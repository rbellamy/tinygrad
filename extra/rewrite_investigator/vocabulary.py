"""Discover reusable scalar UOp fragments and compare them with the fixed guard-search vocabulary."""
from __future__ import annotations
import argparse, json
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from . import SELECTABLE, read_uir
from .guards import BOUNDS, Space, atoms, campaign, inadmissible
from .rules import Row, Trace, construct, hint, select, validated

# Keep only binary integer operations whose input domains we can check. No harvested memory access survives.
BINARY = {Ops.ADD,Ops.MUL,Ops.MAX,Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD,Ops.AND,Ops.OR,Ops.XOR}
ARMS = ("fixed","patterns","traces","combined")


def template(root: UOp, depth: int) -> UOp | None:
    """Cut to a bounded expression with at most two independent inputs. Keep aliases and literal equality."""
    params: dict[UOp,UOp] = {}
    literals: dict[int,UOp] = {}
    def cut(u: UOp, left: int) -> UOp:
        if u.op is Ops.CONST and type(u.arg) is int:
            if u.arg not in literals: literals[u.arg] = UOp.const(2+len(literals))
            return literals[u.arg]
        if left and u.op in BINARY and len(u.src)==2:
            return UOp(u.op,tuple(cut(x,left-1) for x in u.src))
        if u not in params: params[u] = UOp.variable(f"p{len(params)}",0,15)
        return params[u]
    if root.op not in BINARY or len(root.src)!=2 or root.dtype not in dtypes.ints+(dtypes.weakint,): return None
    expr = cut(root,depth)
    return expr if 1<=len(params)<=2 else None


def subpatterns(p: UPat) -> Iterator[UPat]:
    yield p
    if p.strict_length:
        for child in p.src[0]: yield from subpatterns(child)


class Miner:
    def __init__(self, excluded: set[Ops]):
        self.excluded = excluded
        self.origins: dict[UOp,dict[str,set[str]]] = {}
        self.skipped: Counter[str] = Counter()

    def graph(self, root: UOp, kind: str, label: str) -> None:
        blocked: set[UOp] = set()
        for u in root.toposort():
            if u.op in self.excluded or any(x in blocked for x in u.src):
                blocked.add(u)
                continue
            if u.op not in BINARY: continue
            for depth in (1,2):
                if (expr:=template(u,depth)) is None: continue
                self.origins.setdefault(expr,{}).setdefault(kind,set()).add(label)

    def patterns(self, pm: PatternMatcher) -> None:
        for i,(p,_) in enumerate(pm.patterns):
            parts = list(subpatterns(p))
            if any(set(t.op or ())&self.excluded for t in parts): continue
            for part in parts:
                for op in sorted(set(part.op or ())&BINARY,key=lambda o:o.name):
                    try: root = next(construct(part,op,hint(part) or dtypes.weakint,2,False)).root
                    except (ValueError,RuntimeError,AssertionError,TypeError,ArithmeticError) as exc:
                        self.skipped[type(exc).__name__] += 1
                        continue
                    self.graph(root,"patterns",str(i))

    def catalog(self) -> Row:
        entries = [dict(uir=validated(u),origins={k:sorted(v) for k,v in sorted(origins.items())}) for u,origins in self.origins.items()]
        return dict(excluded=sorted(op.name for op in self.excluded),skipped=dict(self.skipped),
                    entries=sorted(entries,key=lambda e:e["uir"]))


def mine(stage: str, excluded: set[Ops]) -> Row:
    from .workloads import CASES
    from .pipeline import trace
    miner = Miner(excluded)
    miner.patterns(SELECTABLE[stage])
    counts: Counter[str] = Counter()
    def record(name: str, root: UOp) -> None:
        counts[workload] += 1
        miner.graph(root,"traces",f"{workload}/{name}")
    for workload in CASES:
        trace(UPat(),workload,on_input=record)
    return dict(stage=stage,passes=dict(counts),**miner.catalog())


def bind(expr: UOp, slot: int, dt: DType, variant: int) -> UOp:
    """Instantiate native placeholders in a private namespace. The target pattern's dtype controls the result."""
    env: dict[UOp,UOp] = {}
    def instantiate(u: UOp) -> UOp:
        if u in env: return env[u]
        if u.op is Ops.PARAM:
            pos = len(env)
            bounds = [(lo,hi) for lo,hi in BOUNDS if dt.min<=lo<hi<=dt.max]
            lo,hi = bounds[(variant+pos)%len(bounds)]
            num = slot if pos==0 else 1000+slot
            env[u] = (UOp.variable(f"v{num}",lo,hi) if dt==dtypes.weakint else UOp.param(num,dt,(),vmin_vmax=(lo,hi)))
            return env[u]
        if u.op is Ops.CONST: return UOp.const(u.arg+variant%4)
        if u.op not in BINARY or len(u.src)!=2: raise ValueError("unsupported vocabulary entry")
        return UOp(u.op,tuple(instantiate(x) for x in u.src))
    return instantiate(expr)


class Vocabulary:
    def __init__(self, catalog: Row, arm: str):
        if arm not in ARMS: raise ValueError(arm)
        self.templates = [(n,read_uir(e["uir"])) for n,e in enumerate(catalog["entries"]) if arm=="combined" or arm in e["origins"]]

    @lru_cache(maxsize=64)
    def __call__(self, slot: int, dt: DType) -> tuple[UOp,...]:
        if dt not in dtypes.ints+(dtypes.weakint,): return ()
        # Index variants by the full catalog so the combined arm is exactly the union of the two single-source arms.
        existing = set(atoms(slot,dt,False))
        additions: dict[UOp,None] = {}
        for n,expr in self.templates:
            variants: set[UOp] = set()
            for step in range(len(BOUNDS)):
                u = bind(expr,slot,dt,n+step*5)
                if u in existing or u.dtype!=dt or inadmissible(u): continue
                variants.add(u)
                additions[u] = None
                if len(variants)==2: break
        return tuple(additions)


def compare(pm: PatternMatcher, ids: list[int], catalog: Row, seeds: list[int], budget: int) -> Row:
    full = Trace(pm,range(len(pm.patterns)))
    vocabularies = {name:Vocabulary(catalog,name) for name in ARMS}
    results: Row = {}
    for i in ids:
        p = pm.patterns[i][0]
        alone = Trace(pm,[i])
        for op in sorted(p.op or (),key=lambda o:o.name):
            group: Row = dict(axes={},runs={})
            results[f"{i}/{op.name}"] = group
            for name,vocab in vocabularies.items():
                try: space = Space(p,op,None if name=="fixed" else vocab)
                except Exception as e:
                    group.setdefault("unsupported",{})[name] = f"{type(e).__name__} {str(e)[:160]}"
                    continue
                group["axes"][name] = [len(a.values) for a in space.axes]
                for seed in seeds:
                    group["runs"][f"{name}/{seed}"] = campaign(space,i,alone,full,seed,budget,True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=SELECTABLE,default="symbolic")
    parser.add_argument("--ops",nargs="+",choices=Ops.__members__,required=True,help="select exclusive root sets or exclude donors while mining")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--mine",type=Path,help="collect non-target patterns and workload inputs, then stop")
    action.add_argument("--catalog",type=Path,help="run the controlled comparison on an existing catalog")
    parser.add_argument("--rule",type=int,action="append",help="restrict to these registrations in the selected family")
    parser.add_argument("--seeds",type=int,nargs="+",default=[19,47,83])
    parser.add_argument("--budget",type=int,default=128)
    parser.add_argument("--save",type=Path)
    args = parser.parse_args()
    ops = {Ops[n] for n in args.ops}
    if args.mine:
        catalog = mine(args.stage,ops)
        args.mine.write_text(json.dumps(catalog,indent=2)+"\n")
        print(f"{len(catalog['entries'])} fragments from {sum(catalog['passes'].values())} pass inputs and {args.stage} patterns")
        return
    catalog = json.loads(args.catalog.read_text())
    pm = SELECTABLE[args.stage]
    ids = [i for i in select(pm,ops) if not args.rule or i in args.rule]
    if not ids or (args.rule and set(ids)!=set(args.rule)) or args.budget<1: parser.error("invalid registration or budget")
    results = compare(pm,ids,catalog,args.seeds,args.budget)
    if args.save:
        args.save.write_text(json.dumps(dict(stage=args.stage,budget=args.budget,groups=results),separators=(",",":"))+"\n")
    for key,g in results.items():
        print(key,g.get("unsupported",""))
        for label,r in g["runs"].items():
            print(f"  {label}  probes={len(r['probes'])}  first pair={r['ordered'].get('first')}  {r['ordered']['labels']}")
    if any(g.get("unsupported") or any(r["errors"] for r in g["runs"].values()) for g in results.values()): raise SystemExit(1)


if __name__=="__main__": main()
