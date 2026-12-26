"""Black-box guard contrasts on tinygrad's scalar UPat registrations. No callback source or bytecode analysis."""
from __future__ import annotations
import argparse, json, math, random, sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from . import SELECTABLE, source
from .domains import Address, at, branching, construct, hint, replace_at
from .rules import Action, Row, Trace, action as action, dispatch_pair, select, validated

Point = tuple[int,...]
Enrich = Callable[[int,DType],Iterable[UOp]]
DIVISION = {Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD}
INTEGERS = sorted({sign*(2**n+delta) for n in range(5) for sign in (-1,1) for delta in (-1,0,1)})
BOUNDS = ((0,15),(1,15),(-16,15),(-16,-1),(-1,1),(0,1),(0,3),(1,3),(2,7),(4,15),(0,63),(1,63),(0,255),(-128,127))


def bounded_param(slot: int, dt: DType, lo: int, hi: int) -> UOp:
    # The interval is part of the binding identity when generating independent axes.
    index = BOUNDS.index((lo,hi))
    return UOp.variable(f"v{slot}_{index}",lo,hi) if dt==dtypes.weakint else UOp.param(100000+slot*len(BOUNDS)+index,dt,(),vmin_vmax=(lo,hi))


def atoms(slot: int, dt: DType, literal: bool) -> list[UOp]:
    """The same scalar vocabulary at every leaf. UPat and input checks decide admissibility."""
    values = [UOp.const(x,dt) for x in INTEGERS if dt.min<=x<=dt.max]
    if literal: return values
    variables = [bounded_param(slot,dt,lo,hi)
                 for lo,hi in BOUNDS if dt.min<=lo<hi<=dt.max]
    expressions = [u.alu(op,UOp.const(n)) for u in variables[:2] for op in (Ops.ADD,Ops.MUL) for n in (2,3,4)]
    return list(dict.fromkeys(variables+expressions+values))


@dataclass
class Axis:
    paths: list[Address]
    values: list[UOp]
    placeholder: UOp


class Space:
    """A tied binding is one coordinate, even if used in multiple places in the expression."""
    def __init__(self, p: UPat, op: Ops, enrich: Enrich | None=None, *, prefer: DType | None=None):
        self.pattern = p
        dt = hint(p) or dtypes.weakint
        types = tuple(dict.fromkeys((dt,hint(p,prefer=prefer) or prefer or dt,prefer or dt,dtypes.weakint)))
        failures = []
        seen: set[UOp] = set()
        for variant,reverse,dtype in ((v,r,t) for v in range(16 if branching(p) else 1) for r in (False,True) for t in types):
            try:
                candidate = next(construct(p,op,dtype,int(p.src is not None),reverse,prefer=prefer,variant=variant))
                if candidate.root in seen: continue
                seen.add(candidate.root)
                validated(candidate.root)
                if not p.match(candidate.root,{}): raise ValueError("constructed root does not match")
                break
            except (ArithmeticError,ValueError,RuntimeError,AssertionError,KeyError,TypeError) as e: failures.append(e)
        else: raise failures[0]
        self.base = candidate.root
        slots: dict[object,Axis] = {}
        def visit(u: UOp, path: Address) -> UOp:
            canonical = next((candidate.aliases[path[:i]]+path[i:] for i in range(len(path),-1,-1) if path[:i] in candidate.aliases),path)
            pat = candidate.patterns.get(canonical)
            if u.op in (Ops.PARAM,Ops.CONST):
                if pat and pat.arg is not None: return u
                key = pat.name if pat and pat.name else u if u.op is Ops.PARAM else canonical
                if key not in slots:
                    options = atoms(len(slots),u.dtype,u.op is Ops.CONST)
                    if enrich and u.op is Ops.PARAM:
                        options = list(dict.fromkeys([*options,*enrich(len(slots),u.dtype)]))
                    slots[key] = Axis([],options,UOp.variable(f"__axis{len(slots)}",0,1,u.dtype))
                slots[key].paths.append(path)
                return slots[key].placeholder
            return u.replace(src=tuple(visit(node,path+(j,)) for j,node in enumerate(u.src)))
        self.template = visit(self.base,())
        self.axes = list(slots.values())

    @classmethod
    def literal(cls, p: UPat, root: UOp, path: Address, values: list[int]) -> Space:
        space = cls.__new__(cls)
        space.pattern,space.base = p,root
        placeholder = UOp.variable("__literal_axis",0,1,at(root,path).dtype)
        space.axes = [Axis([path],[UOp.const(v) for v in values],placeholder)]
        space.template = replace_at(root,path,placeholder)
        return space

    @property
    def size(self) -> int: return math.prod(len(a.values) for a in self.axes)

    def decode(self, n: int, sizes: tuple[int,...] | None=None) -> Point:
        result = []
        for size in sizes if sizes is not None else tuple(len(a.values) for a in self.axes):
            n,v = divmod(n,size)
            result.append(v)
        return tuple(result)

    def instantiate(self, values: Iterable[UOp]) -> UOp:
        nodes = dict(zip((a.placeholder for a in self.axes),values,strict=True))
        return self.template.topovisit(lambda u:u.replace(src=tuple(nodes[x] for x in u.src)) if u.src else u,nodes)

    def build(self, point: Point) -> UOp:
        return self.instantiate(a.values[i] for a,i in zip(self.axes,point,strict=True))

    def coordinates(self, root: UOp, extend: bool=False) -> Point:
        values = [at(root,a.paths[0]) for a in self.axes]
        if self.instantiate(values) is not root: raise ValueError("slot reconstruction changed graph")
        if extend:
            for a,v in zip(self.axes,values,strict=True):
                original = at(self.base,a.paths[0])
                if original.dtype!=v.dtype or (original.op is Ops.CONST and v.op is not Ops.CONST): raise ValueError("slot incompatible")
            for a,v in zip(self.axes,values,strict=True):
                if v not in a.values: a.values.append(v)
        return tuple(a.values.index(v) for a,v in zip(self.axes,values,strict=True))


def hazards(u: UOp, *, signed: bool=False) -> tuple[str | None,bool]:
    overflow = False
    for node in u.toposort():
        if node.op in DIVISION:
            a,b = node.src
            if b.vmin<=0<=b.vmax: return "possible_zero",False
            if node.dtype in dtypes.sints and a.vmin<=node.dtype.min and b.vmin<=-1<=b.vmax: return "possible_overflow",False
        if node.op in (Ops.SHL,Ops.SHR):
            count = node.src[1]
            width = 64 if node.dtype==dtypes.weakint else min(node.dtype.bitsize,64)
            if count.vmin<0 or count.vmax>=width: return "shift_out_of_range",False
        if node.op is Ops.RANGE and node.src[0].vmin<=0: return "bad_extent",False
        if signed and node.dtype in dtypes.sints and (node.vmin<node.dtype.min or node.vmax>node.dtype.max): overflow = True
    return None,overflow


def inadmissible(u: UOp) -> str | None: return hazards(u)[0]


@dataclass(frozen=True)
class Observation:
    point: Point
    isolated: Action
    ordered: Action
    winner: int | None


def change(point: Point, axis: int, value: int) -> Point:
    return point[:axis]+(value,)+point[axis+1:]


def contrast(space: Space, a: Point, b: Point) -> tuple[int,int,int] | None:
    """Sort by adjacent or closer integers, then one changed interval endpoint, then any single-slot edit."""
    diff = [j for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
    if len(diff)!=1: return None
    j = diff[0]
    x,y = (space.axes[j].values[p[j]] for p in (a,b))
    if x.op==y.op==Ops.CONST and type(x.arg) is int and type(y.arg) is int: return 0,abs(x.arg-y.arg),j
    if x.op==y.op==Ops.PARAM and (x.vmin==y.vmin or x.vmax==y.vmax): return 1,int(abs(x.vmin-y.vmin)+abs(x.vmax-y.vmax)),j
    return 2,0,j


def contrasts(space: Space, points: list[Point], labels: Sequence[str]) -> Iterator[tuple[int,int,tuple[int,int,int]]]:
    """All opposite decisions at Hamming distance one, in observation order."""
    buckets: dict[tuple,list[int]] = {}
    for j,(point,label) in enumerate(zip(points,labels,strict=True)):
        if label not in ("replace","decline"): continue
        other = "decline" if label=="replace" else "replace"
        matches = []
        for axis in range(len(point)):
            projection = (axis,point[:axis],point[axis+1:])
            for k in buckets.get((other,*projection),[]):
                if (rank:=contrast(space,point,points[k])) is not None: matches.append((k,rank))
            buckets.setdefault((label,*projection),[]).append(j)
        for k,rank in sorted(matches): yield j,k,rank


def report(space: Space, rows: list[Observation], ordered: bool) -> Row:
    labels = [r.ordered if ordered else r.isolated for r in rows]
    out: Row = {"labels":dict(Counter(labels))}
    best = None
    for n,m,rank in contrasts(space,[r.point for r in rows],labels):
        if best is not None and rank>=best: continue
        best = rank
        out.setdefault("first",n+1)
        pos,neg = (n,m) if labels[n]=="replace" else (m,n)
        out.update(axis=rank[2],kind=("integer","bound","slot")[rank[0]],distance=rank[1] if rank[0]!=2 else None,replace=pos,decline=neg)
    return out


def random_codes(rng: random.Random, size: int, count: int) -> list[int]:
    # random.sample(range(...)) uses Py_ssize_t; large Cartesian spaces do not fit.
    count = min(size,count)
    if size <= sys.maxsize: return rng.sample(range(size),count)
    codes: dict[int,None] = {}
    while len(codes)<count: codes[rng.randrange(size)] = None
    return list(codes)


def proposals(space: Space, seed: int, budget: int, guided: bool, rows: list[Observation]) -> Iterator[Point]:
    if not guided:
        yield from map(space.decode,random_codes(random.Random(seed),space.size,budget*24))
    else:
        from .sampling import Schedule, POLICIES
        yield from Schedule(space,space,POLICIES["fixed"],seed,budget).prioritize(rows,set(),ranked=False)


Suggest = Callable[[list[Observation]],Iterator[Point]]
Record = Callable[[UOp,UOp | None,UOp | None,str],Row]


class ProbeResult(dict[str,Any]):
    """The serialized report plus transient, already-validated inputs for downstream consumers."""
    def __init__(self, inputs: list[tuple[UOp,str]], **fields: Any):
        super().__init__(fields)
        self.inputs = inputs


def recorded_inputs(space: Space, result: Row) -> list[tuple[UOp,str]]:
    if isinstance(result,ProbeResult): return result.inputs
    return [(u,validated(u)) for r in result["probes"] for u in (space.build(tuple(r[0])),)]


def campaign(space: Space, index: int, alone: Trace, full: Trace, seed: int, budget: int, guided: bool, *,
             suggest: Suggest | None=None, check: Callable[[UOp],str | None]=inadmissible, record: Record | None=None) -> ProbeResult:
    limit = min(space.size,budget*24)
    tried: set[Point] = set()
    graphs: set[UOp] = set()
    rows: list[Observation] = []
    inputs: list[tuple[UOp,str]] = []
    reject: Counter[str] = Counter()
    errors: list[Row] = []
    evidence: list[Row] = []
    stream = suggest(rows) if suggest else proposals(space,seed,budget,guided,rows)
    for point in stream:
        if len(rows)>=budget or len(tried)>=limit: break
        if point in tried: continue
        tried.add(point)
        try:
            u = space.build(point)
            if u in graphs:
                reject["duplicate"] += 1
                continue
            graphs.add(u)
            if reason:=check(u):
                reject[reason] += 1
                continue
            text = validated(u)
            if not space.pattern.match(u,{}):
                reject["structural_miss"] += 1
                continue
        except Exception as e:
            reject[f"input_{type(e).__name__}"] += 1
            continue
        dispatch,failures = dispatch_pair(u,index,alone,full)
        inputs.append((u,text))
        errors.extend(dict(probe=len(rows),phase=phase,uir=text,error=error) for phase,error in failures.items())
        if record is not None:
            ev = record(u,alone.last_result,full.last_result,text)
            for phase in failures: ev[f"{phase}_check"] = dict(status="dispatch-error",assignments=0)
            evidence.append(dict(probe=len(rows),**ev))
        rows.append(Observation(point,dispatch["isolated"]["action"],dispatch["ordered"]["action"],dispatch["ordered"]["winner"]))
        if len(rows)>=budget or len(tried)>=limit: break
    result = ProbeResult(inputs,tried=len(tried),rejected=dict(reject),errors=errors,
                         isolated=report(space,rows,False),ordered=report(space,rows,True),
                  probes=[[r.point,r.isolated,r.ordered,r.winner] for r in rows])
    if record is not None: result["evidence"] = evidence
    return result


def studies(pm: PatternMatcher, ids: list[int], seeds: list[int], budget: int, arms: Mapping[str,tuple[Enrich | None,bool]],
            *, vocabulary: bool=False) -> Row:
    results: Row = {}
    full = Trace(pm,range(len(pm.patterns)))
    for index in ids:
        p,alone = pm.patterns[index][0],Trace(pm,[index])
        for op in sorted(p.op or (),key=lambda x:x.name):
            group = results[f"{index}/{op.name}"] = dict(axes={},runs={}) if vocabulary else dict(source=source(p),runs={})
            for name,(enrich,guided) in arms.items():
                try: space = Space(p,op,enrich)
                except Exception as e:
                    error = f"{type(e).__name__} {str(e)[:160]}"
                    if vocabulary: group.setdefault("unsupported",{})[name] = error
                    else: group["unsupported"] = error
                    continue
                if vocabulary: group["axes"][name] = [len(a.values) for a in space.axes]
                else: group["axes"] = [dict(paths=a.paths,size=len(a.values)) for a in space.axes]
                for seed in seeds:
                    result = campaign(space,index,alone,full,seed,budget,guided)
                    if "first" in result["ordered"]:
                        result["witnesses"] = {side:result.inputs[result["ordered"][side]][1] for side in ("replace","decline")}
                    group["runs"][f"{name}/{seed}"] = dict(result)
    return results


def run(pm: PatternMatcher, ids: list[int], seeds: list[int], budget: int) -> Row:
    return studies(pm,ids,seeds,budget,{"uniform":(None,False),"guided":(None,True)})


def main(vocabulary: bool=False) -> None:
    from .vocabulary import compare, mine
    parser = argparse.ArgumentParser(description="Compare vocabulary sources" if vocabulary else __doc__)
    parser.add_argument("--stage",choices=SELECTABLE,default="symbolic")
    choose = parser if vocabulary else parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--ops",nargs="+",choices=Ops.__members__,required=vocabulary)
    choose.add_argument("--rule",type=int,action="append")
    if vocabulary:
        action = parser.add_mutually_exclusive_group(required=True)
        action.add_argument("--mine",type=Path,help="collect non-target patterns and workload inputs")
        action.add_argument("--catalog",type=Path,help="compare graph vocabularies from a saved catalog")
    parser.add_argument("--seeds",type=int,nargs="+",default=[19,47,83])
    parser.add_argument("--budget",type=int,default=128)
    parser.add_argument("--save",type=Path)
    args = parser.parse_args()
    ops = {Ops[n] for n in args.ops or []}
    if vocabulary and args.mine:
        catalog = mine(args.stage,ops)
        args.mine.write_text(json.dumps(catalog,indent=2)+"\n")
        print(f"{len(catalog['entries'])} fragments from {sum(catalog['passes'].values())} pass inputs and {args.stage} patterns")
        return
    pm = SELECTABLE[args.stage]
    ids = select(pm,ops) if ops else args.rule or []
    if args.rule: ids = [i for i in ids if i in args.rule]
    if args.budget<1 or not ids or (args.rule and set(ids)!=set(args.rule)) or any(i<0 or i>=len(pm.patterns) for i in ids):
        parser.error("invalid budget or registration")
    data = compare(pm,ids,json.loads(args.catalog.read_text()),args.seeds,args.budget) if vocabulary else run(pm,ids,args.seeds,args.budget)
    if args.save: args.save.write_text(json.dumps(dict(stage=args.stage,budget=args.budget,groups=data),separators=(",",":"))+"\n")
    for key,g in data.items():
        print(key,g.get("unsupported",""))
        for label,r in g["runs"].items():
            print(f"  {label}  probes={len(r['probes'])}  isolated={r['isolated'].get('first')}  ordered={r['ordered'].get('first')}"
                  f"  {r['ordered']['labels']}")
            if not vocabulary:
                for side,text in r.get("witnesses",{}).items(): print(side,text,sep="\n")
    if any((vocabulary and g.get("unsupported")) or any(r["errors"] for r in g["runs"].values()) for g in data.values()): raise SystemExit(1)


if __name__=="__main__": main()
