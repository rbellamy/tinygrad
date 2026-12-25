"""Black-box guard contrasts on tinygrad's scalar UPat registrations. No callback source or bytecode analysis."""
from __future__ import annotations
import argparse, json, math, random, sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from . import SELECTABLE, source
from .rules import Address, Row, Trace, construct, hint, replace_at, select, validated

Action = Literal["replace","decline","identity","skipped","error"]
Point = tuple[int,...]
Enrich = Callable[[int,DType],Iterable[UOp]]
DIVISION = {Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD}
INTEGERS = sorted({sign*(2**n+delta) for n in range(5) for sign in (-1,1) for delta in (-1,0,1)})
BOUNDS = ((0,15),(1,15),(-16,15),(-16,-1),(-1,1),(0,1),(0,3),(1,3),(2,7),(4,15),(0,63),(1,63),(0,255),(-128,127))


def atoms(slot: int, dt: DType, literal: bool) -> list[UOp]:
    """The same scalar vocabulary at every leaf. UPat and input checks decide admissibility."""
    values = [UOp.const(x,dt) for x in INTEGERS if dt.min<=x<=dt.max]
    if literal: return values
    variables = [UOp.variable(f"v{slot}",lo,hi) if dt==dtypes.weakint else UOp.param(slot,dt,(),vmin_vmax=(lo,hi))
                 for lo,hi in BOUNDS if dt.min<=lo<hi<=dt.max]
    expressions = [u.alu(op,UOp.const(n)) for u in variables[:2] for op in (Ops.ADD,Ops.MUL) for n in (2,3,4)]
    return list(dict.fromkeys(variables+expressions+values))


@dataclass
class Axis:
    paths: list[Address]
    values: list[UOp]


class Space:
    """A tied binding is one coordinate, even if used in multiple places in the expression."""
    def __init__(self, p: UPat, op: Ops, enrich: Enrich | None=None, *, prefer: DType | None=None):
        self.pattern = p
        dt = hint(p) or dtypes.weakint
        self.base = next(construct(p,op,dt,int(p.src is not None),False,prefer=prefer)).root
        slots: dict[object,Axis] = {}
        def visit(u: UOp, pat: UPat | None, path: Address) -> None:
            if u.op in (Ops.PARAM,Ops.CONST):
                if pat and pat.arg is not None: return
                key = pat.name if pat and pat.name else u if u.op is Ops.PARAM else path
                if key not in slots:
                    options = atoms(len(slots),u.dtype,u.op is Ops.CONST)
                    if enrich and u.op is Ops.PARAM:
                        options = list(dict.fromkeys([*options,*enrich(len(slots),u.dtype)]))
                    slots[key] = Axis([],options)
                slots[key].paths.append(path)
                return
            children = pat.src[0] if pat and pat.src else (None,)*len(u.src)
            for j,(node,child) in enumerate(zip(u.src,children)): visit(node,child,path+(j,))
        visit(self.base,p,())
        self.axes = list(slots.values())
        self.size = math.prod(len(a.values) for a in self.axes)

    def decode(self, n: int) -> Point:
        result = []
        for axis in self.axes:
            n,v = divmod(n,len(axis.values))
            result.append(v)
        return tuple(result)

    def build(self, point: Point) -> UOp:
        u = self.base
        for axis,index in zip(self.axes,point,strict=True):
            for path in axis.paths: u = replace_at(u,path,axis.values[index])
        return u


def inadmissible(u: UOp) -> str | None:
    for node in u.toposort():
        if node.op in DIVISION:
            a,b = node.src
            if b.vmin<=0<=b.vmax: return "possible_zero"
            if node.dtype in dtypes.sints and a.vmin<=node.dtype.min and b.vmin<=-1<=b.vmax: return "possible_overflow"
        if node.op in (Ops.SHL,Ops.SHR):
            count = node.src[1]
            width = 64 if node.dtype==dtypes.weakint else min(node.dtype.bitsize,64)
            if count.vmin<0 or count.vmax>=width: return "shift_out_of_range"
        if node.op is Ops.RANGE and node.src[0].vmin<=0: return "bad_extent"
    return None


def action(trace: Row, index: int) -> Action:
    # A decline is credited only if all the target's tried bindings declined.
    for i,status in reversed(trace["calls"]):
        if i==index: return status
    return "skipped"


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


def report(space: Space, rows: list[Observation], ordered: bool) -> Row:
    labels = [r.ordered if ordered else r.isolated for r in rows]
    out: Row = {"labels":dict(Counter(labels))}
    best = None
    for n,kind in enumerate(labels):
        if kind not in ("replace","decline"): continue
        for m in range(n):
            if {kind,labels[m]}!={"replace","decline"}: continue
            rank = contrast(space,rows[n].point,rows[m].point)
            if rank is None or (best is not None and rank>=best): continue
            best = rank
            out.setdefault("first",n+1)
            pos,neg = (n,m) if kind=="replace" else (m,n)
            out.update(axis=rank[2],kind=("integer","bound","slot")[rank[0]],distance=rank[1] if rank[0]!=2 else None,
                       replace=pos,decline=neg)
    return out


def random_codes(rng: random.Random, size: int, count: int) -> list[int]:
    # random.sample(range(...)) uses Py_ssize_t; large Cartesian spaces do not fit.
    count = min(size,count)
    if size <= sys.maxsize: return rng.sample(range(size),count)
    codes: dict[int,None] = {}
    while len(codes)<count: codes[rng.randrange(size)] = None
    return list(codes)


def proposals(space: Space, seed: int, budget: int, guided: bool, rows: list[Observation]) -> Iterator[Point]:
    # Both methods use the same shuffled starts. Only a reached callback can start a local sweep.
    rng = random.Random(seed)
    limit = min(space.size,budget*24)
    starts = iter(random_codes(random.Random(seed),space.size,limit))
    pending: list[Point] = []
    tried: set[Point] = set()
    while len(tried)<limit:
        anchor = not pending
        if anchor:
            code = next(starts,None)
            if code is None: break
            point = space.decode(code)
        else: point = pending.pop()
        if point in tried: continue
        tried.add(point)
        prev_count = len(rows)
        yield point
        if len(rows)==prev_count: continue
        obs = rows[-1]
        if not guided or obs.ordered not in ("replace","decline"): continue
        if anchor:
            # Explore siblings on each axis. Cover adjacent values as well as nonlocal combinations.
            for j,axis in enumerate(space.axes):
                choices = list(range(len(axis.values)))
                for v in rng.sample(choices,min(4,len(choices)))+[point[j]-1,point[j]+1]:
                    if 0<=v<len(choices): pending.append(change(point,j,v))
            rng.shuffle(pending)
        # A bracket suggests another probe. Only concrete observed outcomes earn coverage.
        for prev in reversed(rows[:-1]):
            if {obs.ordered,prev.ordered}!={"replace","decline"}: continue
            rank = contrast(space,point,prev.point)
            if rank is None or rank[0]!=0 or rank[1]<2: continue
            j = rank[2]
            mid = change(point,j,(point[j]+prev.point[j])//2)
            if mid not in tried:
                pending.append(mid)
                break


Suggest = Callable[[list[Observation]],Iterator[Point]]
Record = Callable[[UOp,UOp | None,UOp | None],Row]


def campaign(space: Space, index: int, alone: Trace, full: Trace, seed: int, budget: int, guided: bool, *,
             suggest: Suggest | None=None, check: Callable[[UOp],str | None]=inadmissible, record: Record | None=None) -> Row:
    limit = min(space.size,budget*24)
    tried: set[Point] = set()
    graphs: set[UOp] = set()
    rows: list[Observation] = []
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
            validated(u)
            if not space.pattern.match(u,{}):
                reject["structural_miss"] += 1
                continue
        except Exception as e:
            reject[f"input_{type(e).__name__}"] += 1
            continue
        traces: list[Row | None] = []
        for mode,matcher in (("isolated",alone),("ordered",full)):
            try: traces.append(matcher.dispatch(u))
            except Exception as e:
                errors.append(dict(probe=len(rows),phase=mode,uir=validated(u),error=f"{type(e).__name__} {str(e)[:160]}"))
                traces.append(None)
        single,ordered = traces
        obs = Observation(point,action(single,index) if single is not None else "error",
                          action(ordered,index) if ordered is not None else "error",ordered["winner"] if ordered is not None else None)
        if record is not None:
            ev = record(u,alone.last_result,full.last_result)
            for label,trace in zip(("isolated","ordered"),traces,strict=True):
                if trace is None: ev[f"{label}_check"] = dict(status="dispatch-error",assignments=0)
            evidence.append(dict(probe=len(rows),**ev))
        rows.append(obs)
        if len(rows)>=budget or len(tried)>=limit: break
    result = dict(tried=len(tried),rejected=dict(reject),errors=errors,isolated=report(space,rows,False),ordered=report(space,rows,True),
                  probes=[[r.point,r.isolated,r.ordered,r.winner] for r in rows])
    if record is not None: result["evidence"] = evidence
    return result


def run(pm: PatternMatcher, ids: list[int], seeds: list[int], budget: int) -> Row:
    results: Row = {}
    full = Trace(pm,range(len(pm.patterns)))
    for index in ids:
        p = pm.patterns[index][0]
        alone = Trace(pm,[index])
        for op in sorted(p.op or (),key=lambda x:x.name):
            key = f"{index}/{op.name}"
            group = results[key] = dict(source=source(p),runs={})
            try: space = Space(p,op)
            except Exception as e:
                group["unsupported"] = f"{type(e).__name__} {str(e)[:160]}"
                continue
            group["axes"] = [dict(paths=a.paths,size=len(a.values)) for a in space.axes]
            for seed in seeds:
                for method in ("uniform","guided"):
                    group["runs"][f"{method}/{seed}"] = campaign(space,index,alone,full,seed,budget,method=="guided")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=SELECTABLE,default="symbolic")
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--ops",nargs="+",choices=Ops.__members__)
    choose.add_argument("--rule",type=int,action="append")
    parser.add_argument("--seeds",type=int,nargs="+",default=[19,47,83])
    parser.add_argument("--budget",type=int,default=128)
    parser.add_argument("--save",type=Path)
    args = parser.parse_args()
    pm = SELECTABLE[args.stage]
    ids = args.rule or select(pm,{Ops[name] for name in args.ops})
    if args.budget<1 or not ids or any(i<0 or i>=len(pm.patterns) for i in ids): parser.error("invalid budget or registration")
    data = run(pm,ids,args.seeds,args.budget)
    if args.save:
        args.save.write_text(json.dumps(dict(stage=args.stage,budget=args.budget,groups=data),separators=(",",":"))+"\n")
    for key,g in data.items():
        print(key,g.get("unsupported",""))
        for label,r in g["runs"].items():
            print(f"  {label}  probes={len(r['probes'])}  isolated={r['isolated'].get('first')}  ordered={r['ordered'].get('first')}"
                  f"  {r['ordered']['labels']}")
            if "first" in r["ordered"]:
                i,op = key.split("/")
                space = Space(pm.patterns[int(i)][0],Ops[op])
                for side in ("replace","decline"):
                    print(side,validated(space.build(tuple(r["probes"][r["ordered"][side]][0]))),sep="\n")
    if any(r["errors"] for g in data.values() for r in g["runs"].values()): raise SystemExit(1)


if __name__=="__main__": main()
