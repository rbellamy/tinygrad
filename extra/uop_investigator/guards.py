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
from .domains import Address, Candidate, at, branching, replace_at, subpatterns, witnesses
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


class Chart:
    """One constraint assignment and its tied value coordinates."""
    def __init__(self, candidate: Candidate, enrich: Enrich | None):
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
                    if enrich and u.op is Ops.PARAM: options = list(dict.fromkeys([*options,*enrich(len(slots),u.dtype)]))
                    slots[key] = Axis([],options,UOp.variable(f"__axis{len(slots)}",0,1,u.dtype))
                slots[key].paths.append(path)
                return slots[key].placeholder
            return u.replace(src=tuple(visit(node,path+(j,)) for j,node in enumerate(u.src)))
        self.template = visit(self.base,())
        self.axes = list(slots.values())

    @property
    def sizes(self) -> Point: return tuple(len(a.values) for a in self.axes)

    @property
    def size(self) -> int: return math.prod(self.sizes)

    def decode(self, n: int, sizes: Point | None=None) -> Point:
        result = []
        for size in self.sizes if sizes is None else sizes:
            n,v = divmod(n,size)
            result.append(v)
        return tuple(result)

    def instantiate(self, values: Iterable[UOp]) -> UOp:
        nodes = dict(zip((a.placeholder for a in self.axes),values,strict=True))
        return self.template.topovisit(lambda u:u.replace(src=tuple(nodes[x] for x in u.src)) if u.src else u,nodes)

    def build(self, point: Point) -> UOp:
        return self.instantiate(a.values[i] for a,i in zip(self.axes,point,strict=True))

    def put(self, j: int, v: UOp) -> int:
        values = self.axes[j].values
        if v not in values: values.append(v)
        return values.index(v)

    def coordinates(self, root: UOp, extend: bool=False) -> Point:
        values = [at(root,a.paths[0]) for a in self.axes]
        if self.instantiate(values) is not root: raise ValueError("slot reconstruction changed graph")
        if extend:
            for a,v in zip(self.axes,values,strict=True):
                original = at(self.base,a.paths[0])
                if original.dtype!=v.dtype or (original.op is Ops.CONST and v.op is not Ops.CONST): raise ValueError("slot incompatible")
            return tuple(self.put(j,v) for j,v in enumerate(values))
        return tuple(a.values.index(v) for a,v in zip(self.axes,values,strict=True))


class Space:
    """A disjoint union of charts; a point identifies one structural assignment and its values."""
    def __init__(self, p: UPat, op: Ops, enrich: Enrich | None=None, *, prefer: DType | None=None, admit: Callable[[UOp],None] | None=None,
                 solutions: int=1):
        self.pattern = p
        self.charts: list[Chart] = []
        def accept(root: UOp) -> None:
            if admit is not None: admit(root)
            validated(root)
            if not p.match(root,{}): raise ValueError("constructed root does not match")
        # Type defaults are fallbacks for a requested dtype, not additional structure.
        # Explore native permutations, disjunctions, op/dtype choices and repetitions.
        diverse = branching(p) or any(isinstance(t._in_src,UPat) or len(t.match_dtype or ())>1 for t in subpatterns(p))
        for candidate in witnesses(p,op,prefer,accept):
            chart = Chart(candidate,enrich)
            if not any(c.template is chart.template and c.axes==chart.axes for c in self.charts):
                self.charts.append(chart)
            if len(self.charts)>=solutions or not diverse: break

    @classmethod
    def literal(cls, p: UPat, root: UOp, path: Address, values: list[int]) -> Space:
        space = cls.__new__(cls)
        chart = Chart.__new__(Chart)
        space.pattern,space.charts = p,[chart]
        chart.base = root
        placeholder = UOp.variable("__literal_axis",0,1,at(root,path).dtype)
        chart.axes = [Axis([path],[UOp.const(v) for v in values],placeholder)]
        chart.template = replace_at(root,path,placeholder)
        return space

    @property
    def base(self) -> UOp: return self.charts[0].base
    @property
    def template(self) -> UOp: return self.charts[0].template
    @property
    def axes(self) -> list[Axis]: return self.charts[0].axes
    @property
    def size(self) -> int: return sum(c.size for c in self.charts)
    def split(self, pt: Point) -> tuple[int,Point]: return (pt[0],pt[1:]) if len(self.charts)>1 else (0,pt)
    def pack(self, chart: int, pt: Point) -> Point: return (chart,*pt) if len(self.charts)>1 else pt
    def decode(self, n: int, sizes: Point | None=None) -> Point:
        if sizes is not None: return self.pack(0,self.charts[0].decode(n,sizes))
        for i,c in enumerate(self.charts):
            if n<c.size: return self.pack(i,c.decode(n))
            n -= c.size
        raise IndexError("point outside space")
    def instantiate(self, values: Iterable[UOp]) -> UOp: return self.charts[0].instantiate(values)
    def build(self, point: Point) -> UOp:
        i,pt = self.split(point)
        return self.charts[i].build(pt)
    def coordinates(self, root: UOp, extend: bool=False) -> Point:
        for expand in (False,True) if extend else (False,):
            for i,c in enumerate(self.charts):
                try: return self.pack(i,c.coordinates(root,expand))
                except (ValueError,IndexError,KeyError,TypeError): continue
        raise ValueError("graph outside synthesized charts")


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
    i,a = space.split(a)
    k,b = space.split(b)
    return local_contrast(space.charts[i],a,b) if i==k else None


def local_contrast(chart: Chart, a: Point, b: Point) -> tuple[int,int,int] | None:
    """Adjacent integers, one changed interval endpoint, then any single-coordinate edit."""
    diff = [j for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
    if len(diff)!=1: return None
    j = diff[0]
    x,y = (chart.axes[j].values[p[j]] for p in (a,b))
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
        chart,local = space.split(point)
        for axis in range(len(local)):
            projection = (chart,axis,local[:axis],local[axis+1:])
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
        if len(space.charts)>1: out["chart"] = space.split(rows[pos].point)[0]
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
    if len(space.charts)>1: result["chart_probes"] = dict(Counter(space.split(r.point)[0] for r in rows))
    if record is not None: result["evidence"] = evidence
    return result


def studies(pm: PatternMatcher, ids: list[int], seeds: list[int], budget: int, arms: Mapping[str,tuple[Enrich | None,bool]],
            *, vocabulary: bool=False, solutions: int=1) -> Row:
    results: Row = {}
    full = Trace(pm,range(len(pm.patterns)))
    for index in ids:
        p,alone = pm.patterns[index][0],Trace(pm,[index])
        for op in sorted(p.op or (),key=lambda x:x.name):
            group = results[f"{index}/{op.name}"] = dict(axes={},runs={}) if vocabulary else dict(source=source(p),runs={})
            for name,(enrich,guided) in arms.items():
                try: space = Space(p,op,enrich,solutions=solutions)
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


def run(pm: PatternMatcher, ids: list[int], seeds: list[int], budget: int, solutions: int=1) -> Row:
    return studies(pm,ids,seeds,budget,{"uniform":(None,False),"guided":(None,True)},solutions=solutions)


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
    parser.add_argument("--solutions",type=int,default=1)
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
    if args.budget<1 or args.solutions<1 or not ids or (args.rule and set(ids)!=set(args.rule)) or any(i<0 or i>=len(pm.patterns) for i in ids):
        parser.error("invalid budget or registration")
    data = (compare(pm,ids,json.loads(args.catalog.read_text()),args.seeds,args.budget,args.solutions) if vocabulary
            else run(pm,ids,args.seeds,args.budget,args.solutions))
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
