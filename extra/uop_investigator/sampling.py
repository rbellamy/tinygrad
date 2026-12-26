"""Bounded search over verified native UOp graphs, using only observed matcher outcomes."""
from __future__ import annotations
import math, random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cache

from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops, UPat
from . import read_uir
from .guards import Chart, Enrich, Observation, Point, Record, Space, campaign, change, local_contrast, hazards, proposals, random_codes
from .domains import at
from .rules import Row, Trace


@dataclass(frozen=True)
class Policy:
    expanded: bool = True
    retain: bool = True
    priority: bool = True
    edges: bool = True


POLICIES = {"fixed":Policy(False,False,False,False), "combined":Policy(True,False,False,False),
            "no_retain":Policy(retain=False), "no_priority":Policy(priority=False), "no_edges":Policy(edges=False), "all":Policy()}


def boundaries(dt: DType) -> list[int]:
    """Representable neighbors of the two limits and each power of two."""
    if dt not in dtypes.ints: return []
    centers = {dt.min,dt.max,0} | {sign<<i for i in range(dt.bitsize) for sign in (-1,1)}
    return sorted({int(v+d) for v in centers for d in (-1,0,1) if dt.min<=v+d<=dt.max})


def checked(u: UOp) -> str | None:
    reason,overflow = hazards(u,signed=True)
    return reason or ("possible_overflow" if overflow else None)


def gate_options(slot: int) -> list[UOp]:
    flag = UOp.param(slot,dtypes.bool,(),vmin_vmax=(0,1))
    options = [UOp.const(False),UOp.const(True),flag,flag.logical_not()]
    for lo,hi in ((-1,1),(0,3)):
        v = UOp.variable(f"cond{slot}_{lo+1}_{hi}",lo,hi)
        for k in (-1,0,1,2): options.extend((v<UOp.const(k),UOp.const(k)<v,v.eq(k)))
    return options


def make_space(p: UPat, op: Ops, dtype: DType, policy: Policy, enrich: Enrich | None, *, scalar: bool=False, solutions: int=1) -> Space:
    """The original domain is a prefix of each axis. A bare integer CONST gets its width from its consumer."""
    from .oracle import potentially_supported, supported
    if scalar and not potentially_supported(p,op): raise ValueError("mandatory native constraint outside scalar oracle domain")
    def admit(root: UOp) -> None:
        if not supported(root): raise ValueError("not in the scalar integer/boolean domain")
    space = Space(p,op,enrich if policy.expanded else None,prefer=dtype,admit=admit if scalar else None,solutions=solutions)
    for chart in space.charts:
        for j,axis in enumerate(chart.axes):
            path = axis.paths[0]
            node = at(chart.base,path)
            if scalar and node.op is Ops.PARAM:
                if node.dtype==dtypes.bool: axis.values = gate_options(j)
                elif node.dtype==dtypes.weakint: axis.values = list(dict.fromkeys([*axis.values,UOp.variable("shared",-1,1)]))
            if node.op is not Ops.CONST or type(node.arg) is not int or not path: continue
            types = {s.dtype for s in at(chart.base,path[:-1]).src if s.dtype in dtypes.ints}
            dt = next(iter(types)) if len(types)==1 else dtype
            if dt not in dtypes.ints: continue
            axis.values = [v for v in axis.values if dt.min<=v.arg<=dt.max]
            if policy.edges: axis.values = list(dict.fromkeys(axis.values+[UOp.const(n) for n in boundaries(dt)]))
    return space


def topology(root: UOp) -> tuple | Ops:
    nodes: dict[UOp,tuple | Ops] = {}
    params: dict[UOp,int] = {}
    def visit(u: UOp) -> tuple | Ops:
        if u.op is Ops.PARAM: return u.op,params.setdefault(u,len(params))
        return u.op if u.op is Ops.CONST else (u.op,tuple(nodes[x] for x in u.src))
    return root.topovisit(visit,nodes)


def locate(space: Space, text: str) -> Point | None:
    root = read_uir(text)
    try: return space.coordinates(root)
    except (ValueError,IndexError): return None


class Schedule:
    """The replay, original-prefix and mutation arms feed one fresh search stream."""
    def __init__(self, fixed: Space, space: Space, policy: Policy, seed: int, budget: int, archive: Iterable[str | tuple[str,...]]=(),
                 mutations: Iterable[Point]=(), sizes: tuple[Point,...] | None=None):
        self.fixed,self.space,self.policy,self.seed,self.budget = fixed,space,policy,seed,budget
        self.archive,self.mutations,self.sizes = archive,mutations,sizes
        self.stats: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()
        self.sources: dict[Point,str] = {}

    def __call__(self, rows: list[Observation]) -> Iterator[Point]:
        seen: set[Point] = set()
        quota = self.budget//4
        def emit(points: Iterable[Point], source: str) -> Iterator[Point]:
            for pt in points:
                if pt in seen: continue
                seen.add(pt)
                self.sources[pt] = source
                before = len(rows)
                yield pt
                if len(rows)>before: self.stats[source] += 1
        for entry in self.archive:
            try: coords = [locate(self.space,g) for g in ((entry,) if isinstance(entry,str) else entry)]
            except (ValueError,KeyError,IndexError,TypeError,AssertionError,RuntimeError):
                self.rejected["unreadable"] += 1
                continue
            if None in coords:
                self.rejected["unavailable"] += 1
                continue
            pending = list(dict.fromkeys(p for p in coords if p is not None and p not in seen))
            if len(rows)+len(pending)<=quota: yield from emit(pending,"replay")
        if self.policy.retain:
            warm: list[Observation] = []
            for pt in proposals(self.fixed,self.seed,self.budget,True,warm):
                if len(rows)>=quota: break
                before = len(rows)
                try: point = self.space.coordinates(self.fixed.build(pt))
                except (ValueError,IndexError): continue
                yield from emit((point,),"prefix")
                if len(rows)>before: warm.append(Observation(pt,rows[-1].isolated,rows[-1].ordered,rows[-1].winner))
        yield from emit(self.mutations,"mutation")
        yield from self.prioritize(rows,seen,self.sizes,ranked=self.policy.priority)

    def prioritize(self, rows: list[Observation], tried: set[Point], sizes: tuple[Point,...] | None=None, *, ranked: bool=True) -> Iterator[Point]:
        space = self.space
        sizes = sizes if sizes is not None else tuple(c.sizes for c in space.charts)
        if len(space.charts)==1:
            yield from self.local(space.charts[0],rows,tried,sizes[0],self.seed,ranked)
            return
        # Each chart has its own coordinate arity and local sibling queue, but only
        # this allocator feeds the one campaign's accepted/rejected probe budget.
        local_rows: list[list[Observation]] = [[] for _ in space.charts]
        local_tried: list[set[Point]] = [set() for _ in space.charts]
        recorded = 0
        def update() -> None:
            nonlocal recorded
            for row in rows[recorded:]:
                i,pt = space.split(row.point)
                local_rows[i].append(Observation(pt,row.isolated,row.ordered,row.winner))
            recorded = len(rows)
        for point in tried:
            i,pt = space.split(point)
            local_tried[i].add(pt)
        update()
        streams = {i:self.local(c,local_rows[i],local_tried[i],sizes[i],self.seed+i*104729,ranked)
                   for i,c in enumerate(space.charts)}
        steps = Counter[int]()
        while streams:
            alternatives = [i for i in streams if i!=0]
            # Give structural alternatives an early probe, then one eighth of the
            # fresh stream; rotate by least attempted chart. Exhausted charts yield
            # their remaining quota to the others.
            alternate = alternatives and (0 not in streams or sum(steps.values())%8==1)
            i = min(alternatives,key=lambda j:(steps[j],j)) if alternate else next(iter(streams))
            try: pt = next(streams[i])
            except StopIteration:
                del streams[i]
                continue
            steps[i] += 1
            point = space.pack(i,pt)
            tried.add(point)
            yield point
            update()

    def local(self, space: Chart, rows: list[Observation], tried: set[Point], sizes: Point, seed: int, ranked: bool) -> Iterator[Point]:
        rng = random.Random(seed)
        forms: list[list[int]] = []
        for a in space.axes:
            ids: dict[tuple | Ops,int] = {}
            forms.append([ids.setdefault(topology(u),len(ids)) for u in a.values])
        numbers = [{v.arg:k for k,v in enumerate(a.values[:n]) if v.op is Ops.CONST and type(v.arg) is int} for a,n in zip(space.axes,sizes)]
        def fresh(pt: Point) -> bool: return all(i<n for i,n in zip(pt,sizes,strict=True))
        @cache
        def shape(pt: Point) -> tuple: return tuple(f[i] for f,i in zip(forms,pt))
        def outcome(row: Observation) -> tuple: return row.isolated,row.ordered,row.winner
        structures: Counter[tuple] = Counter()
        outcomes: Counter[tuple] = Counter()
        visits = [[0]*len(a.values) for a in space.axes]
        expanded: Counter[Point] = Counter()
        # Queue siblings of reached callbacks. Rank sparse outcomes ahead of already common ones.
        queue: dict[Point,tuple[Observation,int]] = {}
        def observe(row: Observation) -> None:
            structures[shape(row.point)] += 1
            outcomes[outcome(row)] += 1
            for j,i in enumerate(row.point): visits[j][i] += 1
            if row.ordered not in ("replace","decline"): return
            for j,a in enumerate(space.axes):
                v = a.values[row.point[j]]
                if v.op is Ops.CONST and type(v.arg) is int:
                    # Probe unit changes, sign changes and relationships to other literals.
                    centers = [v.arg,-v.arg]+[axis.values[k].arg for axis,k in zip(space.axes,row.point)
                                            if axis.values[k].op is Ops.CONST and type(axis.values[k].arg) is int]
                    for x in centers:
                        for delta in (-1,0,1):
                            if (ix:=numbers[j].get(x+delta)) is not None:
                                pt = change(row.point,j,ix)
                                if pt not in tried and fresh(pt): queue[pt] = (row,0)
                for ix in rng.sample(range(sizes[j]),min(4,sizes[j])):
                    pt = change(row.point,j,ix)
                    if pt not in tried and fresh(pt): queue.setdefault(pt,(row,1))
            if not ranked:
                for prev in reversed(rows[:recorded]):
                    if {row.ordered,prev.ordered}!={"replace","decline"}: continue
                    rank = local_contrast(space,row.point,prev.point)
                    if rank is None or rank[0]!=0 or rank[1]<2: continue
                    j = rank[2]
                    pt = change(row.point,j,(row.point[j]+prev.point[j])//2)
                    if pt not in tried and fresh(pt): queue[pt] = (row,0)
                    break

        def novelty(pt: Point) -> tuple:
            return structures[shape(pt)],sum(v[i] for v,i in zip(visits,pt))
        def priority(pt: Point) -> tuple:
            parent,dist = queue[pt]
            return outcomes[outcome(parent)],expanded[parent.point],dist,novelty(pt)

        pool: dict[Point,None] = {}
        starts = iter(random_codes(rng,math.prod(sizes),self.budget*24))
        recorded = 0
        step = 0
        while True:
            while recorded<len(rows):
                observe(rows[recorded])
                recorded += 1
            while len(pool)<20 and (n:=next(starts,None)) is not None:
                if (pt:=space.decode(n,sizes)) not in tried: pool[pt] = None
            if queue and (step%3!=0 or not pool):
                point = min(queue,key=priority) if ranked else next(reversed(queue))
                expanded[queue[point][0].point] += 1
                self.stats["sibling"] += 1
            elif pool:
                point = min(pool,key=novelty) if ranked else next(iter(pool))
                self.stats["discovery"] += 1
            else: break
            pool.pop(point,None)
            queue.pop(point,None)
            tried.add(point)
            step += 1
            yield point


def search(space: Space, index: int, alone: Trace, full: Trace, seed: int, budget: int, *,
           fixed: Space | None=None, policy: Policy=POLICIES["no_retain"], archive: Iterable[str | tuple[str,...]]=(),
           mutations: Iterable[Point]=(), sizes: tuple[Point,...] | None=None,
           check: Callable[[UOp],str | None]=checked, record: Record | None=None) -> Row:
    schedule = Schedule(fixed or space,space,policy,seed,budget,archive,mutations,sizes)
    result = campaign(space,index,alone,full,seed,budget,True,suggest=schedule,check=check,record=record)
    result["sources"] = [schedule.sources.get(tuple(r[0]),"search") for r in result["probes"]]
    result["unavailable"] = dict(schedule.rejected)
    if fixed is not None: result["schedule"] = dict(schedule.stats)
    return result
