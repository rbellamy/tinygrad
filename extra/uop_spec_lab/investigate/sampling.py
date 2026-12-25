"""Bounded search over verified native UOp graphs, using only observed matcher outcomes."""
from __future__ import annotations
import math, random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops, UPat
from . import read_uir
from .guards import Enrich, Observation, Point, Space, campaign, change, inadmissible, proposals
from .rules import Row, Trace, validated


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
    if reason:=inadmissible(u): return reason
    for node in u.toposort():
        if node.dtype in dtypes.sints and (node.vmin<node.dtype.min or node.vmax>node.dtype.max): return "possible_overflow"
    return None


def make_space(p: UPat, op: Ops, dtype: DType, policy: Policy, enrich: Enrich | None) -> Space:
    """The original domain is a prefix of each axis. A bare integer CONST gets its width from its consumer."""
    space = Space(p,op,enrich if policy.expanded else None,prefer=dtype)
    for axis in space.axes:
        node = space.base
        for j in axis.paths[0]:
            parent = node
            node = parent.src[j]
        if node.op is not Ops.CONST or type(node.arg) is not int or not axis.paths[0]: continue
        types = {s.dtype for s in parent.src if s.dtype in dtypes.ints}
        dt = next(iter(types)) if len(types)==1 else dtype
        if dt not in dtypes.ints: continue
        axis.values = [v for v in axis.values if dt.min<=v.arg<=dt.max]
        if policy.edges: axis.values = list(dict.fromkeys(axis.values+[UOp.const(n) for n in boundaries(dt)]))
    space.size = math.prod(len(a.values) for a in space.axes)
    return space


def topology(root: UOp) -> tuple:
    names: dict[UOp,int] = {}
    def visit(u: UOp) -> Any:
        if u.op is Ops.PARAM: return u.op,names.setdefault(u,len(names))
        if u.op is Ops.CONST: return u.op
        return u.op,tuple(visit(x) for x in u.src)
    return visit(root)


def locate(space: Space, text: str) -> Point | None:
    root = read_uir(text)
    coords = []
    try:
        for axis in space.axes:
            u = root
            for j in axis.paths[0]: u = u.src[j]
            coords.append(axis.values.index(u))
        point = tuple(coords)
        return point if space.build(point) is root else None
    except (ValueError,IndexError): return None


def productive(space: Space, result: Row, limit: int) -> list[str]:
    """Keep complete pairs first, followed by distinct target decisions and input structures."""
    order = [result["ordered"][k] for k in ("replace","decline") if k in result["ordered"]]
    rows = result["probes"]
    seen: set[tuple] = set()
    saved: list[str] = []
    for n in dict.fromkeys([*order,*range(len(rows))]):
        if len(saved)>=limit: break
        point,_,action,_ = rows[n]
        if action not in ("replace","decline"): continue
        u = space.build(tuple(point))
        key = action,topology(u)
        if key in seen: continue
        saved.append(validated(u))
        seen.add(key)
    return saved


class Schedule:
    def __init__(self, fixed: Space, space: Space, policy: Policy, seed: int, budget: int, archive: Iterable[str]=()):
        self.fixed,self.space,self.policy,self.seed,self.budget = fixed,space,policy,seed,budget
        self.archive = list(archive)
        self.stats: Counter[str] = Counter()

    def __call__(self, rows: list[Observation]) -> Iterator[Point]:
        original = self.fixed if self.policy.retain else self.space
        seen: set[Point] = set()
        if self.policy.retain:
            quota = self.budget//4
            for text in self.archive:
                if len(rows)>=quota: break
                pt = locate(self.space,text)
                if pt is None or pt in seen:
                    self.stats["unavailable"] += 1
                    continue
                seen.add(pt)
                before = len(rows)
                yield pt
                if len(rows)>before: self.stats["replayed"] += 1
            # Preserve early useful probes even when expansion changes all random Cartesian indices.
            warm: list[Observation] = []
            for pt in proposals(original,self.seed,self.budget,True,warm):
                if len(rows)>=quota: break
                if pt in seen: continue
                seen.add(pt)
                before = len(rows)
                yield pt
                if len(rows)>before:
                    warm.append(rows[-1])
                    self.stats["prefix"] += 1
        if not self.policy.priority:
            yield from proposals(self.space,self.seed,self.budget,True,rows)
            return
        yield from self.prioritize(rows,seen)

    def prioritize(self, rows: list[Observation], tried: set[Point]) -> Iterator[Point]:
        rng = random.Random(self.seed)
        space = self.space
        forms = [[topology(u) for u in a.values] for a in space.axes]
        numbers = [{v.arg:k for k,v in enumerate(a.values) if v.op is Ops.CONST and type(v.arg) is int} for a in space.axes]
        def shape(pt: Point) -> tuple: return tuple(f[i] for f,i in zip(forms,pt))
        def outcome(row: Observation) -> tuple: return row.isolated,row.ordered,row.winner
        structures: Counter[tuple] = Counter()
        outcomes: Counter[tuple] = Counter()
        visits: Counter[tuple[int,int]] = Counter()
        expanded: Counter[Point] = Counter()
        # Queue siblings of reached callbacks. Rank sparse outcomes ahead of already common ones.
        queue: dict[Point,tuple[Observation,int]] = {}
        def observe(row: Observation) -> None:
            structures[shape(row.point)] += 1
            outcomes[outcome(row)] += 1
            visits.update(enumerate(row.point))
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
                                if pt not in tried: queue[pt] = (row,0)
                for ix in rng.sample(range(len(a.values)),min(4,len(a.values))):
                    pt = change(row.point,j,ix)
                    if pt not in tried: queue.setdefault(pt,(row,1))

        def novelty(pt: Point) -> tuple:
            return structures[shape(pt)],sum(visits[t] for t in enumerate(pt))
        def priority(pt: Point) -> tuple:
            parent,dist = queue[pt]
            return outcomes[outcome(parent)],expanded[parent.point],dist,novelty(pt)

        pool: dict[Point,None] = {}
        starts = iter(rng.sample(range(space.size),min(space.size,self.budget*24)))
        recorded = 0
        step = 0
        while True:
            while recorded<len(rows):
                observe(rows[recorded])
                recorded += 1
            while len(pool)<20 and (n:=next(starts,None)) is not None:
                if (pt:=space.decode(n)) not in tried: pool[pt] = None
            if queue and (step%3!=0 or not pool):
                point = min(queue,key=priority)
                expanded[queue[point][0].point] += 1
                self.stats["sibling"] += 1
            elif pool:
                point = min(pool,key=novelty)
                self.stats["discovery"] += 1
            else: break
            pool.pop(point,None)
            queue.pop(point,None)
            tried.add(point)
            step += 1
            yield point


def sample(space: Space, fixed: Space, policy: Policy, index: int, alone: Trace, full: Trace, seed: int, budget: int,
           archive: Iterable[str]=()) -> Row:
    scheduler = Schedule(fixed,space,policy,seed,budget,archive)
    result = campaign(space,index,alone,full,seed,budget,True,suggest=scheduler,check=checked)
    result["schedule"] = dict(scheduler.stats)
    return result
