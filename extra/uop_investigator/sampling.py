"""Bounded search over verified native UOp graphs, using only observed matcher outcomes."""
from __future__ import annotations
import math, random
from collections import Counter
from typing import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cache, lru_cache

from tinygrad.uop.ops import DType, UOp, dtypes, Ops, UPat
from . import read_uir, roundtrip
from .guards import Chart, Enrich, Observation, Point, ProbeResult, Record, Space, campaign, change, local_contrast, hazards, proposals, random_codes
from .domains import ERRORS, at, literal_domain, neighborhood
from .rules import Trace

@dataclass(frozen=True)
class Policy:
  expanded: bool = True
  retain: bool = True
  priority: bool = True
  edges: bool = True

POLICIES = {"fixed":Policy(False,False,False,False), "combined":Policy(True,False,False,False),
      "no_retain":Policy(retain=False), "no_priority":Policy(priority=False), "no_edges":Policy(edges=False), "all":Policy()}

def boundaries(dt: DType) -> list[int]: return list(literal_domain(dt,full=True)) if dt in dtypes.ints else []

def checked(u: UOp) -> str | None:
  reason,overflow = hazards(u,signed=True)
  return reason or ("possible_overflow" if overflow else None)

def make_space(p: UPat, op: Ops, dtype: DType, policy: Policy, enrich: Enrich | None, *, scalar: bool=False, solutions: int=1) -> Space:
  """The original domain is a prefix of each axis. A bare integer CONST gets its width from its consumer."""
  from .oracle import potentially_supported, supported
  if scalar and not potentially_supported(p,op): raise ValueError("mandatory native constraint outside scalar oracle domain")
  space = Space(p,op,enrich if policy.expanded else None,prefer=dtype,admit=supported if scalar else None,solutions=solutions)
  for chart in space.charts:
    for axis,node in zip(chart.axes,chart.originals):
      path = axis.paths[0]
      if node.op is not Ops.CONST or type(node.arg) is not int or not path: continue
      types = {s.dtype for s in at(chart.base,path[:-1]).src if s.dtype in dtypes.ints}
      dt = next(iter(types)) if len(types)==1 else dtype
      if dt not in dtypes.ints and (not scalar or dt!=dtypes.weakint): continue
      edges = boundaries(dt) if policy.edges else []
      if scalar: edges += neighborhood(chart.fixed,int(dt.min),int(dt.max))
      axis.values = list(dict.fromkeys([v for v in axis.values if dt.min<=v.arg<=dt.max]+[UOp.const(n) for n in edges]))
  return space

@lru_cache(4096)
def topology(root: UOp) -> tuple | Ops:
  nodes,params = dict[UOp,tuple | Ops](),dict[UOp,int]()
  def visit(u: UOp) -> tuple | Ops:
    if u.op is Ops.PARAM: return u.op,params.setdefault(u,len(params))
    return u.op if u.op is Ops.CONST else (u.op,tuple(nodes[x] for x in u.src))
  return root.topovisit(visit,nodes)

Archive = Iterable[str | tuple[str,...]]

def locate(space: Space, text: str) -> Point:
  u = read_uir(text)
  if roundtrip(u)!=text: raise ValueError("noncanonical replay")
  return space.coordinates(u)

class Schedule:
  """The replay, original-prefix and mutation arms feed one fresh search stream."""
  def __init__(self, fixed: Space, space: Space, policy: Policy, seed: int, budget: int, archive: Archive=(),
        mutations: Iterable[Point]=(), sizes: tuple[Point,...] | None=None):
    self.fixed,self.space,self.policy,self.seed,self.budget = fixed,space,policy,seed,budget
    self.archive,self.mutations,self.sizes = archive,mutations,sizes
    self.stats,self.rejected,self.sources = Counter[str](),Counter[str](),dict[Point,str]()

  def __call__(self, rows: list[Observation]) -> Iterator[Point]:
    seen,quota = set[Point](),self.budget//4
    def emit(points: Iterable[Point], source: str) -> Iterator[Point]:
      for pt in points:
        if pt in seen: continue
        seen.add(pt)
        self.sources[pt] = source
        yield pt
    for entry in self.archive:
      try: pending = list(dict.fromkeys(p for g in ((entry,) if isinstance(entry,str) else entry) if (p:=locate(self.space,g)) not in seen))
      except ERRORS:
        self.rejected["unavailable"] += 1
        continue
      if len(rows)+len(pending)<=quota: yield from emit(pending,"replay")
    if self.policy.retain:
      warm: list[Observation] = []
      for pt in proposals(self.fixed,self.seed,self.budget,True,warm):
        if len(rows)>=quota: break
        before = len(rows)
        try: point = self.space.coordinates(self.fixed.build(pt))
        except (ValueError,IndexError): continue
        yield from emit((point,),"prefix")
        if len(rows)>before: warm.append(rows[-1]._replace(point=pt))
    yield from emit(self.mutations,"mutation")
    # Include a closed expression as a control for preemption by constant folding.
    if self.policy.priority and rows:
      for i,chart in enumerate(self.space.charts):
        sizes = self.sizes[i] if self.sizes else chart.sizes
        ones = [next((k for k,v in enumerate(a.values[:n]) if v.op is Ops.CONST and v.arg==1),-1) for a,n in zip(chart.axes,sizes)]
        # For an open expression with a shared gate, hold weak scalars fixed and keep the predicate and arms live.
        if -1 in ones and any(u.dtype==dtypes.bool and len(a.paths)>1 for u,a in zip(chart.originals,chart.axes)):
          ones = [next((j for j,v in enumerate(a.values[:n]) if v.op is Ops.PARAM and v.dtype!=dtypes.weakint),k)
                  for a,n,k in zip(chart.axes,sizes,ones)]
        if -1 not in ones: yield from emit((self.space.pack(i,tuple(ones)),),"search")
    yield from self.prioritize(rows,seen,self.sizes,ranked=self.policy.priority)

  def prioritize(self, rows: list[Observation], tried: set[Point], sizes: tuple[Point,...] | None=None, *, ranked: bool=True) -> Iterator[Point]:
    space,sizes = self.space,sizes or tuple(c.sizes for c in self.space.charts)
    local_rows = [[r._replace(point=space.split(r.point)[1]) for r in rows if space.split(r.point)[0]==i] for i in range(len(space.charts))]
    streams = {i:self.local(c,local_rows[i],{pt for j,pt in map(space.split,tried) if j==i},sizes[i],self.seed+i*104729,ranked)
         for i,c in enumerate(space.charts)}
    steps = Counter[int]()
    while streams:
      # One in eight fresh attempts rotates among alternatives; exhausted charts relinquish their share.
      alternatives = [i for i in streams if i]
      alternate = alternatives and (0 not in streams or sum(steps.values())%8==1)
      i = min(alternatives,key=lambda j:(steps[j],j)) if alternate else next(iter(streams))
      if (pt:=next(streams[i],None)) is None: del streams[i]
      else:
        steps[i] += 1
        yield (point:=space.pack(i,pt))
        if rows and rows[-1].point==point: local_rows[i].append(rows[-1]._replace(point=pt))

  def local(self, space: Chart, rows: list[Observation], tried: set[Point], sizes: Point, seed: int, ranked: bool) -> Iterator[Point]:
    rng = random.Random(seed)
    forms = [[topology(u) for u in a.values] for a in space.axes]
    numbers = [{v.arg:k for k,v in enumerate(a.values[:n]) if v.op is Ops.CONST and type(v.arg) is int} for a,n in zip(space.axes,sizes)]
    def fresh(pt: Point) -> bool: return all(i<n for i,n in zip(pt,sizes,strict=True))
    @cache
    def shape(pt: Point) -> tuple: return tuple(f[i] for f,i in zip(forms,pt))
    structures,outcomes,expanded = Counter[tuple](),Counter[tuple](),Counter[Point]()
    visits = [[0]*len(a.values) for a in space.axes]
    # Queue siblings of reached callbacks. Rank sparse outcomes ahead of already common ones.
    queue: dict[Point,tuple[Observation,int]] = {}
    def observe(row: Observation) -> None:
      structures[shape(row.point)] += 1
      outcomes[row[1:]] += 1
      for j,i in enumerate(row.point): visits[j][i] += 1
      if row.ordered not in ("replace","decline"): return
      literals = [a.values[i].arg for a,i in zip(space.axes,row.point) if a.values[i].op is Ops.CONST and type(a.values[i].arg) is int]
      for j,a in enumerate(space.axes):
        v = a.values[row.point[j]]
        if v.op is Ops.CONST and type(v.arg) is int:
          for x in (v.arg,-v.arg,*literals):
            for n in range(x-1,x+2):
              if n in numbers[j] and (pt:=change(row.point,j,numbers[j][n])) not in tried and fresh(pt): queue[pt] = (row,0)
        for ix in rng.sample(range(sizes[j]),min(4,sizes[j])):
          if (pt:=change(row.point,j,ix)) not in tried and fresh(pt): queue.setdefault(pt,(row,1))
      if not ranked:
        for prev in reversed(rows[:recorded]):
          if {row.ordered,prev.ordered}!={"replace","decline"}: continue
          rank = local_contrast(space,row.point,prev.point)
          if rank is None or rank[0]!=0 or rank[1]<2: continue
          j = rank[2]
          pt = change(row.point,j,(row.point[j]+prev.point[j])//2)
          if pt not in tried and fresh(pt): queue[pt] = (row,0)
          break

    def novelty(pt: Point) -> tuple: return structures[shape(pt)],sum(v[i] for v,i in zip(visits,pt))

    pool,starts = dict[Point,None](),iter(random_codes(rng,math.prod(sizes),self.budget*24))
    recorded = step = 0
    while True:
      while recorded<len(rows):
        observe(rows[recorded])
        recorded += 1
      while len(pool)<20 and (n:=next(starts,None)) is not None:
        if (pt:=space.decode(n,sizes)) not in tried: pool[pt] = None
      if queue and (step%3==1 or not ranked and step%3==2 or not pool):
        if ranked:
          # Break ties by novelty only within the best outcome/parent stratum.
          best = None
          for pt,(parent,dist) in queue.items():
            rank = outcomes[parent[1:]],expanded[parent.point],dist
            if best is None or rank<best: best,candidates = rank,[pt]
            elif rank==best: candidates.append(pt)
          point = min(candidates,key=novelty)
        else: point = next(reversed(queue))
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
     fixed: Space | None=None, policy: Policy=POLICIES["no_retain"], archive: Archive=(),
     mutations: Iterable[Point]=(), sizes: tuple[Point,...] | None=None,
     check: Callable[[UOp],str | None]=checked, record: Record | None=None) -> ProbeResult:
  schedule = Schedule(fixed or space,space,policy,seed,budget,archive,mutations,sizes)
  result = campaign(space,index,alone,full,seed,budget,True,suggest=schedule,check=check,record=record)
  result.update(sources=[schedule.sources.get(r[0],"search") for r in result["probes"]],unavailable=dict(schedule.rejected))
  if fixed is not None: result["schedule"] = dict(schedule.stats+Counter(s for s in result["sources"] if s!="search"))
  return result
