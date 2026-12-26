"""Black-box guard contrasts on tinygrad's scalar UPat registrations. No callback source or bytecode analysis."""
from __future__ import annotations
from functools import cache, lru_cache
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Sequence
import math, operator, random, sys
from itertools import accumulate, count
from copy import copy
from collections import Counter
from dataclasses import dataclass, replace

from tinygrad.helpers import dedup
from tinygrad.uop.ops import DType, UOp, dtypes, Ops, PatternMatcher, UPat
from . import read_uir, roundtrip, source
from .domains import Address, Candidate, ERRORS, at, branching, instantiate, literal_domain, neighborhood, replace_at, scalar_atoms, subpatterns
from .domains import witnesses
from .rules import Action, Row, Trace, dispatch_pair, validated

Point = tuple[int,...]
Enrich = Callable[[int,DType],Iterable[UOp]]
DIVISION = {Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD}
@dataclass
class Axis:
  paths: list[Address]
  values: list[UOp]
  placeholder: UOp
  def index(self, value: UOp, extend: bool=True) -> int:
    if extend and value not in self.values: self.values.append(value)
    return self.values.index(value)

class Chart:
  """One constraint assignment and its tied value coordinates."""
  def __init__(self, candidate: Candidate, enrich: Enrich | None):
    self.base = self.template = candidate.root
    self.originals,self.axes = [at(self.base,ps[0]) for ps in candidate.slots],list[Axis]()
    for j,(u,paths) in enumerate(zip(self.originals,candidate.slots)):
      values = list(scalar_atoms(j,u.dtype,u.op is Ops.CONST))
      if enrich and u.op is Ops.PARAM: values = dedup([*values,*enrich(j,u.dtype)])
      self.axes.append(axis:=Axis(list(paths),values,UOp.variable(f"__axis{j}",0,1,u.dtype)))
      for path in paths: self.template = replace_at(self.template,path,axis.placeholder)
    self.fixed = tuple(u.arg for u in self.template.toposort() if u.op is Ops.CONST and type(u.arg) is int)

  @property
  def sizes(self) -> Point: return tuple(len(a.values) for a in self.axes)

  def describe(self) -> list[Row]: return [dict(paths=a.paths,size=len(a.values)) for a in self.axes]

  def decode(self, n: int, sizes: Point | None=None) -> Point:
    dims = self.sizes if sizes is None else sizes
    return tuple(n//stride % size for stride,size in zip(accumulate(dims,operator.mul,initial=1),dims))

  def instantiate(self, xs: Iterable[UOp]) -> UOp: return instantiate(self.template,{a.placeholder:v for a,v in zip(self.axes,xs,strict=True)})

  def build(self, point: Point) -> UOp: return self.instantiate(a.values[i] for a,i in zip(self.axes,point,strict=True))

  def coordinates(self, root: UOp, extend: bool=False) -> Point:
    values = [at(root,a.paths[0]) for a in self.axes]
    if self.instantiate(values) is not root: raise ValueError("slot reconstruction changed graph")
    if extend and any(x.dtype!=v.dtype or x.op is Ops.CONST and v.op is not Ops.CONST for x,v in zip(self.originals,values)):
      raise ValueError("slot incompatible")
    return tuple(a.index(v,extend) for a,v in zip(self.axes,values))

class Space:
  """A disjoint union of charts; a point identifies one structural assignment and its values."""
  def __init__(self, p: UPat, op: Ops, enrich: Enrich | None=None, *, prefer: DType | None=None, admit: Callable[[UOp],bool] | None=None,
        solutions: int=1, witness: Candidate | None=None):
    self.pattern,self.charts = p,list[Chart]()
    def accept(root: UOp) -> None:
      if admit is not None and not admit(root): raise ValueError("not in the scalar integer/boolean domain")
      validated(root)
      if not p.match(root,{}): raise ValueError("constructed root does not match")
    # Type defaults are fallbacks for a requested dtype, not additional structure.
    # Explore native permutations, disjunctions, op/dtype choices and repetitions.
    diverse = branching(p) or any(isinstance(t._in_src,UPat) or len(t.match_dtype or ())>1 for t in subpatterns(p))
    for candidate in [witness] if witness else witnesses(p,op,prefer,accept):
      chart = Chart(candidate,enrich)
      if not any(c.template is chart.template and c.axes==chart.axes for c in self.charts): self.charts.append(chart)
      if len(self.charts)>=solutions or not diverse: break

    self.base,self.template,self.axes = self.charts[0].base,self.charts[0].template,self.charts[0].axes

  def fork(self) -> Space:
    space = copy(self)
    space.charts = list(map(copy,self.charts))
    for c in space.charts: c.axes = [replace(a,values=a.values.copy()) for a in c.axes]
    space.axes = space.charts[0].axes
    return space

  @property
  def size(self) -> int: return sum(math.prod(c.sizes) for c in self.charts)
  def split(self, pt: Point) -> tuple[int,Point]: return (pt[0],pt[1:]) if len(self.charts)>1 else (0,pt)
  def pack(self, chart: int, pt: Point) -> Point: return (chart,*pt) if len(self.charts)>1 else pt
  def decode(self, n: int) -> Point:
    for i,c in enumerate(self.charts):
      if n<(size:=math.prod(c.sizes)): return self.pack(i,c.decode(n))
      n -= size
    raise IndexError("point outside space")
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
      count,width = node.src[1],64 if node.dtype==dtypes.weakint else min(node.dtype.bitsize,64)
      if count.vmin<0 or count.vmax>=width: return "shift_out_of_range",False
    if node.op is Ops.RANGE and node.src[0].vmin<=0: return "bad_extent",False
    if signed and node.dtype in dtypes.sints and (node.vmin<node.dtype.min or node.vmax>node.dtype.max): overflow = True
  return None,overflow

def inadmissible(u: UOp) -> str | None: return hazards(u)[0]

class Observation(NamedTuple):
  point: Point
  isolated: Action
  ordered: Action
  winner: int | None

def change(point: Point, axis: int, value: int) -> Point: return point[:axis]+(value,)+point[axis+1:]

def contrast(space: Space, a: Point, b: Point) -> tuple[int,int,int] | None:
  (i,a),(k,b) = space.split(a),space.split(b)
  return local_contrast(space.charts[i],a,b) if i==k else None

def local_contrast(chart: Chart, a: Point, b: Point) -> tuple[int,int,int] | None:
  """Adjacent integers, one changed interval endpoint, then any single-coordinate edit."""
  diff = [j for j,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
  if len(diff)!=1: return None
  axis, = diff
  x,y = (chart.axes[axis].values[p[axis]] for p in (a,b))
  if x.op==y.op==Ops.CONST and type(x.arg) is int and type(y.arg) is int: return 0,abs(x.arg-y.arg),axis
  if x.op==y.op==Ops.PARAM and (x.vmin==y.vmin or x.vmax==y.vmax): return 1,int(abs(x.vmin-y.vmin)+abs(x.vmax-y.vmax)),axis
  return 2,0,axis

def contrasts(space: Space, points: list[Point], labels: Sequence[str]) -> Iterator[tuple[int,int,tuple[int,int,int]]]:
  """All opposite decisions at Hamming distance one, in observation order."""
  buckets: dict[tuple,list[int]] = {}
  for j,(point,label) in enumerate(zip(points,labels,strict=True)):
    if label not in ("replace","decline"): continue
    other,matches = ("decline" if label=="replace" else "replace"),[]
    chart,local = space.split(point)
    for axis in range(len(local)):
      projection = (chart,axis,local[:axis],local[axis+1:])
      matches.extend(buckets.get((other,*projection),[]))
      buckets.setdefault((label,*projection),[]).append(j)
    for k in sorted(matches):
      if rank:=contrast(space,point,points[k]): yield j,k,rank

Edge = tuple[int,int,tuple[int,int,int]]

def report(space: Space, rows: list[Observation], ordered: bool, edges: list[Edge] | None=None) -> Row:
  labels = [r.ordered if ordered else r.isolated for r in rows]
  result,edges = dict[str,Any](labels=dict(Counter(labels))),[] if edges is None else edges
  edges.extend(contrasts(space,[r.point for r in rows],labels))
  if edges:
    n,m,(kind,distance,axis) = min(edges,key=lambda e:e[2])
    pos,neg = (n,m) if labels[n]=="replace" else (m,n)
    if len(space.charts)>1: result["chart"] = space.split(rows[pos].point)[0]
    result.update(axis=axis,first=edges[0][0]+1,kind=("integer","bound","slot")[kind],distance=distance if kind!=2 else None,replace=pos,decline=neg)
  return result

def random_codes(rng: random.Random, size: int, count: int) -> list[int]:
  # random.sample(range(...)) uses Py_ssize_t; large Cartesian spaces do not fit.
  count = min(size,count)
  if size<=sys.maxsize: return rng.sample(range(size),count)
  codes: dict[int,None] = {}
  while len(codes)<count: codes[rng.randrange(size)] = None
  return list(codes)

Suggest = Callable[[list[Observation]],Iterator[Point]]
Record = Callable[[UOp,UOp | None,UOp | None,str],Row]

def dispatch(u: UOp, text: str, index: int, alone: Trace, full: Trace, record: Record | None) -> tuple[Row,dict[str,str],list,Row]:
  traces,errors = dispatch_pair(u,index,alone,full)
  isolated,ordered = traces["isolated"],traces["ordered"]
  ev = record(u,alone.last_result,full.last_result,text) if record else {}
  for phase in errors: ev[phase+"_check"] = dict(status="dispatch-error",assignments=0)
  return traces,errors,[isolated["action"],ordered["action"],ordered["winner"]],ev

class ProbeResult(dict[str,Any]):
  """The serialized report plus transient, already-validated inputs for downstream consumers."""
  def __init__(self) -> None:
    super().__init__(errors=[])
    self.inputs,self.edges = list[tuple[UOp,str]](),list[Edge]()

def campaign(space: Space, index: int, alone: Trace, full: Trace, seed: int, budget: int, guided: bool, *,
      suggest: Suggest | None=None, check: Callable[[UOp],str | None]=inadmissible, record: Record | None=None) -> ProbeResult:
  limit,result = min(space.size,budget*24),ProbeResult()
  tried,graphs,rows,reject = set[Point](),set[UOp](),list[Observation](),Counter[str]()
  if record: result["evidence"] = []
  stream = suggest(rows) if suggest else (proposals(space,rows,set(),seed,budget) if guided else
           map(space.decode,random_codes(random.Random(seed),space.size,budget*24)))
  for point in stream:
    if point in tried: continue
    tried.add(point)
    try:
      u = space.build(point)
      reason = "duplicate" if u in graphs else check(u)
      graphs.add(u)
      if not reason:
        text = validated(u)
        if not space.pattern.match(u,{}): reason = "structural_miss"
    except Exception as e: reason = f"input_{type(e).__name__}"
    if reason: reject[reason] += 1
    else:
      _,failures,actions,ev = dispatch(u,text,index,alone,full,record)
      result.inputs.append((u,text))
      result["errors"].extend(dict(probe=len(rows),phase=k,uir=text,error=v) for k,v in failures.items())
      if record: result["evidence"].append(dict(probe=len(rows),**ev))
      rows.append(Observation(point,*actions))
    if len(rows)>=budget or len(tried)>=limit: break
  result.update(probes=list(map(list,rows)),tried=len(tried),rejected=dict(reject),
                isolated=report(space,rows,False),ordered=report(space,rows,True,result.edges))
  if len(space.charts)>1: result["chart_probes"] = dict(Counter(space.split(r.point)[0] for r in rows))
  return result

def studies(pm: PatternMatcher, ids: list[int], seeds: list[int], budget: int, arms: Mapping[str,tuple[Enrich | None,bool]],
      *, vocabulary: bool=False, solutions: int=1) -> Row:
  results,full = dict[str,Any](),Trace(pm)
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
        else: group["axes"] = space.charts[0].describe()
        for seed in seeds:
          result = campaign(space,index,alone,full,seed,budget,guided)
          if "first" in result["ordered"]:
            result["witnesses"] = {side:result.inputs[result["ordered"][side]][1] for side in ("replace","decline")}
          group["runs"][f"{name}/{seed}"] = dict(result)
  return results

def run(pm: PatternMatcher, ids: list[int], seeds: list[int], budget: int, solutions: int=1) -> Row:
  return studies(pm,ids,seeds,budget,{"uniform":(None,False),"guided":(None,True)},solutions=solutions)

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
      axis.values = dedup([v for v in axis.values if dt.min<=v.arg<=dt.max]+[UOp.const(n) for n in edges])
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

def proposals(space: Space, rows: list[Observation], tried: set[Point], seed: int, budget: int,
              sizes: tuple[Point,...] | None=None, stats: Counter[str] | None=None, ranked: bool=False) -> Iterator[Point]:
  """Each chart sees its own decisions. Rotate through alternatives on every eighth new proposal."""
  sizes = sizes or tuple(c.sizes for c in space.charts)
  seen = [list[Observation]() for _ in sizes]
  for r in rows:
    i,prior = space.split(r.point)
    seen[i].append(r._replace(point=prior))
  streams = {i:local(c,seen[i],{pt for j,pt in map(space.split,tried) if j==i},dims,seed+i*104729,budget,ranked,stats)
             for i,(c,dims) in enumerate(zip(space.charts,sizes,strict=True))}
  steps = Counter[int]()
  while streams:
    others = [i for i in streams if i]
    i = min(others,key=lambda j:(steps[j],j)) if others and (0 not in streams or sum(steps.values())%8==1) else next(iter(streams))
    if (pt:=next(streams[i],None)) is None: del streams[i]
    else:
      steps[i] += 1
      yield (point:=space.pack(i,pt))
      if rows and rows[-1].point==point: seen[i].append(rows[-1]._replace(point=pt))

def local(space: Chart, rows: list[Observation], tried: set[Point], sizes: Point, seed: int, budget: int,
          ranked: bool, stats: Counter[str] | None) -> Iterator[Point]:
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
    values = [a.values[i] for a,i in zip(space.axes,row.point)]
    literals = [v.arg for v in values if v.op is Ops.CONST and type(v.arg) is int]
    for j,v in enumerate(values):
      if v.op is Ops.CONST and type(v.arg) is int:
        for x in (v.arg,-v.arg,*literals):
          for n in range(x-1,x+2):
            if n in numbers[j] and (pt:=change(row.point,j,numbers[j][n])) not in tried and fresh(pt): queue[pt] = (row,0)
      for ix in rng.sample(range(sizes[j]),min(4,sizes[j])):
        if (pt:=change(row.point,j,ix)) not in tried and fresh(pt): queue.setdefault(pt,(row,1))
    if ranked: return
    for prev in reversed(rows[:recorded]):
      if {row.ordered,prev.ordered}!={"replace","decline"}: continue
      if (rank:=local_contrast(space,row.point,prev.point)) and rank[0]==0 and rank[1]>=2:
        j = rank[2]
        if (pt:=change(row.point,j,(row.point[j]+prev.point[j])//2)) not in tried and fresh(pt): queue[pt] = (row,0)
        break

  def novelty(pt: Point) -> tuple: return structures[shape(pt)],sum(v[i] for v,i in zip(visits,pt))

  pool,starts = dict[Point,None](),iter(random_codes(rng,math.prod(sizes),budget*24))
  recorded = 0
  for step in count():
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
      if stats is not None: stats["sibling"] += 1
    elif pool:
      point = min(pool,key=novelty) if ranked else next(iter(pool))
      if stats is not None: stats["discovery"] += 1
    else: break
    pool.pop(point,None)
    queue.pop(point,None)
    tried.add(point)
    yield point

def search(space: Space, index: int, alone: Trace, full: Trace, seed: int, budget: int, *,
     fixed: Space | None=None, policy: Policy=POLICIES["no_retain"], archive: Archive=(),
     mutations: Iterable[Point]=(), sizes: tuple[Point,...] | None=None,
     check: Callable[[UOp],str | None]=checked, record: Record | None=None) -> ProbeResult:
  stats,rejected,sources = Counter[str](),Counter[str](),dict[Point,str]()
  def schedule(rows: list[Observation]) -> Iterator[Point]:
    quota = budget//4
    def emit(points: Iterable[Point], source: str) -> Iterator[Point]:
      for pt in points:
        if pt not in sources:
          sources[pt] = source
          yield pt
    for entry in archive:
      try: pending = dedup(p for g in ((entry,) if isinstance(entry,str) else entry) if (p:=locate(space,g)) not in sources)
      except ERRORS: rejected["unavailable"] += 1
      else:
        if len(rows)+len(pending)<=quota: yield from emit(pending,"replay")
    if policy.retain:
      prefix,warm = fixed or space,list[Observation]()
      for pt in proposals(prefix,warm,set(),seed,budget):
        if len(rows)>=quota: break
        before = len(rows)
        try: point = space.coordinates(prefix.build(pt))
        except (ValueError,IndexError): continue
        yield from emit((point,),"prefix")
        if len(rows)>before: warm.append(rows[-1]._replace(point=pt))
    yield from emit(mutations,"mutation")
    # Include a closed expression as a control for preemption by constant folding.
    if policy.priority and rows:
      for i,chart in enumerate(space.charts):
        dims = sizes[i] if sizes else chart.sizes
        ones = [next((k for k,v in enumerate(a.values[:n]) if v.op is Ops.CONST and v.arg==1),-1) for a,n in zip(chart.axes,dims)]
        # For an open expression with a shared gate, hold weak scalars fixed and keep the predicate and arms live.
        if -1 in ones and any(u.dtype==dtypes.bool and len(a.paths)>1 for u,a in zip(chart.originals,chart.axes)):
          ones = [next((j for j,v in enumerate(a.values[:n]) if v.op is Ops.PARAM and v.dtype!=dtypes.weakint),k)
                  for a,n,k in zip(chart.axes,dims,ones)]
        if -1 not in ones: yield from emit((space.pack(i,tuple(ones)),),"search")
    yield from proposals(space,rows,set(sources),seed,budget,sizes,stats,policy.priority)
  result = campaign(space,index,alone,full,seed,budget,True,suggest=schedule,check=check,record=record)
  result.update(sources=[sources.get(r[0],"search") for r in result["probes"]],unavailable=dict(rejected))
  if fixed is not None: result["schedule"] = dict(stats+Counter(s for s in result["sources"] if s!="search"))
  return result
