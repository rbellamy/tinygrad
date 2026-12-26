"""Black-box guard contrasts on tinygrad's scalar UPat registrations. No callback source or bytecode analysis."""
from __future__ import annotations
from typing import Any, Callable, Iterable, Iterator, Mapping, NamedTuple, Sequence
import math, operator, random, sys
from itertools import accumulate
from copy import copy
from collections import Counter
from dataclasses import dataclass, replace

from tinygrad.uop.ops import DType, UOp, dtypes, Ops, PatternMatcher, UPat
from . import source
from .domains import Address, Candidate, at, branching, instantiate, replace_at, scalar_atoms, subpatterns, witnesses
from .rules import Action, Row, Trace, action as action, dispatch_pair, validated

Point = tuple[int,...]
Enrich = Callable[[int,DType],Iterable[UOp]]
DIVISION = {Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD}
@dataclass
class Axis:
  paths: list[Address]
  values: list[UOp]
  placeholder: UOp

class Chart:
  """One constraint assignment and its tied value coordinates."""
  def __init__(self, candidate: Candidate, enrich: Enrich | None):
    self.base,self.axes = candidate.root,list[Axis]()
    self.originals = [at(self.base,paths[0]) for paths in candidate.slots]
    self.template = self.base
    for j,(u,paths) in enumerate(zip(self.originals,candidate.slots)):
      values = list(scalar_atoms(j,u.dtype,u.op is Ops.CONST))
      if enrich and u.op is Ops.PARAM: values = list(dict.fromkeys([*values,*enrich(j,u.dtype)]))
      self.axes.append(axis:=Axis(list(paths),values,UOp.variable(f"__axis{j}",0,1,u.dtype)))
      for path in paths: self.template = replace_at(self.template,path,axis.placeholder)
    self.fixed = tuple(u.arg for u in self.template.toposort() if u.op is Ops.CONST and type(u.arg) is int)

  @property
  def sizes(self) -> Point: return tuple(len(a.values) for a in self.axes)

  @property
  def size(self) -> int: return math.prod(self.sizes)
  def describe(self) -> list[Row]: return [dict(paths=a.paths,size=len(a.values)) for a in self.axes]

  def decode(self, n: int, sizes: Point | None=None) -> Point:
    dims = self.sizes if sizes is None else sizes
    return tuple(n//stride % size for stride,size in zip(accumulate(dims,operator.mul,initial=1),dims))

  def instantiate(self, values: Iterable[UOp]) -> UOp:
    return instantiate(self.template,dict(zip((a.placeholder for a in self.axes),values,strict=True)))

  def build(self, point: Point) -> UOp: return self.instantiate(a.values[i] for a,i in zip(self.axes,point,strict=True))

  def put(self, j: int, v: UOp) -> int:
    values = self.axes[j].values
    if v not in values: values.append(v)
    return values.index(v)

  def coordinates(self, root: UOp, extend: bool=False) -> Point:
    values = [at(root,a.paths[0]) for a in self.axes]
    if self.instantiate(values) is not root: raise ValueError("slot reconstruction changed graph")
    if extend:
      if any(x.dtype!=v.dtype or (x.op is Ops.CONST and v.op is not Ops.CONST) for x,v in zip(self.originals,values)):
        raise ValueError("slot incompatible")
      return tuple(self.put(j,v) for j,v in enumerate(values))
    return tuple(a.values.index(v) for a,v in zip(self.axes,values,strict=True))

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

    first = self.charts[0]
    self.base,self.template,self.axes = first.base,first.template,first.axes

  def fork(self) -> Space:
    space = copy(self)
    space.charts = list(map(copy,self.charts))
    for c in space.charts: c.axes = [replace(a,values=a.values.copy()) for a in c.axes]
    space.axes = space.charts[0].axes
    return space

  @property
  def size(self) -> int: return sum(c.size for c in self.charts)
  def split(self, pt: Point) -> tuple[int,Point]: return (pt[0],pt[1:]) if len(self.charts)>1 else (0,pt)
  def pack(self, chart: int, pt: Point) -> Point: return (chart,*pt) if len(self.charts)>1 else pt
  def decode(self, n: int) -> Point:
    for i,c in enumerate(self.charts):
      if n<c.size: return self.pack(i,c.decode(n))
      n -= c.size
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

Edge = tuple[int,int,tuple[int,int,int]]

def report(space: Space, rows: list[Observation], ordered: bool, edges: list[Edge] | None=None) -> Row:
  labels = [r.ordered if ordered else r.isolated for r in rows]
  result: Row = dict(labels=dict(Counter(labels)))
  if edges is None: edges = []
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
  if size <= sys.maxsize: return rng.sample(range(size),count)
  codes: dict[int,None] = {}
  while len(codes)<count: codes[rng.randrange(size)] = None
  return list(codes)

def proposals(space: Space, seed: int, budget: int, guided: bool, rows: list[Observation]) -> Iterator[Point]:
  from .sampling import Schedule, POLICIES
  if guided: return Schedule(space,space,POLICIES["fixed"],seed,budget).prioritize(rows,set(),ranked=False)
  return map(space.decode,random_codes(random.Random(seed),space.size,budget*24))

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
  limit = min(space.size,budget*24)
  tried,graphs,rows,reject = set[Point](),set[UOp](),list[Observation](),Counter[str]()
  result = ProbeResult()
  if record: result["evidence"] = []
  for point in suggest(rows) if suggest else proposals(space,seed,budget,guided,rows):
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
  results,full = dict[str,Any](),Trace(pm,range(len(pm.patterns)))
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
