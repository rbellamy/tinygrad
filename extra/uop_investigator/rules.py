"""Generate bounded scalar witnesses from live UPats, then score a saved plan at one root dispatch."""
from __future__ import annotations
from typing import Any, Callable, Iterable, Iterator, Literal, Mapping, NamedTuple, Sequence
import inspect, math, operator, random, sys
from functools import cache, lru_cache, partial
from copy import copy
from dataclasses import dataclass, replace
from collections import Counter, defaultdict
from itertools import accumulate, chain, count, islice, product, repeat

from tinygrad.uop.ops import DType, UOp, dtypes, GroupOp, Ops, PatternMatcher, UPat, graph_rewrite
from tinygrad.helpers import dedup
from . import Row as Row, canonical, read_uir, source, validated as validated, watch_graph
from .oracle import checked as checked, inadmissible as inadmissible, potentially_supported, supported
from .domains import Address, Candidate, ERRORS, assignments, at, branching, construct as construct, hint, instantiate, literal_domain
from .domains import neighborhood, replace_at, scalar_atoms, subpatterns, witnesses

BITWISE = {Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR}
Action = Literal["replace","decline","identity","skipped","error"]

def action(trace: Row, index: int) -> Action:
  statuses = {status for i,status in trace["calls"] if i==index}
  return "replace" if "replace" in statuses else "identity" if "identity" in statuses else "decline" if statuses else "skipped"

def select(pm: PatternMatcher, ops: set[Ops]) -> list[int]: return [i for i,(p,_) in enumerate(pm.patterns) if p.op and set(p.op)<=ops]

def generate(p: UPat) -> Row:
  """Only syntax and input admissibility are visible here. Keep the first label, flag conflicting derivations."""
  accepted,counts = dict[str,Row](),Counter[str]()
  for op in sorted(p.op or (),key=lambda o:o.name):
    seeds = (dtypes.int32,dtypes.uint64,dtypes.weakint) + ((dtypes.bool,) if op in (Ops.AND,Ops.OR,Ops.XOR) else ())
    types = (t,) if (t:=hint(p)) else seeds
    baseline = assignments(p,op,product(types,(False,True)),limit=len(types)*16,vary=True,controls=True)
    variants = assignments(p,op,[(types[0],False)],limit=64,controls=True) if branching(p) else ()
    for c in chain(baseline,variants):
      try:
        if isinstance(c,Exception): raise c
        uir = validated(c.root)
        if uir in accepted: counts["duplicate" if accepted[uir]["expect"]==c.expect else "conflict"] += 1
        else: accepted[uir] = dict(expect=c.expect,reason=c.reason,uir=uir)
      except Exception as exc: counts[type(exc).__name__+" "+str(exc).partition("\n")[0][:100]] += 1
  return dict(source=source(p),counts=dict(counts),cases=list(accepted.values()))

def plan(pm: PatternMatcher, ids: Iterable[int]) -> dict[str,Row]: return {str(i):generate(pm.patterns[i][0]) for i in ids}

class Trace:
  """Collect callback returns without mutating the original matcher. Check each result against stock dispatch."""
  def __init__(self, pm: PatternMatcher, indices: Iterable[int] | None=None, ctx: Any=None):
    ids = list(range(len(pm.patterns)) if indices is None else indices)
    self.stock = pm if indices is None or ids==list(range(len(pm.patterns))) else PatternMatcher([pm.patterns[i] for i in ids])
    self.ctx,self.calls = ctx,list[tuple[int,UOp | None]]()
    self.last_result: UOp | None = None
    # Defaults survive native callback deconstruction, including retries on source permutations.
    def wrap(i: int, fn: Callable) -> Callable:
      def counted(ctx=None, _fn=fn, _i=i, _calls=self.calls, _ctx="ctx" in inspect.signature(fn).parameters, **kw):
        ret = _fn(ctx=ctx,**kw) if _ctx else _fn(**kw)
        _calls.append((_i,ret))
        return ret
      return counted
    self.traced = PatternMatcher([(p,wrap(i,fn)) for i,(p,fn) in zip(ids,self.stock.patterns)])

  def dispatch(self, root: UOp) -> Row:
    self.calls.clear()
    self.last_result = None
    try: ret = self.traced.rewrite(root,self.ctx)
    except Exception as traced:
      try: self.stock.rewrite(root,self.ctx)
      except Exception as stock:
        if type(stock) is type(traced) and str(stock)==str(traced): raise traced
        raise RuntimeError("instrumentation changed exception") from traced
      raise RuntimeError("instrumentation raised on successful stock dispatch") from traced
    if ret is not self.stock.rewrite(root,self.ctx): raise ValueError("instrumentation changed result")
    self.last_result = ret
    calls = [(i,"decline" if r is None else "identity" if r is root else "replace") for i,r in self.calls]
    return dict(calls=calls,winner=self.calls[-1][0] if ret is not None else None)

Record = Callable[[UOp,UOp | None,UOp | None,str],Row]

def dispatch(u: UOp, text: str, index: int, alone: Trace, full: Trace, record: Record | None) -> tuple[dict[str,Row],dict[str,str],list,Row]:
  traces,errors = dict[str,Row](),dict[str,str]()
  for phase,trace in (("isolated",alone),("ordered",full)):
    try: traces[phase] = dict(action=action(raw:=trace.dispatch(u),index),**raw)
    except Exception as exc:
      errors[phase] = f"{type(exc).__name__}: {str(exc)[:160]}"
      traces[phase] = dict(action="error",winner=None)
    if alone is full:
      traces["ordered"] = traces["isolated"]
      if errors: errors["ordered"] = errors["isolated"]
      break
  ev = record(u,alone.last_result,full.last_result,text) if record else {}
  for phase in errors: ev[phase+"_check"] = dict(status="dispatch-error",assignments=0)
  a,b = traces["isolated"],traces["ordered"]
  return traces,errors,[a["action"],b["action"],b["winner"]],ev

def score(pm: PatternMatcher, inputs: dict[str,Row]) -> dict[str,list[Row]]:
  ordered,results = Trace(pm),dict[str,list[Row]]()
  for key,group in inputs.items():
    i,p = int(key),pm.patterns[int(key)][0]
    if source(p)!=group["source"]: raise ValueError(f"rule {key} moved, regenerate the plan")
    isolated,results[key] = Trace(pm,[i]),[]
    for c in group["cases"]:
      row: Row = {}
      try:
        row["bindings"] = len(p.match(root:=canonical(c["uir"]),{}))
        traces,errors,_,_ = dispatch(root,c["uir"],i,isolated,ordered,None)
        row.update(traces)
        if errors: row["error"] = next(iter(errors.values()))
      except Exception as exc: row["error"] = f"{type(exc).__name__} {str(exc)[:180]}"
      results[key].append(row)
  return results

def metrics(inputs: dict[str,Row], results: dict[str,list[Row]]) -> tuple[Row,Row]:
  confusion: dict[str,Counter[str]] = {name:Counter() for name in ("structure","isolated","ordered")}
  by_rule,totals,missing = dict[str,Row](),Counter[str](),dict[str,list[str]]()
  for key,group in inputs.items():
    i,stats,seen = int(key),Counter[str](),set[str]()
    for case,row in zip(group["cases"],results[key],strict=True):
      totals["cases"] += 1
      if "error" in row:
        stats["errors"] += 1
        continue
      single,full,pred = row["isolated"],row["ordered"],case["expect"]
      hits = bool(row["bindings"]),single["winner"]==i,full["winner"]==i
      for (name,counts),hit in zip(confusion.items(),hits,strict=True):
        counts[("T" if hit==pred else "F")+("P" if pred else "N")] += 1
        if hit: stats[name] += 1
      calls = sum(r==i for r,_ in full["calls"])
      totals.update(bindings=row["bindings"],isolated_calls=len(single["calls"]),ordered_calls=calls)
      if calls: totals["ordered_called_cases"] += 1
      if hits[2] and pred: seen.add("predicted hit")
      if not pred and full["winner"] is not None and not hits[2]: totals["negative_other_won"] += 1
      if not pred and case["reason"]!="root" and not hits[0]: stats["near_miss"] += 1
      if hits[1] and not hits[2]: stats["preempted"] += 1
      stats.update({"decline":"declined","identity":"identity"}[s] for s in {v for _,v in single["calls"]} if s in ("decline","identity"))
    if stats["near_miss"]: seen.add("same-root miss")
    if stats["errors"]: totals["errors"] += stats["errors"]
    by_rule[key] = dict(cases=len(group["cases"]),**stats)
    if absent:=sorted({"predicted hit","same-root miss"}-seen): missing[key] = absent
  return dict(metrics=confusion,rules=by_rule),dict(totals=totals,missing=missing,
        generation={k:g["counts"] for k,g in inputs.items() if set(g["counts"])-{"duplicate"}})

def summarize(inputs: dict[str,Row], results: dict[str,list[Row]]) -> Row: return metrics(inputs,results)[0]
def coverage(inputs: dict[str,Row], results: dict[str,list[Row]]) -> Row: return metrics(inputs,results)[1]

def literal_paths(root: UOp, path: Address=()) -> Iterator[tuple[Address,int]]:
  """Change data literals in integer ALU subtrees. Leave shift counts and denominators alone."""
  if root.op not in GroupOp.ALU: return
  for j,child in enumerate(root.src):
    if j and root.op in (Ops.SHL,Ops.SHR,Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD): continue
    if child.op is Ops.CONST and type(child.arg) is int: yield path+(j,),child.arg
    else: yield from literal_paths(child,path+(j,))

def explore(pm: PatternMatcher, inputs: dict[str,Row], results: dict[str,list[Row]], budget: int=64) -> Row:
  """Each literal sweep is a one-coordinate chart of a previously verified witness."""
  ordered,output = Trace(pm),dict[str,Row]()
  for key,group in inputs.items():
    i,counts = int(key),Counter[str]()
    out = output[key] = dict(counts=counts)
    for n,(c,r) in enumerate(zip(group["cases"],results[key],strict=True)):
      if counts["attempts"]>=budget or "pair" in out: break
      if "error" in r or not r["bindings"] or (original:=action(r["ordered"],i)) not in ("replace","decline"): continue
      root = read_uir(c["uir"])
      powers = [1,2,4,8,16]+([1<<(root.dtype.bitsize-1)] if 1<root.dtype.bitsize<=64 else [])
      for path,old in literal_paths(root):
        values = dedup([old,old-1,old+1]+[s*b+d for b in powers for s in (-1,1) for d in (-1,0,1)])[:budget-counts["attempts"]+1]
        space = Space(pm.patterns[i][0],root.op,witness=Candidate(root,True,"literal",((path,),)))
        space.axes[0].values = list(map(UOp.const,values))
        trial = campaign(space,i,ordered,ordered,0,len(values),False,suggest=lambda _:((j,) for j in range(len(values))),check=lambda _:None)
        counts["attempts"] += trial["tried"]-1
        counts.update(Counter(trial["ordered"]["labels"])-Counter([original]))
        for k,v in trial["rejected"].items(): counts["miss" if k=="structural_miss" else "errors"] += v
        if errors:=trial["errors"]: out.setdefault("error",errors[0]["error"])
        if pair:=trial.witnesses():
          edits = {side:values[trial["probes"][trial["ordered"][side]][0][0]] for side in pair}
          out.update(seed=n,path=path,**edits,pair=list(pair.values()))
          break
        if counts["attempts"]>=budget: break
  return output

def traversals(pm: PatternMatcher, inputs: dict[str,Row]) -> Row:
  """Replay the corpus at fixed point. A firing on a descendant does not establish a firing on the original node."""
  wins: dict[int,set[UOp]] = defaultdict(set)
  watch = watch_graph(pm,lambda i,p,u,result:wins[i].add(u) if result is not None else None)
  output: Row = {"children_first":{},"root_first":{}}
  for order,by_rule in output.items():
    for key,group in inputs.items():
      by_rule[key] = dict(original=[],anywhere=[],errors={})
      stats: Row = by_rule[key]
      for n,c in enumerate(group["cases"]):
        wins.clear()
        try:
          root = read_uir(c["uir"])
          out = graph_rewrite(root,watch,bottom_up=order=="root_first")
          if out is not graph_rewrite(root,pm,bottom_up=order=="root_first"): raise ValueError("instrumentation changed graph")
          if root in wins[int(key)]: stats["original"].append(n)
          if wins[int(key)]: stats["anywhere"].append(n)
        except Exception as exc: stats["errors"][n] = f"{type(exc).__name__} {str(exc)[:160]}"
  return output

Point = tuple[int,...]
Enrich = Callable[[int,DType],Iterable[UOp]]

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

  def control(self, sizes: Point) -> Point | None:
    """Probe constant folding, keeping shared predicates and their arms live when needed."""
    axes = [a.values[:n] for a,n in zip(self.axes,sizes)]
    point = tuple(next((k for k,v in enumerate(vs) if v.op is Ops.CONST and v.arg==1),-1) for vs in axes)
    if -1 in point and any(u.dtype==dtypes.bool and len(a.paths)>1 for u,a in zip(self.originals,self.axes)):
      point = tuple(next((j for j,v in enumerate(vs) if v.op is Ops.PARAM and v.dtype!=dtypes.weakint),k) for vs,k in zip(axes,point))
    return None if -1 in point else point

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
    return self.encode(values,extend)

  def encode(self, values: Iterable[UOp], extend: bool=True) -> Point: return tuple(a.index(v,extend) for a,v in zip(self.axes,values,strict=True))

class Space:
  """A disjoint union of charts; a point identifies one structural assignment and its values."""
  def __init__(self, p: UPat, op: Ops, enrich: Enrich | None=None, *, prefer: DType | None=None, admit: Callable[[UOp],bool] | None=None,
        solutions: int=1, witness: Candidate | None=None):
    self.pattern,self.charts = p,list[Chart]()
    def accept(root: UOp) -> None:
      if admit is not None and not admit(root): raise ValueError("not in the scalar integer/boolean domain")
      if not p.match(root,{}): raise ValueError("constructed root does not match")
      validated(root)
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
  def sizes(self) -> tuple[Point,...]: return tuple(c.sizes for c in self.charts)
  @property
  def size(self) -> int: return sum(map(math.prod,self.sizes))
  def split(self, pt: Point) -> tuple[int,Point]: return (pt[0],pt[1:]) if len(self.charts)>1 else (0,pt)
  def pack(self, chart: int, pt: Point) -> Point: return (chart,*pt) if len(self.charts)>1 else pt
  def decode(self, n: int) -> Point:
    for i,c in enumerate(self.charts):
      if n<(size:=math.prod(c.sizes)): return self.pack(i,c.decode(n))
      n -= size
    raise IndexError("point outside space")
  def build(self, point: Point) -> UOp: return self.charts[point[0]].build(point[1:]) if len(self.charts)>1 else self.charts[0].build(point)
  def coordinates(self, root: UOp, extend: bool=False) -> Point:
    for expand in (False,True) if extend else (False,):
      for i,c in enumerate(self.charts):
        try: return self.pack(i,c.coordinates(root,expand))
        except (ValueError,IndexError,KeyError,TypeError): continue
    raise ValueError("graph outside synthesized charts")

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
  return edge_rank(chart,a,b,diff[0]) if len(diff)==1 else None

def edge_rank(chart: Chart, a: Point, b: Point, axis: int) -> tuple[int,int,int]:
  x,y = (chart.axes[axis].values[p[axis]] for p in (a,b))
  if x.op==y.op==Ops.CONST and type(x.arg) is int and type(y.arg) is int: return 0,abs(x.arg-y.arg),axis
  if x.op==y.op==Ops.PARAM and (x.vmin==y.vmin or x.vmax==y.vmax): return 1,int(abs(x.vmin-y.vmin)+abs(x.vmax-y.vmax)),axis
  return 2,0,axis

def contrasts(space: Space, points: list[Point], labels: Sequence[str]) -> Iterator[tuple[int,int,tuple[int,int,int]]]:
  """All opposite decisions at Hamming distance one, in observation order."""
  buckets: dict[tuple,list[int]] = defaultdict(list)
  for j,(point,label) in enumerate(zip(points,labels,strict=True)):
    if label not in ("replace","decline"): continue
    other,matches = ("decline" if label=="replace" else "replace"),list[tuple[int,int]]()
    chart,local = space.split(point)
    for axis in range(len(local)):
      projection = (chart,axis,local[:axis],local[axis+1:])
      matches.extend((k,axis) for k in buckets.get((other,*projection),()))
      buckets[label,*projection].append(j)
    for k,axis in sorted(matches):
      if point!=points[k]: yield j,k,edge_rank(space.charts[chart],local,space.split(points[k])[1],axis)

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

def proposal_limit(budget: int) -> int: return 24*budget

def random_codes(rng: random.Random, size: int, count: int) -> list[int]:
  # random.sample(range(...)) uses Py_ssize_t; large Cartesian spaces do not fit.
  count = min(size,count)
  if size<=sys.maxsize: return rng.sample(range(size),count)
  codes: dict[int,None] = {}
  while len(codes)<count: codes[rng.randrange(size)] = None
  return list(codes)

Suggest = Callable[[list[Observation]],Iterator[Point]]
class ProbeResult(dict[str,Any]):
  """The serialized report plus transient, already-validated inputs for downstream consumers."""
  def __init__(self) -> None:
    super().__init__(errors=[])
    self.inputs,self.edges = list[tuple[UOp,str]](),list[Edge]()

  def witnesses(self) -> dict[str,str]:
    return {s:self.inputs[self["ordered"][s]][1] for s in ("replace","decline")} if "first" in self["ordered"] else {}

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
        if vocabulary: group["axes"][name] = list(space.charts[0].sizes)
        else: group["axes"] = space.charts[0].describe()
        for seed in seeds:
          result = campaign(space,index,alone,full,seed,budget,guided)
          if pair:=result.witnesses(): result["witnesses"] = pair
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

def make_space(p: UPat, op: Ops, dtype: DType, policy: Policy, enrich: Enrich | None, *, scalar: bool=False, solutions: int=1) -> Space:
  """The original domain is a prefix of each axis. A bare integer CONST gets its width from its consumer."""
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

def proposals(space: Space, rows: list[Observation], tried: set[Point], seed: int, budget: int,
              sizes: tuple[Point,...] | None=None, stats: Counter[str] | None=None, ranked: bool=False) -> Iterator[Point]:
  """Each chart sees its own decisions. Rotate through alternatives on every eighth new proposal."""
  sizes = sizes or space.sizes
  if len(sizes)==1:
    yield from local(space.charts[0],rows,tried,sizes[0],seed,budget,ranked,stats)
    return
  history = [list[Observation]() for _ in sizes]
  for r in rows: history[r.point[0]].append(r._replace(point=r.point[1:]))
  streams = {i:local(c,history[i],{p[1:] for p in tried if p[0]==i},dims,seed+i*104729,budget,ranked,stats)
             for i,(c,dims) in enumerate(zip(space.charts,sizes,strict=True))}
  steps = [0]*len(sizes)
  while streams:
    i = 0 if 0 in streams and (len(streams)==1 or sum(steps)%8!=1) else min((j for j in streams if j),key=steps.__getitem__)
    if (pt:=next(streams[i],None)) is None: del streams[i]
    else:
      steps[i] += 1
      yield (point:=space.pack(i,pt))
      if rows and rows[-1].point==point: history[i].append(rows[-1]._replace(point=pt))

def local(space: Chart, rows: list[Observation], tried: set[Point], sizes: Point, seed: int, budget: int,
          ranked: bool, stats: Counter[str] | None) -> Iterator[Point]:
  rng = random.Random(seed)
  numbers = [{v.arg:k for k,v in enumerate(a.values[:n]) if v.op is Ops.CONST and type(v.arg) is int} for a,n in zip(space.axes,sizes)]
  def fresh(pt: Point) -> bool: return pt not in tried and all(map(operator.lt,pt,sizes))
  @cache
  def shape(pt: Point) -> tuple: return tuple(topology(a.values[i]) for a,i in zip(space.axes,pt))
  structures,outcomes,expanded = Counter[tuple](),Counter[tuple](),Counter[Point]()
  visits = [[0]*len(a.values) for a in space.axes]
  # Queue siblings of reached callbacks. Rank sparse outcomes ahead of already common ones.
  queue: dict[Point,tuple[Point,tuple,int]] = {}
  def observe(row: Observation, index: int) -> None:
    point,key = row.point,row[1:]
    structures[shape(point)] += 1
    outcomes[key] += 1
    for j,i in enumerate(point): visits[j][i] += 1
    if row.ordered not in ("replace","decline"): return
    literals = {j:v.arg for j,(a,i) in enumerate(zip(space.axes,point)) if (v:=a.values[i]).op is Ops.CONST and type(v.arg) is int}
    for j,n in enumerate(sizes):
      if j in literals:
        for x,d in product(dedup((literals[j],-literals[j],*literals.values())),(-1,0,1)):
          if x+d in numbers[j] and fresh(pt:=change(point,j,numbers[j][x+d])): queue[pt] = point,key,0
      for ix in rng.sample(range(n),min(4,n)):
        if fresh(pt:=change(point,j,ix)): queue.setdefault(pt,(point,key,1))
    if ranked: return
    for prev in reversed(rows[:index]):
      if {row.ordered,prev.ordered}!={"replace","decline"}: continue
      if (rank:=local_contrast(space,point,prev.point)) and rank[0]==0 and rank[1]>=2:
        j = rank[2]
        if fresh(pt:=change(point,j,(point[j]+prev.point[j])//2)): queue[pt] = point,key,0
        break

  def novelty(pt: Point) -> tuple: return structures[shape(pt)],sum(map(operator.getitem,visits,pt))

  pool,recorded = dict[Point,None](),0
  starts = (p for n in random_codes(rng,math.prod(sizes),proposal_limit(budget)) if (p:=space.decode(n,sizes)) not in tried)
  for step in count():
    for idx in range(recorded,len(rows)): observe(rows[idx],idx)
    recorded = len(rows)
    pool.update(dict.fromkeys(islice(starts,20-len(pool))))
    if (sibling:=bool(queue) and (step%3==1 or not ranked and step%3==2 or not pool)):
      if ranked:
        groups: dict[tuple,list[Point]] = defaultdict(list)
        for pt,(parent,key,dist) in queue.items(): groups[outcomes[key],expanded[parent],dist].append(pt)
        point = min(groups[min(groups)],key=novelty)
        expanded[queue[point][0]] += 1
      else: point = next(reversed(queue))
    elif pool: point = min(pool,key=novelty) if ranked else next(iter(pool))
    else: break
    if stats is not None: stats["sibling" if sibling else "discovery"] += 1
    pool.pop(point,None)
    queue.pop(point,None)
    tried.add(point)
    yield point

def search(space: Space, index: int, alone: Trace, full: Trace, seed: int, budget: int, guided: bool=True, *,
     fixed: Space | None=None, policy: Policy | None=POLICIES["no_retain"], archive: Archive=(), mutations: Iterable[Point]=(),
     sizes: tuple[Point,...] | None=None, check: Callable[[UOp],str | None]=checked, record: Record | None=None,
     suggest: Suggest | None=None) -> ProbeResult:
  """All sources spend the same admission budget. Only admitted rows feed the adaptive sampler."""
  quota,limit,result = budget//4,min(space.size,proposal_limit(budget)),ProbeResult()
  dims_by_chart = sizes or space.sizes
  tried,graphs,rows = dict[Point,str](),set[UOp](),list[Observation]()
  stats,rejected,unavailable = Counter[str](),Counter[str](),Counter[str]()
  def schedule() -> Iterator[tuple[Point,str]]:
    for entry in archive:
      texts = (entry,) if isinstance(entry,str) else entry
      try: pending = dedup(pt for t in texts if (pt:=space.coordinates(canonical(t))) not in tried)
      except ERRORS: unavailable["unavailable"] += 1
      else:
        if len(rows)+len(pending)<=quota: yield from zip(pending,repeat("replay"))
    if policy and policy.retain and len(rows)<quota:
      prefix,warm = fixed or space,list[Observation]()
      for pt in proposals(prefix,warm,set(),seed,budget):
        try: point = space.coordinates(prefix.build(pt))
        except (ValueError,IndexError): continue
        before = len(rows)
        yield point,"prefix"
        if len(rows)>before: warm.append(rows[-1]._replace(point=pt))
        if len(rows)>=quota: break
    yield from zip(mutations,repeat("mutation"))
    ranked = bool(policy and policy.priority)
    if ranked and rows:
      for i,chart in enumerate(space.charts):
        if (control:=chart.control(dims_by_chart[i])) is not None: yield space.pack(i,control),"search"
    if suggest: stream = suggest(rows)
    elif guided: stream = proposals(space,rows,set(tried),seed,budget,dims_by_chart,stats,ranked)
    else: stream = map(space.decode,random_codes(random.Random(seed),space.size,limit))
    yield from zip(stream,repeat("search"))

  if record: result["evidence"] = []
  for point,source_name in islice((item for item in schedule() if item[0] not in tried),limit):
    tried[point] = source_name
    try:
      u = space.build(point)
      reason = "duplicate" if u in graphs else check(u)
      graphs.add(u)
      if not reason:
        text = validated(u)
        if not space.pattern.match(u,{}): reason = "structural_miss"
    except Exception as e: reason = f"input_{type(e).__name__}"
    if reason: rejected[reason] += 1
    else:
      _,failures,actions,ev = dispatch(u,text,index,alone,full,record)
      result.inputs.append((u,text))
      result["errors"].extend(dict(probe=len(rows),phase=k,uir=text,error=v) for k,v in failures.items())
      if record: result["evidence"].append(dict(probe=len(rows),**ev))
      rows.append(Observation(point,*actions))
      if len(rows)>=budget: break
  result.update(probes=list(map(list,rows)),tried=len(tried),rejected=dict(rejected),
                isolated=report(space,rows,False),ordered=report(space,rows,True,result.edges))
  if len(space.charts)>1: result["chart_probes"] = dict(Counter(r.point[0] for r in rows))
  if policy:
    result.update(sources=[tried[r.point] for r in rows],unavailable=dict(unavailable))
    if fixed is not None: result["schedule"] = dict(stats+Counter(s for s in result["sources"] if s!="search"))
  return result

campaign = partial(search,policy=None,check=inadmissible)
