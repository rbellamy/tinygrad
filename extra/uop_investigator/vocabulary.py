"""Discover reusable scalar UOp fragments and compare them with the fixed guard-search vocabulary."""
from __future__ import annotations
import random, json, os, tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from contextlib import ExitStack
from collections import Counter
from functools import lru_cache
from itertools import combinations, islice, permutations, product
from typing import Callable, Iterable, Iterator
from tinygrad.helpers import dedup
from tinygrad.uop.ops import DType, UOp, dtypes, Ops, GroupOp, PatternMatcher, UPat, identity_element
from . import CASES, SELECTABLE, Row, read_uir, trace, validated
from .domains import EXTENT, GROWTH, at, bounded_param, instantiate, intervals, literal_domain, neighborhood, scalar_atoms, signature
from .domains import subpatterns, synthesize
from .oracle import SUPPORTED, BINARY as INTEGER_OPS, ambiguous, cardinality, evaluate, inadmissible, parameters, supported, varies
from .search import Chart, Point, ProbeResult, Space, proposal_limit, studies, topology

@dataclass(frozen=True)
class Entry:
  source: str
  graphs: tuple[str,...]  # A single seed or both sides of a one-slot contrast, in replacement/decline order.

def unique(entries: Iterable[Entry]) -> list[str]: return dedup(g for e in entries for g in e.graphs)

class Corpus:
  """Versioned snapshot. Write once per batch so one trial cannot teach another within a batch."""
  def __init__(self, file: Path):
    self.file,self.original = file,file.read_bytes() if file.exists() else None
    self.data: dict[str,list[Entry]] = {}
    if self.original is None: return
    raw = json.loads(self.original)
    if not isinstance(raw,dict) or raw.get("version")!=1 or not isinstance(raw.get("targets"),dict): raise ValueError("invalid corpus")
    for key,items in raw["targets"].items():
      if not isinstance(items,list): raise ValueError(f"invalid entries for {key}")
      self.data[key] = []
      for e in items:
        match e:
          case {"source":str(src),"graphs":list(gs)} if 1<=len(gs)<=2 and all(isinstance(x,str) and x for x in gs):
            self.data[key].append(Entry(src,tuple(gs)))
          case _: raise ValueError(f"invalid entry for {key}")

  def save(self) -> None:
    blob = (json.dumps(dict(version=1,targets=self.data),default=asdict,sort_keys=True,indent=2)+"\n").encode()
    self.file.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as cleanup:
      with tempfile.NamedTemporaryFile(dir=self.file.parent,delete=False) as tmp:
        cleanup.callback(Path(tmp.name).unlink,missing_ok=True)
        tmp.write(blob)
        tmp.flush()
        os.fsync(tmp.fileno())
      with (lock:=self.file.with_suffix(self.file.suffix+".lock")).open("x"):
        cleanup.callback(lock.unlink)
        if (self.file.read_bytes() if self.file.exists() else None)!=self.original: raise RuntimeError("corpus changed during this run")
        os.replace(tmp.name,self.file)
        self.original = blob

class Curator:
  """Preserve known witnesses, then keep compact representatives of diverse new edits and decisions."""
  def __init__(self) -> None: self.best,self.observed = dict[tuple,tuple[tuple,Entry]](),dict[str,str]()

  def observe(self, space: Space, result: ProbeResult, source: str) -> list[Entry]:
    rows,sources = result["probes"],result.get("sources",[])
    roots,texts = zip(*result.inputs) if result.inputs else ((),())
    shapes = [topology(u) for u in roots]
    def keep(key: tuple, cost: tuple, *indices: int) -> Entry:
      e = Entry(source,tuple(texts[j] for j in indices))
      score = (*cost,sum(map(len,e.graphs)),e.graphs,source)
      if key not in self.best or score<self.best[key][0]: self.best[key] = score,e
      return e
    for j,(_,isolated,ordered,winner) in enumerate(rows):
      self.observed[texts[j]] = ordered
      if ordered=="error": continue
      # Keep broad parameter domains for later mutations even if an earlier rule took the graph.
      width = max((int(v.vmax)-int(v.vmin) for v in parameters(roots[j])),default=0)
      keep(("decision",isolated,ordered,winner),(1,-width),j)
      keep(("shape",ordered,shapes[j]),(2,0),j)
    used,pairs = set[int](),list[Entry]()
    for j,k,rank in sorted(result.edges,key=lambda edge:(edge[0],edge[2],edge[1])):
      if rows[j][2]!="replace": j,k = k,j
      (chart,a),(_,b) = (space.split(rows[i][0]) for i in (j,k))
      axis = rank[2]
      values = space.charts[chart].axes[axis].values
      sign = tuple((values[p[axis]].vmin<0,values[p[axis]].vmax>0) for p in (a,b))
      pair = keep(("edit",chart,axis,shapes[j],shapes[k],sign),(0,*rank),j,k)
      if sources and {j,k}-used and all(sources[i] in ("mutation","replay") for i in (j,k)):
        pairs.append(pair)
        used.update((j,k))
    return pairs

  def select(self, prior: Iterable[Entry]=(), limit: int=32, *, importing: bool=False) -> list[Entry]:
    """A pair is indivisible. Retire previously useful pairs whose fresh observations contradict them."""
    result,used = list[Entry](),set[str]()
    live = (e for _,e in sorted(self.best.values(),key=lambda item:item[0]))
    old = (e for e in prior if len(e.graphs)==2 and (importing or self.confirmed(e)))
    for entries,cap in ((old,limit if importing else limit//2),(live,limit)):
      for e in entries:
        if (new:=set(e.graphs)-used) and len(used)+len(new)<=cap:
          result.append(e)
          used.update(e.graphs)
    return result

  def confirmed(self, e: Entry) -> bool: return [self.observed.get(g) for g in e.graphs]==["replace","decline"]

  def changes(self, prior: Iterable[Entry]) -> list[Row]:
    """Report changed outcomes separately from unavailable or untested graphs."""
    return [dict(source=e.source,uir=g,expected=label,observed=self.observed[g])
        for e in prior if len(e.graphs)==2 for g,label in zip(e.graphs,("replace","decline"),strict=True)
        if g in self.observed and self.observed[g]!=label]

# Keep only binary integer operations whose input domains we can check. No harvested memory access survives.
BINARY = {Ops.ADD,Ops.MUL,Ops.MAX,Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD,Ops.AND,Ops.OR,Ops.XOR}
ARMS = ("fixed","patterns","traces","combined")

def template(root: UOp, depth: int) -> UOp | None:
  """Cut to a bounded expression with at most two independent inputs. Keep aliases and literal equality."""
  params,literals = dict[UOp,UOp](),dict[int,UOp]()
  def cut(u: UOp, left: int) -> UOp:
    if u.op is Ops.CONST and type(u.arg) is int: return literals.setdefault(u.arg,UOp.const(2+len(literals)))
    if left and u.op in BINARY and len(u.src)==2: return UOp(u.op,tuple(cut(x,left-1) for x in u.src))
    if u not in params: params[u] = UOp.variable(f"p{len(params)}",0,15)
    return params[u]
  if root.op not in BINARY or len(root.src)!=2 or root.dtype not in dtypes.ints+(dtypes.weakint,): return None
  expr = cut(root,depth)
  return expr if 1<=len(params)<=2 else None

class Miner:
  def __init__(self, excluded: set[Ops]): self.excluded,self.origins,self.skipped = excluded,dict[UOp,dict[str,set[str]]](),Counter[str]()

  def graph(self, root: UOp, kind: str, label: str) -> None:
    blocked: set[UOp] = set()
    for u in root.toposort():
      if u.op in self.excluded or any(x in blocked for x in u.src): blocked.add(u)
      elif u.op in BINARY:
        for depth in (1,2):
          if (expr:=template(u,depth)) is not None: self.origins.setdefault(expr,{}).setdefault(kind,set()).add(label)

  def patterns(self, pm: PatternMatcher) -> Miner:
    for i,(p,_) in enumerate(pm.patterns):
      parts = list(subpatterns(p))
      if any(set(t.op or ())&self.excluded for t in parts): continue
      for part in parts:
        for op in sorted(set(part.op or ())&BINARY,key=lambda o:o.name):
          try: root = synthesize(part,op,None,lambda _:None,limit=32).root
          except (ValueError,RuntimeError,AssertionError,TypeError,ArithmeticError) as exc: self.skipped[type(exc).__name__] += 1
          else: self.graph(root,"patterns",str(i))
    return self

  def catalog(self) -> Row:
    return dict(excluded=sorted(op.name for op in self.excluded),skipped=dict(self.skipped),
        entries=[dict(uir=validated(u),origins={k:sorted(v) for k,v in sorted(self.origins[u].items())}) for u in sorted(self.origins,key=validated)])

def mine(stage: str, excluded: set[Ops]) -> Row:
  miner,counts = Miner(excluded).patterns(SELECTABLE[stage]),Counter[str]()
  def record(name: str, root: UOp) -> None:
    counts[workload] += 1
    miner.graph(root,"traces",f"{workload}/{name}")
  for workload in CASES: trace(UPat(),workload,on_input=record)
  return dict(stage=stage,passes=dict(counts),**miner.catalog())

def bind(expr: UOp, slot: int, dt: DType, variant: int) -> UOp:
  """Instantiate native placeholders in a private namespace. The target pattern's dtype controls the result."""
  bounds = intervals(dt)
  env = {u:bounded_param(slot if i==0 else 1000+slot,dt,*bounds[(variant+i)%len(bounds)]) for i,u in enumerate(parameters(expr))}
  env.update({u:UOp.const(u.arg+variant%4) for u in expr.toposort() if u.op is Ops.CONST})
  return instantiate(expr,env)

class Vocabulary:
  def __init__(self, catalog: Row, arm: str):
    if arm not in ARMS: raise ValueError(arm)
    self.templates = [(n,read_uir(e["uir"])) for n,e in enumerate(catalog["entries"]) if arm=="combined" or arm in e["origins"]]

  @lru_cache(maxsize=64)
  def __call__(self, slot: int, dt: DType) -> tuple[UOp,...]:
    if dt not in dtypes.ints+(dtypes.weakint,): return ()
    # Index variants by the full catalog so the combined arm is exactly the union of the two single-source arms.
    existing = set(scalar_atoms(slot,dt,False))
    def variants(n: int, expr: UOp) -> Iterator[UOp]:
      seen = set[UOp]()
      for step in range(len(intervals(dt))):
        if (u:=bind(expr,slot,dt,n+step*5)) not in existing and u not in seen and u.dtype==dt and not inadmissible(u):
          seen.add(u)
          yield u
    return tuple(dedup(u for n,expr in self.templates for u in islice(variants(n,expr),2)))

def compare(pm: PatternMatcher, ids: list[int], catalog: Row, seeds: list[int], budget: int, solutions: int=1) -> Row:
  return studies(pm,ids,seeds,budget,{name:(None if name=="fixed" else Vocabulary(catalog,name),True) for name in ARMS},
         vocabulary=True,solutions=solutions)

Values = tuple[UOp,...]
Edit = tuple[int,UOp,UOp]
Projection = tuple[tuple[Values,...],tuple[Values,...]]

def edit(base: Values, changes: dict[int,UOp]) -> Values: return tuple(changes.get(j,u) for j,u in enumerate(base))

def aligned(a: UOp, b: UOp) -> Iterator[tuple[UOp,UOp]]:
  """Extract both whole changes and comparable edits below their shared operators."""
  if a is b: return
  yield a,b
  if a.op is b.op and a.op is not Ops.PARAM and len(a.src)==len(b.src):
    for x,y in zip(a.src,b.src): yield from aligned(x,y)

def rename(root: UOp, slot: int) -> UOp:
  """Separate donor parameters (slots 10000+) by slot while preserving sharing within the transplanted expression."""
  return instantiate(root,{u: UOp.variable(f"donor{slot}p{i}",int(u.vmin),int(u.vmax)) if u.dtype==dtypes.weakint else
              UOp.param(10000+slot*100+i,u.dtype,(),vmin_vmax=(u.vmin,u.vmax))
              for i,u in enumerate(parameters(root))})

class Fragments:
  def __init__(self, entries: Iterable[Entry], excluded: set[Ops]):
    self.roots,self.pairs = dict[str,UOp](),list[tuple[UOp,UOp]]()
    for e in entries:
      try: roots = [read_uir(g) for g in e.graphs]
      except (ValueError,KeyError,IndexError,TypeError,AssertionError,RuntimeError): continue
      if not all(supported(u) and all(n.op not in excluded for n in u.toposort()) for u in roots): continue
      self.roots.update((g,u) for g,u in zip(e.graphs,roots,strict=True) if not ambiguous(u))
      if len(roots)==2 and all(g in self.roots for g in e.graphs): self.pairs.extend(aligned(*roots))
    self.pairs = dedup(self.pairs)
    self.nodes = dedup(n for u in self.roots.values() for n in u.toposort() if n.op is not Ops.STACK)

  def expand(self, chart: Chart) -> list[Edit]:
    edits: list[Edit] = []
    for j,(a,u) in enumerate(zip(chart.axes,chart.originals)):
      values = {n:rename(n,j) for n in self.nodes if n.dtype==u.dtype and (u.op is not Ops.CONST or n.op is Ops.CONST)}
      a.values = dedup([*a.values,*values.values()])
      edits.extend((j,values[x],values[y]) for x,y in self.pairs if x in values and y in values and values[x] is not values[y])
    return dedup(edits)

def donor_blocks(chart: Chart, edits: list[Edit], seed: int) -> Iterator[Iterator[Projection]]:
  rng,vals = random.Random(seed),[tuple(a.values) for a in chart.axes]
  rng.shuffle(edits)
  def contexts(j: int, x: UOp, y: UOp) -> Iterator[Projection]:
    for _ in range(32):
      a,b = (tuple(rng.choice(vs) for vs in vals) for _ in range(2))
      other,independent = edit(a,{j:y}),edit(b,{j:y})
      if other!=independent: yield (edit(a,{j:x}),other),(independent,)
  for j,x,y in edits: yield contexts(j,*((y,x) if rng.getrandbits(1) else (x,y)))

def conditional(chart: Chart) -> bool:
  return len(chart.base.src)==3 and chart.base.src[0].dtype==dtypes.bool and any(p and p[0]==0 for a in chart.axes for p in a.paths)

def near(dt: DType, *centers: int) -> list[int]: return neighborhood(centers,int(dt.min),int(dt.max))
def idempotents(x: UOp) -> Iterator[UOp]: return (UOp(op,(x,x)) for op in sorted(GroupOp.Idempotent))

def correlated(chart: Chart, seed: int, budget: int) -> Iterator[Values]:
  """Lazily solve compatible binding, literal and interval relations against native productions."""
  nodes,vals = chart.originals,[tuple(a.values) for a in chart.axes]
  literals = {j:{u.arg:u for u in vs if u.op is Ops.CONST and type(u.arg) is int} for j,vs in enumerate(vals)
        if nodes[j].op is Ops.CONST and nodes[j].dtype!=dtypes.bool}
  predicates = {Ops.PARAM}|(GroupOp.Comparison-GroupOp.Commutative)
  variables = {j:[u for u in vs if u.op is not Ops.CONST and 1<cardinality(u)<=EXTENT and
                  (nodes[j].dtype!=dtypes.bool or u.op in predicates and varies(u))]
               for j,vs in enumerate(vals) if nodes[j].op is Ops.PARAM}
  if not all(vals): return
  default,rng = tuple(vs[0] for vs in vals),random.Random(seed)
  # Start one arm from small, positive, non-identity terms. Alternate overlapping
  # and separated intervals to exercise ordering independently of literal signs.
  plain = tuple(next((v for v in vs if v.op is Ops.PARAM and (v.vmin==1 or v.dtype==dtypes.bool)),vs[0]) if j not in literals
         else literals[j].get(len(literals)+1-list(literals).index(j),vs[0]) for j,vs in enumerate(vals))
  numeric = [j for j in variables if nodes[j].dtype!=dtypes.bool]
  simple,gate_axis = random.Random(seed).getrandbits(1),conditional(chart)
  binary = len(numeric)==len(vals)==2 and all(len(p)==1 for a in chart.axes for p in a.paths)
  if binary and nodes[0].dtype!=nodes[1].dtype:
    # Compare a small common range against the same operand widened within its declared type.
    yield plain
    for j in numeric:
      # Reserved parameter slots 20000+ keep correlated relation probes separate from chart (300000+) and donor (10000+) slots.
      if (dt:=nodes[j].dtype) in dtypes.ints: yield edit(plain,{j:UOp.param(20000+j,dt,(),vmin_vmax=(1,int(dt.max)//EXTENT))})
      yield edit(plain,{j:plain[1-j].cast(dt)})
  elif binary and not simple: yield plain[::-1]
  elif binary:
    split = EXTENT//4
    yield tuple(next((u for u in vals[j] if u.op is Ops.PARAM and (u.vmin,u.vmax)==bounds),plain[j])
                for j,bounds in enumerate(((0,split-1),(split,EXTENT-1))))
  elif simple and len(numeric)<=2 and not gate_axis and not (literals and len(numeric)==1 and plain[numeric[0]].dtype in dtypes.sints):
    yield plain
    for j,k in permutations(numeric,2):
      if literals and nodes[j].dtype==nodes[k].dtype:
        for op in GROWTH: yield edit(plain,{j:UOp(op,(plain[k],UOp.const(identity_element(op,plain[k].dtype))))})
  for j in numeric:
    dt,vs = nodes[j].dtype,variables[j]
    if not literals or dt not in dtypes.sints or not vs: continue
    p = UOp.param(20000+j,dt,(),vmin_vmax=(dt.min,dt.max))
    controls = [min(vs,key=lambda u:max(abs(u.vmin),abs(u.vmax))),*idempotents(vs[:2][-1])]
    for op in sorted(GroupOp.Binary & INTEGER_OPS.keys() - GroupOp.Comparison,key=lambda o:(o in GroupOp.Commutative,o)):
      repeated = UOp(op,(p,p))
      try:
        if not all(evaluate(repeated,{p:x})==0 for x in (dt.min,0,dt.max)): continue
      except (ArithmeticError,ValueError,KeyError,TypeError): continue
      signs = (1,-1) if simple else (-1,1)
      for k,ls in literals.items():
        others = {i:[ls[n] for n in signs if n in ls] for i,ls in literals.items() if i!=k}
        edges = (ls[n] for n in near(dt,int(dt.min),int(dt.max)) if n in ls)
        for vsigns,v,term in product(product(*others.values()),edges,(repeated,*controls)):
          yield edit(default,{j:term,k:v,**dict(zip(others,vsigns))})
  if len(literals)==len(numeric)==1 and not gate_axis:
    # Repeated source bindings make the operand bounds informative inside a wider expression.
    j,k = numeric[0],next(iter(literals))
    for v in variables[j]:
      for x in parameters(v):
        if x.vmin<0<x.vmax and sum(u.src.count(x) for u in v.toposort())>1:
          yield from (edit(plain,{j:v,k:literals[k][n]}) for n in near(x.dtype,int(x.vmin),int(x.vmax)) if n in literals[k])
  for trial in range(max(1,budget//2)):
    base = tuple(rng.choice(variables.get(j) or vs) for j,vs in enumerate(vals))
    for j,gs in variables.items():
      if len(gs)<2 or not gate_axis or (0,) not in chart.axes[j].paths: continue
      gate,other = base[j],rng.choice([g for g in gs if g is not base[j]])
      for op,dt in product(sorted(GroupOp.Ternary & SUPPORTED),dedup(nodes[k].dtype for k in numeric)):
        if signature(op,dt)!=(gate.dtype,dt,dt): continue
        arms = [k for k in numeric if nodes[k].dtype==dt]
        other_arms = [base[k] for k in arms[1:]+arms[:1]] if len(arms)>1 else [UOp.const(0,dt)]
        nested = {k:UOp(op,(gate,base[k],v)) for k,v in zip(arms,other_arms)}
        for n in range(1,len(arms)+1):
          for ks,g in product(combinations(arms,n),(gate,other)): yield edit(base,{j:g,**{k:nested[k] for k in ks}})
    for j,ls in literals.items():
      dt = nodes[j].dtype
      for literal in near(dt,*(set(chart.fixed)-set(literal_domain(dt)))):
        if literal in ls: yield edit(base,{j:ls[literal]})
    windows: list[dict[int,UOp]] = []
    for j,k in combinations(literals,2):
      if not (shared:=sorted(literals[j].keys() & literals[k].keys())): continue
      peers = [base[i] for i in variables if any(p[:-1]==q[:-1] and at(chart.base,p[:-1]).op in GroupOp.Comparison
          for t in (j,k) for p in chart.axes[t].paths for q in chart.axes[i].paths)]
      center = rng.choice([v for v in shared if any(x.vmin<v<=x.vmax for x in peers)] or shared)
      windows.extend({j:literals[j][center],k:literals[k][w]} for w in (center,center-1,center+1) if w in literals[k])
    if gate_axis and chart.base.src[0].op in GroupOp.Comparison:
      # Pair a gate comparison threshold with a sibling constant arm via the shifted branch a + (arm - cmp).
      for w in (w for w in windows if len(w)==2):
        for a_idx,y_idx in permutations(numeric,2):
          a_node,y_dt = base[a_idx],nodes[y_idx].dtype
          if a_node.dtype!=y_dt or y_dt not in dtypes.sints+(dtypes.weakint,): continue
          if not any(len(p)==2 and p[0]==0 for p in chart.axes[a_idx].paths): continue
          if not any(len(p)==1 and p[0] in (1,2) for p in chart.axes[y_idx].paths): continue
          cmp_lit = next((v.arg for idx,v in w.items() if any(len(p)==2 and p[0]==0 for p in chart.axes[idx].paths)),None)
          arm_lit = next((v.arg for idx,v in w.items() if any(len(p)==1 and p[0] in (1,2) for p in chart.axes[idx].paths)),None)
          if type(cmp_lit) is int and type(arm_lit) is int and cmp_lit!=arm_lit and y_dt.min<=arm_lit-cmp_lit<=y_dt.max:
            yield edit(base,{**w,y_idx:a_node+UOp.const(arm_lit-cmp_lit,y_dt)})
    for window in windows or [{}]:
      yield (b:=edit(base,window))
      if not trial and len(numeric)<=2:
        for j,op in product(numeric,GROWTH):
          x,dt = plain[j],plain[j].dtype
          c = UOp.const(identity_element(op,dt),dt)
          yield edit(plain,{j:UOp(op,(c,x))})
          for k,ls in literals.items():
            if c.arg in ls: yield edit(plain,{k:ls[c.arg]})
          for k,term in product(numeric,idempotents(x)):
            if j!=k and nodes[k].dtype==x.dtype: yield edit(plain,{j:UOp(op,(term,c)),k:term})
      for j,k in combinations(numeric,2):
        if (dt:=nodes[j].dtype)!=nodes[k].dtype: continue
        x,y = (UOp.const(rng.choice(literal_domain(dt)),dt) for _ in range(2))
        for delta in ({j:x,k:y},{j:x},{k:y}): yield edit(b,delta)
      for j,k in permutations(numeric,2):
        x,dt = b[j].cast(nodes[k].dtype),nodes[k].dtype
        yield edit(b,{k:x})
        for op in GROWTH:
          for c in near(dt,int(identity_element(op,dt))): yield edit(b,{k:UOp(op,(x,UOp.const(c)))})
      yield from (edit(b,{j:term}) for j in numeric for term in idempotents(b[j]))
    for j,x in product(literals,(base[k] for k in variables)):
      if x.dtype==nodes[j].dtype: yield from (edit(base,{j:UOp.const(n,x.dtype)}) for n in near(x.dtype,int(x.vmin),int(x.vmax)))

def project(chart: Chart, blocks: Iterable[Iterable[Projection]], quota: int, check: Callable[[UOp],str | None],
            limit: int, conditional: bool=False) -> tuple[list[Point],int]:
  """Charge both ends to the same quota. Prefer variable predicates when a block has any."""
  selected,fallback,seen,tried = list[Values](),list[Values](),set[Values](),0
  def result() -> tuple[list[Point],int]: return [chart.encode(p) for p in (selected or fallback)[:quota]],tried
  for alternatives in blocks:
    for points,other in alternatives:
      if tried>=limit or len(selected)+len(points)>quota: return result()
      if not seen.isdisjoint(batch:=points+other): continue
      tried += 1
      roots = [chart.instantiate(p) for p in batch]
      if any(check(u) is not None for u in roots): continue
      seen.update(batch)
      fallback.extend(unique_points:=dedup(points))
      try:
        if not conditional or ((g:=roots[0].src[0]).vmin!=g.vmax and varies(g,roots[0])): selected.extend(unique_points)
      except (ArithmeticError,ValueError,KeyError,TypeError): pass
      break
  return result()

def propose(space: Space, seed: int, budget: int, check: Callable[[UOp],str | None],
      relations: bool, donors: Fragments | None) -> tuple[list[Point],int]:
  """Solve donor and fresh native projections under one seed's coordinate budget."""
  quota,attempts,points = budget//4,0,list[Point]()
  for i,c in enumerate(space.charts):
    edits = donors.expand(c) if donors else []
    q = quota-len(points)-(quota//8 if i==0 and len(space.charts)>1 else 0)
    fresh = ((((u,),()),) for u in correlated(c,seed,budget)) if relations else ()
    for stream,gate in ((fresh,conditional(c)),(donor_blocks(c,edits,seed),False)):
      if not q: break
      ps,n = project(c,stream,q,check,proposal_limit(budget)-attempts,gate)
      attempts,q = attempts+n,q-len(ps)
      points.extend(space.pack(i,pt) for pt in ps)
  return points,attempts
