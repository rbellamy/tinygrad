"""Discover reusable scalar UOp fragments and compare them with the fixed guard-search vocabulary."""
from __future__ import annotations
import random
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations, product
from typing import Callable, Iterable, Iterator
from tinygrad.helpers import dedup
from tinygrad.uop.ops import DType, UOp, dtypes, Ops, GroupOp, PatternMatcher, UPat, identity_element
from . import SELECTABLE, read_uir
from .domains import EXTENT, GROWTH, at, bounded_param, instantiate, intervals, literal_domain, neighborhood, scalar_atoms, signature
from .domains import subpatterns, synthesize
from .corpus import Entry
from .oracle import SUPPORTED, BINARY as INTEGER_OPS, ambiguous, cardinality, evaluate, parameters, supported, varies
from .guards import Chart, Point, Space, inadmissible, studies
from .rules import Row, validated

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
    entries = [dict(uir=validated(u),origins={k:sorted(v) for k,v in sorted(origins.items())}) for u,origins in self.origins.items()]
    return dict(excluded=sorted(op.name for op in self.excluded),skipped=dict(self.skipped),
          entries=sorted(entries,key=lambda e:e["uir"]))

def mine(stage: str, excluded: set[Ops]) -> Row:
  from .pipeline import CASES, trace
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
    additions: dict[UOp,None] = {}
    for n,expr in self.templates:
      variants: set[UOp] = set()
      for step in range(len(intervals(dt))):
        u = bind(expr,slot,dt,n+step*5)
        if u in existing or u.dtype!=dt or inadmissible(u): continue
        variants.add(u)
        additions[u] = None
        if len(variants)==2: break
    return tuple(additions)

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
  """Separate donor parameters by slot while preserving sharing within the transplanted expression."""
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
    self.nodes = dict.fromkeys(n for u in self.roots.values() for n in u.toposort() if n.op is not Ops.STACK)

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
      left,other,independent = edit(a,{j:x}),edit(a,{j:y}),edit(b,{j:y})
      if other!=independent: yield (left,other),(independent,)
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
      if (dt:=nodes[j].dtype) in dtypes.ints: yield edit(plain,{j:UOp.param(20000+j,dt,(),vmin_vmax=(1,int(dt.max)//EXTENT))})
      yield edit(plain,{j:plain[1-j].cast(dt)})
  elif binary and not simple: yield plain[::-1]
  elif binary:
    split = EXTENT//4
    yield tuple(next((u for u in vals[j] if u.op is Ops.PARAM and (u.vmin,u.vmax)==bounds),plain[j])
                for j,bounds in enumerate(((0,split-1),(split,EXTENT-1))))
  elif simple and len(numeric)<=2 and not gate_axis and not (literals and len(numeric)==1 and plain[numeric[0]].dtype in dtypes.sints):
    yield plain
    if literals:
      for j,k in permutations(numeric,2):
        if nodes[j].dtype==nodes[k].dtype:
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
      for k,ls in literals.items():
        others = [i for i in literals if i!=k]
        signs = (1,-1) if simple else (-1,1)
        choices = [[literals[i][n] for n in signs if n in literals[i]] for i in others]
        for vsigns in product(*choices):
          for n in near(dt,int(dt.min),int(dt.max)):
            if n in ls:
              for term in (repeated,*controls): yield edit(default,{j:term,k:ls[n],**dict(zip(others,vsigns))})
  if len(literals)==len(numeric)==1 and not gate_axis:
    # Repeated source bindings make the operand bounds informative inside a wider expression.
    j,k = numeric[0],next(iter(literals))
    for v in variables[j]:
      for x in parameters(v):
        if x.vmin<0<x.vmax and sum(u.src.count(x) for u in v.toposort())>1:
          for n in near(x.dtype,int(x.vmin),int(x.vmax)):
            if n in literals[k]: yield edit(plain,{j:v,k:literals[k][n]})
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
    for window in windows or [{}]:
      yield (b:=edit(base,window))
      if not trial and len(numeric)<=2:
        for j,op in product(numeric,GROWTH):
          x,dt = plain[j],plain[j].dtype
          c = UOp.const(identity_element(op,dt),dt)
          yield edit(plain,{j:UOp(op,(c,x))})
          for k,ls in literals.items():
            if c.arg in ls: yield edit(plain,{k:ls[c.arg]})
          for k in numeric:
            if j==k or nodes[k].dtype!=x.dtype: continue
            for term in idempotents(x): yield edit(plain,{j:UOp(op,(term,c)),k:term})
      for j,k in combinations(numeric,2):
        dt = nodes[j].dtype
        if dt==nodes[k].dtype:
          x,y = (UOp.const(rng.choice(literal_domain(dt)),dt) for _ in range(2))
          for delta in ({j:x,k:y},{j:x},{k:y}): yield edit(b,delta)
      for j,k in permutations(numeric,2):
        x,dt = b[j],nodes[k].dtype
        if x.dtype!=dt: x = x.cast(dt)
        yield edit(b,{k:x})
        for op in GROWTH:
          for c in near(dt,int(identity_element(op,dt))): yield edit(b,{k:UOp(op,(x,UOp.const(c)))})
      for j in numeric:
        for term in idempotents(b[j]): yield edit(b,{j:term})
    for j,k in product(literals,variables):
      x = base[k]
      if x.dtype==nodes[j].dtype:
        for n in near(x.dtype,int(x.vmin),int(x.vmax)): yield edit(base,{j:UOp.const(n,x.dtype)})

def project(chart: Chart, blocks: Iterable[Iterable[Projection]], quota: int, check: Callable[[UOp],str | None],
      limit: int, conditional: bool=False) -> tuple[list[Point],int]:
  """Solve one admissible context per relation. Both endpoints are charged to the same quota."""
  selected,fallback,controls,tried = dict[Values,None](),dict[Values,None](),set[Values](),0
  def result() -> tuple[list[Point],int]: return [tuple(a.index(u) for a,u in zip(chart.axes,p)) for p in list(selected or fallback)[:quota]],tried
  for alternatives in blocks:
    for points,other in alternatives:
      if tried>=limit or len(selected)+len(points)>quota: return result()
      if any(p in fallback or p in controls for p in (*points,*other)): continue
      tried += 1
      roots = [chart.instantiate(p) for p in (*points,*other)]
      if any(check(u) is not None for u in roots): continue
      fallback.update(dict.fromkeys(points))
      controls.update(other)
      try:
        if not conditional or (roots[0].src[0].vmin!=roots[0].src[0].vmax and varies(roots[0].src[0],roots[0])):
          selected.update(dict.fromkeys(points))
      except (ArithmeticError,ValueError,KeyError,TypeError): pass
      break
  return result()

def propose(space: Space, seed: int, budget: int, check: Callable[[UOp],str | None],
      relations: bool, donors: Fragments | None) -> tuple[list[Point],int]:
  """Solve donor and fresh native projections under one seed's coordinate budget."""
  quota,attempts,points = budget//4,0,list[Point]()
  for i,c in enumerate(space.charts):
    edits = donors.expand(c) if donors else []
    q = min(quota-len(points),quota-quota//8 if i==0 and len(space.charts)>1 else quota)
    if q<=0: continue
    fresh = ((((u,),()),) for u in correlated(c,seed,budget)) if relations else ()
    for stream,gate in ((fresh,conditional(c)),(donor_blocks(c,edits,seed),False)):
      if not q: break
      ps,n = project(c,stream,q,check,budget*24-attempts,gate)
      attempts,q = attempts+n,q-len(ps)
      points.extend(space.pack(i,pt) for pt in ps)
  return points,attempts
