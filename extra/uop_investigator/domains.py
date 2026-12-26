"""Native UPat/spec structural derivation and bounded scalar test domains."""
from __future__ import annotations
from typing import Any, Callable, Iterable, Iterator, TypeVar
import math, random
from collections import deque
from dataclasses import dataclass, field, replace
from functools import cache, lru_cache
from itertools import count, product
from tinygrad.helpers import dedup
from tinygrad import Device, UOp, dtypes
from tinygrad.uop.ops import DType, AxisType, GroupOp, Ops, PatternMatcher, UPat
from tinygrad.uop.spec import spec_tensor, type_verify

Scalar = int | float | bool

def neighborhood(centers: Iterable[int], lo: int, hi: int) -> list[int]:
  return sorted({x+d for x in centers for d in (-1,0,1) if lo<=x+d<=hi})

# A bounded scalar exploration scale, not an inferred matcher precondition.
EXTENT = 1<<4

@cache
def literal_domain(dt: DType, extent: int=EXTENT, *, full: bool=False) -> tuple[int,...]:
  if dt==dtypes.bool: return (0,1)
  if not (dtypes.is_int(dt) or dtypes.is_float(dt)): return ()
  lo,hi = (int(dt.min),int(dt.max)) if dtypes.is_int(dt) else (-extent-1,extent+1)
  centers = {sign<<i for i in range(dt.bitsize if full else extent.bit_length()) for sign in (-1,1)}
  if full: centers.update((lo,hi))
  return tuple(neighborhood(centers,lo,hi))

@cache
def intervals(dt: DType) -> tuple[tuple[int,int],...]:
  """Sign partitions and dyadic subranges of the finite scalar exploration scale."""
  if dt==dtypes.bool: return ((0,1),)
  if not (dtypes.is_int(dt) or dtypes.is_float(dt)): return ()
  n = EXTENT
  domains = [(0,n-1),(1,n-1),(-n,n-1),(-n,-1),(-1,1)]
  # The smallest dyadic prefixes and the quarter-to-end subranges provide
  # narrow positive domains; the next two scales probe larger cardinalities.
  domains += [(0,(1<<i)-1) for i in range(1,n.bit_length()-2)]
  domains += [(1<<(i-2),(1<<i)-1) for i in range(2,n.bit_length())]
  domains += [(0,4*n-1),(1,4*n-1),(0,n*n-1),(-n*n//2,n*n//2-1)]
  return tuple((lo,hi) for lo,hi in domains if dt.min<=lo<hi<=dt.max)

def bounded_param(slot: int, dt: DType, lo: int, hi: int) -> UOp:
  # Use a separate namespace from historical corpus bindings.
  index = intervals(dt).index((lo,hi))
  return UOp.variable(f"d{slot}_{lo}_{hi}",lo,hi) if dt==dtypes.weakint else UOp.param(300000+slot*64+index,dt,(),vmin_vmax=(lo,hi))

GROWTH = tuple(sorted(GroupOp.Reduce-GroupOp.Idempotent))

@lru_cache(256)
def scalar_atoms(slot: int, dt: DType, literal: bool) -> tuple[UOp,...]:
  """Native scalar terminals and one-step growth productions; no rule callback or history."""
  constants = tuple(UOp.const(x,dt) for x in literal_domain(dt))
  if literal: return constants
  variables = [bounded_param(slot,dt,lo,hi) for lo,hi in intervals(dt)]
  if dt==dtypes.bool:
    flag = variables[0]
    # A small signed and unsigned predicate domain, both sides of every
    # nearby threshold, derived from comparison symmetry.
    gates = (UOp(op,src) for lo,hi in intervals(dtypes.weakint) if (lo==-hi and hi==1 or lo==0 and hi==3)
        for v in (bounded_param(slot,dtypes.weakint,lo,hi),)
        for k in neighborhood((0,1),-1,2) for c in (UOp.const(k),)
        for op in sorted(GroupOp.Comparison) for src in ((v,c),(c,v)) if src[0] is v or op not in GroupOp.Commutative)
    return tuple(dedup((*constants,flag,flag.logical_not(),*gates)))
  # Generate growth terms from non-idempotent native reduction productions.
  terms = (UOp(op,(u,UOp.const(n))) for u in variables[:2] for op in GROWTH
      for n in range(2,(1<<2)+1) if dt.min<=n<=dt.max)
  return tuple(dedup((*variables,*terms,*constants)))

def instantiate(root: UOp, bindings: dict[UOp,UOp]) -> UOp:
  """Parallel substitution: never revisit a replacement as another key."""
  return root.topovisit(lambda u:u.replace(src=tuple(bindings[x] for x in u.src)) if u.src else u,bindings)

ARITY = {op:n for n,group in enumerate((GroupOp.Unary,GroupOp.Binary,GroupOp.Ternary),1) for op in group}

def schema(op: Ops, pattern: UPat | None=None) -> UPat:
  """Pick the native fixed source signature, falling back to the target's arity."""
  fixed = {p.required_len:p for p,_,_ in reversed(spec_tensor.pdict.get(op,[])) if p.strict_length}
  n = ARITY.get(op,next(iter(fixed)) if len(fixed)==1 else None)
  if n is None:
    if pattern is None or not (pattern.strict_length or pattern.required_len): raise ValueError(f"{op.name} has no fixed arity")
    n = pattern.required_len
  return fixed.get(n) or UPat(op,src=(UPat(),)*n)

def arity(op: Ops) -> int: return schema(op).required_len

def signature(op: Ops | UPat, dtype: DType) -> tuple[DType,...]:
  spec = schema(op) if isinstance(op,Ops) else op
  return tuple(p.match_dtype[0] if p.match_dtype and dtype not in p.match_dtype else dtype for p in spec.src[0])

def subpatterns(p: UPat) -> Iterator[UPat]:
  yield p
  for c in (p._in_src,) if isinstance(p._in_src,UPat) else p._in_src or (): yield from subpatterns(c)

def branching(p: UPat) -> bool: return any(c.is_any or (c is not p and len(c.op or ())>1) or len(c.src or ())>1 for c in subpatterns(p))

def hint(p: UPat, op: Ops | None=None, prefer: DType | None=None) -> DType | None:
  """Follow native dtype constraints through value-producing operands, not gate or cast arguments."""
  if p.match_dtype: return prefer if prefer in p.match_dtype else p.match_dtype[0]
  if p.is_any: return next(filter(None,(hint(c,prefer=prefer) for c in p.src[0])),None)
  kind = op or (p.op[0] if p.op else None)
  if kind is None: return None
  try: spec = schema(kind,p)
  except ValueError: return None
  if spec.match_dtype and len(spec.match_dtype)==1: return spec.match_dtype[0]
  if kind in GroupOp.Elementwise-GroupOp.ALU: return None  # CAST/BITCAST independently state the result dtype
  children = (p._in_src,)*spec.required_len if isinstance(p._in_src,UPat) else p.src[0] if p.src else ()
  return next((dt for child,c in zip(children,spec.src[0]) if not c.match_dtype and (dt:=hint(child,prefer=prefer)) is not None),None)

Address = tuple[int,...]
Edit = tuple[Address,str,UOp | DType]

def param(i: int, dtype: DType) -> UOp: return UOp.variable(f"v{i}",0,15,dtype) if dtype in dtypes.weaks else UOp.param(i,dtype,())

def at(root: UOp, path: Address) -> UOp:
  for j in path: root = root.src[j]
  return root

def replace_at(node: UOp, path: Address, new: UOp) -> UOp:
  if not path: return new
  i = path[0]
  return node.replace(src=(*node.src[:i],replace_at(node.src[i],path[1:],new),*node.src[i+1:]))

@dataclass(frozen=True)
class Candidate:
  root: UOp
  expect: bool
  reason: str
  slots: tuple[tuple[Address,...],...] = ()
  attempts: int = 1

T = TypeVar("T")
ERRORS = (ArithmeticError,ValueError,RuntimeError,AssertionError,KeyError,TypeError,IndexError,AttributeError)

def intersect(a: tuple[T,...] | None, b: tuple[T,...] | None) -> tuple[T,...] | None:
  if a is None or b is None: return a or b
  if shared:=tuple(x for x in a if x in b): return shared
  raise ValueError("incompatible binding constraints")

def unify(a: T | None, b: T | None) -> T | None:
  if a is not None and b is not None and a!=b: raise ValueError("incompatible binding constraints")
  return b if a is None else a

class Decisions:
  """Enumerate siblings of the current prefix in breadth-first order."""
  def __init__(self, path: Address):
    self.path,self.siblings = path,list[Address]()
    self.used: Address = ()
  def pick(self, choices: list[T] | tuple[T,...], reverse: bool=False) -> T:
    if not choices: raise ValueError("empty constraint domain")
    if len(choices)==1: return choices[0]
    i = self.path[len(self.used)] if len(self.used)<len(self.path) else 0
    self.siblings.extend((*self.used,j) for j in range(len(choices)) if j!=i)
    self.used = (*self.used,i)
    return choices[-1-i if reverse else i]

@dataclass(eq=False)
class Hole:
  """One equivalence class of UPat obligations, not a second graph representation."""
  parent: Hole | None = None
  ops: tuple[Ops,...] | None = None
  types: tuple[DType,...] | None = None
  arg: Any = None
  length: int | None = None
  children: list[Hole] = field(default_factory=list)
  repeats: list[tuple[UPat,object]] = field(default_factory=list)
  target: list[UPat] = field(default_factory=list)
  spec: UPat | None = None

  def root(self) -> Hole:
    if self.parent is not None: self.parent = self.parent.root()
    return self.parent or self

  def constrain(self, p: UPat | Hole) -> None:
    ops,types,n = (p.ops,p.types,p.length) if isinstance(p,Hole) else (p.op,p.match_dtype,p.required_len if p.strict_length else None)
    self.ops,self.types = intersect(self.ops,ops),intersect(self.types,types)
    self.arg,self.length = unify(self.arg,p.arg),unify(self.length,n)
    if self.length is not None and len(self.children)>self.length: raise ValueError("incompatible source counts")

  def compatible(self, p: UPat) -> bool:
    h = self.root()
    try: replace(h).constrain(p)
    except ValueError: return False
    return h.length is None or p.required_len<=h.length

class Constraints:
  """Propagate native structural clauses and equate named occurrences before making any UOps."""
  def __init__(self, pattern: UPat, op: Ops, decide: Decisions, reverse: bool, spec: PatternMatcher):
    self.decide,self.reverse,self.spec = decide,reverse,spec
    self.holes = [Hole(ops=(op,))]
    self.names,self.pending = dict[tuple[object,str],Hole](),deque[tuple[Hole,UPat,object]]()
    self.obligations,self.target_scope = 0,object()
    self.add(self.holes[0],pattern,self.target_scope)
    self.expand()

  def grow(self, h: Hole, n: int) -> None:
    h = h.root()
    if n>32 or h.length is not None and n>h.length: raise ValueError("incompatible source counts")
    while len(h.children)<n:
      if len(self.holes)>=256: raise ValueError("constraint node budget exhausted")
      self.holes.append(child:=Hole())
      h.children.append(child)
      for p,scope in h.repeats: self.add(child,p,scope)

  def join(self, a: Hole, b: Hole) -> Hole:
    a,b = a.root(),b.root()
    if a is b: return a
    # Merge identities before recursing, including descendant binding equalities.
    b.parent = a
    a.constrain(b)
    a.target,a.spec = a.target+b.target,a.spec or b.spec
    self.grow(a,len(b.children))
    for x,y in zip(a.children,b.children): self.join(x,y)
    for p,scope in b.repeats: self.repeat(a,p,scope)
    return a.root()

  def repeat(self, h: Hole, p: UPat, scope: object) -> None:
    h.repeats.append((p,scope))
    for child in h.children: self.add(child,p,scope)

  def add(self, h: Hole, p: UPat, scope: object) -> None:
    h = h.root()
    self.obligations += 1
    if self.obligations>4096: raise ValueError("constraint obligation budget exhausted")
    if p.name is not None: h = self.join(self.names.setdefault((scope,p.name),h),h)
    h.constrain(p)
    if scope is self.target_scope: h.target.append(p)
    if isinstance(p._in_src,UPat): self.repeat(h,p._in_src,scope)
    elif p.src is not None:
      if not p.is_any: self.grow(h,p.required_len)
      if p.is_any or len(p.src)>1: self.pending.append((h,p,scope))
      else:
        for child,part in zip(h.children,p.src[0]): self.add(child,part,scope)

  def resolve(self) -> None:
    # Propagate all unconditional clauses before choosing a disjunction or permutation.
    while self.pending:
      slot,p,scope = self.pending.popleft()
      children = [slot.root()] if p.is_any else slot.root().children
      orders = [(x,) for x in p.src[0]] if p.is_any else p.src
      valid = [order for order in orders if all(c.compatible(x) and (x.name is None or (scope,x.name) not in self.names or
           self.names[scope,x.name].compatible(x)) for c,x in zip(children,order))]
      for c,x in zip(children,self.decide.pick(valid,self.reverse)): self.add(c,x,scope)

  def expand(self) -> None:
    # Structural target equalities are already propagated. Select and attach one native spec
    # clause at every operation; its binding names are local to that registration occurrence.
    self.resolve()
    for slot in self.holes:
      h = slot.root()
      if h.spec is not None: continue
      if h.ops is None:
        if not (h.children or h.repeats or h.length is not None or h.arg is not None): continue
        h.ops = tuple(sorted(self.spec.pdict,key=lambda op:(op is not Ops.CONST,op not in GroupOp.ALU,op.name)))
      op = self.decide.pick(h.ops)
      h.ops,h.length = (op,),unify(h.length,ARITY.get(op))
      native = [p for p,_,_ in self.spec.pdict.get(op,[]) if h.compatible(p)]
      # Prefer the native fixed arity clause, as before, but retain prefix and alternative clauses.
      native.sort(key=lambda p:(not p.strict_length, sum(c.op is not None for c in subpatterns(p) if c is not p)))
      h.spec = self.decide.pick(native) if native else UPat(op,src=(UPat(),)*h.length if h.length is not None else None)
      self.add(h,h.spec,object())
      self.resolve()
      h = h.root()
      # Minimal witness first, then bounded extension for repeats/prefixes.
      if h.length is None: h.length = len(h.children)+self.decide.pick((0,1,2))
      self.grow(h,h.length)
      self.resolve()

  def materialize(self, dtype: DType, choose: Decisions | None, prefer: DType | None, broad: bool) -> tuple[Candidate,list[Edit]]:
    names,active,slots,edits = dict[Hole,UOp](),set[Hole](),count(),list[Edit]()
    def build(h: Hole, dt: DType, path: Address) -> UOp:
      h = h.root()
      if h in active: raise ValueError("cyclic binding constraint")
      if (alias:=names.get(h)) is not None:
        edits.append((path,"unbind",alias.dtype))
        return alias
      active.add(h)
      if h.types:
        first = prefer if prefer in h.types else dt if dt in h.types and not any(p.match_dtype for p in h.target) else h.types[0]
        dt = self.decide.pick(dedup((first,*h.types)))
      kind = h.ops[0] if h.ops else None
      if kind is None:
        node = UOp(Ops.NOOP) if dt==dtypes.void else param(next(slots),dt)
        if choose is not None and dt!=dtypes.void:
          one = UOp.const(1,dt)
          peers = [v for v in names.values() if v.dtype==dt]
          node = choose.pick(dedup([node,*peers,UOp.const(0,dt),one,*(UOp(op,(node,one)) for op in GROWTH)]))
        if broad:
          # Pure terminal forms, including the native empty shape argument.
          choices = [node,UOp(Ops.STACK),UOp(Ops.NOOP)] + ([UOp.const(0,dt)] if dt!=dtypes.void else [])
          node = self.decide.pick(dedup(x for x in choices if not h.types or x.dtype in h.types))
      elif kind is Ops.CONST:
        value = h.arg if h.arg is not None else choose.pick([1,0,*(v for v in literal_domain(dt) if 1<v<=EXTENT)]) if choose else 1
        node = UOp.const(dt.const(value))
        edits.append((path,"nonconstant",dt))
        if dt != node.dtype: edits.append((path,"cast",UOp.const(value,dt)))
        if isinstance(h.arg,(int,bool)): edits.append((path,"literal",UOp.const(dt.const(int(h.arg)^1))))
      else:
        # Results such as comparisons have their own dtype; choose the operand
        # type from the propagated children, not from the result constraint.
        child_dt = dt
        if h.spec is not None and h.spec.match_dtype:
          targets = [p for c in h.children for p in c.root().target]
          child_dt = next((t for p in targets if (t:=hint(p)) is not None),dtype)
          if prefer is not None and any(prefer in (p.match_dtype or ()) for p in targets): child_dt = prefer
        src = tuple(build(c,child_dt,path+(j,)) for j,c in enumerate(h.children))
        # Native associative productions can nest at independent wildcard operands.
        if choose and kind in GroupOp.Associative and len(src)==2:
          free = {v for c in h.children if not ((v:=c.root()).ops or v.children or v.arg is not None)}
          if len(free)==2 and (nested:=UOp(kind,src)).dtype==src[0].dtype: src = choose.pick([src,(nested,src[0])])
        if kind is Ops.RANGE and h.arg is None: node = UOp.range(src[0],next(slots),AxisType.LOOP,dtype=src[0].dtype)
        elif kind is Ops.PARAM and h.arg is None: node = param(next(slots),dt).replace(src=src)
        else: node = UOp(kind,src,arg=h.arg if h.arg is not None else dt if kind in GroupOp.Elementwise-GroupOp.ALU else None)
        if path: edits.append((path,"subtree",node.dtype))
      if (h.ops is not None and node.op not in h.ops or h.types is not None and node.dtype not in h.types or
        h.arg is not None and node.arg!=h.arg or h.length is not None and len(node.src)!=h.length):
        raise ValueError("materialized UOp contradicts structural constraints")
      active.remove(h)
      names[h] = node  # Peer choices follow completion order, children before parents.
      return node

    root = build(self.holes[0],dtype,())
    # Each solved equivalence class defines one coordinate, even for equal interned literals.
    axes: dict[Hole,list[Address]] = {}
    def visit(h: Hole, node: UOp, path: Address) -> None:
      if node.op in (Ops.PARAM,Ops.CONST) and h.arg is None: axes.setdefault(h,[]).append(path)
      for j,c in enumerate(h.children): visit(c.root(),node.src[j],path+(j,))
    if choose is None and not broad: visit(self.holes[0].root(),root,())
    return Candidate(root,True,"permutation" if self.reverse else "construct",tuple(map(tuple,axes.values()))),edits

def assignments(p: UPat, op: Ops, starts: Iterable[tuple[DType,bool]], *, prefer: DType | None=None, limit: int=128,
                spec: PatternMatcher | None=None, broad: bool=False, vary: bool=False, controls: bool=False) -> Iterator[Candidate | Exception]:
  """Breadth-first choices. Only rule plans ask for negative controls."""
  pending: deque[tuple[DType,bool,Address]] = deque((dt,r,()) for dt,r in starts)
  visited = set(pending)
  for attempt in range(1,limit+1):
    if not pending: break
    dtype,reverse,path = pending.popleft()
    decide = Decisions(path)
    try:
      graph = Constraints(p,op,decide,reverse,spec if spec is not None else spec_tensor)
      c,edits = graph.materialize(dtype,decide if vary else None,prefer,broad)
      yield replace(c,attempts=attempt)
      if controls and not (vary and path):
        for addr,reason,v in edits:
          try: changed = replace_at(c.root,addr,param(100,v) if isinstance(v,DType) else v)
          except ERRORS: continue
          yield Candidate(changed,False,reason+"@"+".".join(map(str,addr)))
        if p.src is None and p.match_dtype and dtypes.int32 not in p.match_dtype:
          yield Candidate(UOp(op,tuple(param(i,dtypes.int32) for i in range(len(c.root.src)))),False,"dtype")
        if not reverse and len(c.root.src)==2 and (other:=next((o for o in (Ops.ADD,Ops.MUL,Ops.OR) if o not in (p.op or ())),None)):
          yield Candidate(UOp(other,c.root.src),False,"root")
    except ERRORS as exc: yield exc
    visited.update((dtype,reverse,decide.used[:i]) for i in range(len(decide.used)+1))
    new = [(dtype,reverse,s) for s in decide.siblings if (dtype,reverse,s) not in visited]
    pending.extend(new)
    visited.update(new)

def construct(pattern: UPat, op: Ops, dtype: DType, reverse: bool=False, **options: Any) -> Iterator[Candidate]:
  for c in assignments(pattern,op,[(dtype,reverse)],limit=1,controls=True,**options):
    if isinstance(c,Exception): raise c
    yield c

class Unresolved(ValueError):
  def __init__(self, attempts: int, reason: Exception | None):
    self.attempts = attempts
    super().__init__(f"constraint search unresolved after {attempts} assignments: {reason or 'no candidates'}")

def witnesses(p: UPat, op: Ops, prefer: DType | None, accept: Callable[[UOp],None], *, limit: int=128,
       spec: PatternMatcher | None=None, broad: bool=False) -> Iterator[Candidate]:
  """Enumerate distinct admitted assignments under one construction limit."""
  default = hint(p) or dtypes.weakint
  types = dedup((default,hint(p,prefer=prefer) or prefer or default,prefer or default,dtypes.weakint))
  if broad: types = dedup([*types,dtypes.weakfloat,dtypes.float,dtypes.bool])
  seen,first,attempts,found = set[tuple](),None,0,False
  trials = assignments(p,op,((t,r) for r,t in product((False,True),types)),prefer=prefer,limit=limit,spec=spec,broad=broad)
  for attempts,c in enumerate(trials,1):
    if isinstance(c,Exception): first = first or c
    elif (key:=(c.root,c.slots)) not in seen:
      seen.add(key)
      try: accept(c.root)
      except ERRORS as exc: first = first or exc
      else:
        found = True
        yield c
  if not found: raise Unresolved(attempts,first)

def synthesize(p: UPat, op: Ops, prefer: DType | None, accept: Callable[[UOp],None], *, limit: int=128,
       spec: PatternMatcher | None=None, broad: bool=False) -> Candidate:
  return next(witnesses(p,op,prefer,accept,limit=limit,spec=spec,broad=broad))

def check_arity(ops: Iterable[Ops]) -> dict[str,Any]:
  """Vary source count only. These intentionally malformed controls never enter an execution queue."""
  rows: list[dict[str,Any]] = []
  for op,n in product(ops,range(1,5)):
    types = signature(op,dtypes.bool)
    src = tuple(UOp.param(i,types[i%len(types)],3) for i in range(n))
    error = None
    try: type_verify(UOp(op,src),spec_tensor)
    except Exception as exc: error = type(exc).__name__
    rows.append(dict(op=op.name,arity=n,expected=len(types),error=error))
  return dict(rows=rows,accepted_invalid=[r for r in rows if r["arity"]!=r["expected"] and not r["error"]],
        rejected_valid=[r for r in rows if r["arity"]==r["expected"] and r["error"]])

def host_types() -> tuple[DType,...]:
  supported = Device[Device.DEFAULT].renderer.supported_dtypes()
  return tuple(sorted(dt for dt in dtypes.all if dt.fmt and dt in supported))

def pool(dtype: DType, rng: random.Random, draws: int) -> list[int | str]:
  """Preserve nonfinite values and negative zero as JSON tokens. Interior draws are exactly representable."""
  if dtype==dtypes.bool: return [0,1]
  if dtypes.is_int(dtype):
    edges = sorted({dtype.min,dtype.max,0,1,max(dtype.min,-1)})
    lo,hi = max(-1000,dtype.min),min(1000,dtype.max)
  elif dtypes.is_float(dtype) and dtype.fmt:
    limit = min(1000,1<<(dtypes.finfo(dtype)[1]+1))
    edges,lo,hi = ["nan","-inf","inf","-0.0",0],-limit,limit
  else: raise ValueError(f"Unsupported host dtype {dtype}")
  return edges+[rng.randint(lo,hi) for _ in range(draws)]

def values(dtype: DType, rng: random.Random) -> list[Scalar]:
  xs = pool(dtype,rng,2)
  if dtype==dtypes.bool or dtypes.is_int(dtype): return list(map(bool if dtype==dtypes.bool else int,xs))
  exp,mantissa = dtypes.finfo(dtype)
  # Largest finite normal number and first precision boundary of a binary IEEE format.
  finite = math.ldexp(2.0-2.0**-mantissa,(1<<(exp-1))-1)
  return [float(x) for x in xs]+[finite,-finite,float(1<<(mantissa+1)),1.,-1.]

def columns(types: tuple[DType,...], rng: random.Random) -> list[list[Scalar]]:
  """Aligned and rotated inputs include equal pairs and both operand orders at the edges."""
  pools = {dt:values(dt,rng) for dt in dict.fromkeys(types)}
  width = max(map(len,pools.values()))
  return [[pools[dt][(i+shift*slot)%len(pools[dt])] for shift in (0,1,-1) for i in range(width)] for slot,dt in enumerate(types)]
