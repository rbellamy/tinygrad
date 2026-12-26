"""Native UPat/spec structural derivation and bounded scalar test domains."""
from __future__ import annotations
import math, random
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import cache, lru_cache
from typing import Any, TypeVar
from tinygrad import Device, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import AxisType, GroupOp, Ops, PatternMatcher, UPat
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


def growth_ops() -> tuple[Ops,...]: return tuple(sorted(GroupOp.Reduce-GroupOp.Idempotent))


@lru_cache(256)
def scalar_atoms(slot: int, dt: DType, literal: bool) -> tuple[UOp,...]:
    """Native scalar terminals and one-step growth productions; no rule callback or history."""
    constants = [UOp.const(x,dt) for x in literal_domain(dt)]
    if literal: return tuple(constants)
    variables = [bounded_param(slot,dt,lo,hi) for lo,hi in intervals(dt)]
    if dt==dtypes.bool:
        flag = variables[0]
        # A small signed and unsigned predicate domain, both sides of every
        # nearby threshold, derived from comparison symmetry.
        gates = (UOp(op,src) for lo,hi in intervals(dtypes.weakint) if (lo==-hi and hi==1 or lo==0 and hi==3)
                 for v in (bounded_param(slot,dtypes.weakint,lo,hi),)
                 for k in neighborhood((0,1),-1,2) for c in (UOp.const(k),)
                 for op in sorted(GroupOp.Comparison) for src in ((v,c),(c,v)) if src[0] is v or op not in GroupOp.Commutative)
        return tuple(dict.fromkeys([*constants,flag,flag.logical_not(),*gates]))
    # Generate growth terms from non-idempotent native reduction productions.
    terms = (UOp(op,(u,UOp.const(n))) for u in variables[:2] for op in growth_ops()
             for n in range(2,(1<<2)+1) if dt.min<=n<=dt.max)
    return tuple(dict.fromkeys([*variables,*terms,*constants]))


def instantiate(root: UOp, bindings: dict[UOp,UOp]) -> UOp:
    """Parallel substitution: never revisit a replacement as another key."""
    return root.topovisit(lambda u:u.replace(src=tuple(bindings[x] for x in u.src)) if u.src else u,bindings)


def arity(op: Ops) -> int:
    for n,group in enumerate((GroupOp.Unary,GroupOp.Binary,GroupOp.Ternary),1):
        if op in group: return n
    sizes = {p.required_len for p,_,_ in spec_tensor.pdict.get(op,[]) if p.strict_length}
    if len(sizes)==1: return sizes.pop()
    raise ValueError(f"{op.name} has no fixed arity")


def schema(op: Ops, pattern: UPat | None=None) -> UPat:
    """A native structural suggestion, not a proof of callback acceptance."""
    try: n = arity(op)
    except ValueError:
        if pattern is None or not (pattern.strict_length or pattern.required_len): raise
        n = pattern.required_len
    return next((p for p,_,_ in spec_tensor.pdict.get(op,[]) if p.strict_length and p.required_len==n), UPat(op,src=(UPat(),)*n))


def signature(op: Ops | UPat, dtype: DType) -> tuple[DType,...]:
    spec = schema(op) if isinstance(op,Ops) else op
    return tuple(p.match_dtype[0] if p.match_dtype and dtype not in p.match_dtype else dtype for p in spec.src[0])


def children(p: UPat, spec: UPat, order: int=0) -> tuple[UPat,...]:
    """Instantiate a native repetition or prefix at the opcode's declared arity."""
    n = spec.required_len
    if p.src is None: return (UPat(),)*n
    if isinstance(p._in_src,UPat): return (p._in_src,)*n
    src = p.src[order]
    return src if p.strict_length else src+(UPat(),)*max(0,n-len(src))


def subpatterns(p: UPat, *, alternatives: bool=True) -> Iterator[UPat]:
    yield p
    if alternatives or not p.is_any:
        for child in (p._in_src,) if isinstance(p._in_src,UPat) else p._in_src or ():
            yield from subpatterns(child)


def branching(p: UPat) -> bool:
    return any(c.is_any or (c is not p and len(c.op or ())>1) or len(c.src or ())>1 for c in subpatterns(p))


def hint(p: UPat, op: Ops | None=None, prefer: DType | None=None) -> DType | None:
    """Follow native dtype constraints through value-producing operands, not gate or cast arguments."""
    if p.match_dtype: return prefer if prefer in p.match_dtype else p.match_dtype[0]
    if p.is_any: return next((dt for c in p.src[0] if (dt:=hint(c,prefer=prefer)) is not None),None)
    kind = op or (p.op[0] if p.op else None)
    if kind is None: return None
    try: spec = schema(kind,p)
    except ValueError: return None
    if spec.match_dtype and len(spec.match_dtype)==1: return spec.match_dtype[0]
    if kind in GroupOp.Elementwise-GroupOp.ALU: return None  # CAST/BITCAST independently state the result dtype
    if p.src is not None:
        return next((dt for child,c in zip(children(p,spec),spec.src[0]) if not c.match_dtype
                     and (dt:=hint(child,prefer=prefer)) is not None),None)
    return None


Address = tuple[int, ...]


def param(i: int, dtype: DType) -> UOp:
    return UOp.variable(f"v{i}",0,15,dtype) if dtype in dtypes.weaks else UOp.param(i,dtype,())


def at(root: UOp, path: Address) -> UOp:
    for j in path: root = root.src[j]
    return root


def replace_at(node: UOp, path: Address, new: UOp) -> UOp:
    if not path: return new
    return node.replace(src=tuple(replace_at(c,path[1:],new) if j==path[0] else c for j,c in enumerate(node.src)))


@dataclass(frozen=True)
class Candidate:
    root: UOp
    expect: bool
    reason: str
    patterns: dict[Address,UPat] = field(default_factory=dict)
    aliases: dict[Address,Address] = field(default_factory=dict)
    attempts: int = 1


T = TypeVar("T")
ERRORS = (ArithmeticError,ValueError,RuntimeError,AssertionError,KeyError,TypeError,IndexError,AttributeError)


def intersect(a: tuple[T,...] | None, b: tuple[T,...] | None) -> tuple[T,...] | None:
    if a is None: return b
    if b is None: return a
    if not (shared:=tuple(x for x in a if x in b)): raise ValueError("incompatible binding constraints")
    return shared


class Decisions:
    """A finite branch assignment. Record siblings for bounded backtracking, rather than guessing a flat variant number."""
    def __init__(self, path: tuple[int,...]=()):
        self.path = path
        self.used: list[int] = []
        self.siblings: list[tuple[int,...]] = []

    def __call__(self, n: int, reverse: bool=False) -> int:
        if n==0: raise ValueError("empty constraint domain")
        if n==1: return 0
        i = self.path[len(self.used)] if len(self.used)<len(self.path) else 0
        if i>=n: raise ValueError("stale constraint choice")
        self.siblings.extend((*self.used,j) for j in range(n) if j!=i)
        self.used.append(i)
        return n-1-i if reverse else i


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

    def constrain(self, p: UPat) -> None:
        self.ops = intersect(self.ops,p.op)
        self.types = intersect(self.types,p.match_dtype)
        if p.arg is not None:
            if self.arg is not None and self.arg!=p.arg: raise ValueError("incompatible binding arguments")
            self.arg = p.arg
        if p.strict_length:
            if self.length is not None and self.length!=p.required_len: raise ValueError("incompatible source counts")
            self.length = p.required_len


class Constraints:
    """Propagate native structural clauses and equate named occurrences before making any UOps."""
    def __init__(self, pattern: UPat, op: Ops, decide: Decisions, reverse: bool, spec: PatternMatcher):
        self.decide,self.reverse,self.spec = decide,reverse,spec
        self.holes: list[Hole] = []
        self.names: dict[tuple[object,str],Hole] = {}
        self.pending: deque[tuple[Hole,UPat,object]] = deque()
        self.obligations = 0
        self.target_scope = object()
        self.root = self.new()
        self.root.ops = (op,)
        self.add(self.root,pattern,self.target_scope)
        self.resolve()
        self.expand()

    def new(self) -> Hole:
        if len(self.holes)>=256: raise ValueError("constraint node budget exhausted")
        self.holes.append(Hole())
        return self.holes[-1]

    def grow(self, h: Hole, n: int) -> None:
        h = h.root()
        if n>32 or h.length is not None and n>h.length: raise ValueError("incompatible source counts")
        while len(h.children)<n:
            child = self.new()
            h.children.append(child)
            for p,scope in h.repeats: self.add(child,p,scope)

    def join(self, a: Hole, b: Hole) -> Hole:
        a,b = a.root(),b.root()
        if a is b: return a
        # Merge identities before recursing, including descendant binding equalities.
        b.parent = a
        a.constrain(UPat(b.ops,b.types,arg=b.arg))
        if b.length is not None:
            if a.length is not None and a.length!=b.length: raise ValueError("incompatible source counts")
            a.length = b.length
        a.target += b.target
        a.spec = a.spec or b.spec
        self.grow(a,len(b.children))
        if a.length is not None and len(a.children)>a.length: raise ValueError("incompatible source counts")
        for x,y in zip(a.children,b.children): self.join(x,y)
        for p,scope in b.repeats:
            a.repeats.append((p,scope))
            for child in a.children: self.add(child,p,scope)
        return a.root()

    def add(self, h: Hole, p: UPat, scope: object) -> None:
        h = h.root()
        self.obligations += 1
        if self.obligations>4096: raise ValueError("constraint obligation budget exhausted")
        if p.name is not None:
            key = (scope,p.name)
            h = self.join(self.names.setdefault(key,h),h)
        h.constrain(p)
        if scope is self.target_scope: h.target.append(p)
        if p.is_any: self.pending.append((h,p,scope))
        elif isinstance(p._in_src,UPat):
            h.repeats.append((p._in_src,scope))
            for child in h.children: self.add(child,p._in_src,scope)
        elif p.src is not None:
            self.grow(h,p.required_len)
            if len(p.src)>1: self.pending.append((h,p,scope))
            else:
                for child,part in zip(h.children,p.src[0]): self.add(child,part,scope)
        if h.length is not None and len(h.children)>h.length: raise ValueError("incompatible source counts")

    @staticmethod
    def compatible(h: Hole, p: UPat) -> bool:
        h = h.root()
        return (not h.ops or not p.op or bool(set(h.ops)&set(p.op))) and \
               (not h.types or not p.match_dtype or bool(set(h.types)&set(p.match_dtype))) and \
               (h.arg is None or p.arg is None or h.arg==p.arg) and \
               (h.length is None or (p.required_len<=h.length and (not p.strict_length or p.required_len==h.length)))

    def possible(self, h: Hole, p: UPat, scope: object) -> bool:
        bound = self.names.get((scope,p.name)) if p.name is not None else None
        return self.compatible(h,p) and (bound is None or self.compatible(bound,p))

    def resolve(self) -> None:
        # Select only after unconditional clauses have propagated, so an equality at
        # a later occurrence narrows alternatives at the earlier one.
        while self.pending:
            h,p,scope = self.pending.popleft()
            h = h.root()
            if p.is_any:
                options = [x for x in p.src[0] if self.possible(h,x,scope)]
                self.add(h,options[self.decide(len(options),self.reverse)],scope)
            else:
                orders = [parts for parts in p.src if all(self.possible(c,x,scope) for c,x in zip(h.children,parts))]
                for child,part in zip(h.children,orders[self.decide(len(orders),self.reverse)]): self.add(child,part,scope)

    def expand(self) -> None:
        # Structural target equalities are already propagated. Select and attach one native spec
        # clause at every operation; its binding names are local to that registration occurrence.
        for slot in self.holes:
            h = slot.root()
            if h.spec is not None: continue
            if h.ops is None:
                if not (h.children or h.repeats or h.length is not None or h.arg is not None): continue
                h.ops = tuple(sorted(self.spec.pdict,key=lambda op:(op is not Ops.CONST,op not in GroupOp.ALU,op.name)))
            op = h.ops[self.decide(len(h.ops))]
            h.ops = (op,)
            fixed = next((n for n,group in enumerate((GroupOp.Unary,GroupOp.Binary,GroupOp.Ternary),1) if op in group),h.length)
            if fixed is not None:
                if h.length is not None and h.length!=fixed: raise ValueError("incompatible source counts")
                h.length = fixed
            native = [p for p,_,_ in self.spec.pdict.get(op,[]) if
                      (not p.strict_length or h.length in (None,p.required_len)) and
                      (h.length is None or p.required_len<=h.length) and
                      (not p.match_dtype or not h.types or set(p.match_dtype)&set(h.types))]
            # Prefer the native fixed arity clause, as before, but retain prefix and alternative clauses.
            native.sort(key=lambda p:(not p.strict_length, sum(c.op is not None for c in subpatterns(p) if c is not p)))
            fallback = UPat(op,src=(UPat(),)*fixed) if fixed is not None else UPat(op)
            if not native: native = [fallback]
            spec = native[self.decide(len(native))]
            h.spec = spec
            self.add(h,spec,object())
            self.resolve()
            h = h.root()
            # Minimal witness first, then bounded extension for repeats/prefixes.
            if h.length is None: h.length = len(h.children)+self.decide(3)
            self.grow(h,h.length)
            self.resolve()

    def materialize(self, dtype: DType, choose: Decisions | None, prefer: DType | None, broad: bool
                    ) -> tuple[UOp,dict[Address,UPat],dict[Address,Address],list[tuple[Address,str,UOp | DType]]]:
        names: dict[Hole,tuple[UOp,Address]] = {}
        patterns: dict[Address,UPat] = {}
        aliases: dict[Address,Address] = {}
        edits: list[tuple[Address,str,UOp | DType]] = []
        def pick(options: list[T]) -> T: return options[choose(len(options)) if choose is not None else 0]
        slots = iter(range(256))
        active: set[Hole] = set()
        def pat(h: Hole) -> UPat:
            # Metadata records target constraints, not the locally scoped verifier bindings.
            dtype = None
            for p in h.target: dtype = intersect(dtype,p.match_dtype)
            return UPat(h.ops,dtype,arg=h.arg,name=next((p.name for p in h.target if p.name),None))
        def wish(h: Hole, default: DType) -> DType:
            if not h.types: return default
            # Prefer the requested explicit target type, or the surrounding type for spec-only constraints.
            first = prefer if prefer in h.types else default if default in h.types and not any(p.match_dtype for p in h.target) else h.types[0]
            choices = tuple(dict.fromkeys((first,*h.types)))
            return choices[self.decide(len(choices))]
        def build(h: Hole, dt: DType, path: Address) -> UOp:
            h = h.root()
            if h in active: raise ValueError("cyclic binding constraint")
            if h in names:
                node,aliases[path] = names[h]
                edits.append((path,"unbind",node.dtype))
                return node
            active.add(h)
            patterns[path] = pat(h)
            dt = wish(h,dt)
            kind = h.ops[0] if h.ops else None
            if kind is None:
                if h.arg is not None or h.children: raise ValueError("constrained wildcard")
                node = UOp(Ops.NOOP) if dt==dtypes.void else param(next(slots),dt)
                if choose is not None and dt!=dtypes.void:
                    peers = [v for v,_ in names.values() if v.dtype==dt]
                    node = pick(list(dict.fromkeys([node,*peers,UOp.const(0,dt),UOp.const(1,dt),
                        *(UOp(op,(node,UOp.const(1,dt))) for op in growth_ops())])))
                if broad:
                    # Pure terminal forms, including the native empty shape argument.
                    choices = [node,UOp(Ops.STACK),UOp(Ops.NOOP)]
                    if dt!=dtypes.void: choices.append(UOp.const(0,dt))
                    options = tuple(dict.fromkeys(x for x in choices if h.types is None or x.dtype in h.types))
                    node = options[self.decide(len(options))]
            elif kind is Ops.CONST:
                value = h.arg if h.arg is not None else pick([1,0,*[v for v in literal_domain(dt) if 1<v<=EXTENT]])
                node = UOp.const(dt.const(value))
                edits.append((path,"nonconstant",dt))
                if dt != node.dtype: edits.append((path,"cast",UOp.const(value,dt)))
                if isinstance(h.arg,(int,bool)): edits.append((path,"literal",UOp.const(dt.const(int(h.arg)^1))))
            else:
                # Results such as comparisons have their own dtype; choose the operand
                # type from the propagated children, not from the result constraint.
                child_dt = dt
                if h.spec is not None and h.spec.match_dtype:
                    child_dt = next((t for c in h.children for p in c.root().target if (t:=hint(p)) is not None),dtype)
                    if prefer is not None and any(prefer in (p.match_dtype or ()) for c in h.children for p in c.root().target): child_dt = prefer
                src = tuple(build(c,child_dt,path+(j,)) for j,c in enumerate(h.children))
                # Native associative productions can nest at independent wildcard operands.
                if choose is not None and kind in GroupOp.Associative and len(src)==2 and len({c.root() for c in h.children})==2 and \
                   all(c.root().ops is None and not c.root().children and c.root().arg is None for c in h.children):
                    nested = UOp(kind,src)
                    if nested.dtype==src[0].dtype: src = pick([src,(nested,src[0])])
                if kind is Ops.RANGE and h.arg is None: node = UOp.range(src[0],next(slots),AxisType.LOOP,dtype=src[0].dtype)
                elif kind is Ops.PARAM and h.arg is None: node = param(next(slots),dt).replace(src=src)
                else:
                    arg = h.arg if h.arg is not None else dt if kind in GroupOp.Elementwise-GroupOp.ALU else None
                    node = UOp(kind,src,arg=arg)
                if path: edits.append((path,"subtree",node.dtype))
            if (h.ops is not None and node.op not in h.ops or h.types is not None and node.dtype not in h.types or
                h.arg is not None and node.arg!=h.arg or h.length is not None and len(node.src)!=h.length):
                raise ValueError("materialized UOp contradicts structural constraints")
            active.remove(h)
            names[h] = node,path
            return node
        return build(self.root,dtype,()),patterns,aliases,edits


def construct(pattern: UPat, op: Ops, dtype: DType, reverse: bool=False, *, prefer: DType | None=None,
              decisions: Decisions | None=None, vary: bool=False, spec: PatternMatcher | None=None,
              broad: bool=False) -> Iterator[Candidate]:
    """Solve native structural clauses, then materialize one assignment and its negative controls."""
    decide = decisions or Decisions()
    constraints = Constraints(pattern,op,decide,reverse,spec if spec is not None else spec_tensor)
    root,patterns,aliases,edits = constraints.materialize(dtype,decide if vary else None,prefer,broad)
    yield Candidate(root,True,"permutation" if reverse else "construct",patterns,aliases)
    if vary and decide.path: return
    for path,reason,replacement in edits:
        try: changed = replace_at(root,path,param(100,replacement) if isinstance(replacement,DType) else replacement)
        except ERRORS: continue
        yield Candidate(changed,False,reason+"@"+".".join(map(str,path)))
    if pattern.src is None and pattern.match_dtype and dtypes.int32 not in pattern.match_dtype:
        yield Candidate(UOp(op,tuple(param(i,dtypes.int32) for i in range(len(root.src)))),False,"dtype")
    if not reverse:
        other = next((o for o in (Ops.ADD,Ops.MUL,Ops.OR) if o not in (pattern.op or ()) and len(root.src)==2),None)
        if other: yield Candidate(UOp(other,root.src),False,"root")


def assignments(p: UPat, op: Ops, starts: Iterable[tuple[DType,bool]], *, prefer: DType | None=None, limit: int=128,
                spec: PatternMatcher | None=None, broad: bool=False, vary: bool=False
                ) -> Iterator[tuple[Candidate,Iterator[Candidate]] | Exception]:
    """Bounded traversal of native structural and value decisions."""
    pending: deque[tuple[DType,bool,tuple[int,...]]] = deque((dt,r,()) for dt,r in starts)
    visited = set(pending)
    for _ in range(limit):
        if not pending: break
        dtype,reverse,path = pending.popleft()
        decide = Decisions(path)
        try:
            candidates = construct(p,op,dtype,reverse,prefer=prefer,decisions=decide,vary=vary,spec=spec,broad=broad)
            yield next(candidates),candidates
        except ERRORS as exc: yield exc
        visited.update((dtype,reverse,tuple(decide.used[:i])) for i in range(len(decide.used)+1))
        for sibling in decide.siblings:
            key = dtype,reverse,sibling
            if key not in visited:
                pending.append(key)
                visited.add(key)


class Unresolved(ValueError):
    def __init__(self, attempts: int, reason: Exception | None):
        self.attempts = attempts
        super().__init__(f"constraint search unresolved after {attempts} assignments: {reason or 'no candidates'}")


def witnesses(p: UPat, op: Ops, prefer: DType | None, accept: Callable[[UOp],None], *, limit: int=128,
              spec: PatternMatcher | None=None, broad: bool=False) -> Iterator[Candidate]:
    """Enumerate distinct admitted assignments under one construction limit."""
    dt = hint(p) or dtypes.weakint
    types = tuple(dict.fromkeys((dt,hint(p,prefer=prefer) or prefer or dt,prefer or dt,dtypes.weakint,
                                *((dtypes.weakfloat,dtypes.float,dtypes.bool) if broad else ()))))
    seen: set[tuple] = set()
    first: Exception | None = None
    attempts = 0
    found = False
    for trial in assignments(p,op,((t,r) for r in (False,True) for t in types),prefer=prefer,limit=limit,spec=spec,broad=broad):
        attempts += 1
        try:
            if isinstance(trial,Exception): raise trial
            c,_ = trial
            key = (c.root,tuple((path,t.name,t.arg is not None) for path,t in c.patterns.items()),tuple(c.aliases.items()))
            if key not in seen:
                seen.add(key)
                accept(c.root)
                found = True
                yield replace(c,attempts=attempts)
        except ERRORS as exc:
            if first is None: first = exc
    if not found: raise Unresolved(attempts,first)


def synthesize(p: UPat, op: Ops, prefer: DType | None, accept: Callable[[UOp],None], *, limit: int=128,
               spec: PatternMatcher | None=None, broad: bool=False) -> Candidate:
    return next(witnesses(p,op,prefer,accept,limit=limit,spec=spec,broad=broad))


def check_arity(ops: Iterable[Ops]) -> dict[str,Any]:
    """Vary source count only. These intentionally malformed controls never enter an execution queue."""
    accepted, rejected, rows = [], [], []
    for op in ops:
        types = signature(op,dtypes.bool)
        for n in range(1,5):
            src = tuple(UOp.param(i,types[i%len(types)],3) for i in range(n))
            error = None
            try: type_verify(UOp(op,src),spec_tensor)
            except Exception as exc: error = type(exc).__name__
            row = dict(op=op.name,arity=n,expected=len(types),error=error)
            rows.append(row)
            if n!=len(types) and not error: accepted.append(row)
            if n==len(types) and error: rejected.append(row)
    return dict(accepted_invalid=accepted,rejected_valid=rejected,rows=rows)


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
    if dtype==dtypes.bool: return [bool(x) for x in xs]
    if dtypes.is_int(dtype): return [int(x) for x in xs]
    exp,mantissa = dtypes.finfo(dtype)
    # Largest finite normal number and first precision boundary of a binary IEEE format.
    finite = math.ldexp(2.0-2.0**-mantissa,(1<<(exp-1))-1)
    return [float(x) for x in xs]+[finite,-finite,float(1<<(mantissa+1)),1.,-1.]


def columns(types: tuple[DType,...], rng: random.Random) -> list[list[Scalar]]:
    """Aligned and rotated inputs include equal pairs and both operand orders at the edges."""
    pools = {dt:values(dt,rng) for dt in dict.fromkeys(types)}
    width = max(map(len,pools.values()))
    return [[pools[dt][(i+shift*slot)%len(pools[dt])] for shift in (0,1,-1) for i in range(width)] for slot,dt in enumerate(types)]
