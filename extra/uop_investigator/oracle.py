"""Independent, bounded integer/boolean evaluation of root replacements."""
from __future__ import annotations
from tinygrad.dtype import Invalid
from tinygrad.uop.ops import UOp, dtypes, Ops, UPat
from tinygrad.uop.uir import render_uir
from functools import lru_cache
from typing import Callable, Iterator
import itertools, math, operator
from .rules import Row, validated
from . import roundtrip

def quot(a: int, b: int) -> int: return (-1 if (a<0)!=(b<0) else 1)*(abs(a)//abs(b))

BINARY: dict[Ops,Callable[[int,int],int]] = {
  Ops.ADD:operator.add,Ops.SUB:operator.sub,Ops.MUL:operator.mul,Ops.MAX:max,Ops.DIV:operator.floordiv,Ops.MOD:operator.mod,
  Ops.TRUNCDIV:quot,Ops.TRUNCMOD:lambda a,b:a-quot(a,b)*b,Ops.SHL:operator.lshift,Ops.SHR:operator.rshift,
  Ops.AND:operator.and_,Ops.OR:operator.or_,Ops.XOR:operator.xor,Ops.CMPEQ:operator.eq,Ops.CMPNE:operator.ne,Ops.CMPLT:operator.lt}

def evaluate(u: UOp, env: dict[UOp,int]) -> int:
  if u in env: return env[u]
  if u.op is Ops.CONST: return u.arg
  if u.op is Ops.CAST: v = evaluate(u.src[0],env)
  elif u.op is Ops.WHERE: v = evaluate(u.src[1 if evaluate(u.src[0],env) else 2],env)
  else:
    a,b = u.src
    left,right = evaluate(a,env),evaluate(b,env)
    if u.op in (Ops.SHL,Ops.SHR) and not 0<=right<64: raise ValueError("unbounded shift")
    v = BINARY[u.op](left,right)
  if u.dtype==dtypes.bool: v = int(bool(v))
  if u.dtype in dtypes.uints: v &= int(u.dtype.max)
  if (u.dtype in dtypes.sints or u.dtype==dtypes.weakint) and not u.dtype.min<=v<=u.dtype.max: raise OverflowError(u)
  env[u] = v
  return v

@lru_cache(4096)
def parameters(u: UOp) -> tuple[UOp,...]: return tuple(v for v in u.toposort() if v.op is Ops.PARAM)

def ambiguous(u: UOp) -> bool:
  # Weak symbolic variables bind by name; scalar arguments bind by slot. Distinct UOps
  # describing the same binding do not establish independent input coordinates.
  params = parameters(u)
  return len(params)!=len({(v.arg.addrspace,v.arg.slot if v.arg.slot>=0 else v.arg.name) for v in params})

def bounds(v: UOp) -> range:
  lo,hi = (v.arg.val,v.arg.val) if v.is_bound_var else v.arg.vmin_vmax or (v.dtype.min,v.dtype.max)
  if not v.dtype.min<=lo<=hi<=v.dtype.max: raise ValueError("unusable parameter bounds")
  return range(int(lo),int(hi)+1)

@lru_cache(4096)
def cardinality(u: UOp) -> int: return math.prod(b.stop-b.start for b in map(bounds,parameters(u)))

def assignments(u: UOp, limit: int | None=None) -> Iterator[dict[UOp,int]]:
  if ambiguous(u): raise ValueError("ambiguous parameter bindings")
  params = parameters(u)
  if limit is not None and cardinality(u)>limit: raise ValueError("unusable domain")
  for vs in itertools.product(*map(bounds,params)): yield dict(zip(params,vs))

@lru_cache(4096)
def varies(gate: UOp, root: UOp | None=None) -> bool:
  if ambiguous(gate if root is None else root): return False
  values = (bool(evaluate(gate,env)) for env in assignments(gate,limit=4096))
  first = next(values)
  return any(v!=first for v in values)

SCALARS = set(dtypes.ints) | {dtypes.bool, dtypes.weakint}
SUPPORTED = set(BINARY) | {Ops.PARAM, Ops.CONST, Ops.CAST, Ops.WHERE}

@lru_cache(4096)
def supported(u: UOp) -> bool:
  return u.dtype in SCALARS and all((n.op is Ops.STACK and not n.src) or
       (n.op in SUPPORTED and n.dtype in SCALARS and (n.op is not Ops.CONST or isinstance(n.arg,(int,bool)))) for n in u.toposort())

def potentially_supported(p: UPat, op: Ops | None=None) -> bool:
  """Conservative structural exclusion, never callback/value evidence. A repeated source may be empty."""
  ops = (op,) if op is not None else p.op
  if ops is not None and not any(k in SUPPORTED or k is Ops.STACK for k in ops): return False
  if ops == (Ops.CONST,) and p.arg is Invalid: return False
  if p.is_any: return any(potentially_supported(c,op) for c in p.src[0])
  if p._in_src is None or isinstance(p._in_src,UPat): return True
  return all(potentially_supported(c) for c in p._in_src)

def compare(before: UOp, after: UOp | None, limit: int) -> Row:
  if after is None: return dict(status="no-replacement", assignments=0)
  if after is before: return dict(status="identity", assignments=0)
  if not limit: return dict(status="disabled", assignments=0)
  try: validated(after)
  except Exception as exc: return dict(status="invalid-output", assignments=0, reason=f"{type(exc).__name__}: {str(exc)[:200]}")
  if before.dtype != after.dtype: return dict(status="dtype-changed", assignments=0, before=str(before.dtype), after=str(after.dtype))
  if not supported(before) or not supported(after): return dict(status="unsupported", assignments=0)
  params = parameters(before)
  if any(n not in params for n in parameters(after)): return dict(status="new-parameter", assignments=0)
  if ambiguous(before): return dict(status="ambiguous-binding", assignments=0)
  count,reason = 0,None
  try:
    for env in assignments(before,limit=limit):
      # One binding, one memo. The two DAGs often share most of their nodes.
      try: a,b = evaluate(before,env),evaluate(after,env)
      except (ArithmeticError,ValueError,KeyError,TypeError) as exc:
        reason = f"{type(exc).__name__}: {str(exc)[:160]}"
        continue
      count += 1
      if a != b: return dict(status="mismatch", assignments=count, values=[env[n] for n in params], expected=a, actual=b)
  except ValueError as exc: reason = f"ValueError: {exc}"
  return dict(status="unchecked", assignments=count, reason=reason) if reason else dict(status="equal", assignments=count)

def evidence(root: UOp, isolated: UOp | None, ordered: UOp | None, limit: int=4096, *, uir: str | None=None) -> Row:

  def render(u: UOp | None) -> str | None:
    if u is None: return None
    try: return roundtrip(u)
    except Exception:
      try: return render_uir(u,False)
      except Exception: return None
  a,single = render(isolated),compare(root,isolated,limit)
  b,full = (a,single) if ordered is isolated else (render(ordered),compare(root,ordered,limit))
  return dict(uir=uir if uir is not None else validated(root),isolated_uir=a,ordered_uir=b,isolated_check=single,ordered_check=full,
              ambiguous_binding=ambiguous(root))

def certify(u: UOp) -> str | None:
  from .guards import hazards
  reason,overflow = hazards(u,signed=True)
  if reason or not overflow: return reason
  try:
    for env in assignments(u,limit=4096): evaluate(u,env)
  except (ArithmeticError,ValueError,KeyError,TypeError): return "possible_overflow"
  return None
