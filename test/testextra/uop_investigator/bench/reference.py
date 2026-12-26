"""Bounded value reference and input geometry. No investigator or symbolic evaluator imports."""
from __future__ import annotations
import itertools, math, operator
from collections.abc import Callable
from functools import lru_cache
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.uir import parse_uir, render_uir

LIMIT = 256

def read(text:str) -> UOp:
  if "`" in text: raise ValueError("object literals disabled")
  u = parse_uir(text)
  type_verify(u,spec_tensor)
  if u.shape != () or render_uir(u,False) != text: raise ValueError("expected canonical scalar UIR")
  return u

def parameters(u:UOp) -> list[UOp]: return [v for v in u.toposort() if v.op is Ops.PARAM]

def interval(p:UOp) -> tuple[int,int]:
  if p.is_bound_var: return p.arg.val,p.arg.val
  return p.arg.vmin_vmax or (int(p.dtype.min),int(p.dtype.max))

def geometry(u:UOp) -> tuple[tuple,tuple[int,...]]:
  """Alpha-normalize parameters in encounter order, retaining aliasing. Ignore generator coordinates."""
  ids:dict[UOp,int] = {}
  values:list[int] = []
  def visit(n:UOp) -> tuple:
    if n.op is Ops.PARAM:
      if n not in ids:
        ids[n] = len(ids)
        values.extend(interval(n))
      return n.op,n.dtype,ids[n],n.arg.addrspace,n.is_bound_var
    if n.op is Ops.CONST:
      values.append(int(n.arg))
      return n.op,n.dtype
    return n.op,n.dtype,tuple(map(visit,n.src))
  return visit(u),tuple(values)

def adjacent(a:tuple[int,...], b:tuple[int,...]) -> bool:
  return sum(abs(i-j) for i,j in zip(a,b,strict=True))==1

def trunc(a:int,b:int) -> int: return (-1 if a*b<0 else 1)*divmod(abs(a),abs(b))[0]

OPS:dict[Ops,Callable] = {Ops.ADD:operator.add,Ops.MUL:operator.mul,Ops.SUB:operator.sub,Ops.MAX:max,Ops.AND:operator.and_,
  Ops.OR:operator.or_,Ops.XOR:operator.xor,Ops.CMPEQ:operator.eq,Ops.CMPNE:operator.ne,Ops.CMPLT:operator.lt,
  Ops.DIV:lambda a,b:divmod(a,b)[0],Ops.MOD:lambda a,b:divmod(a,b)[1],Ops.TRUNCDIV:trunc,Ops.TRUNCMOD:lambda a,b:a-b*trunc(a,b),
  Ops.SHL:operator.lshift,Ops.SHR:operator.rshift}

def value(n:UOp, env:dict[UOp,int]) -> int:
  if n in env: return env[n]
  if n.op is Ops.CONST: return int(n.arg)
  if n.op is Ops.WHERE: v = value(n.src[1] if value(n.src[0],env) else n.src[2],env)
  elif n.op is Ops.CAST: v = value(n.src[0],env)
  else:
    a,b = (value(x,env) for x in n.src)
    if n.op in (Ops.SHL,Ops.SHR) and not 0<=b<min(64,n.dtype.bitsize): raise ValueError("shift")
    v = OPS[n.op](a,b)
  if n.dtype==dtypes.bool: v = int(bool(v))
  elif n.dtype in dtypes.uints: v %= 1<<n.dtype.bitsize
  elif n.dtype not in (*dtypes.sints,dtypes.weakint) or not n.dtype.min<=v<=n.dtype.max: raise ValueError("outside signed range")
  env[n] = v
  return v

@lru_cache(4096)
def check(u:UOp, out:UOp) -> tuple[str,tuple[int,...]]:
  """Only complete defined grids count as equal. A single defined counterexample refutes equality."""
  ps = parameters(u)
  if out is not u:
    try: type_verify(out,spec_tensor)
    except Exception: return "invalid",()
  if len({(p.arg.addrspace,p.arg.slot if p.arg.slot>=0 else p.arg.name) for p in ps})!=len(ps): return "ambiguous",()
  if u.dtype!=out.dtype or not set(parameters(out))<=set(ps): return "invalid",()
  bounds = [interval(p) for p in ps]
  if any(not p.dtype.min<=a<=b<=p.dtype.max for p,(a,b) in zip(ps,bounds)): return "invalid",()
  if math.prod(b-a+1 for a,b in bounds)>LIMIT: return "over_limit",()
  status = "equal"
  for xs in itertools.product(*(range(a,b+1) for a,b in bounds)):
    env = dict(zip(ps,xs,strict=True))
    try:
      if value(u,env)!=value(out,env): return "mismatch",xs
    except (ArithmeticError,ValueError,KeyError,TypeError): status = "undefined"
  return status,()
