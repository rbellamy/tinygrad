"""Independent mutation oracle. Exhaustively compare three DAGs, including the unmodified stock result."""
from __future__ import annotations
import itertools, math, operator
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.spec import type_verify, spec_tensor
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import parse_uir, render_uir
from .faults import Fault, suite

LIMIT = 256
ALU:dict[Ops,Callable[...,int]] = {
  Ops.ADD:operator.add,Ops.SUB:operator.sub,Ops.MUL:operator.mul,Ops.MAX:max,Ops.CMPEQ:operator.eq,Ops.CMPNE:operator.ne,Ops.CMPLT:operator.lt,
  Ops.AND:operator.and_,Ops.OR:operator.or_,Ops.XOR:operator.xor,Ops.SHL:operator.lshift,Ops.SHR:operator.rshift,
  Ops.DIV:operator.floordiv,Ops.MOD:operator.mod,Ops.TRUNCDIV:lambda a,b:int(Fraction(a,b)),Ops.TRUNCMOD:lambda a,b:a-b*int(Fraction(a,b)),
  Ops.WHERE:lambda gate,t,f:t if gate else f}

def read(text:str) -> UOp:
  if "`" in text: raise ValueError("disabled literal")
  u = parse_uir(text)
  type_verify(u,spec_tensor)
  if u.shape!=() or render_uir(u,False)!=text: raise ValueError("expected a canonical scalar")
  return u

def evaluate(n:UOp, args:tuple[int,...]) -> int:
  if n.op is Ops.CONST: val = n.arg
  elif n.op is Ops.CAST: val = args[0]
  else:
    if n.op in (Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD):
      if args[1]==0 or (n.dtype in dtypes.sints and args==(n.dtype.min,-1)): raise ArithmeticError
    if n.op in (Ops.SHL,Ops.SHR) and not 0<=args[1]<min(n.dtype.bitsize,64): raise ArithmeticError
    val = ALU[n.op](*args)
  if not isinstance(val,int): raise ValueError
  if n.dtype==dtypes.bool: return int(bool(val))
  if n.dtype in dtypes.uints: return val & int(n.dtype.max)
  if n.dtype not in (*dtypes.sints,dtypes.weakint) or not n.dtype.min<=val<=n.dtype.max: raise ArithmeticError
  return val

def compare(u:UOp, good:UOp, bad:UOp) -> tuple[str,tuple[int,...]]:
  for out in (good,bad):
    if u.dtype!=out.dtype: return "invalid",()
    try: type_verify(out,spec_tensor)
    except Exception: return "invalid",()
  params = tuple(n for n in u.toposort() if n.op is Ops.PARAM)
  if len({(p.arg.addrspace,p.arg.slot if p.arg.slot>=0 else p.arg.name) for p in params})!=len(params): return "ambiguous",()
  bounds = [(p.arg.val,p.arg.val) if p.is_bound_var else p.arg.vmin_vmax or (int(p.dtype.min),int(p.dtype.max)) for p in params]
  if any(not p.dtype.min<=lo<=hi<=p.dtype.max for p,(lo,hi) in zip(params,bounds)): return "invalid",()
  if math.prod(hi-lo+1 for lo,hi in bounds)>LIMIT: return "over_limit",()
  ordered = dict.fromkeys(n for root in (u,good,bad) for n in root.toposort())
  if any(n.op is Ops.PARAM and n not in params for n in ordered): return "new_binding",()
  nodes = [n for n in ordered if n.op not in (Ops.STACK,Ops.PARAM)]
  counterexample = None
  for vs in itertools.product(*(range(lo,hi+1) for lo,hi in bounds)):
    env = dict(zip(params,vs))
    try:
      for n in nodes: env[n] = evaluate(n,tuple(env[s] for s in n.src))
    except (ArithmeticError,ValueError,KeyError,TypeError): return "undefined",()
    if env[u]!=env[good]: return "stock_mismatch",vs
    if env[u]!=env[bad] and counterexample is None: counterexample = vs
  return ("killed",counterexample) if counterexample is not None else ("neutral",())

@cache
def matchers(f:Fault) -> tuple[PatternMatcher,...]:
  i = f.index
  replacement = [(sym.patterns[i][0],f.change)]
  return tuple(PatternMatcher(ps) for ps in (sym.patterns[:i],sym.patterns[i:i+1],replacement,sym.patterns[:i]+replacement+sym.patterns[i+1:]))

def assess(f:Fault, u:UOp) -> tuple[str,tuple[int,...],UOp|None]:
  p = sym.patterns[f.index][0]
  if u.op not in (p.op or ()) or not p.match(u,{}): return "miss",(),None
  prefix,original,altered,mutant = matchers(f)
  try:
    if prefix.rewrite(u) is not None: return "preempted",(),None
    if (good:=original.rewrite(u)) is None: return "declined",(),None
    if sym.rewrite(u) is not good: raise RuntimeError("stock dispatch disagreement")
  except (ArithmeticError,ValueError,KeyError,TypeError,AssertionError): return "stock_error",(),None
  try:
    if (bad:=altered.rewrite(u)) is None: return "inactive",(),None
    if mutant.rewrite(u) is not bad: raise RuntimeError("mutant dispatch disagreement")
  except (ArithmeticError,ValueError,KeyError,TypeError,AssertionError): return "mutant_error",(),None
  status,values = compare(u,good,bad)
  return status,values,bad

def controls() -> dict:
  checks = {}
  for f in suite():
    if f.name in checks: raise ValueError("duplicate fault")
    pair = []
    for u,expected in [(f.positive,"killed"),(f.negative,"neutral")]:
      text = render_uir(u,False)
      status,vs,bad = assess(f,read(text))
      if status!=expected or bad is None: raise ValueError(f"{f.name} expected {expected}, got {status}")
      pair.append(dict(input=text,output=render_uir(bad,False),status=status,assignment=list(vs)))
    checks[f.name] = dict(site=f.index,controls=pair)
  return checks
