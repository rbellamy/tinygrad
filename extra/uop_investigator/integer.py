"""Finite scalar oracle for the integer UOp fragment used by the investigation lab."""
from __future__ import annotations
import itertools, math, operator
from collections.abc import Callable, Iterator
from functools import lru_cache
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops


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
    if u.dtype in dtypes.sints and not u.dtype.min<=v<=u.dtype.max: raise OverflowError(u)
    env[u] = v
    return v


def parameters(u: UOp) -> list[UOp]: return [v for v in u.toposort() if v.op is Ops.PARAM]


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
    ranges = [bounds(v) for v in params]
    if limit is not None and math.prod(b.stop-b.start for b in ranges)>limit: raise ValueError("unusable domain")
    for vs in itertools.product(*ranges): yield dict(zip(params,vs,strict=True))


@lru_cache(4096)
def varies(gate: UOp, root: UOp | None=None) -> bool:
    if ambiguous(gate if root is None else root): return False
    seen = set()
    for env in assignments(gate,limit=4096):
        seen.add(bool(evaluate(gate,env)))
        if len(seen)==2: return True
    return False
