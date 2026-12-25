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


def assignments(u: UOp, limit: int | None=None) -> Iterator[dict[UOp,int]]:
    params = [v for v in u.toposort() if v.op is Ops.PARAM]
    widths = [int(v.vmax)-int(v.vmin)+1 for v in params]
    if any(w<=0 for w in widths) or (limit is not None and math.prod(widths)>limit): raise ValueError("unusable domain")
    bounds = [range(int(v.vmin),int(v.vmax)+1) for v in params]
    for vs in itertools.product(*bounds): yield dict(zip(params,vs,strict=True))


@lru_cache(4096)
def varies(gate: UOp) -> bool:
    seen = set()
    for env in assignments(gate,limit=4096):
        seen.add(bool(evaluate(gate,env)))
        if len(seen)==2: return True
    return False
