"""Bounded ALU inputs from tinygrad's native groups, verification patterns and scalar datatypes."""
from __future__ import annotations
import math, random
from collections.abc import Iterable
from typing import Any
from tinygrad import Device, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import GroupOp, Ops
from tinygrad.uop.spec import spec_shared, spec_tensor, type_verify

Scalar = int | float | bool


def arity(op: Ops) -> int:
    for n,group in enumerate((GroupOp.Unary,GroupOp.Binary,GroupOp.Ternary),1):
        if op in group: return n
    raise ValueError(f"{op.name} has no fixed ALU arity")


def signature(op: Ops, dtype: DType) -> tuple[DType,...]:
    """Use singleton UPat operand constraints, then try a homogeneous strong dtype for unconstrained slots."""
    n = arity(op)
    for rule,_ in spec_shared.patterns:
        if rule.op and op in rule.op and rule.strict_length and rule.required_len==n:
            return tuple(x.match_dtype[0] if x.match_dtype and len(x.match_dtype)==1 else dtype for x in rule.src[0])
    return (dtype,)*n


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
