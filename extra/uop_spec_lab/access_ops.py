"""Host primitives for address forms, value compatibility and observable memory effects."""
from tinygrad.dtype import DType, weak_dtype
from tinygrad.uop.ops import Ops, UOp, GroupOp


def uncast(addr: UOp) -> UOp:
    return addr.src[0] if addr.op is Ops.CAST and len(addr.src) == 1 else addr


def invalid_index(addr: UOp) -> bool:
    idx = uncast(addr)
    return idx.op is Ops.INDEX and len(idx.src) >= 2 and idx.src[1].is_invalid


def nonvolatile(addr: UOp) -> bool:
    buf = addr.buf_uop
    return buf.op not in (Ops.PARAM, Ops.REFPARAM) or not buf.arg.volatile


def matches_dtype(value: UOp, target: DType) -> bool:
    from tinygrad.uop.spec import matches_dtype as matches
    return matches(value, target)


def assignable(value: UOp, target: DType) -> bool:
    return matches_dtype(value, target) or value.dtype == weak_dtype(target)


def check_address(addr: UOp, gate: UOp | None, write: bool) -> bool | None:
    idx = uncast(addr)
    if idx.op in (Ops.INDEX, Ops.SHRINK):
        # Retain the caller's CHECK_OOB policy, including the original gate and Z3 fallback.
        from tinygrad.uop.spec import validate_index
        return validate_index(idx, gate)
    if not write or gate is not None:
        return None
    base = addr.storage_base
    return True if base.op in GroupOp.Defines or base.op is Ops.STAGE else None if base.op is Ops.INDEX else False
