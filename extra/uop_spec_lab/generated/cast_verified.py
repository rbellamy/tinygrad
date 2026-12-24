"""Generated from cast.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
from tinygrad.dtype import DType, can_lossless_cast
if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import type_ops as types
else:
    import type_ops as types

def structure(root: UOp) -> bool:
    return len(root.src) == 1 and isinstance(root.arg, DType)

def defined(root: UOp) -> bool:
    return (root.op is Ops.CAST and structure(root) and types.dtype_of(root.src[0]) in types.NUMERIC and root.arg in types.NUMERIC)

structure_pattern = UPat(Ops.CAST, name="root")

TENSOR_RULE = (structure_pattern, structure)


# constant (line 11)
def rewrite_constant(root: UOp) -> UOp | None:
    if not (defined(root.src[0]) and defined(root) and not root.src[0].src[0].is_invalid and root.src[0].arg in types.CONCRETE and root.arg in types.CONCRETE):
        return None
    return root.const_like(root.src[0].arg.const(root.src[0].src[0].val))

pattern_constant = UPat(Ops.CAST, src=(UPat(Ops.CAST, src=(UPat(Ops.CONST, src=()),)),), name="root")


# identity (line 15)
def rewrite_identity(root: UOp) -> UOp | None:
    if not (types.dtype_of(root.src[0]) == root.arg and defined(root)):
        return None
    return root.src[0]

pattern_identity = UPat(Ops.CAST, src=(UPat(),), name="root")


# roundtrip (line 19)
def rewrite_roundtrip(root: UOp) -> UOp | None:
    if not (types.dtype_of(root.src[0].src[0]) == root.arg and defined(root.src[0]) and defined(root) and can_lossless_cast(root.arg, root.src[0].arg)):
        return None
    return root.src[0].src[0]

pattern_roundtrip = UPat(Ops.CAST, src=(UPat(Ops.CAST, src=(UPat(),)),), name="root")

SYMBOLIC_RULES: list[tuple[UPat, Callable]] = [
    (pattern_constant, rewrite_constant),
    (pattern_identity, rewrite_identity),
    (pattern_roundtrip, rewrite_roundtrip),
]
