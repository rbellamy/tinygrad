"""Generated from bitcast.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import sint
if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import type_ops as types
else:
    import type_ops as types

def structure(root: UOp) -> bool:
    return len(root.src) == 1 and isinstance(root.arg, DType)

def infer_shape(x: UOp, t: DType) -> tuple[sint, ...] | None:
    return types.rescale(x, t)

def defined(root: UOp) -> bool:
    return (root.op is Ops.BITCAST and structure(root) and types.dtype_of(root.src[0]) in types.CONCRETE and root.arg in types.CONCRETE and root.arg.itemsize > 0 and types.fits_bytes(root.src[0], root.arg))

structure_pattern = UPat(Ops.BITCAST, name="root")

TENSOR_RULE = (structure_pattern, structure)


# identity (line 12)
def rewrite_identity(root: UOp) -> UOp | None:
    if not (types.dtype_of(root.src[0]) == root.arg and defined(root)):
        return None
    return root.src[0]

pattern_identity = UPat(Ops.BITCAST, src=(UPat(),), name="root")


# compose (line 17)
def rewrite_compose(root: UOp) -> UOp | None:
    if not (defined(root.src[0]) and defined(root) and root.src[0].arg is not dtypes.bool):
        return None
    return root.src[0].src[0].bitcast(root.arg)

pattern_compose = UPat(Ops.BITCAST, src=(UPat(Ops.BITCAST, src=(UPat(),)),), name="root")

SYMBOLIC_RULES: list[tuple[UPat, Callable]] = [
    (pattern_identity, rewrite_identity),
    (pattern_compose, rewrite_compose),
]
