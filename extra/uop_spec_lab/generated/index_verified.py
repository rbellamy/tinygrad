"""Generated from index.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
from tinygrad.dtype import dtypes

def structure(root: UOp) -> bool | None:
    return (bool(root.src) and all(dtypes.is_int(i.dtype) or i.base.is_invalid for i in root.src[1:])) or None

def defined(root: UOp) -> bool:
    if not root.src:
        return False
    shape = root.src[0].shape
    return (root.op is Ops.INDEX and structure(root) is True and len(root.src[1:]) <= len(shape) and all(i.op is Ops.CONST and not i.src and type(i.arg) is int and type(d) is int and 0 <= i.arg < d for i, d in zip(root.src[1:], shape)))

structure_pattern = UPat(Ops.INDEX, name="root")

TENSOR_RULE = (structure_pattern, structure)

if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop.stack_generated import defined as stack_defined, promoted_at
else:
    from generated.stack_verified import defined as stack_defined, promoted_at

# select (line 11)
def rewrite_select(root: UOp) -> UOp | None:
    if not (type(root.src[1].arg) is int and 0 <= root.src[1].arg < len(root.src[0].src) and stack_defined(root.src[0])):
        return None
    return promoted_at(root.src[0], root.src[1].arg)

pattern_select = UPat(Ops.INDEX, src=(UPat(Ops.STACK), UPat(Ops.CONST, src=())), name="root")

MOVEMENT_RULES: list[tuple[UPat, Callable]] = [
    (pattern_select, rewrite_select),
]
