"""Generated from index.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint

if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import type_ops as types
else:
    import type_ops as types

def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...]:
    return tuple(d for i in src[1:] for d in i.shape) + src[0].shape[len(src)-1:]

def infer_dtype(src: tuple[UOp, ...]) -> DType:
    return types.access_dtype(src[0])

def structure(root: UOp) -> bool | None:
    return (bool(root.src) and all(dtypes.is_int(i.dtype) or i.base.is_invalid for i in root.src[1:])) or None

def defined(root: UOp) -> bool:
    if not root.src:
        return False
    shape = root.src[0].shape
    return (root.op is Ops.INDEX and structure(root) is True and len(root.src[1:]) <= len(shape) and all(i.op is Ops.CONST and not i.src and type(i.arg) is int and type(d) is int and 0 <= i.arg < d for i, d in zip(root.src[1:], shape)))

class _Predicate:
    def __init__(self, op: Ops, early: set[Ops], lower: Callable[[UOp], UOp]):
        self.op, self.early_reject, self.lower_predicate = (op,), early, lower
        self.location = (lower.__code__.co_filename, lower.__code__.co_firstlineno)

    def match(self, *_):
        raise RuntimeError("direct predicates require compiled matching (UPAT_COMPILE=1)")

def _node(value: UOp, op: Ops, arity: int) -> tuple[UOp, UOp]:
    return (UOp.native("{0}.op is {1}", fmt=True).call(value, UOp(Ops.PYLITERAL, arg=op)),
            UOp.native("len({0}.src) == " + str(arity), fmt=True).call(value))

def _bind(name: str, value: UOp) -> UOp:
    return UOp(Ops.STORE, src=(UOp.native(name, fmt=True).call(inline=True), value))

def _lower_structure_pattern(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        _bind("root", uop),
    ))

structure_pattern = _Predicate(Ops.INDEX, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)

from typing import TYPE_CHECKING
if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop.stack_generated import defined as stack_defined, promoted_at
else:
    from generated.stack_verified import defined as stack_defined, promoted_at

# select (line 10)
def rewrite_select(root: UOp) -> UOp | None:
    if not (type(root.src[1].arg) is int and 0 <= root.src[1].arg < len(root.src[0].src) and stack_defined(root.src[0])):
        return None
    return promoted_at(root.src[0], root.src[1].arg)

def _lower_pattern_select(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        _bind("root", uop),
        *_node(uop, Ops.INDEX, 2),
        UOp.native("{0}.op is {1}", fmt=True).call(uop.index(0), UOp(Ops.PYLITERAL, arg=Ops.STACK)),
        *_node(uop.index(1), Ops.CONST, 0),
    ))

pattern_select = _Predicate(Ops.INDEX, {Ops.STACK, Ops.CONST}, _lower_pattern_select)

MOVEMENT_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_select, rewrite_select),
]
