"""Generated from bitcast.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint

if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import type_ops as types
else:
    import type_ops as types

def structure(root: UOp) -> bool:
    return len(root.src) == 1 and isinstance(root.arg, DType)

def infer_dtype(target: DType) -> DType:
    assert isinstance(target, DType)
    return target

def infer_shape(x: UOp, t: DType) -> tuple[sint, ...] | None:
    return types.rescale(x, t)

def defined(root: UOp) -> bool:
    return (root.op is Ops.BITCAST and structure(root) and types.dtype_of(root.src[0]) in types.CONCRETE and root.arg in types.CONCRETE and root.arg.itemsize > 0 and types.fits_bytes(root.src[0], root.arg))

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

structure_pattern = _Predicate(Ops.BITCAST, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)


# identity (line 12)
def rewrite_identity(root: UOp) -> UOp | None:
    if not (types.dtype_of(root.src[0]) == root.arg and defined(root)):
        return None
    return root.src[0]

def _lower_pattern_identity(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.BITCAST, 1),
        _bind("root", uop),
    ))

pattern_identity = _Predicate(Ops.BITCAST, set(), _lower_pattern_identity)


# compose (line 17)
def rewrite_compose(root: UOp) -> UOp | None:
    if not (defined(root.src[0]) and defined(root) and root.src[0].arg is not dtypes.bool):
        return None
    return root.src[0].src[0].bitcast(root.arg)

def _lower_pattern_compose(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.BITCAST, 1),
        _bind("root", uop),
        *_node(uop.index(0), Ops.BITCAST, 1),
    ))

pattern_compose = _Predicate(Ops.BITCAST, {Ops.BITCAST}, _lower_pattern_compose)

SYMBOLIC_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_identity, rewrite_identity),
    (pattern_compose, rewrite_compose),
]
