"""Generated from cast.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint
from tinygrad.dtype import can_lossless_cast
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
    return x._shape

def defined(root: UOp) -> bool:
    return (root.op is Ops.CAST and structure(root) and types.dtype_of(root.src[0]) in types.NUMERIC and root.arg in types.NUMERIC)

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

structure_pattern = _Predicate(Ops.CAST, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)


# constant (line 11)
def rewrite_constant(root: UOp) -> UOp | None:
    if not (defined(root.src[0]) and defined(root) and not root.src[0].src[0].is_invalid and root.src[0].arg in types.CONCRETE and root.arg in types.CONCRETE):
        return None
    return root.const_like(root.src[0].arg.const(root.src[0].src[0].val))

def _lower_pattern_constant(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.CAST, 1),
        _bind("root", uop),
        *_node(uop.index(0), Ops.CAST, 1),
        *_node(uop.index(0).index(0), Ops.CONST, 0),
    ))

pattern_constant = _Predicate(Ops.CAST, {Ops.CAST}, _lower_pattern_constant)


# identity (line 15)
def rewrite_identity(root: UOp) -> UOp | None:
    if not (types.dtype_of(root.src[0]) == root.arg and defined(root)):
        return None
    return root.src[0]

def _lower_pattern_identity(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.CAST, 1),
        _bind("root", uop),
    ))

pattern_identity = _Predicate(Ops.CAST, set(), _lower_pattern_identity)


# roundtrip (line 19)
def rewrite_roundtrip(root: UOp) -> UOp | None:
    if not (types.dtype_of(root.src[0].src[0]) == root.arg and defined(root.src[0]) and defined(root) and can_lossless_cast(root.arg, root.src[0].arg)):
        return None
    return root.src[0].src[0]

def _lower_pattern_roundtrip(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.CAST, 1),
        _bind("root", uop),
        *_node(uop.index(0), Ops.CAST, 1),
    ))

pattern_roundtrip = _Predicate(Ops.CAST, {Ops.CAST}, _lower_pattern_roundtrip)

SYMBOLIC_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_constant, rewrite_constant),
    (pattern_identity, rewrite_identity),
    (pattern_roundtrip, rewrite_roundtrip),
]
