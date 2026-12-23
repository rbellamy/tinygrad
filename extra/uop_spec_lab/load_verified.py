"""Generated from load.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint

if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import access_ops as types
else:
    import access_ops as types

ROLES = ("read", "fallback", "predicate")
ADDRESS = 0
WRITES = False


def uses(root: UOp) -> tuple[tuple[int, str, UOp], ...]:
    if root.op is not Ops.LOAD or len(root.src) not in (1, 3):
        raise ValueError("wrong LOAD form")
    return tuple((i, ROLES[i], src) for i, src in enumerate(root.src))


def infer_dtype(src: tuple[UOp, ...]) -> DType:
    return src[ADDRESS].dtype


def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...] | None:
    return src[ADDRESS]._shape


def structure(root: UOp) -> bool | None:
    if len(root.src) not in (1, 3):
        return None
    addr, gate = root.src[0], None
    if len(root.src) == 3:
        gate = root.src[2]
        if gate.dtype is not dtypes.bool:
            return None
        if not types.matches_dtype(root.src[1], addr.dtype) or root.src[1]._shape != addr._shape:
            return False
    return types.check_address(addr, gate, WRITES)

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

structure_pattern = _Predicate(Ops.LOAD, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)


# masked_zero (line 15)
def rewrite_masked_zero(root: UOp) -> UOp | None:
    if not types.invalid_index(root.src[0]):
        return None
    return root.const_like(0)

def _lower_pattern_masked_zero(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.LOAD, 1),
        _bind("root", uop),
    ))

pattern_masked_zero = _Predicate(Ops.LOAD, set(), _lower_pattern_masked_zero)


# masked_fallback (line 19)
def rewrite_masked_fallback(root: UOp) -> UOp | None:
    if not (types.invalid_index(root.src[0]) and root.src[2].dtype is dtypes.bool and types.matches_dtype(root.src[1], root.src[0].dtype) and root.src[1]._shape == root.src[0]._shape):
        return None
    return root.src[1]

def _lower_pattern_masked_fallback(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.LOAD, 3),
        _bind("root", uop),
    ))

pattern_masked_fallback = _Predicate(Ops.LOAD, set(), _lower_pattern_masked_fallback)

DATA_INVALID_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_masked_zero, rewrite_masked_zero),
    (pattern_masked_fallback, rewrite_masked_fallback),
]

SYMBOLIC_RULES: list[tuple[_Predicate, Callable]] = [
]
