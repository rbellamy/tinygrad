"""Generated from after.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint
from tinygrad.uop.ops import GroupOp
if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import ordering_ops as types
else:
    import ordering_ops as types

DEPENDENCIES = 1
KEEP = frozenset(GroupOp.Effect | {Ops.RANGE, Ops.END, Ops.BACKEDGE, Ops.LINEAR, Ops.STAGE, Ops.LOAD})


def uses(root: UOp) -> tuple[tuple[int, str, UOp], ...]:
    if root.op is not Ops.AFTER or len(root.src) < DEPENDENCIES:
        raise ValueError("wrong AFTER form")
    return tuple((i, "dependency" if i >= DEPENDENCIES else "value", x) for i, x in enumerate(root.src))


def infer_dtype(src: tuple[UOp, ...]) -> DType:
    return src[0].dtype


def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...] | None:
    return src[0]._shape


def ended_ranges(src: tuple[UOp, ...]) -> tuple[UOp, ...]:
    return tuple(r for dep in src[DEPENDENCIES:] for r in dep.ended_ranges)


def structure(root: UOp) -> bool:
    return bool(root.src) and types.orderable(root.src[0])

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

structure_pattern = _Predicate(Ops.AFTER, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)


# simplify (line 16)
def rewrite_simplify(root: UOp) -> UOp | None:
    if not bool(root.src):
        return None
    return types.normalize(root, KEEP)

def _lower_pattern_simplify(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        _bind("root", uop),
    ))

pattern_simplify = _Predicate(Ops.AFTER, set(), _lower_pattern_simplify)


# inline_output (line 20)
def rewrite_inline_output(root: UOp) -> UOp | None:
    if not (len(root.src) >= 2 and root.src[1].op is Ops.SINK):
        return None
    return types.inline_output(root)

def _lower_pattern_inline_output(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        _bind("root", uop),
    ))

pattern_inline_output = _Predicate(Ops.AFTER, set(), _lower_pattern_inline_output)

SYMBOLIC_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_simplify, rewrite_simplify),
]

INLINE_CALLS_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_inline_output, rewrite_inline_output),
]
