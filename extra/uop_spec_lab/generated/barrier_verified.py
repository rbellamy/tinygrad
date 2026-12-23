"""Generated from barrier.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint
from tinygrad.dtype import AddrSpace
if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import ordering_ops as types
else:
    import ordering_ops as types

DEPENDENCIES = 0
SCOPES = {None: "workgroup", "system": "fence"}


def synchronized(node: UOp) -> bool:
    return node.op is Ops.BARRIER and SCOPES.get(node.arg) == "workgroup"



def uses(root: UOp) -> tuple[tuple[int, str, UOp], ...]:
    if root.op is not Ops.BARRIER or len(root.src) < DEPENDENCIES:
        raise ValueError("wrong BARRIER form")
    return tuple((i, "dependency" if i >= DEPENDENCIES else "value", x) for i, x in enumerate(root.src))


def infer_dtype(src: tuple[UOp, ...]) -> DType:
    return dtypes.void


def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...] | None:
    return None


def ended_ranges(src: tuple[UOp, ...]) -> tuple[UOp, ...]:
    return tuple(r for dep in src[DEPENDENCIES:] for r in dep.ended_ranges)


def structure(root: UOp) -> bool:
    return root.arg in SCOPES and root.dtype is dtypes.void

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

structure_pattern = _Predicate(Ops.BARRIER, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)


# before_read (line 15)
def rewrite_before_read(root: UOp) -> UOp | None:
    if not (root.addrspace is AddrSpace.LOCAL and types.pending_local_write(root.src[1:], synchronized)):
        return None
    return root.src[0].after(UOp(Ops.BARRIER, src=root.src[1:]))

def _lower_pattern_before_read(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        _bind("root", uop),
    ))

pattern_before_read = _Predicate(Ops.AFTER, set(), _lower_pattern_before_read)


# before_reuse (line 19)
def rewrite_before_reuse(root: UOp) -> UOp | None:
    if not (not synchronized(root.src[0]) and types.local_reuse(root)):
        return None
    return root.replace(src=(root.src[0].barrier(),) + root.src[1:])

def _lower_pattern_before_reuse(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        _bind("root", uop),
    ))

pattern_before_reuse = _Predicate(Ops.END, set(), _lower_pattern_before_reuse)

IMPLICIT_BARRIERS_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_before_read, rewrite_before_read),
    (pattern_before_reuse, rewrite_before_reuse),
    (_Predicate(Ops.BACKEDGE, set(), _lower_pattern_before_reuse), rewrite_before_reuse),
]
