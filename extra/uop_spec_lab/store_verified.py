"""Generated from store.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint

if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import access_ops as types
else:
    import access_ops as types

ROLES = ("write", "value", "predicate")
ADDRESS = 0
WRITES = True


def uses(root: UOp) -> tuple[tuple[int, str, UOp], ...]:
    if root.op is not Ops.STORE or len(root.src) not in (2, 3):
        raise ValueError("wrong STORE form")
    return tuple((i, ROLES[i], src) for i, src in enumerate(root.src))


def infer_dtype(src: tuple[UOp, ...]) -> DType:
    return dtypes.void


def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...] | None:
    return src[ADDRESS]._shape


def structure(root: UOp) -> bool | None:
    if len(root.src) not in (2, 3):
        return None
    addr, gate = root.src[0], None
    if not types.assignable(root.src[1], addr.dtype):
        return False
    if len(root.src) == 3:
        gate = root.src[2]
        if gate.dtype is not dtypes.bool:
            return None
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

structure_pattern = _Predicate(Ops.STORE, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)

def add_value_load(x: UOp, maybe_load: Callable[[UOp], UOp]) -> UOp:
    return x.replace(src=(x.src[0], maybe_load(x.src[1])) + x.src[2:])


# masked_value (line 14)
def rewrite_masked_value(root: UOp) -> UOp | None:
    if not root.src[1].is_invalid:
        return None
    return UOp(Ops.NOOP).after(*root.src)

def _lower_pattern_masked_value(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.STORE, 2),
        _bind("root", uop),
    ))

pattern_masked_value = _Predicate(Ops.STORE, {Ops.CONST}, _lower_pattern_masked_value)


# masked_write (line 18)
def rewrite_masked_write(root: UOp) -> UOp | None:
    if not types.invalid_index(root.src[0]):
        return None
    return UOp(Ops.NOOP).after(*root.src)

def _lower_pattern_masked_write(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.STORE, 2),
        _bind("root", uop),
    ))

pattern_masked_write = _Predicate(Ops.STORE, set(), _lower_pattern_masked_write)


# redundant (line 23)
def rewrite_redundant(root: UOp) -> UOp | None:
    if not (root.src[1].src[0] is root.src[0] and root.src[0].op is Ops.INDEX and types.nonvolatile(root.src[0])):
        return None
    return UOp(Ops.NOOP).after(root.src[0])

def _lower_pattern_redundant(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.STORE, 2),
        *_node(uop.index(1), Ops.LOAD, 1),
        _bind("root", uop),
    ))

pattern_redundant = _Predicate(Ops.STORE, {Ops.LOAD}, _lower_pattern_redundant)


# write_if (line 27)
def rewrite_write_if(root: UOp) -> UOp | None:
    if not (root.src[1].src[2].src[0] is root.src[0] and root.src[0].op is Ops.INDEX and len(root.src[0].src) == 2 and root.src[1].src[0].dtype is dtypes.bool and types.nonvolatile(root.src[0])):
        return None
    return root.src[0].src[0].index(root.src[0].src[1].valid(root.src[1].src[0])).store(root.src[1].src[1])

def _lower_pattern_write_if(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.STORE, 2),
        *_node(uop.index(1), Ops.WHERE, 3),
        *_node(uop.index(1).index(2), Ops.LOAD, 1),
        _bind("root", uop),
    ))

pattern_write_if = _Predicate(Ops.STORE, {Ops.WHERE}, _lower_pattern_write_if)


# write_unless (line 31)
def rewrite_write_unless(root: UOp) -> UOp | None:
    if not (root.src[1].src[1].src[0] is root.src[0] and root.src[0].op is Ops.INDEX and len(root.src[0].src) == 2 and root.src[1].src[0].dtype is dtypes.bool and types.nonvolatile(root.src[0])):
        return None
    return root.src[0].src[0].index(root.src[0].src[1].valid(root.src[1].src[0].logical_not())).store(root.src[1].src[2])

def _lower_pattern_write_unless(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.STORE, 2),
        *_node(uop.index(1), Ops.WHERE, 3),
        *_node(uop.index(1).index(1), Ops.LOAD, 1),
        _bind("root", uop),
    ))

pattern_write_unless = _Predicate(Ops.STORE, {Ops.WHERE}, _lower_pattern_write_unless)


# write_valid (line 35)
def rewrite_write_valid(root: UOp) -> UOp | None:
    if not (root.src[1].src[2].is_invalid and root.src[0].op is Ops.INDEX and len(root.src[0].src) == 2 and root.src[1].src[0].dtype is dtypes.bool):
        return None
    return root.src[0].src[0].index(root.src[0].src[1].valid(root.src[1].src[0])).store(root.src[1].src[1])

def _lower_pattern_write_valid(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.STORE, 2),
        *_node(uop.index(1), Ops.WHERE, 3),
        _bind("root", uop),
    ))

pattern_write_valid = _Predicate(Ops.STORE, {Ops.WHERE}, _lower_pattern_write_valid)

DATA_INVALID_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_masked_value, rewrite_masked_value),
    (pattern_masked_write, rewrite_masked_write),
]

SYMBOLIC_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_redundant, rewrite_redundant),
    (pattern_write_if, rewrite_write_if),
    (pattern_write_unless, rewrite_write_unless),
    (pattern_write_valid, rewrite_write_valid),
]
