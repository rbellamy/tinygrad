"""Generated from store.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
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


def structure(root: UOp) -> bool | None:
    if len(root.src) not in (2, 3):
        return None
    addr, gate = root.src[0], None
    if not types.assignable(root.src[1], addr.dtype):
        return False
    if len(root.src) == 3:
        gate = root.src[2]
        if not types.boolean(gate):
            return None
    return types.check_address(addr, gate, WRITES)

structure_pattern = UPat(Ops.STORE, name="root")

TENSOR_RULE = (structure_pattern, structure)

def add_value_load(x: UOp, maybe_load: Callable[[UOp], UOp]) -> UOp:
    return x.replace(src=(x.src[0], maybe_load(x.src[1])) + x.src[2:])


# masked_value (line 15)
def rewrite_masked_value(root: UOp) -> UOp | None:
    if not root.src[1].is_invalid:
        return None
    return UOp(Ops.NOOP).after(*root.src)

pattern_masked_value = UPat(Ops.STORE, src=(UPat(), UPat(Ops.CONST),), name="root")


# masked_write (line 19)
def rewrite_masked_write(root: UOp) -> UOp | None:
    if not types.invalid_index(root.src[0]):
        return None
    return UOp(Ops.NOOP).after(*root.src)

pattern_masked_write = UPat(Ops.STORE, src=(UPat(), UPat(),), name="root")


# redundant (line 24)
def rewrite_redundant(root: UOp) -> UOp | None:
    if not (root.src[1].src[0] is root.src[0] and root.src[0].op is Ops.INDEX and types.nonvolatile(root.src[0])):
        return None
    return UOp(Ops.NOOP).after(root.src[0])

pattern_redundant = UPat(Ops.STORE, src=(UPat(), UPat(Ops.LOAD, src=(UPat(),)),), name="root")


# write_if (line 28)
def rewrite_write_if(root: UOp) -> UOp | None:
    if not (root.src[1].src[2].src[0] is root.src[0] and root.src[0].op is Ops.INDEX and len(root.src[0].src) == 2 and types.boolean(root.src[1].src[0]) and types.nonvolatile(root.src[0])):
        return None
    return root.src[0].src[0].index(root.src[0].src[1].valid(root.src[1].src[0])).store(root.src[1].src[1])

pattern_write_if = UPat(Ops.STORE, src=(UPat(), UPat(Ops.WHERE, src=(UPat(), UPat(), UPat(Ops.LOAD, src=(UPat(),)),)),), name="root")


# write_unless (line 32)
def rewrite_write_unless(root: UOp) -> UOp | None:
    if not (root.src[1].src[1].src[0] is root.src[0] and root.src[0].op is Ops.INDEX and len(root.src[0].src) == 2 and types.boolean(root.src[1].src[0]) and types.nonvolatile(root.src[0])):
        return None
    return root.src[0].src[0].index(root.src[0].src[1].valid(root.src[1].src[0].logical_not())).store(root.src[1].src[2])

pattern_write_unless = UPat(Ops.STORE, src=(UPat(), UPat(Ops.WHERE, src=(UPat(), UPat(Ops.LOAD, src=(UPat(),)), UPat(),)),), name="root")


# write_valid (line 36)
def rewrite_write_valid(root: UOp) -> UOp | None:
    if not (root.src[1].src[2].is_invalid and root.src[0].op is Ops.INDEX and len(root.src[0].src) == 2 and types.boolean(root.src[1].src[0])):
        return None
    return root.src[0].src[0].index(root.src[0].src[1].valid(root.src[1].src[0])).store(root.src[1].src[1])

pattern_write_valid = UPat(Ops.STORE, src=(UPat(), UPat(Ops.WHERE, src=(UPat(), UPat(), UPat(),)),), name="root")

DATA_INVALID_RULES: list[tuple[UPat, Callable]] = [
    (pattern_masked_value, rewrite_masked_value),
    (pattern_masked_write, rewrite_masked_write),
]

SYMBOLIC_RULES: list[tuple[UPat, Callable]] = [
    (pattern_redundant, rewrite_redundant),
    (pattern_write_if, rewrite_write_if),
    (pattern_write_unless, rewrite_write_unless),
    (pattern_write_valid, rewrite_write_valid),
]
