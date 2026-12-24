"""Generated from load.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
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


def structure(root: UOp) -> bool | None:
    if len(root.src) not in (1, 3):
        return None
    addr, gate = root.src[0], None
    if len(root.src) == 3:
        gate = root.src[2]
        if not types.boolean(gate):
            return None
        if not types.compatible_fallback(addr, root.src[1]):
            return False
    return types.check_address(addr, gate, WRITES)

structure_pattern = UPat(Ops.LOAD, name="root")

TENSOR_RULE = (structure_pattern, structure)


# masked_zero (line 16)
def rewrite_masked_zero(root: UOp) -> UOp | None:
    if not types.invalid_index(root.src[0]):
        return None
    return root.const_like(0)

pattern_masked_zero = UPat(Ops.LOAD, src=(UPat(),), name="root")


# masked_fallback (line 20)
def rewrite_masked_fallback(root: UOp) -> UOp | None:
    if not (types.invalid_index(root.src[0]) and types.boolean(root.src[2]) and types.compatible_fallback(root.src[0], root.src[1])):
        return None
    return root.src[1]

pattern_masked_fallback = UPat(Ops.LOAD, src=(UPat(), UPat(), UPat(),), name="root")

DATA_INVALID_RULES: list[tuple[UPat, Callable]] = [
    (pattern_masked_zero, rewrite_masked_zero),
    (pattern_masked_fallback, rewrite_masked_fallback),
]

SYMBOLIC_RULES: list[tuple[UPat, Callable]] = [
]
