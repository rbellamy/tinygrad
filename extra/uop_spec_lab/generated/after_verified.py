"""Generated from after.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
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


def structure(root: UOp) -> bool:
    return bool(root.src) and types.orderable(root.src[0])

structure_pattern = UPat(Ops.AFTER, name="root")

TENSOR_RULE = (structure_pattern, structure)


# simplify (line 16)
def rewrite_simplify(root: UOp) -> UOp | None:
    if not bool(root.src):
        return None
    return types.normalize(root, KEEP)

pattern_simplify = UPat(Ops.AFTER, name="root")


# inline_output (line 20)
def rewrite_inline_output(root: UOp) -> UOp | None:
    if not (len(root.src) >= 2 and root.src[1].op is Ops.SINK):
        return None
    return types.inline_output(root)

pattern_inline_output = UPat(Ops.AFTER, name="root")

SYMBOLIC_RULES: list[tuple[UPat, Callable]] = [
    (pattern_simplify, rewrite_simplify),
]

INLINE_CALLS_RULES: list[tuple[UPat, Callable]] = [
    (pattern_inline_output, rewrite_inline_output),
]
