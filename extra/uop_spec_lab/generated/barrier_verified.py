"""Generated from barrier.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
from tinygrad.dtype import AddrSpace, dtypes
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


def structure(root: UOp) -> bool:
    return root.arg in SCOPES and root.dtype is dtypes.void

structure_pattern = UPat(Ops.BARRIER, name="root")

TENSOR_RULE = (structure_pattern, structure)


# before_read (line 15)
def rewrite_before_read(root: UOp) -> UOp | None:
    if not (root.addrspace is AddrSpace.LOCAL and types.pending_local_write(root.src[1:], synchronized)):
        return None
    return root.src[0].after(UOp(Ops.BARRIER, src=root.src[1:]))

pattern_before_read = UPat(Ops.AFTER, name="root")


# before_reuse (line 19)
def rewrite_before_reuse(root: UOp) -> UOp | None:
    if not (not synchronized(root.src[0]) and types.local_reuse(root)):
        return None
    return root.replace(src=(root.src[0].barrier(),) + root.src[1:])

pattern_before_reuse = UPat(Ops.END, name="root")

IMPLICIT_BARRIERS_RULES: list[tuple[UPat, Callable]] = [
    (pattern_before_read, rewrite_before_read),
    (pattern_before_reuse, rewrite_before_reuse),
    (UPat(Ops.BACKEDGE, name="root"), rewrite_before_reuse),
]
