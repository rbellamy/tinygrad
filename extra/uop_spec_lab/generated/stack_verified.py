"""Generated from stack.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.uop.ops import Ops, UOp, UPat
from tinygrad.dtype import weak_dtype
from tinygrad.helpers import all_same
if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import type_ops as types
else:
    import type_ops as types

_PROVED = object()
same_declaration = types.same_declaration
promoted_at = types.promoted_at

def structure(root: UOp) -> bool | None:
    if root.__dict__.get("_stack_valid") is _PROVED:
        return True
    if root.src and same_declaration(root.src):
        root.__dict__["_stack_valid"] = _PROVED
        return True
    ok = (all_same([x.shape for x in root.src]) and all(x.dtype == root.dtype or x.base.is_invalid or x.dtype == weak_dtype(root.dtype) for x in root.src))
    if ok:
        root.__dict__["_stack_valid"] = _PROVED
    return ok

def defined(root: UOp) -> bool:
    return (root.op is Ops.STACK and structure(root) is True)

structure_pattern = UPat(Ops.STACK, name="root")

TENSOR_RULE = (structure_pattern, structure)


# rebuild (line 11)
def rewrite_rebuild(root: UOp, source: UOp) -> UOp | None:
    if not (bool(source.shape) and len(root.src) == source.shape[0] and root.src[0].dtype == source.dtype and all(t.op is Ops.INDEX and len(t.src) == 2 and t.src[0] is source and t.src[1].op is Ops.CONST and not t.src[1].src and type(t.src[1].arg) is int and t.src[1].arg == j for j, t in enumerate(root.src))):
        return None
    return source

pattern_rebuild = UPat(Ops.STACK, src=(UPat(Ops.INDEX, src=(UPat(name="source"), UPat())),), allow_any_len=True, name="root")

MOVEMENT_RULES: list[tuple[UPat, Callable]] = [
    (pattern_rebuild, rewrite_rebuild),
]
