"""Independent checked reference for the lab. Stock tinygrad has no EXPAND cleanup."""
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, resolve, sint

OPERATION = Ops.EXPAND
TYPES = frozenset(dtypes.ints + (dtypes.weakint, dtypes.void))
_PROVED, _UNKNOWN = object(), object()

def infer_node(node: UOp, ps: tuple[sint, ...] | None = None) -> tuple[sint, ...]:
    if node.op is not Ops.EXPAND or len(node.src) != 2 or node.src[1].dtype not in TYPES:
        raise ValueError("invalid EXPAND operands")
    parent = node.src[0].shape
    if ps is not None and parent is not ps:
        raise ValueError("foreign input shape")
    state = _PROVED
    for axis in node.marg:
        if type(axis) is int:
            if axis < 0:
                raise ValueError("negative axis")
        elif resolve(axis < 0, False):
            raise ValueError("negative axis")
        elif not resolve(axis >= 0, False):
            state = _UNKNOWN
    node.__dict__["_expand_valid"] = state
    return node.marg + parent

def valid(node: UOp) -> bool:
    _ = node.shape
    state = node.__dict__.get("_expand_valid")
    if state is not _PROVED and state is not _UNKNOWN:
        infer_node(node)
        state = node.__dict__["_expand_valid"]
    return state is _PROVED

def rewrite_compose(root: UOp, inner: UOp) -> UOp | None:
    if root.src[0] is not inner or not valid(inner) or not valid(root):
        return None
    a, b = inner.src[1], root.src[1]
    if not root.marg:
        return inner
    axes = b
    if inner.marg:
        if a.dtype != b.dtype:
            return None
        axes = UOp(Ops.STACK, (b.src if b.op is Ops.STACK else (b,)) + (a.src if a.op is Ops.STACK else (a,)))
    y = root.replace(src=(inner.src[0], axes))
    if "_shape" not in y.__dict__:
        y.__dict__["_shape"] = root.shape
        y.__dict__["_expand_valid"] = _PROVED
    return y

TENSOR_RULE = (UPat(Ops.EXPAND, src=(UPat(), UPat(dtype=tuple(TYPES)))), lambda: True)
MOVEMENT_RULES = [
    (UPat(Ops.EXPAND, src=(UPat(Ops.EXPAND, src=(UPat(), UPat()), name="inner"), UPat()), name="root"), rewrite_compose),
    (UPat(Ops.EXPAND, src=(UPat(), UPat(Ops.STACK, src=())), name="root"), lambda root: root.src[0] if valid(root) else None),
]
