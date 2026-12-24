"""Generated from permute.tspec. Regenerate with python3 generate.py --spec spec/permute.tspec --strategy transitive --backend verified."""
from typing import Callable
from tinygrad.dtype import dtypes
from math import prod
from tinygrad.uop.ops import GroupOp, Ops, UOp, UPat, sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.PERMUTE in GroupOp.PassthroughDType

def _constant_axes(axes: UOp) -> bool:
    return (axes.op is Ops.STACK and len(axes.src) >= 2 and
            all(v.op is Ops.CONST and v.dtype == dtypes.weakint and type(v.arg) is int for v in axes.src))

def structure(axes: UOp) -> bool:
    return _constant_axes(axes) and sorted(v.arg for v in axes.src) == list(range(len(axes.src)))

TENSOR_RULE = (UPat(Ops.PERMUTE, src=(UPat(), UPat(name="axes"))), structure)

# The tokens belong to this loaded specification. They carry no graph references.
_PROVED, _UNKNOWN = object(), object()

def _certify(x_shape: Shape, s: Shape) -> bool:
    complete = True
    # line 4
    if any(type(i) is not int for i in s) or sorted(s) != list(range(len(x_shape))):
        raise ValueError(f"invalid permutation {s} for {x_shape}")
    return complete

def infer_shape(x_shape: Shape, s: Shape) -> Shape:
    _certify(x_shape, s)
    return tuple(x_shape[int(i)] for i in s)

def infer_node(node: UOp, ps: Shape | None = None) -> Shape:
    # Only publish after every requirement runs. Exceptions leave no new evidence.
    if node.op is not Ops.PERMUTE or len(node.src) != 2 or not _constant_axes(node.src[1]):
        raise ValueError("invalid PERMUTE operands")
    if ps is not None and ps is not node.src[0]._shape:
        raise ValueError("foreign input shape")
    if ps is None:
        ps = node.src[0].shape
    s = node.marg
    complete = _certify(ps, s)
    node.__dict__["_permute_valid"] = _PROVED if complete else _UNKNOWN
    return tuple(ps[int(i)] for i in s)

def proven(x_shape: Shape, s: Shape) -> bool:
    try:
        return _certify(x_shape, s)
    except ValueError:
        return False

def defined(node: UOp) -> bool:
    # A cached shape alone may have come from another spec. Revalidate in that case.
    _ = node.shape
    state = node.__dict__.get("_permute_valid")
    if state is _PROVED:
        return True
    if state is _UNKNOWN:
        return False
    infer_node(node)
    return node.__dict__["_permute_valid"] is _PROVED

def preserves(x: bytes, y: bytes, shape: tuple[int, ...], order: tuple[int, ...]) -> bool:
    """Test the reindex equation on row-major, one-byte elements."""
    from itertools import product
    if len(x) != prod(shape) or not proven(shape, order):
        return False
    strides = tuple(prod(shape[i+1:]) for i in order)
    return y == bytes(x[sum(i*s for i,s in zip(idx, strides))] for idx in product(*(range(shape[j]) for j in order)))

# compose (line 10)
def rewrite_compose(root: UOp, inner1: UOp, v_x: UOp) -> UOp | None:
    if not ((inner1.__dict__.get("_permute_valid") is _PROVED or defined(inner1)) and (root.__dict__.get("_permute_valid") is _PROVED or defined(root)) and root.src[0] is inner1 and inner1.src[0] is v_x):
        return None
    # Both orders are bijections on the same rank. Composition preserves bijectivity.
    order = tuple(inner1.marg[i] for i in root.marg)
    if order == tuple(range(len(order))):
        return v_x
    axes = UOp(Ops.STACK, tuple(inner1.src[1].src[i] for i in root.marg))
    result = root.replace(src=(v_x, axes))
    if "_shape" not in (cache := result.__dict__):
        cache["_shape"] = root.shape
        cache["_permute_valid"] = _PROVED
    return result

pattern_compose = UPat(Ops.PERMUTE, src=(UPat(Ops.PERMUTE, src=(UPat(name="v_x"), UPat()), name="inner1"), UPat()), name="root")

MOVEMENT_RULES: list[tuple[UPat, Callable]] = [
    (pattern_compose, rewrite_compose),
]
