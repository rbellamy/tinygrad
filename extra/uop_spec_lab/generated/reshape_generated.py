"""Generated from reshape.tspec. Regenerate with python3 generate.py."""
from tinygrad.dtype import dtypes
from tinygrad.helpers import all_int, prod
from tinygrad.uop.ops import GroupOp, Ops, UOp, UPat, resolve, sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.RESHAPE in GroupOp.PassthroughDType

def structure() -> bool:
    return True

TENSOR_RULE = (UPat(Ops.RESHAPE, src=(UPat(), UPat(dtype=dtypes.ints + (dtypes.weakint, dtypes.void)))), structure)

def infer_shape(x_shape: Shape, s: Shape) -> Shape:
    if not all(resolve(d >= 0) for d in s):  # line 3
        raise ValueError(f"shape can't contain negative numbers: {x_shape} -> {s}")
    if resolve(prod(x_shape) != prod(s), False):  # line 4
        raise ValueError(f"bad reshape: {x_shape} -> {s}")
    return s

def proven(x_shape: Shape, s: Shape) -> bool:
    return all(resolve(d >= 0, False) for d in s) and not resolve(prod(x_shape) != prod(s), True)

def defined(node: UOp) -> bool:
    # Force validation first, including intermediate nodes. Cached by UOp._shape.
    before, after = node.src[0].shape, node.shape
    return (all_int(before) and all_int(after)) or proven(before, after)

def preserves(x: bytes, y: bytes) -> bool:
    """Test only. Supply logical row-major bytes with matching element types."""
    return y == x

# compose (line 13)
def rewrite_compose(root: UOp, inner1: UOp, v_x: UOp, v_b: UOp) -> UOp | None:
    if not (defined(inner1) and defined(root)):
        return None
    return root.replace(src=(v_x, v_b))

pattern_compose = UPat(Ops.RESHAPE, src=(UPat(Ops.RESHAPE, src=(UPat(name="v_x"), UPat()), name="inner1"), UPat(name="v_b")), name="root")

# identity (line 10)
def rewrite_identity(root: UOp, v_x: UOp) -> UOp | None:
    if not (v_x._shape is not None and root.shape == v_x.shape):
        return None
    return v_x

pattern_identity = UPat(Ops.RESHAPE, src=(UPat(name="v_x"), UPat()), name="root")

MOVEMENT_RULES = [
    (pattern_compose, rewrite_compose),
    (pattern_identity, rewrite_identity),
]
