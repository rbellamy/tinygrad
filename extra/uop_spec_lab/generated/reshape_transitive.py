"""Generated from reshape.tspec. Regenerate with python3 generate.py --strategy transitive --out reshape_transitive.py."""
from tinygrad.dtype import dtypes
from tinygrad.helpers import prod
from tinygrad.uop.ops import GroupOp, Ops, UOp, UPat, resolve, sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.RESHAPE in GroupOp.PassthroughDType

def structure() -> bool:
    return True

TENSOR_RULE = (UPat(Ops.RESHAPE, src=(UPat(), UPat(dtype=dtypes.ints + (dtypes.weakint, dtypes.void)))), structure)

# The tokens belong to this loaded specification. They carry no graph references.
_PROVED, _UNKNOWN = object(), object()

def _certify(x_shape: Shape, s: Shape) -> bool:
    complete = True
    for d in s:  # line 3
        ok = d >= 0
        if not resolve(ok, False):
            if not resolve(ok, True):
                raise ValueError(f"shape can't contain negative numbers: {x_shape} -> {s}")
            complete = False
    mismatch = prod(x_shape) != prod(s)  # line 4
    if resolve(mismatch, True):
        if resolve(mismatch, False):
            raise ValueError(f"bad reshape: {x_shape} -> {s}")
        complete = False
    return complete

def infer_shape(x_shape: Shape, s: Shape) -> Shape:
    _certify(x_shape, s)
    return s

def infer_node(node: UOp) -> Shape:
    # Only publish after every requirement runs. Exceptions leave no new evidence.
    s = node.marg
    complete = _certify(node.src[0].shape, s)
    node.__dict__["_reshape_valid"] = _PROVED if complete else _UNKNOWN
    return s

def proven(x_shape: Shape, s: Shape) -> bool:
    return all(resolve(d >= 0, False) for d in s) and not resolve(prod(x_shape) != prod(s), True)

def defined(node: UOp) -> bool:
    # A cached shape alone may have come from another spec. Revalidate in that case.
    _ = node.shape
    state = node.__dict__.get("_reshape_valid")
    if state is _PROVED:
        return True
    if state is _UNKNOWN:
        return False
    infer_node(node)
    return node.__dict__["_reshape_valid"] is _PROVED

def preserves(x: bytes, y: bytes) -> bool:
    """Test only. Supply logical row-major bytes with matching element types."""
    return y == x

# compose (line 13)
def rewrite_compose(root: UOp, inner1: UOp, v_x: UOp, v_b: UOp) -> UOp | None:
    if inner1.__dict__.get("_reshape_valid") is not _PROVED and not defined(inner1):
        return None
    if root.__dict__.get("_reshape_valid") is not _PROVED and not defined(root):
        return None
    # requires 3 | all_nonnegative(b) | root@3
    # requires 4 | product(x.shape) == product(b) | product(x.shape) ==[inner1@4] product(a) ==[root@4] product(b)
    if not (root.src[0] is inner1 and inner1.src[0] is v_x and root.src[1] is v_b):
        return None
    result = root.replace(src=(v_x, v_b))
    if "_shape" not in (cache := result.__dict__):
        # Same target. All declared constraints follow from the proven chain.
        cache["_shape"] = root.shape
        cache["_reshape_valid"] = _PROVED
    return result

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
