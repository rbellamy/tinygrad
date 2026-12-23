"""Generated from reshape.tspec. Regenerate with python3 generate.py --strategy transitive --backend verified."""
from typing import Callable
from tinygrad.dtype import dtypes
from math import prod
from tinygrad.uop.ops import GroupOp, Ops, UOp, resolve, sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.RESHAPE in GroupOp.PassthroughDType

def structure() -> bool:
    return True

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
        *_node(uop, Ops.RESHAPE, 2),
        UOp.native("{0}.dtype in {1}", fmt=True).call(uop.index(1), UOp(Ops.PYLITERAL, arg=frozenset(dtypes.ints + (dtypes.weakint, dtypes.void)))),
    ))

structure_pattern = _Predicate(Ops.RESHAPE, set(), _lower_structure_pattern)
TENSOR_RULE = (structure_pattern, structure)

# The tokens belong to this loaded specification. They carry no graph references.
_PROVED, _UNKNOWN = object(), object()

def _certify(x_shape: Shape, s: Shape) -> bool:
    complete = True
    # line 3
    for d in s:
        bad = d < 0
        if (bad is not False and resolve(bad, True)):
            if resolve(bad, False):
                raise ValueError(f"shape can't contain negative numbers: {x_shape} -> {s}")
            complete = False
    # line 4
    bad = prod(x_shape) != prod(s)
    if (bad is not False and resolve(bad, True)):
        if resolve(bad, False):
            raise ValueError(f"bad reshape: {x_shape} -> {s}")
        complete = False
    return complete

def infer_shape(x_shape: Shape, s: Shape) -> Shape:
    _certify(x_shape, s)
    return s

def infer_node(node: UOp, ps: Shape | None = None) -> Shape:
    # Only publish after every requirement runs. Exceptions leave no new evidence.
    if ps is not None and ps is not node.src[0]._shape:
        raise ValueError("foreign input shape")
    s = node.marg
    complete = _certify(node.src[0].shape if ps is None else ps, s)
    node.__dict__["_reshape_valid"] = _PROVED if complete else _UNKNOWN
    return s

def proven(x_shape: Shape, s: Shape) -> bool:
    try:
        return _certify(x_shape, s)
    except ValueError:
        return False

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
    if not ((inner1.__dict__.get("_reshape_valid") is _PROVED or defined(inner1)) and (root.__dict__.get("_reshape_valid") is _PROVED or defined(root)) and root.src[0] is inner1 and inner1.src[0] is v_x and root.src[1] is v_b):
        return None
    # requires 3 | all_nonnegative(b) | root@3
    # requires 4 | product(x.shape) == product(b) | product(x.shape) ==[inner1@4] product(a) ==[root@4] product(b)
    result = root.replace(src=(v_x, v_b))
    if "_shape" not in (cache := result.__dict__):
        # Same target. All declared constraints follow from the proven chain.
        cache["_shape"] = root.shape
        cache["_reshape_valid"] = _PROVED
    return result

def _lower_pattern_compose(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.RESHAPE, 2),
        _bind("root", uop),
        *_node(uop.index(0), Ops.RESHAPE, 2),
        _bind("inner1", uop.index(0)),
        _bind("v_x", uop.index(0).index(0)),
        _bind("v_b", uop.index(1)),
    ))

pattern_compose = _Predicate(Ops.RESHAPE, {Ops.RESHAPE}, _lower_pattern_compose)

# identity (line 10)
def rewrite_identity(root: UOp, v_x: UOp) -> UOp | None:
    if not (v_x._shape is not None and root.shape == v_x.shape):
        return None
    return v_x

def _lower_pattern_identity(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.RESHAPE, 2),
        _bind("root", uop),
        _bind("v_x", uop.index(0)),
    ))

pattern_identity = _Predicate(Ops.RESHAPE, set(), _lower_pattern_identity)

MOVEMENT_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_compose, rewrite_compose),
    (pattern_identity, rewrite_identity),
]
