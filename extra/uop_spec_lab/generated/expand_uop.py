"""Generated from expand.tspec. Regenerate with python3 generate.py --spec spec/expand.tspec --strategy transitive --backend uop."""
from typing import Callable
from tinygrad.dtype import dtypes
from tinygrad.helpers import prod
from tinygrad.uop.ops import GroupOp, Ops, UOp, resolve, sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.EXPAND in GroupOp.PassthroughDType

def structure() -> bool:
    return True

OPERATION = Ops.EXPAND
_AXIS_DTYPES = frozenset(dtypes.ints + (dtypes.weakint, dtypes.void))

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
        *_node(uop, Ops.EXPAND, 2),
        UOp.native("{0}.dtype in {1}", fmt=True).call(uop.index(1), UOp(Ops.PYLITERAL, arg=frozenset(dtypes.ints + (dtypes.weakint, dtypes.void)))),
    ))

structure_pattern = _Predicate(Ops.EXPAND, set(), _lower_structure_pattern)
TENSOR_RULE = (structure_pattern, structure)

# The tokens belong to this loaded specification. They carry no graph references.
_PROVED, _UNKNOWN = object(), object()

def _certify(x_shape: Shape, s: Shape) -> bool:
    complete = True
    for d in s:  # line 4
        ok = d >= 0
        if not resolve(ok, False):
            if not resolve(ok, True):
                raise ValueError(f"shape can't contain negative numbers: {x_shape} -> {s}")
            complete = False
    return complete

def infer_shape(x_shape: Shape, s: Shape) -> Shape:
    _certify(x_shape, s)
    return s + x_shape

def infer_node(node: UOp, ps: Shape | None = None) -> Shape:
    # Only publish after every requirement runs. Exceptions leave no new evidence.
    if node.op is not OPERATION or len(node.src) != 2 or node.src[1].dtype not in _AXIS_DTYPES:
        raise ValueError("invalid EXPAND operands")
    if ps is not None and ps is not node.src[0]._shape:
        raise ValueError("foreign input shape")
    if ps is None:
        ps = node.src[0].shape
    s = node.marg
    complete = _certify(ps, s)
    node.__dict__["_expand_valid"] = _PROVED if complete else _UNKNOWN
    return s + ps

def proven(x_shape: Shape, s: Shape) -> bool:
    return all(resolve(d >= 0, False) for d in s)

def defined(node: UOp) -> bool:
    # A cached shape alone may have come from another spec. Revalidate in that case.
    _ = node.shape
    state = node.__dict__.get("_expand_valid")
    if state is _PROVED:
        return True
    if state is _UNKNOWN:
        return False
    infer_node(node)
    return node.__dict__["_expand_valid"] is _PROVED

def _concat_axes(a: UOp, b: UOp) -> UOp | None:
    # Retain existing symbolic operands. A singleton axis can be encoded without STACK.
    left = a.src if a.op is Ops.STACK else (a,)
    right = b.src if b.op is Ops.STACK else (b,)
    if not left:
        return b
    if not right:
        return a
    if a.dtype != b.dtype:
        return None
    return UOp(Ops.STACK, left + right)

def preserves(x: bytes, y: bytes, s: tuple[int, ...]) -> bool:
    """Test only. Supply logical row-major bytes with matching element types."""
    return y == x * prod(s)

# compose (line 14)
def rewrite_compose(root: UOp, inner1: UOp, v_x: UOp) -> UOp | None:
    if inner1.__dict__.get("_expand_valid") is not _PROVED and not defined(inner1):
        return None
    if root.__dict__.get("_expand_valid") is not _PROVED and not defined(root):
        return None
    # requires 4 | all_nonnegative(concat(b, a)) | concat(root@4, inner1@4)
    if not (root.src[0] is inner1 and inner1.src[0] is v_x):
        return None
    axes = _concat_axes(root.src[1], inner1.src[1])
    if axes is None:
        return None
    result = root.replace(src=(v_x, axes))
    if "_shape" not in (cache := result.__dict__):
        # Prefix concatenation preserves shape and all declared constraints.
        cache["_shape"] = root.shape
        cache["_expand_valid"] = _PROVED
    return result

def _lower_pattern_compose(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.EXPAND, 2),
        _bind("root", uop),
        *_node(uop.index(0), Ops.EXPAND, 2),
        _bind("inner1", uop.index(0)),
        _bind("v_x", uop.index(0).index(0)),
    ))

pattern_compose = _Predicate(Ops.EXPAND, {Ops.EXPAND}, _lower_pattern_compose)

# identity (line 10)
def rewrite_identity(root: UOp, v_x: UOp) -> UOp | None:
    if root.__dict__.get("_expand_valid") is not _PROVED and not defined(root):
        return None
    return v_x

def _lower_pattern_identity(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.EXPAND, 2),
        _bind("root", uop),
        _bind("v_x", uop.index(0)),
        *_node(uop.index(1), Ops.STACK, 0),
    ))

pattern_identity = _Predicate(Ops.EXPAND, {Ops.STACK}, _lower_pattern_identity)

MOVEMENT_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_compose, rewrite_compose),
    (pattern_identity, rewrite_identity),
]
