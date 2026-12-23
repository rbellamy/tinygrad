"""Generated from shrink.tspec. Regenerate with python3 generate.py --spec spec/shrink.tspec --strategy transitive --backend verified."""
from typing import Callable
from tinygrad.dtype import dtypes
from math import prod
from tinygrad.uop.ops import GroupOp, Ops, UOp, resolve, shape_to_shape_arg, sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.SHRINK in GroupOp.PassthroughDType

_AXIS_DTYPES = frozenset(dtypes.ints + (dtypes.weakint, dtypes.void))

def structure(arg1: UOp, arg2: UOp) -> bool:
    if arg1.dtype not in _AXIS_DTYPES or arg2.dtype not in _AXIS_DTYPES:
        return False
    if arg1.op is Ops.STACK:
        return (arg2.op is Ops.STACK and len(arg1.src) == len(arg2.src) and
                all(v.op is Ops.CONST or v._shape == () for v in arg1.src + arg2.src))
    return arg2.op is not Ops.STACK and arg1._shape == arg2._shape == ()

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
        *_node(uop, Ops.SHRINK, 3),
        _bind("arg1", uop.index(1)),
        _bind("arg2", uop.index(2)),
    ))

structure_pattern = _Predicate(Ops.SHRINK, set(), _lower_structure_pattern)
TENSOR_RULE = (structure_pattern, structure)

# The tokens belong to this loaded specification. They carry no graph references.
_PROVED, _UNKNOWN = object(), object()

def _certify(x_shape: Shape, o: Shape, s: Shape) -> bool:
    complete = True
    # line 3
    for d in o:
        bad = d < 0
        if (bad is not False and resolve(bad, True)):
            if resolve(bad, False):
                raise ValueError(f"shape can't contain negative numbers: {x_shape} -> {s}")
            complete = False
    # line 4
    for d in s:
        bad = d < 0
        if (bad is not False and resolve(bad, True)):
            if resolve(bad, False):
                raise ValueError(f"shape can't contain negative numbers: {x_shape} -> {s}")
            complete = False
    # line 5
    for d in x_shape:
        bad = d < 0
        if (bad is not False and resolve(bad, True)):
            if resolve(bad, False):
                raise ValueError(f"shape can't contain negative numbers: {x_shape} -> {s}")
            complete = False
    # line 6
    for offset, extent, limit in zip(o, s, x_shape, strict=True):
        bad = limit < (offset + extent)
        if (bad is not False and resolve(bad, True)):
            if resolve(bad, False):
                raise ValueError(f"invalid shrink at offset {o}: {x_shape} -> {s}")
            complete = False
    return complete

def infer_shape(x_shape: Shape, o: Shape, s: Shape) -> Shape:
    _certify(x_shape, o, s)
    return s

def infer_node(node: UOp, ps: Shape | None = None) -> Shape:
    # Only publish after every requirement runs. Exceptions leave no new evidence.
    if node.op is not Ops.SHRINK or len(node.src) != 3 or not structure(node.src[1], node.src[2]):
        raise ValueError("invalid SHRINK operands")
    if ps is not None and ps is not node.src[0]._shape:
        raise ValueError("foreign input shape")
    o, s = node.src[1].as_shape, node.src[2].as_shape
    complete = _certify(node.src[0].shape if ps is None else ps, o, s)
    node.__dict__["_shrink_valid"] = _PROVED if complete else _UNKNOWN
    return s

def proven(x_shape: Shape, o: Shape, s: Shape) -> bool:
    try:
        return _certify(x_shape, o, s)
    except ValueError:
        return False

def defined(node: UOp) -> bool:
    # A cached shape alone may have come from another spec. Revalidate in that case.
    _ = node.shape
    state = node.__dict__.get("_shrink_valid")
    if state is _PROVED:
        return True
    if state is _UNKNOWN:
        return False
    infer_node(node)
    return node.__dict__["_shrink_valid"] is _PROVED

def preserves(x: tuple[int | None, ...], y: tuple[int | None, ...], shape: tuple[int, ...],
              o: tuple[int, ...], s: tuple[int, ...]) -> bool:
    """Concrete row-major oracle. None represents an invalid lane before fill selection."""
    from itertools import product
    if len(x) != prod(shape) or len(y) != prod(s) or not proven(shape, o, s):
        return False
    for value, index in zip(y, product(*(range(n) for n in s)), strict=True):
        flat = 0
        for i, off, n in zip(index, o, shape, strict=True):
            j = i + off
            if not 0 <= j < n:
                if value is not None:
                    return False
                break
            flat = flat * n + j
        else:
            if x[flat] != value:
                return False
    return True

# compose (line 12)
def rewrite_compose(root: UOp, inner1: UOp, v_x: UOp) -> UOp | None:
    if not ((inner1.__dict__.get("_shrink_valid") is _PROVED or defined(inner1)) and (root.__dict__.get("_shrink_valid") is _PROVED or defined(root)) and root.src[0] is inner1 and inner1.src[0] is v_x):
        return None
    # Compose containment by adding the two offsets on each axis.
    a, b = inner1.src[1].as_shape, root.src[1].as_shape
    offsets = tuple(i + j for i, j in zip(a, b, strict=True))
    axes = shape_to_shape_arg(offsets)
    if len(offsets) == 1 and root.src[2].op is Ops.STACK:
        axes = UOp(Ops.STACK, (axes,))
    result = root.replace(src=(v_x, axes, root.src[2]))
    if not all(type(i) is int for i in offsets):
        return result if defined(result) else None
    if "_shape" not in (cache := result.__dict__):
        cache["_shape"] = root.shape
        cache["_shrink_valid"] = _PROVED
    return result

def _lower_pattern_compose(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.SHRINK, 3),
        _bind("root", uop),
        *_node(uop.index(0), Ops.SHRINK, 3),
        _bind("inner1", uop.index(0)),
        _bind("v_x", uop.index(0).index(0)),
    ))

pattern_compose = _Predicate(Ops.SHRINK, {Ops.SHRINK}, _lower_pattern_compose)

MOVEMENT_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_compose, rewrite_compose),
]
