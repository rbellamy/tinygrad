"""Generated from stack.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint
from tinygrad.dtype import weak_dtype
from tinygrad.helpers import all_same
from tinygrad.uop.ops import ParamArg, promo_dtype

def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...]:
    return (len(src),) + src[0].shape if src else ()

def infer_dtype(src: tuple[UOp, ...]) -> DType:
    return promo_dtype(src) if src else dtypes.void

_PROVED = object()

_DECLARED = {Ops.PARAM, Ops.REFPARAM, Ops.ALLOC, Ops.BUFFER, Ops.EXTERN}

def same_declaration(xs: tuple[UOp, ...]) -> bool:
    # These five ops derive shape only from src[0] and image, and dtype from ParamArg.
    # Validate one representative. Otherwise use the full per-lane checks.
    first = xs[0]
    if first.op not in _DECLARED or not first.src or not isinstance(first.arg, ParamArg):
        return False
    _ = first.shape
    return all(x.op in _DECLARED and x.src and x.src[0] is first.src[0] and isinstance(x.arg, ParamArg)
               and x.arg.image == first.arg.image and x.arg.dtype == first.arg.dtype for x in xs)

def promoted_at(stack: UOp, i: int) -> UOp:
    x = stack.src[i]
    dtype = x.arg.dtype if x.op in _DECLARED else x.dtype
    return x.ccast(stack.dtype) if dtype in dtypes.weaks and dtype != stack.dtype else x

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
        _bind("root", uop),
    ))

structure_pattern = _Predicate(Ops.STACK, set(), _lower_structure_pattern)

TENSOR_RULE = (structure_pattern, structure)


# rebuild (line 10)
def rewrite_rebuild(root: UOp, source: UOp) -> UOp | None:
    if not (bool(source.shape) and len(root.src) == source.shape[0] and root.src[0].dtype == source.dtype and all(t.op is Ops.INDEX and len(t.src) == 2 and t.src[0] is source and t.src[1].op is Ops.CONST and not t.src[1].src and type(t.src[1].arg) is int and t.src[1].arg == j for j, t in enumerate(root.src))):
        return None
    return source

def _lower_pattern_rebuild(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        _bind("root", uop),
        UOp.native("bool({0}.src)", fmt=True).call(uop),
        *_node(uop.index(0), Ops.INDEX, 2),
        _bind("source", uop.index(0).index(0)),
    ))

pattern_rebuild = _Predicate(Ops.STACK, {Ops.INDEX}, _lower_pattern_rebuild)

MOVEMENT_RULES: list[tuple[_Predicate, Callable]] = [
    (pattern_rebuild, rewrite_rebuild),
]
