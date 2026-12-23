"""Host primitives for generated contracts. These depend only on tinygrad."""
from tinygrad.dtype import DType, dtypes
from tinygrad.helpers import is_image_shape
from tinygrad.uop.ops import Ops, ParamArg, UOp, resolve, sint, ssimplify

_DECLARED = {Ops.PARAM, Ops.REFPARAM, Ops.ALLOC, Ops.BUFFER, Ops.EXTERN}
NUMERIC = frozenset(dtypes.all + dtypes.weaks)
CONCRETE = frozenset(dtypes.all)


def dtype_of(x: UOp) -> DType:
    return x.arg.dtype if x.op in _DECLARED else x.dtype


def access_dtype(x: UOp) -> DType:
    return dtypes.float if x.op is Ops.PARAM and is_image_shape(x.shape) else dtype_of(x)


def same_declaration(xs: tuple[UOp, ...]) -> bool:
    # These ops derive shape only from src[0] and image, and dtype from ParamArg.
    first = xs[0]
    if first.op not in _DECLARED or not first.src or not isinstance(first.arg, ParamArg):
        return False
    _ = first.shape
    return all(x.op in _DECLARED and x.src and x.src[0] is first.src[0] and isinstance(x.arg, ParamArg)
               and x.arg.image == first.arg.image and x.arg.dtype == first.arg.dtype for x in xs)


def promoted_at(stack: UOp, i: int) -> UOp:
    x = stack.src[i]
    dt = dtype_of(x)
    return x.ccast(stack.dtype) if dt in dtypes.weaks and dt != stack.dtype else x


def fits_bytes(x: UOp, t: DType) -> bool:
    # Width-changing folds need evidence that no bytes would be lost, even at an intermediate step.
    a, b = dtype_of(x).itemsize, t.itemsize
    if a == b:
        return True
    if not (shape := x._shape):
        return False
    return a % b == 0 or not resolve((shape[-1] * a) % b != 0, True)


def rescale(x: UOp, t: DType) -> tuple[sint, ...] | None:
    shape = x._shape
    a, b = dtype_of(x), t
    if a not in CONCRETE or b not in CONCRETE:
        raise RuntimeError("bitcast requires concrete dtypes")
    if shape is None or a.itemsize == b.itemsize:
        return shape
    if not shape or (isinstance(shape[-1], int) and (shape[-1] * a.itemsize) % b.itemsize):
        raise RuntimeError("unsupported size in bitcast")
    return shape[:-1] + (ssimplify((shape[-1] * a.itemsize) // b.itemsize),)
