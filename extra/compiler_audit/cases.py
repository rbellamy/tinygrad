"""Small independent CPU oracles. Construct inputs outside the compiler interval."""
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, UOp
from tinygrad.engine.realize import run_linear
from tinygrad.codegen import to_program_cache
from tinygrad.uop.ops import Ops
from hashlib import sha256

CASES = ("map", "window", "softmax", "matmul", "symbolic", "conv")

def example(case: str, i: int) -> tuple[Tensor, np.ndarray]:
    rng = np.random.default_rng(7100 + i)
    n = 64 + 8*i
    def data(*shape: int) -> tuple[Tensor, np.ndarray]:
        a = rng.integers(-8, 9, size=shape).astype(np.float32) / 8
        return Tensor(a, device="CPU").realize(), a
    if case == "conv":
        x, a = data(1, 4, 16+i, 24)
        w, b = data(8, 4, 3, 3)
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(a, ((0,0),(0,0),(1,1),(1,1))), (3,3), axis=(2,3))
        return x.conv2d(w, padding=1).relu(), np.maximum(0, np.einsum("nchwrs,ocrs->nohw", windows, b))
    x, a = data(n, 128)
    if case == "map":
        y, b = data(128)
        return (x * y + 0.5).relu(), np.maximum(0, a*b + 0.5)
    if case == "window":
        y = x.T.pad(((1,3),(2,1))).shrink(((0,131),(1,n+3)))
        b = np.pad(a.T, ((1,3),(2,1)))[:131,1:n+3]
        return (y+0.25).sum(axis=1), (b+0.25).sum(axis=1)
    if case == "softmax":
        b = np.exp(a - a.max(axis=-1, keepdims=True))
        return x.softmax(axis=-1), b / b.sum(axis=-1, keepdims=True)
    if case == "matmul":
        y, b = data(128, 64)
        return x @ y, a @ b
    if case == "symbolic":
        k = UOp.variable("rows", 1, n).bind(n-3)
        return x.shrink(((0,k),None)).square().sum(axis=0), (a[:n-3]**2).sum(axis=0)
    raise ValueError(case)

def fingerprint() -> dict[str, list[str]]:
    return {op.name: [sha256(u.arg if isinstance(u.arg, bytes) else str(u.arg).encode()).hexdigest()
                      for p in to_program_cache.values() for u in p.src if u.op is op] for op in (Ops.SOURCE, Ops.BINARY)}

def execute(linked: UOp, ext: tuple[UOp,...]) -> None:
    run_linear(linked, input_uops=ext, update_stats=False, wait=True)

def validate(case: str, out: Tensor, expected: np.ndarray) -> None:
    actual = out.numpy()
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if case == "softmax":
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
    else:
        np.testing.assert_array_equal(actual, expected)
