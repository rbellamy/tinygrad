"""Observe named compiler boundaries for existing audit workloads in a single worker."""
from __future__ import annotations
from typing import Any, Callable, Iterator, TYPE_CHECKING
from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from hashlib import sha256
from tinygrad.engine.realize import run_linear
from unittest.mock import patch

from tinygrad import Tensor, UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from tinygrad.helpers import Context
import tinygrad.codegen as cg
from tinygrad.codegen import compile as compiler, prepare, rangeify

@contextmanager
def watch_passes(modules: tuple, observe: Callable[[str,PatternMatcher,UOp,UOp],None]) -> Iterator[None]:
  def capture(sink: UOp, pm: PatternMatcher, *args: Any, **kw: Any) -> UOp:
    result = original(sink,pm,*args,**kw)
    observe(kw.get("name",""),pm,sink,result)
    return result
  original = cg.graph_rewrite
  with ExitStack() as stack:
    for module in modules: stack.enter_context(patch.object(module,"graph_rewrite",capture))
    yield

@contextmanager
def harvest(focus: UPat, matcher: PatternMatcher) -> Iterator[list[tuple[str,UOp,UOp]]]:
  """Collect actual preparation graphs including consumers, even when the pass introduces the selected UOp."""
  graphs: list[tuple[str,UOp,UOp]] = []
  def record(name: str, pm: PatternMatcher, src: UOp, dst: UOp) -> None:
    if pm is matcher and any(focus.match(u,{}) for graph in (src,dst) for u in graph.toposort()): graphs.append((name,src,dst))
  with watch_passes((prepare,),record): yield graphs

def snapshot(root: UOp, focus: UPat) -> dict[str, Any]:
  nodes = root.toposort()
  counts = Counter(u.op.name+(str(u._shape) if u.op in (Ops.LOAD,Ops.STORE) else "") for u in nodes if focus.match(u,{}))
  return dict(nodes=len(nodes), matches=dict(counts))

def trace(focus: UPat, workload: str, size: int = 0, measure: int = 0, *,
     on_input: Callable[[str,UOp],None] | None = None) -> dict[str, Any]:
  samples,boundaries = list[dict[str,float]](),list[dict[str,Any]]()
  coalesce = cg.memory_coalescing

  def record(stage: str, src: UOp, dst: UOp) -> UOp:
    if on_input is not None: on_input(stage,src)
    before, after = snapshot(src,focus), snapshot(dst,focus)
    if before["matches"] or after["matches"]: boundaries.append(dict(stage=stage,before=before,after=after,changed=src is not dst))
    return dst

  def traced(name: str, pm: PatternMatcher, src: UOp, dst: UOp) -> None:
    if name: record(name,src,dst)

  # Patch only inside this context. Never execute a supplied UIR on the device.
  def one(observe: bool, timed: bool = False) -> dict[str, Any]:
    output, expected = example(workload,size)
    fn, ext = output.export()
    with ExitStack() as stack, patch.object(cg,"to_program_cache",{}), patch.object(compiler,"to_program_cache",cg.to_program_cache):
      if observe:
        stack.enter_context(watch_passes((cg,compiler,prepare,rangeify),traced))
        stack.enter_context(patch.object(cg,"memory_coalescing",lambda u,r:record("memory_coalescing",u,coalesce(u,r))))
      start = perf_counter_ns()
      program = Tensor.compile(fn)
      compiled,hashes = perf_counter_ns()-start,fingerprint()
      if not hashes["BINARY"] or len(hashes["SOURCE"]) != len(hashes["BINARY"]): raise RuntimeError("Missing source or binary for workload")
    linked = Tensor.link(program,ext)
    execute(linked,ext)
    if timed:
      start = perf_counter_ns()
      for _ in range(12): execute(linked,ext)
      samples.append(dict(compile_ms=compiled/1e6, run_us=(perf_counter_ns()-start)/12000))
    validate(workload,output,expected)
    return hashes

  with Context(PARALLEL=0, SCACHE=0, CCACHE=0, CACHELEVEL=0, BEAM=0):
    baseline = one(False)
    if one(True) != baseline: raise RuntimeError("Tracing changed emitted source or binary")
    for _ in range(measure):
      if one(False,True) != baseline: raise RuntimeError("Emitted code changed during measurement")
  return dict(samples=samples, workload=workload, size=size, baseline=baseline, boundaries=boundaries, numpy_checked=True)

if TYPE_CHECKING: import numpy as np

CASES = ("map", "window", "softmax", "matmul", "symbolic", "conv")

def example(case: str, i: int) -> tuple[Tensor, np.ndarray]:
  import numpy as np
  rng,n = np.random.default_rng(7100+i),64+8*i
  def data(*shape: int) -> tuple[Tensor, np.ndarray]:
    a = rng.integers(-8, 9, size=shape).astype(np.float32) / 8
    return Tensor(a, device="CPU").realize(), a
  if case == "conv":
    (x,a),(w,b) = data(1,4,16+i,24),data(8,4,3,3)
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
           for p in cg.to_program_cache.values() for u in p.src if u.op is op] for op in (Ops.SOURCE, Ops.BINARY)}

def execute(linked: UOp, ext: tuple[UOp,...]) -> None: run_linear(linked, input_uops=ext, update_stats=False, wait=True)

def validate(case: str, out: Tensor, expected: np.ndarray) -> None:
  import numpy as np
  actual = out.numpy()
  assert actual.shape == expected.shape and actual.dtype == expected.dtype
  if case == "softmax": np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-7)
  else: np.testing.assert_array_equal(actual,expected)
