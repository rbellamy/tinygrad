"""Observe named compiler boundaries for existing audit workloads in a single worker."""
from __future__ import annotations
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

from tinygrad import Tensor, UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from tinygrad.helpers import Context
import tinygrad.codegen as cg
from tinygrad.codegen import compile as compiler, prepare, rangeify


@contextmanager
def harvest(focus: UPat, matcher: PatternMatcher) -> Iterator[list[tuple[str,UOp,UOp]]]:
    """Collect actual preparation graphs including consumers, even when the pass introduces the selected UOp."""
    original = prepare.graph_rewrite
    graphs: list[tuple[str,UOp,UOp]] = []
    def capture(sink: UOp, pm: PatternMatcher, *args: Any, **kw: Any) -> UOp:
        result = original(sink,pm,*args,**kw)
        if pm is matcher and any(focus.match(u,{}) for graph in (sink,result) for u in graph.toposort()):
            graphs.append((kw.get("name",""),sink,result))
        return result
    with patch.object(prepare,"graph_rewrite",capture):
        yield graphs


def snapshot(root: UOp, focus: UPat) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    nodes = root.toposort()
    for u in nodes:
        if focus.match(u, {}):
            key = u.op.name
            if u.op in (Ops.LOAD, Ops.STORE): key += str(u._shape)
            counts[key] += 1
    return dict(nodes=len(nodes), matches=dict(counts))


def trace(focus: UPat, workload: str, size: int = 0, measure: int = 0, *,
          on_input: Callable[[str,UOp],None] | None = None) -> dict[str, Any]:
    from extra.compiler_audit.cases import example, execute, fingerprint, validate
    samples: list[dict[str, float]] = []
    boundaries: list[dict[str, Any]] = []
    original, coalesce = cg.graph_rewrite, cg.memory_coalescing

    def record(stage: str, src: UOp, dst: UOp) -> UOp:
        if on_input is not None: on_input(stage,src)
        before, after = snapshot(src,focus), snapshot(dst,focus)
        if before["matches"] or after["matches"]:
            boundaries.append(dict(stage=stage, before=before, after=after, changed=src is not dst))
        return dst

    def traced(sink: UOp, *args: Any, **kw: Any) -> UOp:
        result = original(sink,*args,**kw)
        return record(kw["name"],sink,result) if kw.get("name") else result

    def grouped(sink: UOp, ren: Any) -> UOp:
        return record("memory_coalescing",sink,coalesce(sink,ren))

    # Patch only inside this context. Never execute a supplied UIR on the device.
    def one(observe: bool, timed: bool = False) -> dict[str, Any]:
        output, expected = example(workload,size)
        fn, ext = output.export()
        with ExitStack() as stack:
            stack.enter_context(patch.object(cg,"to_program_cache",{}))
            stack.enter_context(patch.object(compiler,"to_program_cache",cg.to_program_cache))
            import extra.compiler_audit.cases as fixtures
            stack.enter_context(patch.object(fixtures,"to_program_cache",cg.to_program_cache))
            if observe:
                for module in (cg,compiler,prepare,rangeify):
                    stack.enter_context(patch.object(module,"graph_rewrite",traced))
                stack.enter_context(patch.object(cg,"memory_coalescing",grouped))
            start = perf_counter_ns()
            program = Tensor.compile(fn)
            compiled = perf_counter_ns()-start
            hashes = fingerprint()
            if not hashes["BINARY"] or len(hashes["SOURCE"]) != len(hashes["BINARY"]):
                raise RuntimeError("Missing source or binary for workload")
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
