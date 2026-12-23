"""Fresh, shape-cold micrographs and separate, exported Tensor.compile workloads."""
from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns

from composition import CASES, label, merges, tensor_case

METRICS = tuple(f"{stage}_{label(*case)}_{clock}" for stage in ("cleanup", "compile")
                for case in CASES for clock in ("wall", "cpu"))

def worker(batch: int) -> None:
    import tinygrad
    from tinygrad import Tensor, dtypes
    from tinygrad.codegen import to_program_cache
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import Ops, UOp, graph_rewrite, shape_to_shape_arg

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    policy = Path.cwd().name
    ids = itertools.count(1000)
    dimensions = itertools.count(11)
    axes = {"reshape": (shape_to_shape_arg((2, 3)), shape_to_shape_arg((3, 2))),
            "expand": (UOp.const(2), UOp.const(4))}

    def cleanup(op: str, shared: bool) -> tuple[float, float]:
        kind = Ops[op.upper()]
        a, b = axes[op]
        graphs = []
        for _ in range(batch):
            x = UOp.param(next(ids), dtypes.int, (6,))
            assert x.shape == (6,)
            inner = UOp(kind, (x, a))
            outer = UOp(kind, (inner, b))
            assert all("_shape" not in u.__dict__ and f"_{op}_valid" not in u.__dict__ for u in (outer, inner))
            graphs.append(UOp.sink(outer, inner) if shared else UOp.sink(outer))
        wall, cpu = perf_counter_ns(), process_time_ns()
        results = [graph_rewrite(g, mop_cleanup, bottom_up=True) for g in graphs]
        consumed = [tuple(u.shape for u in result.src) for result in results]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        expected = ((3, 2), (2, 3)) if op == "reshape" else ((4, 2, 6), (2, 6))
        combine = merges(policy, op, shared)
        for before, after, shapes in zip(graphs, results, consumed, strict=True):
            assert shapes == expected[:1+shared]
            assert after.src[1:] == before.src[1:]
            assert (after.src[0] is not before.src[0]) == combine
            if combine:
                assert after.src[0].src[0] is before.src[0].src[0].src[0]
            if policy != "handwritten":
                assert f"_{op}_valid" in after.src[0].__dict__
        return duration / batch, elapsed / batch

    def compile_case(op: str, shared: bool, n: int) -> tuple[int, int]:
        outputs, fn, bindings = tensor_case(op, shared, n)
        to_program_cache.clear()
        wall, cpu = perf_counter_ns(), process_time_ns()
        linear = Tensor.compile(fn)
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        assert any(u.op is Ops.PROGRAM for u in linear.toposort(enter_calls=True))
        return duration, elapsed

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        n = next(dimensions)
        data = [t for case in CASES for t in cleanup(*case)]
        data.extend(t for i, case in enumerate(CASES) for t in compile_case(*case, n + 16*i))
        gc.collect()
        print(json.dumps(data), flush=True)
