"""Fresh raw conversion chains. No fold with a known wrong result is timed."""
from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns

WIDTH = 32
BATCHES = {"identity": 96, "hit": 96, "miss": 96, "checked": 64, "wide": 4, "resize": 96}
CASES = tuple((op, mode) for op in ("cast", "bitcast") for mode in BATCHES if mode != "resize" or op == "bitcast")
METRICS = tuple(f"{op}_{mode}_{clock}" for op, mode in CASES for clock in ("wall", "cpu"))


def worker() -> None:
    import tinygrad
    from tinygrad import UOp, dtypes
    from tinygrad.uop import Ops
    from tinygrad.uop.ops import graph_rewrite
    from tinygrad.uop.spec import spec_tensor, type_verify
    from tinygrad.uop.symbolic import sym_simple

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    ids = itertools.count(1000)
    cold = {"_shape", "_src_ops", "dtype"}

    def measure(op: str, mode: str) -> tuple[float, float]:
        kind = Ops[op.upper()]
        if op == "cast":
            start, via = (dtypes.int32 if mode == "miss" else dtypes.int16), dtypes.float32
        else:
            start, via = (dtypes.uint8 if mode == "resize" else dtypes.float32), dtypes.uint32
        graphs: list[UOp] = []
        expected: list[tuple[UOp, ...]] = []
        for _ in range(BATCHES[mode]):
            roots, answers = [], []
            for _ in range(WIDTH if mode == "wide" else 1):
                x = UOp.param(next(ids), start, (32,))
                inner = UOp(kind, (x,), start if mode == "identity" else via)
                root = inner if mode == "identity" or (op == "bitcast" and mode == "miss") else UOp(kind, (inner,), start)
                assert all(cold.isdisjoint(node.__dict__) for node in (inner, root))
                roots.append(root)
                answers.append(root if mode == "miss" else x)
            graphs.append(UOp.sink(*roots) if mode == "wide" else roots[0])
            expected.append(tuple(answers))

        wall, cpu = perf_counter_ns(), process_time_ns()
        if mode == "checked":
            for g in graphs:
                type_verify(g, spec_tensor)
        results = [graph_rewrite(g, sym_simple, bottom_up=True) for g in graphs]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        for before, result, want in zip(graphs, results, expected, strict=True):
            assert (result.src if mode == "wide" else (result,)) == want, (op, mode, result, want)
            for a, b in zip(before.src, result.src, strict=True) if mode == "wide" else [(before, result)]:
                assert a.dtype == b.dtype and a.shape == b.shape
        return duration / len(graphs), elapsed / len(graphs)

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        row = [v for case in CASES for v in measure(*case)]
        gc.collect()
        print(json.dumps(row), flush=True)
