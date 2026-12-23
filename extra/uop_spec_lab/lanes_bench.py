"""Fresh raw UOps avoid UOp.index's eager shortcut. Time equivalent work before inspecting results."""
from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns

BATCHES = {2: 96, 8: 48, 32: 20}
CASES = tuple((op, width, mode) for op in ("stack", "index") for width in BATCHES for mode in ("hit", "miss", "checked"))
METRICS = tuple(f"{op}_{width}_{mode}_{clock}" for op, width, mode in CASES for clock in ("wall", "cpu"))


def worker() -> None:
    import tinygrad
    from tinygrad import UOp, dtypes
    from tinygrad.uop import Ops
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import graph_rewrite
    from tinygrad.uop.spec import spec_tensor, type_verify

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    generated = Path.cwd().name == "generated"
    ids = itertools.count(1000)
    indices = tuple(UOp.const(i) for i in range(max(BATCHES)))

    def measure(op: str, width: int, mode: str) -> tuple[float, float]:
        graphs: list[UOp] = []
        expected: list[UOp] = []
        cold = {"_shape", "_src_ops", "_stack_valid", "dtype"}
        for j in range(BATCHES[width]):
            if op == "stack":
                source = UOp.param(next(ids), dtypes.int, width)
                order = indices[:width]
                if mode == "miss":
                    order = (*order[:-2], order[-1], order[-2])
                lanes = tuple(UOp(Ops.INDEX, (source, i)) for i in order)
                root = UOp(Ops.STACK, lanes)
                assert all(cold.isdisjoint(t.__dict__) for t in lanes)
                answer = source
            else:
                operands = tuple(UOp.param(next(ids), dtypes.int, ()) for _ in range(width))
                stack = UOp(Ops.STACK, operands)
                pos = j % width
                index = UOp.variable(f"i{next(ids)}", 0, width-1) if mode == "miss" else indices[pos]
                root = UOp(Ops.INDEX, (stack, index))
                assert cold.isdisjoint(stack.__dict__)
                answer = operands[pos]
            assert cold.isdisjoint(root.__dict__)
            graphs.append(root)
            expected.append(root if mode == "miss" else answer)

        wall, cpu = perf_counter_ns(), process_time_ns()
        if mode == "checked":
            for g in graphs:
                type_verify(g, spec_tensor)
        results = [graph_rewrite(g, mop_cleanup, bottom_up=True) for g in graphs]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        for g, r, want in zip(graphs, results, expected, strict=True):
            assert r is want and r.shape == g.shape and r.dtype == g.dtype
            if generated and op == "index" and mode != "miss":
                assert "_stack_valid" in g.src[0].__dict__
        return duration / len(graphs), elapsed / len(graphs)

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        row = [v for case in CASES for v in measure(*case)]
        gc.collect()
        print(json.dumps(row), flush=True)
