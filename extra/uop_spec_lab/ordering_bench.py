"""Time equivalent outputs only. Each worker uses a single staged tinygrad tree."""
from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns

WIDTH = 32
BATCHES = {"simplify": 48, "direct": 48, "inline": 48, "checked": 32, "wide": 3, "raw": 48, "protected": 48, "loop": 24}
CASES = (tuple(("after", k) for k in ("direct", "simplify", "inline", "checked", "wide")) +
         tuple(("barrier", k) for k in ("raw", "protected", "loop", "checked", "wide")))
METRICS = tuple(f"{op}_{mode}_{clock}" for op, mode in CASES for clock in ("wall", "cpu"))


def worker() -> None:
    import tinygrad
    from tinygrad import UOp, dtypes
    from tinygrad.codegen import pm_implicit_barriers
    from tinygrad.codegen.prepare import pm_inline_calls
    from tinygrad.dtype import AddrSpace
    from tinygrad.helpers import CHECK_OOB
    from tinygrad.uop.ops import Ops, ParamArg, graph_rewrite
    from tinygrad.uop.spec import spec_tensor, type_verify
    from tinygrad.uop.symbolic import symbolic

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad" and not CHECK_OOB
    ids = itertools.count(1000)
    cold = {"_shape", "_src_ops", "dtype", "ended_ranges", "addrspace", "ranges", "backward_slice_with_self"}
    zero, val = UOp.const(0), UOp.const(7, dtypes.int)

    def case(op: str, mode: str) -> UOp:
        slot = next(ids)
        addrspace = AddrSpace.LOCAL if op == "barrier" else AddrSpace.GLOBAL
        buf = UOp(Ops.BUFFER if op == "barrier" else Ops.PARAM, (UOp.const(4),), arg=ParamArg(slot, dtypes.int, addrspace=addrspace))
        i = UOp(Ops.INDEX, (buf, zero))
        if mode == "loop":
            r = UOp.range(4, slot)
            store = UOp(Ops.STORE, (UOp(Ops.INDEX, (buf, r)), val))
            read = UOp(Ops.LOAD, (UOp(Ops.INDEX, (buf.after(store.barrier()), zero)),))
            return UOp(Ops.STORE, (UOp.param(next(ids), dtypes.int, 4).index(r), read)).end(r)
        store = UOp(Ops.STORE, (i, val))
        if op == "barrier":
            return buf.after(store.barrier() if mode in ("protected", "checked") else store)
        if mode == "inline":
            return buf.after(UOp.sink(UOp(Ops.STORE, (buf, val.broadcast(4)))))
        if mode == "direct":
            return buf.after(store)
        return buf.after(UOp.sink(store, store), store)

    def check(before: UOp, out: UOp, op: str, mode: str) -> None:
        if mode == "loop":
            assert out is before.replace(src=(before.src[0].barrier(), *before.src[1:]))
        elif op == "barrier":
            want = before if mode in ("protected", "checked") else before.src[0].after(before.src[1].barrier())
            assert out is want
        elif mode == "inline":
            assert out is before.src[0].after(before.src[1].src[0])
        else:
            assert out is before.src[0].after(before.src[-1])

    def measure(op: str, mode: str) -> tuple[float, float]:
        graphs: list[UOp] = []
        for _ in range(BATCHES[mode]):
            nodes = tuple(case(op, mode) for _ in range(WIDTH if mode == "wide" else 1))
            assert all(cold.isdisjoint(x.__dict__) and cold.isdisjoint(x.src[0].__dict__) for x in nodes), (op, mode)
            graphs.append(UOp.sink(*nodes) if mode == "wide" else nodes[0])
        pm = pm_implicit_barriers if op == "barrier" else pm_inline_calls if mode == "inline" else symbolic
        wall, cpu = perf_counter_ns(), process_time_ns()
        if mode == "checked":
            for g in graphs:
                type_verify(g, spec_tensor)
        results = [graph_rewrite(g, pm) for g in graphs]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        for before, out in zip(graphs, results, strict=True):
            if mode == "wide":
                assert out.op is Ops.SINK
                for x, y in zip(before.src, out.src, strict=True):
                    check(x, y, op, mode)
            else:
                check(before, out, op, mode)
        return duration / len(graphs), elapsed / len(graphs)

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        row = [v for case_id in CASES for v in measure(*case_id)]
        gc.collect()
        print(json.dumps(row), flush=True)
