"""Cold access nodes and warmed pattern compilers. Each worker imports one staged tinygrad."""
from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns

WIDTH = 32
BATCHES = {"hit": 64, "miss": 64, "masked": 48, "checked": 48, "wide": 3, "io": 3}
CASES = tuple((op, mode) for op in ("load", "store") for mode in BATCHES if mode != "io") + (("mixed", "io"),)
METRICS = tuple(f"{op}_{mode}_{clock}" for op, mode in CASES for clock in ("wall", "cpu"))


def worker() -> None:
    import tinygrad
    from tinygrad import UOp, dtypes
    from tinygrad.helpers import CHECK_OOB
    from tinygrad.uop.ops import Ops, ProgramInfo, graph_rewrite
    from tinygrad.uop.spec import spec_tensor, type_verify
    from tinygrad.uop.symbolic import sym

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad" and not CHECK_OOB
    ids = itertools.count(1000)
    cold = {"_shape", "_src_ops", "dtype"}
    value, inv = UOp.const(7, dtypes.int), UOp.invalid()
    zero = UOp.const(0, dtypes.int)

    def case(op: str, mode: str, j: int) -> UOp:
        slot = next(ids)
        buf = UOp.param(slot, dtypes.int, 16)
        i = buf.index(0)
        g = UOp.variable(f"g{slot}", 0, 1).ne(0) if mode in ("masked", "checked") else None
        hit = mode == "hit" or (mode == "wide" and j % 2 == 0)
        if op == "load":
            addr = buf.index(inv) if hit or mode == "masked" else i
            return addr.load(value, g) if g is not None else addr.load()
        if mode == "io":
            src = UOp.param(next(ids), dtypes.int, 16)
            src_index = src.index(1)
            return UOp(Ops.STORE, (i, src_index.load()))
        if mode == "checked":
            return UOp(Ops.STORE, (i, value, g))
        if mode == "masked":
            return UOp(Ops.STORE, (i, UOp(Ops.WHERE, (g, value, i.load()))))
        return UOp(Ops.STORE, (i, (i if hit else buf.index(1)).load()))

    def measure(op: str, mode: str) -> tuple[float, float]:
        wide = mode in ("wide", "io")
        graphs: list[UOp] = []
        for _ in range(BATCHES[mode]):
            nodes = tuple(case(op, mode, j) for j in range(WIDTH if wide else 1))
            assert all(cold.isdisjoint(n.__dict__) and cold.isdisjoint(n.src[0].__dict__) for n in nodes)
            graphs.append(UOp.sink(*nodes) if wide else nodes[0])
        wall, cpu = perf_counter_ns(), process_time_ns()
        if mode == "io":
            infos = [ProgramInfo.from_sink(g) for g in graphs]
        else:
            if mode == "checked":
                for g in graphs:
                    type_verify(g, spec_tensor)
            results = [graph_rewrite(g, sym, bottom_up=True) for g in graphs]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        if mode == "io":
            for graph, info in zip(graphs, infos, strict=True):
                assert info.outs == tuple(st.src[0].src[0].arg.slot for st in graph.src)
                assert info.ins == tuple(st.src[1].src[0].src[0].arg.slot for st in graph.src)
        else:
            for before, out in zip(graphs, results, strict=True):
                if mode == "wide":
                    want = before.src[1::2] if op == "store" else tuple(zero if j % 2 == 0 else x for j, x in enumerate(before.src))
                    assert out.op is Ops.SINK and out.src == want
                elif mode in ("miss", "checked"):
                    assert out is before
                elif op == "load":
                    assert out is (value if mode == "masked" else zero)
                elif mode == "hit":
                    assert out.op is Ops.NOOP
                else:
                    addr, where = before.src
                    assert out is addr.src[0].index(addr.src[1].valid(where.src[0])).store(value)
        return duration / len(graphs), elapsed / len(graphs)

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        row = [v for case in CASES for v in measure(*case)]
        gc.collect()
        print(json.dumps(row), flush=True)
