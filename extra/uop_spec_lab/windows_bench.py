"""Paired cold window graphs, plus separately timed compilation of exported public tensors."""
from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING

from generate import WINDOWS

if TYPE_CHECKING:
    from tinygrad.tensor import Tensor
    from tinygrad.uop.ops import UOp

WIDTH = 32
CASES = tuple((op, stage) for op in WINDOWS for stage in ("shape", "sole", "shared", "wide", "compile"))
METRICS = tuple(f"{op.lower()}_{stage}_{clock}" for op, stage in CASES for clock in ("wall", "cpu"))

def exported(op: str, n: int) -> tuple[Tensor, Tensor, UOp, tuple[UOp, ...]]:
    from tinygrad.tensor import Tensor
    x = Tensor(list(range(n))).realize()
    if op == "PAD":
        inner = x.pad((1, 2))
        outer = inner.pad((3, 1))
    else:
        inner = x.shrink(((1, n-1),))
        outer = inner.shrink(((2, n-3),))
    a, b = (outer + 10).contiguous(), (inner + 20).contiguous()
    fn, bindings = a.export(b)
    assert sum(u.op.name == op and u.src[0].op == u.op for u in fn.toposort()) == 1
    return a, b, fn, bindings

def worker(batch: int) -> None:
    import tinygrad
    from tinygrad.tensor import Tensor
    from tinygrad.dtype import dtypes
    from tinygrad.codegen import to_program_cache
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop import Ops
    from tinygrad.uop.ops import UOp, graph_rewrite, shape_to_shape_arg

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    assert batch % WIDTH == 0
    policy = Path.cwd().name
    ids = itertools.count(1000)
    dimensions = itertools.count(11)

    def measure(op: str, stage: str, n: int) -> tuple[float, float]:
        if stage == "compile":
            out, shared, fn, bindings = exported(op, n)
            to_program_cache.clear()
            wall, cpu = perf_counter_ns(), process_time_ns()
            linear = Tensor.compile(fn)
            elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
            assert any(u.op is Ops.PROGRAM for u in linear.toposort(enter_calls=True))
            return duration, elapsed

        width = WIDTH if stage == "wide" else 1
        kind = Ops[op]
        sign = 1 if op == "PAD" else -1
        graphs, answers = [], []
        for _ in range(batch // width):
            nodes, expected = [], []
            for j in range(width):
                slot = next(ids)
                size = (slot+30, 17)
                x = UOp.param(slot, dtypes.int, size)
                assert x.shape == size
                mid = (size[0]+sign*5, size[1]+sign*3)
                end = (mid[0]+sign*6, mid[1]+sign*4)
                a, b = (1+slot%3, 1), (2, 2)
                inner = UOp(kind, (x, shape_to_shape_arg(a), shape_to_shape_arg(mid)))
                outer = UOp(kind, (inner, shape_to_shape_arg(b), shape_to_shape_arg(end)))
                assert all(not {"_shape", "marg", "_pad_valid", "_shrink_valid"}.intersection(u.__dict__) for u in (outer, inner))
                nodes.append(outer)
                expected.append(end)
                if stage == "shared" or (stage == "wide" and j%2):
                    nodes.append(inner)
                    expected.append(mid)
            graphs.append(UOp.sink(*nodes))
            answers.append(tuple(expected))
        wall, cpu = perf_counter_ns(), process_time_ns()
        results = graphs if stage == "shape" else [graph_rewrite(g, mop_cleanup, bottom_up=True) for g in graphs]
        consumed = [tuple(u.shape for u in g.src) for g in results]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        assert consumed == answers
        merge = stage != "shape" and (op == "SHRINK" or policy == "both")
        for before, after in zip(graphs, results, strict=True):
            for orig, got in zip(before.src, after.src, strict=True):
                if merge and orig.src[0].op is kind:
                    inner = orig.src[0]
                    assert got.src[0] is inner.src[0] and got.src[1].as_shape == tuple(
                        a+b for a, b in zip(inner.src[1].as_shape, orig.src[1].as_shape, strict=True))
                else:
                    assert got is orig
                if policy != "handwritten":
                    assert f"_{op.lower()}_valid" in got.__dict__
        return duration / len(graphs), elapsed / len(graphs)

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        n = next(dimensions)
        data = [t for case in CASES for t in measure(*case, n)]
        gc.collect()
        print(json.dumps(data), flush=True)
