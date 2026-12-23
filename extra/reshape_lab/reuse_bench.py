"""Charge the whole prepare_rangeify traversal, including the pass supplying consumer information."""
from __future__ import annotations

from dataclasses import dataclass
import gc
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from tinygrad import Tensor, UOp

@dataclass(frozen=True)
class Work:
    op: str
    width: int
    sharing: str

    @property
    def key(self) -> str:
        return f"{self.op}_{self.width}_{self.sharing}"

    @property
    def batch(self) -> int:
        return max(1, 128 // self.width)

CASES = tuple(Work(op, width, sharing) for op in ("reshape", "expand")
              for width, sharing in ((1, "sole"), (16, "sole"), (128, "sole"), (128, "shared"))) + (
    Work("both", 128, "half"), Work("both", 128, "none"))
METRICS = tuple(f"{key}_{clock}" for key in (*[w.key for w in CASES], "compile_both_16_half") for clock in ("wall", "cpu"))

def graph(work: Work, ids: Iterator[int]) -> UOp:
    from tinygrad import dtypes
    from tinygrad.uop.ops import Ops, UOp, shape_to_shape_arg
    outputs: list[UOp] = []
    for i in range(work.width):
        x = UOp.param(next(ids), dtypes.int, (6,), device="CPU")
        assert x.shape == (6,)
        reshape = work.op == "reshape" or (work.op == "both" and i%2 == 0)
        op = Ops.RESHAPE if reshape else Ops.EXPAND
        inner = UOp(op, (x, shape_to_shape_arg((2, 3) if reshape else (2,))))
        outer = inner if work.sharing == "none" else UOp(op, (inner, shape_to_shape_arg((3, 2) if reshape else (4,))))
        assert all("_shape" not in u.__dict__ and "_reshape_valid" not in u.__dict__ and "_expand_valid" not in u.__dict__
                   for u in (inner, outer))
        # A nonmovement user keeps each output alive through the SINK cleanup rule.
        outputs.append(UOp(Ops.NEG, (outer,)))
        if work.sharing == "shared" or (work.sharing == "half" and i%4 < 2):
            outputs.append(UOp(Ops.NEG, (inner,)))
    return UOp.sink(*outputs)

def check(work: Work, before: UOp, after: UOp, policy: str) -> None:
    from tinygrad.uop.ops import Ops
    if policy != "handwritten":
        from tinygrad.uop import expand_generated, reshape_generated
    assert len(before.src) == len(after.src)
    pos = 0
    for i in range(work.width):
        shared = work.sharing == "shared" or (work.sharing == "half" and i%4 < 2)
        orig = before.src[pos].src[0]
        out = after.src[pos].src[0]
        reshape = orig.op is Ops.RESHAPE
        combine = work.sharing != "none" and (reshape if policy == "handwritten" else policy == "always" or not shared)
        assert out.op is orig.op and out.dtype == orig.dtype
        assert out.shape == orig.shape and (out is not orig) == combine
        if combine:
            assert out.src[0] is orig.src[0].src[0]
            assert out.marg == ((3, 2) if reshape else (4, 2))
        if shared:
            assert after.src[pos+1] is before.src[pos+1] and after.src[pos+1].src[0] is orig.src[0]
        if policy != "handwritten":
            mod = reshape_generated if reshape else expand_generated
            key = "_reshape_valid" if reshape else "_expand_valid"
            assert out.__dict__[key] is mod._PROVED
            if policy != "always" or work.sharing != "none":
                assert orig.__dict__[key] is mod._PROVED
        pos += 1 + int(shared)
    assert pos == len(before.src)

def exported(n: int, *, ramp: bool = False) -> tuple[list[Tensor], UOp, tuple[UOp, ...]]:
    from tinygrad import Tensor
    from tinygrad.uop.ops import Ops
    outer: list[Tensor] = []
    extra: list[list[Tensor]] = [[], []]
    for i in range(16):
        size = 8*n if i%2 == 0 else n
        x = Tensor(list(range(i+1, i+1+size)) if ramp else [i+1] * size).realize()
        a = x.reshape(2, 4, n) if i%2 == 0 else x.expand(2, n)
        outer.append(a.reshape(4, 2, n) if i%2 == 0 else a.expand(4, 2, n))
        if i%4 < 2:
            extra[i%2].append(a)
    outputs = [sum(group[1:], group[0]).contiguous() for group in [outer, *extra]]
    fn, bindings = outputs[0].export(*outputs[1:])
    nodes = fn.toposort()
    for op in (Ops.RESHAPE, Ops.EXPAND):
        pairs = [u for u in nodes if u.op is op and u.src[0].op is op]
        assert len(pairs) == 8 and sorted(sum(u.src[0] in v.src for v in nodes) for u in pairs) == [1]*4 + [2]*4
    return outputs, fn, bindings

def worker() -> None:
    import tinygrad
    from tinygrad import Tensor
    from tinygrad.codegen import to_program_cache
    from tinygrad.codegen.prepare import prepare_rangeify
    from tinygrad.uop.ops import Ops
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    policy = Path.cwd().name
    ids = itertools.count(10000)

    def batch(work: Work) -> tuple[float, float]:
        graphs = [graph(work, ids) for _ in range(work.batch)]
        wall, cpu = perf_counter_ns(), process_time_ns()
        results = [prepare_rangeify(g) for g in graphs]
        shapes = [tuple(u.shape for u in result.src) for result in results]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        for before, after, dims in zip(graphs, results, shapes, strict=True):
            assert dims == tuple(u.shape for u in before.src)
            check(work, before, after, policy)
        return duration / work.batch, elapsed / work.batch

    def compile_case(n: int) -> tuple[int, int]:
        outputs, fn, bindings = exported(n)
        to_program_cache.clear()
        wall, cpu = perf_counter_ns(), process_time_ns()
        linear = Tensor.compile(fn)
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        assert any(u.op is Ops.PROGRAM for u in linear.toposort(enter_calls=True))
        return duration, elapsed

    gc.disable()
    for n, line in enumerate(sys.stdin, 11):
        if line.strip() == "stop":
            return
        times = [t for work in CASES for t in batch(work)]
        times.extend(compile_case(n))
        gc.collect()
        print(json.dumps(times), flush=True)
