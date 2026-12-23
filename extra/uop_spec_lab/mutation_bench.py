"""Measure the entire preparation pipeline across sparse and dense changes and a separate native compile."""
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

OPS = ("reshape", "expand", "permute")
WIDTH = 96
GROUP = 8

@dataclass(frozen=True)
class Case:
    op: str
    changed: int

    @property
    def key(self) -> str:
        return f"{self.op}_{self.changed}"

CASES = tuple(Case(op, n) for op in (*OPS, "mixed") for n in (0, 1, WIDTH // GROUP))
METRICS = tuple(f"{name}_{clock}" for name in (*[c.key for c in CASES], "compile") for clock in ("wall", "cpu"))

def graph(case: Case, slots: Iterator[int]) -> UOp:
    from tinygrad import dtypes
    from tinygrad.uop.ops import Ops, UOp, shape_to_shape_arg
    groups = []
    for group in range(WIDTH // GROUP):
        outputs, arguments = [], []
        for j in range(GROUP):
            i = group*GROUP+j
            op = OPS[i%3] if case.op == "mixed" else case.op
            shape, a, b = {"reshape": ((24,), (2, 4, 3), (4, 2, 3)),
                           "expand": ((3,), (2,), (4,)),
                           "permute": ((2, 4, 3), (2, 0, 1), (2, 1, 0))}[op]
            x = UOp.param(next(slots), dtypes.int, shape, device="CPU")
            assert x.shape == shape
            kind = Ops[op.upper()]
            inner = UOp(kind, (x, shape_to_shape_arg(a)))
            outer = UOp(kind, (inner, shape_to_shape_arg(b)))
            assert all("_shape" not in u.__dict__ and f"_{op}_valid" not in u.__dict__ for u in (inner, outer))
            outputs.append(UOp(Ops.NEG, (outer,)))
            if i%2 == 0:
                outputs.append(UOp(Ops.NEG, (inner,)))
            else:
                arguments.append(inner)
        # Inlining a body with unused arguments retires a real consumer. Every density has identical live outputs.
        marker = UOp.sink()
        if group < case.changed:
            marker = marker.call(*arguments)
        groups.append(UOp.sink(*outputs, marker))
    return UOp.sink(*groups)

def check(before: UOp, after: UOp, policy: str) -> None:
    from tinygrad.uop.ops import Ops
    if policy != "handwritten":
        from tinygrad.uop import reshape_generated, expand_generated, permute_generated
        modules = {Ops.RESHAPE: reshape_generated, Ops.EXPAND: expand_generated, Ops.PERMUTE: permute_generated}
    assert len(before.src) == len(after.src) == WIDTH // GROUP
    for start, end in zip(before.src, after.src, strict=True):
        assert len(start.src) == len(end.src) == GROUP*3//2+1
        assert end.src[-1].op is Ops.SINK and not end.src[-1].src
        pos = 0
        for j in range(GROUP):
            outer = start.src[pos].src[0]
            inner, y = outer.src[0], end.src[pos].src[0]
            shared = j%2 == 0
            merge = (outer.op is not Ops.EXPAND) if policy == "handwritten" else not shared
            assert y.op is outer.op and y.shape == (4, 2, 3) and (y is not outer) == merge
            if merge:
                assert y.src[0] is inner.src[0]
                assert y.marg == {Ops.RESHAPE: (4, 2, 3), Ops.EXPAND: (4, 2), Ops.PERMUTE: (1, 0, 2)}[y.op]
            if shared:
                assert end.src[pos+1] is start.src[pos+1] and end.src[pos+1].src[0] is inner
            if policy != "handwritten":
                token = modules[y.op]._PROVED
                assert all(u.__dict__.get(f"_{y.op.name.lower()}_valid") is token for u in (inner, outer, y))
            pos += 1 + shared

def exported(n: int) -> tuple[list[Tensor], UOp, tuple[UOp, ...]]:
    from tinygrad import Tensor
    from tinygrad.uop.ops import Ops
    groups: list[list[Tensor]] = [[], [], [], []]
    for i in range(12):
        op = i%3
        size = n if op == 1 else 8*n
        x = Tensor(list(range(i*1000, i*1000+size))).realize()
        if op == 0:
            a = x.reshape(2, 4, n)
            b = a.reshape(4, 2, n)
        elif op == 1:
            a = x.expand(2, n)
            b = a.expand(4, 2, n)
        else:
            a = x.reshape(2, 4, n).permute(2, 0, 1)
            b = a.permute(2, 1, 0)
        groups[0].append(b)
        if i%2 == 0:
            groups[op+1].append(a)
    outputs = [sum(g[1:], g[0]).contiguous() for g in groups]
    fn, bindings = outputs[0].export(*outputs[1:])
    nodes = fn.toposort()
    for op in (Ops.RESHAPE, Ops.EXPAND, Ops.PERMUTE):
        pairs = [u for u in nodes if u.op is op and u.src[0].op is op]
        assert len(pairs) == 4 and sorted(sum(u.src[0] in v.src for v in nodes) for u in pairs) == [1, 1, 2, 2], (op, len(pairs))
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
    def measure(case: Case) -> tuple[int, int]:
        g = graph(case, ids)
        wall, cpu = perf_counter_ns(), process_time_ns()
        result = prepare_rangeify(g)
        shapes = [u.shape for group in result.src for u in group.src[:-1]]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        assert len(shapes) == WIDTH*3//2
        check(g, result, policy)
        return duration, elapsed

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
        # Rotate case order equally for each policy in each round.
        times = {c.key: measure(c) for c in CASES[n%len(CASES):]+CASES[:n%len(CASES)]}
        data = [v for case in CASES for v in times[case.key]]
        data.extend(compile_case(n))
        gc.collect()
        print(json.dumps(data), flush=True)
