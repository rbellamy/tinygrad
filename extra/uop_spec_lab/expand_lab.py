"""Stage the EXPAND backends and exercise fresh graph workloads in fresh_probe.py."""
from __future__ import annotations

import gc
import itertools
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter_ns, process_time_ns

from generate import HERE, build
from integrate import install

SPEC = HERE / "spec" / "expand.tspec"
CONFIGS = ("handwritten", "upat", "uop", "control", "verified")
WORK = ("shape", "single", "cleanup", "shared", "vary", "shared_stock_rules", "vary_stock_rules")
METRICS = tuple(f"{case}_{clock}" for case in WORK for clock in ("wall", "cpu"))

def prepare_expand(repo: Path, base: Path) -> dict[str, Path]:
    trees = {k: base / k for k in CONFIGS}
    shutil.copytree(repo / "tinygrad", trees["handwritten"] / "tinygrad",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    patches = {}
    for k, tree in trees.items():
        if k == "handwritten":
            continue
        out = HERE / "expand_control.py" if k == "control" else HERE / "generated" / f"expand_{k}.py"
        if k != "control":
            build(SPEC, out, verify=True, strategy="transitive", backend=k)
        patches[k] = install(repo, tree, out)
    assert patches["uop"] == (HERE / "integration" / "integration-expand.diff").read_text()
    assert patches["verified"] == patches["upat"] == patches["control"]
    return trees

def worker(batch_size: int) -> None:
    import tinygrad
    from tinygrad import dtypes
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import Ops, UOp, PatternMatcher, graph_rewrite, shape_to_shape_arg

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    stock = Path.cwd().name == "handwritten"
    assert (Ops.EXPAND not in mop_cleanup.pdict) == stock
    # Matched scope control. Keep generated inference and proof publication, drop only the new cleanup laws.
    stock_rules = PatternMatcher([(p, f) for p, f in mop_cleanup.patterns if Ops.EXPAND not in p.op])
    assert Ops.EXPAND not in stock_rules.pdict
    ids = itertools.count(1000)
    two, five = UOp.const(2), UOp.const(5)

    def fixture(work: str) -> UOp:
        i = next(ids)
        x = UOp.param(i, dtypes.int, (3,))
        assert x.shape == (3,)
        if work.startswith("vary"):
            a, b = shape_to_shape_arg((2*i, 1)), UOp.const(2*i+1)
            assert all("_shape" not in u.__dict__ for u in (a, b))
        else:
            a, b = two, five
        inner = UOp(Ops.EXPAND, (x, a))
        outer = UOp(Ops.EXPAND, (inner, b))
        assert all("_shape" not in u.__dict__ and "_expand_valid" not in u.__dict__ for u in (inner, outer))
        if work == "single":
            return inner
        return outer if work == "shape" else UOp.sink(outer, inner)

    def batch(work: str) -> tuple[float, float]:
        baseline = work.endswith("_stock_rules")
        pm = stock_rules if baseline else mop_cleanup
        graphs = [fixture(work) for _ in range(batch_size)]
        wall, cpu = perf_counter_ns(), process_time_ns()
        if work == "shape":
            shapes = [g.shape for g in graphs]
        elif work == "single":
            shapes = [graph_rewrite(g, pm).shape for g in graphs]
        elif work == "cleanup":
            outputs = [graph_rewrite(g, pm) for g in graphs]
        else:
            outputs = [graph_rewrite(g, pm) for g in graphs]
            consumed = [(g.src[0].shape, g.src[1].shape) for g in outputs]
        elapsed, duration = process_time_ns() - cpu, perf_counter_ns() - wall
        if work in ("shape", "single"):
            expected = (5, 2, 3) if work == "shape" else (2, 3)
            assert all(s == expected for s in shapes)
        else:
            for i, (before, after) in enumerate(zip(graphs, outputs, strict=True)):
                outer, inner = before.src
                y, kept = after.src
                assert kept is inner and y.op is Ops.EXPAND
                assert (y is outer) if stock or baseline else (y.src[0] is inner.src[0] and y.marg == outer.marg + inner.marg)
                if work != "cleanup":
                    assert consumed[i] == (outer.marg + inner.marg + (3,), inner.marg + (3,))
                if not stock:
                    assert "_expand_valid" in y.__dict__
        return duration / batch_size, elapsed / batch_size

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        print(json.dumps([t for work in WORK for t in batch(work)]), flush=True)
