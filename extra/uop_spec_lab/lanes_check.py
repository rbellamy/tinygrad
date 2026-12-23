"""Check actual tinygrad dispatch, arithmetic witnesses and generator execution overlap."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import FrameType
from typing import Any

from generate import HERE, VARIADIC, generate
from lanes_lab import prepare, stage
from run import run


def generation_lines() -> dict[str, set[tuple[str, int]]]:
    files = ("generate.py", "grammar.py", "variadic.py", "verification.py", "typed.py", "conversions.py", "access.py", "ordering.py", "vocabulary.py")
    paths = {str(HERE / f): f for f in files}
    sources = {p.stem: p.read_text() for p in (HERE / "spec").glob("*.tspec")}
    def build(op: str) -> str:
        return generate(sources[op], strategy="transitive", backend="verified")
    outputs = {k: build(k) for k in sources}

    def visited(op: str) -> set[tuple[str, int]]:
        seen: set[tuple[str, int]] = set()
        def trace(frame: FrameType, event: str, arg: Any) -> Any:
            if (name := paths.get(frame.f_code.co_filename)) is None:
                return None
            if event == "line":
                seen.add((name, frame.f_lineno))
            return trace
        old = sys.gettrace()
        sys.settrace(trace)
        try:
            assert build(op) == outputs[op]
        finally:
            sys.settrace(old)
        return seen

    return {k: visited(k) for k in sources}


def reuse() -> dict[str, Any]:
    trace = generation_lines()
    a, b = (trace[op.lower()] for op in VARIADIC)
    prior = set().union(*(trace[k] for k in ("reshape", "expand", "permute", "pad", "shrink")))
    return {k: dict(Counter(f for f, _ in v)) for k, v in
            (("shared", a & b), ("stack_only", a-b), ("index_only", b-a), ("pair", a | b),
             ("also_used_by_prior_five", (a | b) & prior))}


def witness() -> dict[str, Any]:
    from tinygrad import UOp, dtypes, Tensor
    from tinygrad.uop import Ops
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import graph_rewrite
    from tinygrad.uop.spec import type_verify, spec_tensor
    stock = Path.cwd().name == "handwritten"
    results = {}
    for value, dt, expected, wrong in ((255, dtypes.uint8, 0, 256), (2048., dtypes.half, 2048, 2049)):
        x, y = UOp.const(value), UOp.const(0, dt)
        rows = {}
        for mode, s in (("raw", UOp(Ops.STACK, (x, y))), ("normalized", x.stack(y))):
            i = UOp(Ops.INDEX, (s, UOp.const(0)))
            expr = (i + UOp.const(type(value)(1))).cast(dtypes.int)
            type_verify(expr, spec_tensor)
            folded = graph_rewrite(i, mop_cleanup)
            cleaned = graph_rewrite(expr, mop_cleanup)
            type_verify(cleaned, spec_tensor)
            assert folded is s.index(0)
            actual = cleaned.simplify().val
            assert actual == (wrong if mode == "raw" and stock else expected)
            rows[mode] = {"before": str(i.dtype), "after": str(folded.dtype), "simplified": actual}
            if sys.argv[-1] == "--native":
                # Start from the unoptimized expression, independent of the explicit cleanup above.
                rows[mode]["tensor"] = Tensor(expr).item()
                assert rows[mode]["tensor"] == actual
        results[str(dt)] = rows
    return results


def execute() -> dict[str, Any]:
    from tinygrad import UOp, dtypes, Tensor
    from tinygrad.uop import Ops
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import graph_rewrite
    from tinygrad.uop.spec import type_verify, spec_tensor
    counts: Counter[str] = Counter()
    for n in range(1, 6):
        x = UOp.param(n, dtypes.int, n)
        lanes = tuple(x.index(i) for i in range(n))
        for order in product(range(n), repeat=n):
            root = UOp(Ops.STACK, tuple(lanes[i] for i in order))
            match = mop_cleanup.rewrite(root)
            assert match is (x if order == tuple(range(n)) else None)
            counts["ordered" if match is x else "rejected"] += 1
    for width in (1, 2, 8, 32):
        for shape in ((), (0,), (3,), (2, 3)):
            xs = tuple(UOp.param(100+j, dtypes.int, shape) for j in range(width))
            for values in (xs, (xs[0],)*width):
                s = UOp(Ops.STACK, values)
                assert s.shape == (width, *shape)
                for j, lane in enumerate(values):
                    root = UOp(Ops.INDEX, (s, UOp.const(j)))
                    type_verify(root, spec_tensor)
                    assert root.shape == shape and root.dtype == lane.dtype
                    assert mop_cleanup.rewrite(root) is lane
                    counts["selected"] += 1
            x = UOp.param(0, dtypes.int, (width, *shape))
            rebuilt = UOp(Ops.STACK, tuple(x.index(i) for i in range(width)))
            assert mop_cleanup.rewrite(rebuilt) is x
            assert graph_rewrite(UOp.sink(rebuilt, rebuilt.src[0]), mop_cleanup).src[0] is x
            counts["shared"] += 1
    if Path.cwd().name in ("generated", "always"):
        stack_generated = import_module("tinygrad.uop.stack_generated")
        index_generated = import_module("tinygrad.uop.index_generated")
        mismatched = UOp(Ops.STACK, (UOp.param(0, dtypes.int, 2), UOp.param(1, dtypes.int, 3)))
        mixed = UOp(Ops.STACK, (UOp.param(2, dtypes.int, ()), UOp.param(3, dtypes.float, ())))
        for bad in (mismatched, mixed):
            assert spec_tensor.rewrite(bad) is False and not stack_generated.defined(bad)
            assert mop_cleanup.rewrite(UOp(Ops.INDEX, (bad, UOp.const(0)))) is None
        s = UOp(Ops.STACK, (UOp.const(7), UOp.const(3, dtypes.int)))
        s.__dict__["_stack_valid"] = object()
        assert stack_generated.defined(s) and s.__dict__["_stack_valid"] is stack_generated._PROVED
        for i in (UOp.const(-1), UOp.const(2), UOp.const(0.), UOp.const(False), UOp.invalid(),
                  UOp.variable("dynamic", 0, 1), UOp.const((1, 0))):
            node = UOp(Ops.INDEX, (s, i))
            assert not index_generated.defined(node) and mop_cleanup.rewrite(node) is None
        empty = UOp(Ops.STACK)
        assert empty.shape == () and empty.dtype == dtypes.void and mop_cleanup.rewrite(empty) is None
        assert mop_cleanup.rewrite(UOp(Ops.INDEX, (empty, UOp.const(0)))) is None
        x, y = (UOp.param(i, dtypes.int, 2) for i in (101, 102))
        assert mop_cleanup.rewrite(UOp(Ops.STACK, (x.index(0), y.index(1)))) is None
        assert mop_cleanup.rewrite(UOp(Ops.STACK, (x.index(0),))) is None
        assert mop_cleanup.rewrite(UOp(Ops.STACK, (x.index(0), x.index(UOp.const(True))))) is None
        assert UOp(Ops.INDEX, (x, UOp.const((1, 0)))).shape == (2,)
        for i in (0, 1):
            assert mop_cleanup.rewrite(UOp(Ops.INDEX, (x.stack(y), UOp.const(i), UOp.const(0)))) is (x, y)[i].index(0)
    a, b = Tensor([2, 3, 5]).realize(), Tensor([7, 11, 13]).realize()
    t = a.stack(b)
    assert t.tolist() == [[2, 3, 5], [7, 11, 13]]
    assert (t[1] * 2 + t[0]).tolist() == [16, 25, 31]
    from tinygrad.uop.ops import ParamArg
    image = UOp(Ops.PARAM, (UOp.const(24),), ParamArg(0, dtypes.half, image=(2, 3)))
    rows = UOp.stack(image.index(0), image.index(1))
    type_verify(rows, spec_tensor)
    after = graph_rewrite(rows, mop_cleanup)
    type_verify(after, spec_tensor)
    assert rows.dtype == dtypes.float and after is (rows if Path.cwd().name in ("generated", "always") else image)
    return {"counts": dict(counts), "promotion": witness(), "image": [str(rows.dtype), str(after.dtype)]}


if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 and assertions")
    if sys.argv[1:] in (["--native"], ["--python"]):
        report = execute()
        if Path.cwd().name == "always":
            from windows_check import joint
            report["other_five"] = joint()
        print(json.dumps(report))
    else:
        from windows_lab import prepare_all
        cli = argparse.ArgumentParser()
        cli.add_argument("repo", type=Path)
        cli.add_argument("--save", type=Path, required=True)
        args = cli.parse_args()
        traces = {"executed_lines": reuse()}
        with TemporaryDirectory() as tmp:
            trees = prepare(args.repo.resolve(), Path(tmp))
            trees["joint"] = prepare_all(args.repo.resolve(), Path(tmp))
            stage(trees["joint"])
            for dev, mode in (("PYTHON", "--python"), ("CPU:LLVM", "--native")):
                traces[dev] = {k: run(tree, "lanes_check.py", mode, dev=dev) for k, tree in trees.items()}
                print(dev, "passed")
        args.save.write_text(json.dumps(traces, indent=2) + "\n")
