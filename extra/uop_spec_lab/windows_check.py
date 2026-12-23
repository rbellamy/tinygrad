"""Execute the timed export family and check nested windows against independent data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import FrameType
from typing import Any

from generate import HERE, WINDOWS, generate
from run import run
from windows_bench import exported
from windows_lab import prepare, prepare_all

def reuse() -> dict[str, Any]:
    """Measure distinct executed lines after import, with the same renderer and warm caches."""
    files = ("generate.py", "verification.py")
    paths = {str(HERE / f): f for f in files}
    sources = [(HERE / "spec" / f"{op.lower()}.tspec").read_text() for op in WINDOWS]
    def build(source: str) -> str:
        return generate(source, strategy="transitive", backend="verified")
    originals = list(map(build, sources))
    def visited(i: int) -> set[tuple[str, int]]:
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
            assert build(sources[i]) == originals[i]
        finally:
            sys.settrace(old)
        return seen
    a, b = visited(0), visited(1)
    stats = {}
    for f in files:
        def count(lines: set[tuple[str, int]]) -> int:
            return sum(path == f for path, _ in lines)
        assert count(a & b) > 0
        stats[f] = {"shared": count(a & b), "pad_only": count(a-b), "shrink_only": count(b-a)}
    return stats

def joint() -> dict[str, Any]:
    from tinygrad.tensor import Tensor
    from tinygrad.uop import GroupOp
    x = Tensor([1, 2, 3, 4, 5, 6]).realize().reshape(2, 3).expand(2, 2, 3)
    y = x.permute(1, 2, 0).pad((1, 2)).shrink((None, None, (1, 4)))
    assert y.shape == (2, 3, 3)
    views = [u for u in y.uop.toposort() if u.op in GroupOp.Movement]
    assert {u.op for u in views} == GroupOp.Movement
    for view in views:
        op = view.op.name.lower()
        mod = sys.modules[f"tinygrad.uop.{op}_generated"]
        assert view.__dict__[f"_{op}_valid"] is mod._PROVED
    expected = [[[i, i, 0] for i in row] for row in ((1, 2, 3), (4, 5, 6))]
    assert y.contiguous().tolist() == expected
    return {"certified": [view.op.name for view in views], "elements": 18}

def execute() -> dict[str, Any]:
    from tinygrad.tensor import Tensor
    from tinygrad.uop import Ops
    policy = Path.cwd().name
    traces = {}
    for op in WINDOWS:
        n = 17
        a, b, fn, bindings = exported(op, n)
        hits = 0
        def observe(frame: FrameType, event: str, result: Any) -> None:
            nonlocal hits
            if event == "return" and frame.f_code.co_name == "rewrite_compose" and result is not None:
                hits += 1
        sys.setprofile(observe)
        try:
            linear = Tensor.compile(fn)
        finally:
            sys.setprofile(None)
        assert hits == int(policy == "both" or (policy == "matched" and op == "SHRINK")), (policy, op, hits)
        Tensor.run(linear, bindings)
        x = list(range(n))
        outer, inner = ([0]*4+x+[0]*3, [0]+x+[0]*2) if op == "PAD" else (x[3:-2], x[1:-1])
        assert a.tolist() == [v+10 for v in outer] and b.tolist() == [v+20 for v in inner]
        programs = [u for u in linear.toposort(enter_calls=True) if u.op is Ops.PROGRAM]
        assert programs
        traces[op] = {"merges": hits, "elements": len(outer)+len(inner), "programs": len(programs),
                      "binaries": [hashlib.sha256(u.arg).hexdigest() for p in programs for u in p.src if u.op is Ops.BINARY]}

    # Only one direction is an inverse. Cropping away real values is lossy.
    data = [[1, 2, 3], [4, 5, 6]]
    t = Tensor(data).realize()
    frame = t.pad(((1, 2), (2, 1)), value=9)
    assert frame.shrink(((1, 3), (2, 5))).tolist() == data
    assert t.shrink((None, (1, 3))).pad((1, 0)).tolist() == [[0, 2, 3], [0, 5, 6]]
    assert t.pad((-1, 2), value=8).tolist() == [[2, 3, 8, 8], [5, 6, 8, 8]]
    assert t.pad((1, 1), value=9).pad((2, 1), value=7).tolist() == [[7, 7, 9]+row+[9, 7] for row in data]
    assert t.shrink((None, (3, 3))).shape == (2, 0)
    assert t.shrink((None, (0, 0))).pad((1, 2), value=5).tolist() == [[5, 5, 5], [5, 5, 5]]
    return traces

if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 with assertions")
    if sys.argv[1:] == ["--joint"]:
        print(json.dumps(joint()))
    elif sys.argv[1:] == ["--execute"]:
        print(json.dumps(execute()))
    else:
        cli = argparse.ArgumentParser()
        cli.add_argument("repo", type=Path)
        cli.add_argument("--save", required=True, type=Path)
        args = cli.parse_args()
        traces = {"executed_lines": reuse()}
        with TemporaryDirectory() as tmp:
            trees = prepare(args.repo.resolve(), Path(tmp))
            all_ops = prepare_all(args.repo.resolve(), Path(tmp))
            for dev in ("PYTHON", "CPU:LLVM"):
                traces[dev] = {k: run(tree, "windows_check.py", "--execute", dev=dev) for k, tree in trees.items()}
                traces[dev]["joint"] = run(all_ops, "windows_check.py", "--joint", dev=dev)
                print(dev, "passed")
        args.save.write_text(json.dumps(traces, indent=2) + "\n")
