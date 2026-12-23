"""Untimed pass-level observations and end-to-end equality checks."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import FrameType
from typing import TYPE_CHECKING, Any

from composition import CASES, label, merges, prepare, tensor_case
from run import run, source_digest

if TYPE_CHECKING:
    from tinygrad.uop.ops import UOp

def digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()

def inventory(sink: UOp) -> dict[str, int]:
    from tinygrad.uop.ops import Ops
    nodes = sink.toposort()
    return {"nodes": len(nodes), "edges": sum(len(u.src_without_body) for u in nodes),
            "pairs": sum(u.op in (Ops.RESHAPE, Ops.EXPAND) and u.src[0].op == u.op for u in nodes),
            **{op.name: sum(u.op is op for u in nodes) for op in (Ops.RESHAPE, Ops.EXPAND, Ops.STACK)}}

def observe_case(policy: str, op: str, shared: bool, n: int, wide: bool) -> dict[str, Any]:
    from tinygrad import Tensor
    from tinygrad.codegen import to_program_cache
    from tinygrad.uop.ops import Ops, PatternMatcher
    from tinygrad.uop.uir import render_uir
    def fixture(size: int):
        if not wide:
            return tensor_case(op, shared, size)
        assert op == "expand"
        inner = Tensor(list(range(size))).realize().expand(2, 3, size)
        outer = inner.expand(4, 5, 2, 3, size)
        outputs = [(outer + 10).contiguous()]
        if shared:
            outputs.append((inner + 20).contiguous())
        return outputs, *outputs[0].export(*outputs[1:])

    # Prime compiler machinery on a different graph, then force code generation.
    Tensor.compile(fixture(n+8)[1])
    outputs, fn, bindings = fixture(n)
    to_program_cache.clear()
    early: dict[str, Any] = {}
    scans: list[int] = []
    decisions: list[bool] = []
    later: Counter[str] = Counter()
    matcher = PatternMatcher.rewrite.__code__

    def profile(frame: FrameType, event: str, result: Any) -> None:
        if event != "return":
            return
        code = frame.f_code
        if code.co_name == "rewrite_compose" and frame.f_locals["root"].op.name == op.upper():
            decisions.append(result is not None)
        elif code.co_name == "discover" and code.co_filename.endswith("/uop/consumer.py"):
            scans.append(len(frame.f_locals["self"].sink.toposort()))
        elif code.co_name == "graph_rewrite" and code.co_filename.endswith("/uop/ops.py"):
            context = frame.f_locals
            if context["name"] == "earliest rewrites":
                assert not early
                early.update(before=inventory(context["sink"]), after=inventory(result))
            elif early:
                later["rewrite_calls"] += 1
                later["replacement_entries"] += len(context["rewrite_ctx"].replace)
        elif early and code is matcher:
            later["matcher_calls"] += 1

    sys.setprofile(profile)
    try:
        linear = Tensor.compile(fn)
    finally:
        sys.setprofile(None)
    combined = merges(policy, op, shared)
    assert early["before"]["pairs"] == 1 and early["after"]["pairs"] == int(not combined), (policy, op, early)
    if policy == "single":
        assert decisions == [not shared] and scans == [early["before"]["nodes"]], (op, decisions, scans)
    elif policy != "handwritten":
        assert decisions == ([True] if combined else [])
    assert later["matcher_calls"] and later["replacement_entries"]
    Tensor.run(linear, bindings)
    values = [out.tolist() for out in outputs]
    if op == "reshape":
        expected = [[[10+2*i, 11+2*i] for i in range(n)], [list(range(20, 20+n)), list(range(20+n, 20+2*n))]]
    elif wide:
        expected = [[[[[list(range(10, 10+n))]*3]*2]*5]*4, [[list(range(20, 20+n))]*3]*2]
    else:
        expected = [[[list(range(10, 10+n))]*2]*4, [list(range(20, 20+n))]*2]
    assert values == expected[:len(outputs)]
    programs = [u for u in linear.toposort(enter_calls=True) if u.op is Ops.PROGRAM]
    instructions = [u for p in programs for u in p.src if u.op is Ops.LINEAR]
    assert programs and instructions
    fingerprints = {"values": digest(json.dumps(values)), "export": digest(render_uir(fn, color=False)),
                    "instructions": [digest(render_uir(u, color=False)) for u in instructions],
                    "binaries": [digest(u.arg) for p in programs for u in p.src if u.op is Ops.BINARY],
                    "sources": [digest(u.arg) for p in programs for u in p.src if u.op is Ops.SOURCE]}
    return {"early": early, "generated_decisions": decisions, "scan_sizes": scans, "later": dict(later),
            "programs": len(programs), "instructions": [len(u.src) for u in instructions], "sha256": fingerprints}

def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("--save", type=Path, required=True)
    args = cli.parse_args()
    repo = args.repo.resolve()
    trace: dict[str, Any] = {"source_sha256": source_digest(repo), "n": 3}
    with TemporaryDirectory() as tmp:
        trees = prepare(repo, Path(tmp))
        for dev in ("PYTHON", "CPU:LLVM"):
            # Isolate matcher warmup per workload. Earlier shapes can otherwise prime different later passes.
            runs = {k: {label(op, shared) + ("_wide" if wide else ""):
                        run(tree, "composition_check.py", "--worker", k, str(trace["n"]), op, str(int(shared)), str(int(wide)), dev=dev)
                        for op, shared in CASES for wide in ([False, True] if op == "expand" else [False])}
                    for k, tree in trees.items()}
            for k, cases in runs.items():
                for name, case in cases.items():
                    assert case["sha256"] == runs["handwritten"][name]["sha256"], (dev, k, name)
                    if dev == "CPU:LLVM":
                        assert case["sha256"]["binaries"] and case["sha256"]["sources"]
            trace[dev] = runs
            print(dev, "passed", flush=True)
    assert trace["source_sha256"] == source_digest(repo)
    args.save.write_text(json.dumps(trace, indent=2) + "\n")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:2] == ["--worker"]:
        import tinygrad
        assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
        key, n, op, shared, wide = sys.argv[2:]
        print(json.dumps(observe_case(key, op, bool(int(shared)), int(n), bool(int(wide)))))
    else:
        main()
