"""Untimed comparison with a fresh ownership scan and real tensor execution."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import FrameType
from typing import Any, Callable, TypeVar

from composition_check import digest
from reuse import KEYS, REUSE, prepare
from reuse_bench import CASES, check, exported, graph
from run import run, source_digest

T = TypeVar("T")

def observe(fn: Callable[[], T], policy: str) -> tuple[T, dict[str, Any]]:
    from tinygrad.uop.ops import Ops
    if policy != "handwritten":
        from tinygrad.uop import expand_generated, reshape_generated
    tracks = policy in (*REUSE, "incremental")
    if tracks:
        from tinygrad.uop.consumer import Consumers
        from tinygrad.uop.consumer_reuse import FromOrder

    counts: Counter[str] = Counter()
    passes: list[dict[str, Any]] = []
    def profile(frame: FrameType, event: str, result: Any) -> None:
        if frame.f_code.co_name == "finish" and frame.f_code.co_filename.endswith("/uop/consumer_delta.py"):
            index = frame.f_locals["self"]
            if event == "call":
                counts["union_nodes"] += len(index.owners)
            elif event == "return":
                counts["retired"] = counts["union_nodes"] - len(index.owners)
                # Check every vertex, including non-movement nodes and newly exposed inputs.
                reference = {result.sink: None}
                for parent in result.sink.toposort(enter_calls=result.enter_calls):
                    for child in parent.src if result.enter_calls else parent.src_without_body:
                        if reference.setdefault(child, parent) is not parent:
                            reference[child] = None
                assert index.owners == reference
        if event != "return":
            return
        code = frame.f_code
        if code.co_name == "graph_rewrite" and code.co_filename.endswith("/uop/ops.py"):
            loc = frame.f_locals
            if loc["name"] == "inline calls":
                order = loc["rewrite_ctx"].replace
                # Is there any nontrivial representative path left to compress?
                hops = sum(order.get(v) is not v for v in order.values())
                assert not hops
                passes.append({"in": len(loc["sink"].toposort()), "out": len(result.toposort()),
                               "changed": result is not loc["sink"], "entries": len(order),
                               "aliases": sum(k is not v for k, v in order.items()), "multi_hop": hops})
            elif loc["name"] == "earliest rewrites":
                passes[-1]["after"] = len(result.toposort())
        elif code.co_name == "take" and code.co_filename.endswith("/uop/consumer_reuse.py"):
            source = "parents" if result.owners is not None else "order" if isinstance(result, FromOrder) else "fallback"
            counts[source] += 1
            # The Python profiler suspends callbacks inside this observer. Reference scans stay outside all timings.
            expected = Consumers(result.sink, result.enter_calls).discover()
            actual = result.owners if result.owners is not None else result.discover()
            assert all(k in actual and actual[k] is v for k, v in expected.items())
            assert all(u in expected or u is result.sink for u in actual if u.op in (Ops.RESHAPE, Ops.EXPAND))
        elif code.co_name == "discover":
            if code.co_filename.endswith("/uop/consumer.py"):
                counts["full_scans"] += 1
            if code.co_filename.endswith("/uop/consumer_reuse.py"):
                counts["order_reads"] += 1
        elif code.co_name == "rewrite_compose":
            node = frame.f_locals["root"]
            mod = reshape_generated if node.op is Ops.RESHAPE else expand_generated
            if node.op is Ops.PERMUTE:
                from tinygrad.uop import permute_generated
                mod = permute_generated
            key = f"_{node.op.name.lower()}_valid"
            assert node.__dict__.get(key) is mod._PROVED
            assert frame.f_locals["inner1"].__dict__.get(key) is mod._PROVED
            if result is not None:
                assert result.__dict__.get(key) is mod._PROVED
            counts[node.op.name + ("_merged" if result is not None else "_skipped")] += 1

    sys.setprofile(profile)
    try:
        output = fn()
    finally:
        sys.setprofile(None)
    assert passes
    if tracks:
        assert counts["fallback"] == counts["full_scans"] == 0
        assert counts["parents"] + counts["order"] == len(passes)
        if policy == "incremental":
            assert counts["order_reads"] == 0 and counts["parents"] == len(passes) == 1
    return output, {"counts": dict(counts), "passes": passes}

def worker(policy: str) -> dict[str, Any]:
    import tinygrad
    from tinygrad import Tensor
    from tinygrad.codegen import to_program_cache
    from tinygrad.codegen.prepare import prepare_rangeify
    from tinygrad.uop.ops import Ops
    from tinygrad.uop.uir import render_uir
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    data = {}
    ids = itertools.count(10000)
    for work in CASES:
        before = graph(work, ids)
        after, trace = observe(lambda: prepare_rangeify(before), policy)
        check(work, before, after, policy)
        trace["output"] = after.key.hex()
        counts = Counter(trace["counts"])
        candidate = int(work.sharing != "none")
        if policy == "single":
            assert counts["full_scans"] == candidate
        if policy in REUSE:
            assert counts["order_reads"] == (candidate if policy == "order" else 0)
            assert counts["parents" if policy == "fused" else "order"] == 1
        data[work.key] = trace

    outputs, fn, bindings = exported(7, ramp=True)
    to_program_cache.clear()
    linear, trace = observe(lambda: Tensor.compile(fn), policy)
    if policy == "single" or policy in REUSE:
        for op in ("RESHAPE", "EXPAND"):
            assert trace["counts"][op + "_merged"] == trace["counts"][op + "_skipped"] == 4, trace
    Tensor.run(linear, bindings)
    values = [out.tolist() for out in outputs]
    assert [t.shape for t in outputs] == [(4, 2, 7), (2, 4, 7), (2, 7)]
    assert [x for row in values[0] for vec in row for x in vec] == [136+8*i+8*(i%7) for i in range(56)]
    assert [x for row in values[1] for vec in row for x in vec] == [28+4*i for i in range(56)]
    assert [x for vec in values[2] for x in vec] == [32+4*(i%7) for i in range(14)]
    programs = [u for u in linear.toposort(enter_calls=True) if u.op is Ops.PROGRAM]
    instructions = [render_uir(u, color=False) for p in programs for u in p.src if u.op is Ops.LINEAR]
    sources = [u.arg for p in programs for u in p.src if u.op is Ops.SOURCE]
    hashes = {"values": digest(json.dumps(values)), "export": digest(render_uir(fn, color=False)),
              "instructions": [digest(s) for s in instructions],
              "objects": [digest(u.arg) for p in programs for u in p.src if u.op is Ops.BINARY],
              "sources": [digest(s) for s in sources]}
    # Keep raw digests. Check the precise spelling difference observed between stock and guarded policies.
    if policy in ("single", *REUSE) and hashes["objects"] and any("loop_entry_0_0:" in s for s in sources):
        assert not any("loop_entry_0:" in s for s in sources if "loop_entry_0_0:" in s)
        trace["relabeled_sources"] = [digest(re.sub(r"(loop_(?:entry|latch|body|footer|exit)_0)_0\b", r"\1", s)) for s in sources]
        trace["relabeled_instructions"] = [digest(s.replace("slot=[0 0] axis=WEAK", "slot=0 axis=WEAK")) for s in instructions]
    assert programs and hashes["instructions"]
    return {"graphs": data, "compiled": trace, "sha256": hashes}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--save", required=True, type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    data: dict[str, Any] = {"source_sha256": source_digest(repo)}
    with TemporaryDirectory() as tmp:
        trees = prepare(repo, Path(tmp))
        for dev in ("PYTHON", "CPU:LLVM"):
            runs = {k: run(trees[k], "reuse_check.py", "--worker", k, dev=dev) for k in KEYS}
            for k, result in runs.items():
                stock = runs["handwritten"]["sha256"]
                raw = result["sha256"]
                if k in REUSE:
                    assert raw == runs["single"]["sha256"], (dev, k)
                if k == "always":
                    assert raw == stock, (dev, k)
                for key in stock:
                    if raw[key] != stock[key]:
                        assert dev == "CPU:LLVM" and key in ("sources", "instructions")
                        assert result["compiled"]["relabeled_" + key] == stock[key], (dev, k, key)
                if dev == "CPU:LLVM":
                    assert result["sha256"]["objects"] and result["sha256"]["sources"]
                if k in REUSE:
                    for key, graph_data in result["graphs"].items():
                        assert graph_data["output"] == runs["single"]["graphs"][key]["output"]
            data[dev] = runs
            print(dev, "passed", flush=True)
    assert source_digest(repo) == data["source_sha256"]
    args.save.write_text(json.dumps(data, indent=2) + "\n")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(sys.argv[2])))
    else:
        main()
