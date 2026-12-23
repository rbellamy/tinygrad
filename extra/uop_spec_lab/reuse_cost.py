"""Isolate the marginal cost of supplying an ownership map on stable graphs."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
from pathlib import Path
import random
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import process_time_ns
from typing import Any

from bench import SEED, machine
from reuse import prepare
from reuse_bench import CASES
from run import run

METHODS = ("bare", "scan", "order", "fused")

def worker() -> dict[str, Any]:
    import tinygrad
    from tinygrad.codegen.prepare import pm_disk_copy, pm_inline_calls, pm_views
    from tinygrad.uop.consumer import Consumers
    from tinygrad.uop.consumer_reuse import Handoff
    from tinygrad.uop.ops import RewriteContext, UOp
    from reuse_bench import graph
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    pm = pm_views + pm_inline_calls + pm_disk_copy
    ids = itertools.count(200000)
    rng = random.Random(SEED)

    def supply(g: UOp, method: str) -> dict[UOp, UOp | None] | None:
        ctx = RewriteContext(pm, None)
        parents: dict[UOp, UOp | None] | None = {g: None} if method == "fused" else None
        result = ctx.unified_rewrite(g, parents)
        if method == "bare":
            return None
        if method == "scan":
            state = Consumers(result, False)
        else:
            h = Handoff()
            h.publish(g, result, False, ctx.replace, parents)
            state = h.take(result, False)
        return state.owners if state.owners is not None else state.discover()

    gc.disable()
    records = {}
    for w in CASES:
        if w.sharing == "none":
            continue
        for method in METHODS:
            supply(graph(w, ids), method)
        permutations = list(itertools.permutations(METHODS)) * 2
        rng.shuffle(permutations)
        samples: dict[str, list[float]] = {k: [] for k in METHODS}
        for sequence in permutations:
            for method in sequence:
                graphs = [graph(w, ids) for _ in range(w.batch)]
                start = process_time_ns()
                maps = [supply(g, method) for g in graphs]
                ns = process_time_ns() - start
                samples[method].append(ns / (w.batch * w.width))
                if method != "bare":
                    for g, owners in zip(graphs, maps, strict=True):
                        expected = Consumers(g, False).discover()
                        assert owners is not None and expected and all(k in owners and owners[k] is v for k, v in expected.items())
                del maps, graphs
        delta = {k: median(x-y for x,y in zip(samples[k], samples["bare"], strict=True)) for k in METHODS[1:]}
        records[w.key] = {"sequences": permutations, "ns_per_chain": samples, "marginal_ns": delta,
                          "saved_vs_scan_ns": {k: median(x-y for x,y in zip(samples["scan"], samples[k], strict=True))
                                               for k in METHODS[2:]}}
        gc.collect()
    return records

if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 with assertions enabled")
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(worker()))
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("repo", type=Path)
        cli.add_argument("--save", type=Path, required=True)
        cli.add_argument("--cpu", type=int)
        args = cli.parse_args()
        data = machine(args.cpu)
        data.update(clock="process_time_ns", unit="ns per input chain", staged="fused")
        with TemporaryDirectory() as tmp:
            tree = prepare(args.repo.resolve(), Path(tmp))["fused"]
            data["cases"] = run(tree, "reuse_cost.py", "--worker")
        args.save.write_text(json.dumps(data, indent=2) + "\n")
