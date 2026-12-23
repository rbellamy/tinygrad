"""Measure the inlining pass plus its consumer map on the same staged implementation."""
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
from incremental import prepare
from mutation_bench import Case, WIDTH, graph
from run import run

METHODS = ("bare", "scan", "order", "incremental")

def worker() -> dict[str, Any]:
    import tinygrad
    from tinygrad.codegen.prepare import pm_views, pm_inline_calls, pm_disk_copy
    from tinygrad.uop.consumer import Consumers
    from tinygrad.uop.consumer_delta import ParentIndex
    from tinygrad.uop.consumer_reuse import Handoff
    from tinygrad.uop.ops import RewriteContext, UOp
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    pm = pm_views + pm_inline_calls + pm_disk_copy
    ids = itertools.count(300000)
    rng = random.Random(SEED)

    def produce(root: UOp, mode: str) -> tuple[UOp, dict[UOp, UOp | None] | None]:
        ctx = RewriteContext(pm, None)
        index = ParentIndex(root) if mode == "incremental" else None
        result = ctx.unified_rewrite(root, index)
        if mode == "bare":
            return result, None
        if mode == "scan":
            state = Consumers(result, False)
        else:
            handoff = Handoff()
            if index is None:
                handoff.publish(root, result, False, ctx.replace)
            else:
                handoff.pending = index.finish(result, False)
            state = handoff.take(result, False)
        return result, state.owners if state.owners is not None else state.discover()

    records = {}
    gc.disable()
    for n in (0, 1, 3, 6, 9, 12):
        case = Case("mixed", n)
        for mode in METHODS:
            produce(graph(case, ids), mode)
        sequences = list(itertools.permutations(METHODS))*2
        rng.shuffle(sequences)
        times: dict[str, list[int]] = {mode: [] for mode in METHODS}
        for sequence in sequences:
            for mode in sequence:
                root = graph(case, ids)
                start = process_time_ns()
                output, owners = produce(root, mode)
                times[mode].append(process_time_ns() - start)
                assert (root is not output) == (n > 0)
                if mode != "bare":
                    reference = Consumers(output, False).discover()
                    assert owners is not None and reference and all(k in owners and owners[k] is v for k,v in reference.items())
                    del reference
                del root, output, owners
        def difference(a: str, b: str) -> float:
            return median(x-y for x,y in zip(times[a], times[b], strict=True))
        records[case.key] = {"sequences": sequences, "ns": times,
                             "added_ns": {k: difference(k, "bare") for k in METHODS[1:]},
                             "saved_ns": {k: difference(k, "incremental") for k in ("scan", "order")}}
        gc.collect()
    return records

if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 with assertions")
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(worker()))
    else:
        cli = argparse.ArgumentParser(description=__doc__)
        cli.add_argument("repo", type=Path)
        cli.add_argument("--cpu", type=int)
        cli.add_argument("--save", type=Path, required=True)
        args = cli.parse_args()
        data = machine(args.cpu)
        data.update(clock="process_time_ns", unit="ns per graph", chains=WIDTH, staged="incremental")
        with TemporaryDirectory() as tmp:
            tree = prepare(args.repo.resolve(), Path(tmp))["incremental"]
            data["cases"] = run(tree, "mutation_cost.py", "--worker")
        args.save.write_text(json.dumps(data, indent=2) + "\n")
