"""Three integrated versions, each measured in its own Python interpreter."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import timeit
from typing import Any

from generate import OUTPUT, SPEC, build
from integrate import REV, install
from run import run, source_digest

CHAIN = "%x = [1 2 3 4 5 6]\n%a = reshape %x [2 3]\n%b = reshape %a [3 2]"
BATCHES = {"structure": 25000, "compose": 6500, "shared": 750}
REPEATS = 7
SEED = 542019

def machine(cpu: int | None) -> dict[str, Any]:
    if cpu is not None:
        os.sched_setaffinity(0, {cpu})
        assert os.sched_getaffinity(0) == {cpu}
    info = Path("/proc/cpuinfo")
    model = next((line.split(":", 1)[1].strip() for line in info.read_text().splitlines()
                  if line.startswith("model name")), "") if info.is_file() else platform.processor()
    return {"target": REV, "platform": platform.machine(), "python": platform.python_version(),
            "model": model, "affinity": cpu, "clock": "wall, perf_counter", "seed": SEED,
            "env": {"DEV": "PYTHON", "SPEC": 1, "UPAT_COMPILE": 1, "PYTHONHASHSEED": 0}}

def measure(split_first: bool) -> dict[str, Any]:
    import tinygrad
    from tinygrad.uop.uir import parse_uir
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import Ops, UOp, graph_rewrite
    from tinygrad.uop.spec import spec_tensor
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    root = parse_uir(CHAIN)
    if split_first:
        # Replicate the three steps inside lazy_compile separately, without timing dispatch.
        p, fn = next((p, f) for p, f in mop_cleanup.patterns if Ops.RESHAPE in p.op)
        assert "tinygrad.uop.upat" not in sys.modules
        assert all("_shape" not in n.__dict__ for n in (root, root.src[0], root.src[0].src[0]))
        start = perf_counter_ns()
        from tinygrad.uop.upat import upat_compile
        imported = perf_counter_ns()
        match = upat_compile(p, fn)
        compiled = perf_counter_ns()
        reduced = match(root, None)
        finished = perf_counter_ns()
        assert reduced is not None and reduced.src == (root.src[0].src[0], root.src[1])
        assert mop_cleanup.rewrite(root) is reduced
        return {"import": [imported-start], "compile": [compiled-imported],
                "first_direct_call": [finished-compiled], "total": [finished-start]}
    start = perf_counter_ns()
    reduced = mop_cleanup.rewrite(root)
    cold = perf_counter_ns() - start
    assert reduced is not None and reduced.src == (root.src[0].src[0], root.src[1])
    assert mop_cleanup.pdict[Ops.RESHAPE][0][1].__name__ == "compiled_match"
    shared = UOp.sink(root, root.src[0])
    kept = graph_rewrite(shared, mop_cleanup)
    assert kept.src == (reduced, root.src[0])
    assert spec_tensor.rewrite(root) is True
    assert root.shape == (3, 2) and root.src[0].shape == (2, 3)
    out: dict[str, list[float]] = {"first_match": [cold]}
    for key, fn in [("structure", lambda: spec_tensor.rewrite(root)), ("compose", lambda: mop_cleanup.rewrite(root)),
                    ("shared", lambda: graph_rewrite(shared, mop_cleanup))]:
        timer = timeit.Timer(fn)
        timer.timeit(100)
        n = BATCHES[key]
        out[key] = [t * 1e9 / n for t in timer.repeat(REPEATS, n)]
    return out

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--split-first", action="store_true", help="separate lazy import, matcher compilation and first direct call")
    parser.add_argument("--cpu", type=int, help="pin to a logical CPU on Linux")
    parser.add_argument("--cycles", type=int, default=2, help="each cycle visits all six version orders")
    args = parser.parse_args()
    if args.cycles < 1 or not __debug__:
        parser.error("need positive cycles and assertions enabled")
    repo = args.repo.resolve()
    build(verify=True)
    results = machine(args.cpu)
    results.update(source_sha256=source_digest(repo), batches={} if args.split_first else BATCHES,
                   repeats=1 if args.split_first else REPEATS, chain=CHAIN)
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        previous = base / "previous.py"
        build(SPEC, previous, eliminate_dead=False)
        assert previous.read_bytes() != OUTPUT.read_bytes()
        results["module_sha256"] = {k: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for k, p in (("unpruned", previous), ("optimized", OUTPUT))}
        trees = {"handwritten": base / "hand", "unpruned": base / "five", "optimized": base / "four"}
        # PYTHONDONTWRITEBYTECODE prevents writes but still permits reads. Stage all trees alike.
        shutil.copytree(repo / "tinygrad", trees["handwritten"] / "tinygrad",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        install(repo, trees["unpruned"], previous)
        install(repo, trees["optimized"], OUTPUT)
        for tree in trees.values():
            assert not any(tree.rglob("*.pyc"))
            assert (repo / "tinygrad/uop/upat.py").read_bytes() == (tree / "tinygrad/uop/upat.py").read_bytes()
        results["tinygrad_bytecode"] = "no pyc files in any tree, writes disabled"
        orders = list(itertools.permutations(trees)) * args.cycles
        random.Random(SEED).shuffle(orders)
        raw = []
        worker = "--split-worker" if args.split_first else "--worker"
        for i, order in enumerate(orders):
            raw.append({k: run(trees[k], "bench.py", worker) for k in order})
            print(f"Integrated round {i + 1}/{len(orders)}", file=sys.stderr, flush=True)
    assert results["source_sha256"] == source_digest(repo)
    results["raw_ns"] = raw
    results["medians_ns"] = {k: {m: statistics.median(statistics.median(r[k][m]) for r in raw)
                                  for m in raw[0][k]} for k in trees}
    print(json.dumps(results["medians_ns"], indent=2))
    if args.save:
        args.save.write_text(json.dumps(results, indent=2) + "\n")

if __name__ == "__main__":
    if sys.argv[1:] in (["--worker"], ["--split-worker"]):
        print(json.dumps(measure(sys.argv[1] == "--split-worker")))
    else:
        main()
