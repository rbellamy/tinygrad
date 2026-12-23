"""Paired ablations for RESHAPE. Unsafe controls exist only in memory on a known valid fixture."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import fmean, median, quantiles
import sys
import timeit
from types import FrameType, ModuleType
from typing import Any

from bench import CHAIN, SEED, machine
from generate import SPEC, build, generate
from run import run, source_digest

def schedule(long_batches: bool) -> tuple[dict[str, int], int]:
    return ({"compose": 6000, "shared": 620}, 12) if long_batches else ({"compose": 1000, "shared": 104}, 72)

BOOTSTRAPS = 10000
GUARD = "    if not (defined(inner1) and defined(root)):\n        return None\n"
PROOF = "    return (all_int(before) and all_int(after)) or proven(before, after)"
KEYS = ("handwritten", "unpruned", "optimized", "unpruned_off", "optimized_off", "optimized_reads")

def sources() -> dict[str, str]:
    text = SPEC.read_text()
    a, b = generate(text, eliminate_dead=False), generate(text)
    assert a.count(GUARD) == b.count(GUARD) == b.count(PROOF) == 1
    assert a != b and "v_a" in a and "v_a" not in b
    # No flag in the generator can disable validation. All controls preserve callback arguments.
    return {"unpruned": a, "optimized": b, "unpruned_off": a.replace(GUARD, ""),
            "optimized_off": b.replace(GUARD, ""), "optimized_reads": b.replace(PROOF, "    return True")}

def worker(seed: int, long_batches: bool) -> dict[str, Any]:
    import tinygrad
    from tinygrad.uop.uir import parse_uir
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import Ops, UOp, PatternMatcher, graph_rewrite
    from tinygrad.uop.upat import _get_code
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    batches, repeats = schedule(long_batches)
    rng = random.Random(seed)
    root = parse_uir(CHAIN)
    inner = root.src[0]
    assert (inner.src[0].shape, inner.shape, root.shape) == ((6,), (2, 3), (3, 2))
    shared = UOp.sink(root, inner)
    rules = mop_cleanup.patterns
    first, last = [i for i, (p, _) in enumerate(rules) if Ops.RESHAPE in p.op]
    assert last == first + 1
    matchers = {"handwritten": mop_cleanup}
    candidates = list(sources().items())
    rng.shuffle(candidates)
    for name, src in candidates:
        module = ModuleType(name)
        exec(compile(src, f"<{name}>", "exec"), module.__dict__)
        matchers[name] = PatternMatcher(rules[:first] + module.MOVEMENT_RULES + rules[last+1:])
    assert set(matchers) == set(KEYS)
    reduced = mop_cleanup.rewrite(root)
    assert reduced is not None and reduced.src == (inner.src[0], root.src[1])
    # Hold strong references to both outputs. All variants reuse the same hash-consed UOps.
    kept = graph_rewrite(shared, mop_cleanup)
    assert kept.src == (reduced, inner)
    code: dict[str, str] = {}
    timers: dict[str, dict[str, timeit.Timer]] = {"compose": {}, "shared": {}}
    for name, pm in matchers.items():
        assert pm.rewrite(root) is reduced and graph_rewrite(shared, pm) is kept
        p, fn, _ = pm.pdict[Ops.RESHAPE][0]
        assert fn.__name__ == "compiled_match"
        code[name] = _get_code(p, False)[0].split("\n", 1)[1]
        timers["compose"][name] = timeit.Timer(lambda pm=pm: pm.rewrite(root))
        timers["shared"][name] = timeit.Timer(lambda pm=pm: graph_rewrite(shared, pm))
    assert code["unpruned"] == code["unpruned_off"]
    assert code["optimized"] == code["optimized_off"] == code["optimized_reads"]
    assert "v_a=" not in code["optimized"] and "len(uop.src[0].src) == 2" in code["optimized"]
    raw: dict[str, list[dict[str, float]]] = {}
    metrics = list(batches)
    rng.shuffle(metrics)
    for metric in metrics:
        n = batches[metric]
        group = timers[metric]
        for t in group.values():
            t.timeit(500)
        raw[metric] = []
        for _ in range(repeats // 2):
            order = list(KEYS)
            rng.shuffle(order)
            for seq in (order, order[::-1]):
                raw[metric].append({name: group[name].timeit(n) * 1e9 / n for name in seq})
    # Count calls after timing. Never profile a timed iteration.
    profiles = {}
    for name, pm in matchers.items():
        counts: Counter[str] = Counter()
        def observe(frame: FrameType, event: str, result: Any) -> None:
            if event == "call" and (key := frame.f_code.co_name) in ("defined", "shape", "proven", "all_int", "infer_shape"):
                counts[key] += 1
        sys.setprofile(observe)
        try:
            assert pm.rewrite(root) is reduced
        finally:
            sys.setprofile(None)
        profiles[name] = dict(counts)
    assert profiles["optimized"] == profiles["unpruned"] == {"defined": 2, "shape": 4, "all_int": 4}
    assert profiles["optimized_reads"] == {"defined": 2, "shape": 4}
    assert profiles["handwritten"] == profiles["optimized_off"] == profiles["unpruned_off"] == {}
    return {"raw_ns": raw, "profiles": profiles, "matcher": code, "seed": seed}

def costs(avg: dict[str, float]) -> dict[str, float]:
    h, u, o, u0, o0, reads = (avg[k] for k in KEYS)
    return {**avg, "dead_saved_ns": u-o, "dead_saved_pct": 100*(u-o)/u, "dead_saved_off_ns": u0-o0,
            "unpruned_overhead_ns": u-h, "unpruned_guard_ns": u-u0, "unpruned_residual_ns": u0-h,
            "unpruned_guard_share_pct": 100*(u-u0)/(u-h),
            "overhead_ns": o-h, "guard_ns": o-o0, "residual_ns": o0-h,
            "guard_share_pct": 100*(o-o0)/(o-h), "guard_fraction_total_pct": 100*(o-o0)/o,
            "calls_and_reads_ns": reads-o0, "concrete_predicate_ns": o-reads,
            "concrete_predicate_share_of_guard_pct": 100*(o-reads)/(o-o0)}

def summarize(rows: list[dict[str, Any]], metric: str) -> dict[str, dict[str, float]]:
    # One estimate per process and variant. Resample whole processes so differences stay paired.
    medians = [[median(block[k] for block in r["raw_ns"][metric]) for k in KEYS] for r in rows]
    def estimate(sample: list[list[float]]) -> dict[str, float]:
        return costs(dict(zip(KEYS, map(fmean, zip(*sample)), strict=True)))
    point = estimate(medians)
    rng = random.Random(SEED)
    sims = [estimate(rng.choices(medians, k=len(rows))) for _ in range(BOOTSTRAPS)]
    intervals = {}
    for k, v in point.items():
        q = quantiles([s[k] for s in sims], n=40, method="inclusive")
        intervals[k] = {"estimate": v, "lo95": q[0], "hi95": q[-1]}
    return intervals

def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("--save", type=Path)
    cli.add_argument("--long-batches", action="store_true", help="use fewer, longer timing batches")
    cli.add_argument("--workers", type=int, default=32, help="sequential fresh interpreters")
    cli.add_argument("--cpu", type=int, help="pin to a logical CPU on Linux")
    args = cli.parse_args()
    if not __debug__ or args.workers < 2:
        cli.error("need assertions and at least two workers")
    repo = args.repo.resolve()
    build(verify=True)
    batches, repeats = schedule(args.long_batches)
    data = machine(args.cpu)
    data.update(source_sha256=source_digest(repo), chain=CHAIN, batches=batches, repeats=repeats,
                bootstrap_draws=BOOTSTRAPS, aggregation="mean of worker medians, paired process bootstrap")
    rows = []
    seed = SEED if args.long_batches else SEED + 10000
    data["worker_seed_start"] = seed
    for i in range(args.workers):
        row = run(repo, "guard_bench.py", "--worker", str(seed+i), str(int(args.long_batches)))
        for key in ("matcher", "profiles"):
            value = row.pop(key)
            assert data.setdefault(key, value) == value
        rows.append(row)
        print(f"Paired worker {i+1}/{args.workers}", file=sys.stderr, flush=True)
    data["rows"] = rows
    data["summary"] = {m: summarize(rows, m) for m in batches}
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n")
    for metric, figures in data["summary"].items():
        print(metric)
        for k, d in figures.items():
            print(f"{k:40s} {d['estimate']:10.2f}  [{d['lo95']:9.2f}, {d['hi95']:9.2f}]")

if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        print(json.dumps(worker(int(sys.argv[2]), bool(int(sys.argv[3])))))
    else:
        main()
