"""Benchmark verification strategies or matcher backends in isolated interpreters."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import itertools
import json
from pathlib import Path
import random
import shutil
from statistics import median, quantiles
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import timeit
from types import FrameType
from typing import Any

from bench import CHAIN, SEED, machine
from generate import HERE, OUTPUT, SPEC, STRATEGIES, build
from integrate import install
from run import run, source_digest

KEYS = ("handwritten", *STRATEGIES)
BACKENDS = ("handwritten", "upat", "uop")
# Repeat the verified module with the original integration hook to isolate its cost.
VERIFICATION = (*BACKENDS, "original_hook", "verified")
WARM = {"local": 5800, "shared": 510}
EXTRA = {"miss": 5800, "unknown": 3000, "structure": 12000}
FRESH = {"infer": 300, "infer_local": 300, "fresh_shared": 190, "fresh_targets": 160, "infer_result": 230}
REPEATS = 9
DRAWS = 10000

def prepare(repo: Path, base: Path, backends: bool = False, verification: bool = False) -> dict[str, Path]:
    trees = {k: base / k for k in (VERIFICATION if verification else BACKENDS if backends else KEYS)}
    shutil.copytree(repo / "tinygrad", trees["handwritten"] / "tinygrad",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for k in trees:
        if k == "handwritten":
            continue
        mode = "transitive" if backends or verification else k
        backend = "verified" if k in ("original_hook", "verified") else "uop" if k == "uop" else "upat"
        suffix = "" if backend == "upat" else f"_{backend}"
        output = OUTPUT if mode == "independent" else HERE / "generated" / f"reshape_{mode}{suffix}.py"
        build(SPEC, output, verify=True, strategy=mode, backend=backend)
        patch = install(repo, trees[k], output, original_hook=k == "original_hook")
        diff = "integration-facts.diff" if mode in ("facts", "transitive") else "integration.diff"
        if k == "verified":
            diff = "integration-verified.diff"
        elif backend == "uop":
            diff = "integration-uop.diff"
        assert patch == (HERE / "integration" / diff).read_text()
    for tree in trees.values():
        assert not any(tree.rglob("*.pyc"))
    return trees

def many_chains() -> int:
    from tinygrad import Tensor
    inputs = [Tensor([i+j for j in range(6)]).realize() for i in range(16)]
    out = sum(x.reshape(2, 3).reshape(3, 2) for x in inputs).contiguous()
    fn, bindings = out.export()
    start = perf_counter_ns()
    linear = Tensor.compile(fn)
    elapsed = perf_counter_ns() - start
    Tensor.run(linear, bindings)
    assert out.tolist() == [[120, 136], [152, 168], [184, 200]]
    return elapsed

def first_use() -> dict[str, Any]:
    """One isolated call. Do not import tinygrad, construct matchers or run graph tests beforehand."""
    assert "tinygrad" not in sys.modules
    start = perf_counter_ns()
    import tinygrad
    from tinygrad import Tensor
    imported = perf_counter_ns()
    a = Tensor([1, 2, 3, 4, 5, 6]).realize()
    out = (a.reshape(2, 3).reshape(3, 2) + 10).contiguous()
    fn, ext = out.export()
    exported = perf_counter_ns()
    linear = Tensor.compile(fn)
    finished = perf_counter_ns()
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    Tensor.run(linear, ext)
    assert out.tolist() == [[11, 12], [13, 14], [15, 16]]
    return {"ns": {"import": [imported-start], "setup_export": [exported-imported],
                   "first_compile": [finished-exported], "import_through_compile": [finished-start]}}

def worker(key: str, seed: int, backends: bool = False) -> dict[str, Any]:
    import tinygrad
    from tinygrad import Tensor
    from tinygrad.uop.uir import parse_uir
    from tinygrad.uop.movement import mop_cleanup as pm
    from tinygrad.uop.ops import Ops, UOp, graph_rewrite, shape_to_shape_arg
    from tinygrad.uop.spec import spec_tensor
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    warm = WARM | EXTRA if backends else WARM
    once = {}
    if backends:
        from tinygrad.uop.upat import upat_compile
        rules = [(p, f) for group in (pm, spec_tensor) for p, f in group.patterns if Ops.RESHAPE in p.op]
        assert len(rules) == 3 and all(hasattr(p, "lower_predicate") == (key == "uop") for p, _ in rules)
        before = upat_compile.cache_info().misses
        start = perf_counter_ns()
        matchers = [upat_compile(p, f) for p, f in rules]
        once["build_rules"] = [perf_counter_ns() - start]
        assert upat_compile.cache_info().misses == before + 3
    root = parse_uir(CHAIN)
    inner = root.src[0]
    x = inner.src[0]
    assert root.shape == (3, 2) and inner.shape == (2, 3) and x.shape == (6,)
    assert spec_tensor.rewrite(root) is True
    if key in ("facts", "transitive", *VERIFICATION[1:]):
        from tinygrad.uop.reshape_generated import _PROVED
        assert all(n.__dict__["_reshape_valid"] is _PROVED for n in (inner, root))
    else:
        assert all("_reshape_valid" not in n.__dict__ for n in (inner, root))
    reduced = pm.rewrite(root)
    assert reduced is not None and reduced.src == (x, root.src[1])
    assert pm.pdict[Ops.RESHAPE][0][1].__name__ == "compiled_match"
    shared = UOp.sink(root, inner)
    kept = graph_rewrite(shared, pm)
    assert kept.src == (reduced, inner)
    timers = {"local": timeit.Timer(lambda: pm.rewrite(root)),
              "shared": timeit.Timer(lambda: graph_rewrite(shared, pm))}
    if backends:
        assert pm.pdict[Ops.RESHAPE][0][1] is matchers[0]
        assert pm.rewrite(inner) is None  # a single nonidentity reshape
        n = UOp.variable("n_bench", 1, 8)
        symbolic = inner.replace(src=(x, shape_to_shape_arg((n,))))
        unresolved = root.replace(src=(symbolic, root.src[1]))
        assert (pm.rewrite(unresolved) is None) == (key != "handwritten")
        timers.update(miss=timeit.Timer(lambda: pm.rewrite(inner)),
                      unknown=timeit.Timer(lambda: pm.rewrite(unresolved)),
                      structure=timeit.Timer(lambda: spec_tensor.rewrite(root)))
    ids = itertools.count(1000)
    def fixture() -> UOp:
        # Distinct inputs defeat UOp interning even if earlier results are retained.
        src = x.replace(src=x.src[:-1] + (x.src[-1].replace(arg=next(ids)),))
        assert src.shape == (6,)
        a = inner.replace(src=(src, inner.src[1]))
        b = root.replace(src=(a, root.src[1]))
        assert all("_shape" not in u.__dict__ and "_reshape_valid" not in u.__dict__ for u in (a, b))
        return b

    def distinct_targets() -> UOp:
        # Fresh cardinality, input, shape operands and views, without allocating physical tensors.
        n = 100000 + next(ids)
        src = UOp(Ops.EXPAND, (UOp.const(1), shape_to_shape_arg((2*n,))))
        a = UOp(Ops.RESHAPE, (src, shape_to_shape_arg((n, 2))))
        b = UOp(Ops.RESHAPE, (a, shape_to_shape_arg((2, n))))
        assert all("_shape" not in u.__dict__ and "_reshape_valid" not in u.__dict__
                   for u in (src, src.src[1], a, a.src[1], b, b.src[1]))
        return b

    def fresh(metric: str, n: int) -> float:
        make = distinct_targets if metric == "fresh_targets" else fixture
        roots = [make() for _ in range(n)]
        if metric in ("fresh_shared", "fresh_targets"):
            sinks = [UOp.sink(r, r.src[0]) for r in roots]
            start = perf_counter_ns()
            result = [graph_rewrite(s, pm) for s in sinks]
            elapsed = perf_counter_ns() - start
            assert all(y.src[1] is r.src[0] and y.src[0].src == (r.src[0].src[0], r.src[1])
                       for r, y in zip(roots, result))
            assert all(y.src[0].shape == r.marg for r, y in zip(roots, result))
        elif metric == "infer_result":
            start = perf_counter_ns()
            consumed = [(r.shape, pm.rewrite(r).shape) for r in roots]
            elapsed = perf_counter_ns() - start
            assert all(a == b == (3, 2) for a, b in consumed)
        elif metric == "infer_local":
            start = perf_counter_ns()
            pairs = [(r.shape, pm.rewrite(r)) for r in roots]
            elapsed = perf_counter_ns() - start
            assert all(shape == (3, 2) and y is not None and y.src == (r.src[0].src[0], r.src[1])
                       for r, (shape, y) in zip(roots, pairs))
        else:
            assert metric == "infer"
            start = perf_counter_ns()
            shapes = [r.shape for r in roots]
            elapsed = perf_counter_ns() - start
            assert all(s == (3, 2) for s in shapes)
        return elapsed / n

    rng = random.Random(seed)
    samples: dict[str, list[float]] = {k: [] for k in (*warm, *FRESH)}
    gc.collect()
    gc.disable()
    try:
        for t in timers.values():
            t.timeit(200)
        for metric in FRESH:
            fresh(metric, 50)
        for _ in range(REPEATS):
            order = list(samples)
            rng.shuffle(order)
            for k in order:
                samples[k].append(timers[k].timeit(warm[k]) * 1e9 / warm[k] if k in warm else fresh(k, FRESH[k]))
    finally:
        gc.enable()

    # One real Tensor.compile call per worker. Keep build, export, execution and profiling outside.
    a = Tensor([1, 2, 3, 4, 5, 6]).realize()
    out = (a.reshape(2, 3).reshape(3, 2) + 10).contiguous()
    fn, ext = out.export()
    start = perf_counter_ns()
    linear = Tensor.compile(fn)
    samples["tensor_compile"] = [perf_counter_ns() - start]
    Tensor.run(linear, ext)
    assert out.tolist() == [[11, 12], [13, 14], [15, 16]]
    if backends:
        samples.update(once)
        samples["tensor_16"] = [many_chains()]
    counts: Counter[str] = Counter()
    def observe(frame: FrameType, event: str, result: Any) -> None:
        if event == "call" and (name := frame.f_code.co_name) in (
            "shape", "all_int", "defined", "proven", "infer_shape", "infer_node", "_certify", "rewrite_compose"):
            counts[name] += 1
    sys.setprofile(observe)
    try:
        assert pm.rewrite(root) is reduced
    finally:
        sys.setprofile(None)
    expected = dict.fromkeys((*KEYS, *VERIFICATION), (0, 0)) | {"independent": (4, 4), "cse": (3, 3)}
    assert (counts["shape"], counts["all_int"]) == expected[key] and counts["rewrite_compose"] == int(key != "handwritten")
    assert not counts["proven"] and not counts["_certify"]
    return {"ns": samples, "warm_profile": dict(counts)}

def orders(cycles: int, backends: bool = False, verification: bool = False, *, configurations: tuple[str, ...] = ()) -> list[list[str]]:
    # A balanced Latin square, with randomized labels and row order per cycle.
    rng = random.Random(SEED)
    out = []
    for _ in range(cycles):
        labels = list(configurations or (VERIFICATION if verification else BACKENDS if backends else KEYS))
        rng.shuffle(labels)
        if len(labels) == 3:
            rows = [list(p) for p in itertools.permutations(labels)]
        else:
            # The odd-size Williams design pairs each sequence with its reverse.
            assert len(labels) == 5
            rows = [[labels[(i+j) % 5] for j in (0, 1, 4, 2, 3)] for i in range(5)]
            rows.extend([r[::-1] for r in rows])
        rng.shuffle(rows)
        out.extend(rows)
    return out

def summarize(rows: list[dict[str, Any]], backends: bool = False, verification: bool = False, *,
              configurations: tuple[str, ...] = ()) -> dict[str, Any]:
    summary = {}
    keys = BACKENDS if backends else KEYS
    refs = ("handwritten", "upat") if backends else ("handwritten", "independent", "facts")
    if verification:
        keys, refs = VERIFICATION, VERIFICATION[:-1]
    if configurations:
        keys, refs = configurations, configurations[:-1]
    for metric in rows[0]["handwritten"]["ns"]:
        values = {k: [median(r[k]["ns"][metric]) for r in rows] for k in keys}
        rng = random.Random(SEED)
        def relative(xs: list[float], ys: list[float]) -> list[float]:
            paired = [100 * (x / y - 1) for x, y in zip(xs, ys)]
            sims = [median(rng.choices(paired, k=len(paired))) for _ in range(DRAWS)]
            q = quantiles(sims, n=40, method="inclusive")
            return [median(paired), q[0], q[-1]]
        summary[metric] = {k: {"median_ns": median(values[k]),
                               **{f"vs_{'hand' if ref == 'handwritten' else ref}_pct": relative(values[k], values[ref])
                                  for ref in refs}} for k in keys}
    return summary

def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("--cpu", type=int)
    cli.add_argument("--cycles", type=int, default=2)
    cli.add_argument("--save", type=Path)
    cli.add_argument("--backends", action="store_true", help="compare handwritten, generated UPat and direct UOp with transitive proofs")
    cli.add_argument("--verification", action="store_true", help="also compare UOp verification with the original and optimized hooks")
    cli.add_argument("--first-use", action="store_true", help="run the backend comparison with a fresh, unprimed Tensor.compile per worker")
    args = cli.parse_args()
    if args.first_use or args.verification:
        args.backends = True
    if sys.version_info[:2] != (3, 11):
        cli.error("Use Python 3.11 to reproduce the comparison")
    if not __debug__ or args.cycles < 1:
        cli.error("enable assertions and provide a positive cycle count")
    repo = args.repo.resolve()
    data = machine(args.cpu)
    data.update(chain=CHAIN, source_sha256=source_digest(repo), repeats=REPEATS, fresh=FRESH, warm=WARM | EXTRA if args.backends else WARM,
                draws=DRAWS, units="ns per operation", comparison="paired median percent change, 95% percentile interval")
    if args.first_use:
        data.update(first_use=True, repeats=1, fresh={}, warm={})
    rows = []
    with TemporaryDirectory() as tmp:
        trees = prepare(repo, Path(tmp), args.backends, args.verification)
        data["modules"] = {k: hashlib.sha256((trees[k] / "tinygrad/uop/reshape_generated.py").read_bytes()).hexdigest()
                           for k in trees if k != "handwritten"}
        if args.backends:
            data.update(strategy="transitive", staged_sources={k: source_digest(v) for k,v in trees.items()})
        if args.verification:
            assert data["modules"]["original_hook"] == data["modules"]["verified"]
            assert data["staged_sources"]["original_hook"] == data["staged_sources"]["uop"]
        rounds = orders(args.cycles, args.backends, args.verification)
        for i, order in enumerate(rounds):
            worker_args = (str(SEED+i), str(int(args.backends)))
            row = {k: run(trees[k], "strategy_bench.py", "--first-worker") if args.first_use else
                   run(trees[k], "strategy_bench.py", "--worker", k, *worker_args) for k in order}
            rows.append(row)
            print(f"Round {i+1}/{len(rounds)} complete", file=sys.stderr, flush=True)
    assert data["source_sha256"] == source_digest(repo)
    data.update(raw=rows, summary=summarize(rows, args.backends, args.verification))
    if args.save:
        args.save.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["summary"], indent=2))

if __name__ == "__main__":
    if sys.argv[1:] == ["--first-worker"]:
        print(json.dumps(first_use()))
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "--worker":
        print(json.dumps(worker(sys.argv[2], int(sys.argv[3]), sys.argv[4:] == ["1"])))
    else:
        main()
