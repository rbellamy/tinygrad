"""Interleave short batches on fresh shared graphs. Keep one interpreter per backend per block."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from bench import CHAIN, machine
from run import env, source_digest
from strategy_bench import VERIFICATION, orders, prepare, summarize

BATCH = 160
METRICS = ("shared_wall", "shared_cpu", "targets_wall", "targets_cpu")

def worker() -> None:
    import tinygrad
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import Ops, UOp, graph_rewrite, shape_to_shape_arg
    from tinygrad.uop.uir import parse_uir

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    root = parse_uir(CHAIN)
    inner, x = root.src[0], root.src[0].src[0]
    ids = itertools.count(1000)

    def fixture(vary: bool) -> UOp:
        i = next(ids)
        if vary:
            n = 100000 + i
            src = UOp(Ops.EXPAND, (UOp.const(1), shape_to_shape_arg((2*n,))))
            a = UOp(Ops.RESHAPE, (src, shape_to_shape_arg((n, 2))))
            b = UOp(Ops.RESHAPE, (a, shape_to_shape_arg((2, n))))
            assert all("_shape" not in u.__dict__ for u in (src, a.src[1], b.src[1]))
        else:
            src = x.replace(src=x.src[:-1] + (x.src[-1].replace(arg=i),))
            assert src.shape == (6,)
            a = inner.replace(src=(src, inner.src[1]))
            b = root.replace(src=(a, root.src[1]))
        assert all("_shape" not in u.__dict__ and "_reshape_valid" not in u.__dict__ for u in (a, b))
        return UOp.sink(b, a)

    def batch(vary: bool) -> tuple[float, float]:
        graphs = [fixture(vary) for _ in range(BATCH)]
        wall = perf_counter_ns()
        cpu = process_time_ns()
        results = [graph_rewrite(g, mop_cleanup) for g in graphs]
        elapsed = process_time_ns() - cpu
        duration = perf_counter_ns() - wall
        for before, after in zip(graphs, results, strict=True):
            b, a = before.src
            y, kept = after.src
            assert kept is a and y.src == (a.src[0], b.src[1]) and y.shape == b.marg
        return duration / BATCH, elapsed / BATCH

    gc.disable()
    for line in sys.stdin:
        if line.strip() == "stop":
            return
        print(json.dumps((*batch(False), *batch(True))), flush=True)

def request(proc: subprocess.Popen[str]) -> list[float]:
    assert proc.stdin and proc.stdout
    proc.stdin.write("run\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--blocks", type=int, default=10)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--expand", action="store_true", help="benchmark EXPAND with an independent handwritten cleanup control")
    mode_group.add_argument("--composition", action="store_true", help="compare composition policies on both verified operations")
    mode_group.add_argument("--reuse", action="store_true", help="compare consumer discovery and traversal reuse across graph sizes")
    mode_group.add_argument("--mutation", action="store_true", help="track live consumers as inlining changes the graph")
    mode_group.add_argument("--ordering", action="store_true", help="compare fresh AFTER and BARRIER operations")
    mode_group.add_argument("--access", action="store_true", help="compare fresh LOAD and STORE operations")
    mode_group.add_argument("--casts", action="store_true", help="compare fresh CAST and BITCAST cleanups")
    mode_group.add_argument("--lanes", action="store_true", help="compare fresh STACK and INDEX cleanups")
    mode_group.add_argument("--windows", action="store_true", help="compare PAD and SHRINK on fresh views and exports")
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or sys.version_info[:2] != (3, 11) or args.blocks < 2:
        parser.error("use Python 3.11, assertions and at least two blocks")
    repo = args.repo.resolve()
    data = machine(args.cpu)
    keys, metrics, module, mode = VERIFICATION, METRICS, "reshape_generated.py", "--worker"
    dev = "PYTHON"
    if args.ordering:
        from ordering_lab import CONFIGS as order_keys
        from ordering_bench import METRICS as order_metrics, BATCHES, WIDTH as order_width
        keys, metrics, mode = order_keys, order_metrics, "--ordering-worker"
        data.update(operations_per_wide_graph=order_width)
        data["env"]["CHECK_OOB"] = 0
    if args.access:
        from access_lab import CONFIGS as access_keys
        from access_bench import METRICS as access_metrics, BATCHES, WIDTH as access_width
        keys, metrics, mode = access_keys, access_metrics, "--access-worker"
        data.update(accesses_per_wide_graph=access_width, pairs_per_io_graph=access_width)
        data["env"]["CHECK_OOB"] = 0
    if args.casts:
        from casts_lab import CONFIGS as cast_keys
        from casts_bench import METRICS as cast_metrics, BATCHES, WIDTH as cast_width
        keys, metrics, mode = cast_keys, cast_metrics, "--casts-worker"
        data.update(chains_per_wide_graph=cast_width)
    if args.lanes:
        from lanes_lab import CONFIGS as lane_keys
        from lanes_bench import METRICS as lane_metrics, BATCHES
        keys, metrics, mode = lane_keys, lane_metrics, "--lanes-worker"
    if args.windows:
        from windows_lab import CONFIGS as window_keys
        from windows_bench import METRICS as window_metrics, WIDTH as window_width
        keys, metrics, mode, dev = window_keys, window_metrics, "--windows-worker", "CPU:LLVM"
        data["env"].update(DEV=dev, SCACHE=0, CACHELEVEL=0, CCACHE=0, PARALLEL=0)
    if args.mutation:
        from incremental import KEYS, prepare as prepare_reuse
        from mutation_bench import METRICS as mutation_metrics, WIDTH, GROUP
        keys, metrics, mode, dev = KEYS, mutation_metrics, "--mutation-worker", "CPU:LLVM"
        data["env"].update(DEV=dev, SCACHE=0, CACHELEVEL=0, CCACHE=0, PARALLEL=0)
    if args.reuse:
        from reuse import KEYS, prepare as prepare_reuse
        from reuse_bench import CASES, METRICS as reuse_metrics
        keys, metrics, mode, dev = KEYS, reuse_metrics, "--reuse-worker", "CPU:LLVM"
        data["env"].update(DEV=dev, SCACHE=0, CACHELEVEL=0, CCACHE=0, PARALLEL=0)
    if args.composition:
        from composition import POLICIES
        from composition_bench import METRICS as policy_metrics
        keys, metrics, mode, dev = POLICIES, policy_metrics, "--composition-worker", "CPU:LLVM"
        data["env"].update(DEV=dev, SCACHE=0, CACHELEVEL=0, CCACHE=0, PARALLEL=0)
    if args.expand:
        from expand_lab import CONFIGS, METRICS as expand_metrics
        keys, metrics, module, mode = CONFIGS, expand_metrics, "expand_generated.py", "--expand-worker"
    sequences = orders(args.blocks, configurations=keys)
    rounds = len(sequences) // args.blocks
    rows = []
    with TemporaryDirectory() as tmp:
        if args.ordering:
            from ordering_lab import prepare as prepare_ordering
            trees = prepare_ordering(repo, Path(tmp))
            data.update(prepare_sha256={k: hashlib.sha256((v / "tinygrad/codegen/prepare.py").read_bytes()).hexdigest()
                                        for k, v in trees.items()})
        elif args.access:
            from access_lab import prepare as prepare_access
            trees = prepare_access(repo, Path(tmp))
        elif args.casts:
            from casts_lab import prepare as prepare_casts
            trees = prepare_casts(repo, Path(tmp))
        elif args.lanes:
            from lanes_lab import prepare as prepare_lanes
            trees = prepare_lanes(repo, Path(tmp))
        elif args.windows:
            from windows_lab import prepare as prepare_windows
            trees = prepare_windows(repo, Path(tmp))
        elif args.reuse or args.mutation:
            trees = prepare_reuse(repo, Path(tmp))
        elif args.composition:
            from composition import prepare as prepare_policies
            trees = prepare_policies(repo, Path(tmp))
        elif args.expand:
            from expand_lab import prepare_expand
            trees = prepare_expand(repo, Path(tmp))
        else:
            trees = prepare(repo, Path(tmp), True, True)
        data.update(batch=BATCH, units="ns per graph", source_sha256=source_digest(repo),
                    staged_sources={k: source_digest(v) for k,v in trees.items()})
        if args.access or args.ordering:
            data.update(codegen_sha256={k: hashlib.sha256((v / "tinygrad/codegen/__init__.py").read_bytes()).hexdigest()
                                        for k, v in trees.items()})
        if args.lanes or args.casts or args.access or args.ordering:
            data.update(batch=BATCHES, rounds=rounds,
                        modules={k: {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted((v / "tinygrad/uop").glob("*.py"))
                                     if p.name.endswith("_generated.py") or p.name in ("type_ops.py", "symbolic.py", "access_ops.py", "ordering_ops.py")}
                                 for k, v in trees.items()})
        elif args.windows:
            data.update(batch={"shape": BATCH, "sole": BATCH, "shared": BATCH, "wide": BATCH // window_width, "compile": 1},
                        chains_per_wide_graph=window_width, rounds=rounds, compile_n="11 warmup, then 12..17",
                        modules={k: {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted((v / "tinygrad/uop").glob("*_generated.py"))}
                                 for k, v in trees.items()})
        elif args.mutation:
            data.update(batch=1, chains=WIDTH, group_size=GROUP, compile_n="11 warmup, then 12..21",
                        modules={k: {name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for name in ("codegen/prepare.py", "uop/consumer.py", "uop/consumer_reuse.py",
                                                  "uop/consumer_delta.py", "uop/reshape_generated.py",
                                                  "uop/expand_generated.py", "uop/permute_generated.py")
                                     if (p := v / "tinygrad" / name).is_file()}
                                 for k, v in trees.items()})
        elif args.reuse:
            data.update(batch={**{w.key: w.batch for w in CASES}, "compile_both_16_half": 1},
                        compile_n="11 warmup, then 12..21",
                        modules={k: {name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for name in ("codegen/prepare.py", "uop/consumer.py", "uop/consumer_reuse.py",
                                                  "uop/reshape_generated.py", "uop/expand_generated.py")
                                     if (p := v / "tinygrad" / name).is_file()}
                                 for k, v in trees.items()})
        elif args.composition:
            data.update(batch={"cleanup": BATCH, "compile": 1}, compile_n="11 warmup, then 12..21 + 16 * case index",
                        modules={k: {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted((v / "tinygrad/uop").glob("*.py"))
                                     if p.name in ("consumer.py", "reshape_generated.py", "expand_generated.py")}
                                 for k, v in trees.items()})
        else:
            data.update(modules={k: hashlib.sha256((v / "tinygrad/uop" / module).read_bytes()).hexdigest()
                                 for k,v in trees.items() if k != "handwritten"})
        for block in range(args.blocks):
            samples = {k: {"ns": {m: [] for m in metrics}} for k in keys}
            with ExitStack() as stack:
                workers: dict[str, subprocess.Popen[str]] = {}
                for k in sequences[rounds*block]:
                    tree = trees[k]
                    p = workers[k] = stack.enter_context(subprocess.Popen(
                        [sys.executable, str(Path(__file__).resolve()), mode], cwd=tree, env=env(tree, dev),
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
                    request(p)  # prime the matcher and all fixture types before switching workers
                for order in sequences[rounds*block:rounds*(block+1)]:
                    for k in order:
                        for metric, value in zip(metrics, request(workers[k]), strict=True):
                            samples[k]["ns"][metric].append(value)
                for p in workers.values():
                    assert p.stdin
                    p.stdin.write("stop\n")
                    p.stdin.flush()
                    if p.wait() != 0:
                        raise RuntimeError("worker failed")
            rows.append(samples)
            print(f"Block {block+1}/{args.blocks} complete", file=sys.stderr, flush=True)
    # Resample independent interpreter blocks. Treating each batch as independent would understate uncertainty.
    data.update(orders=sequences, raw=rows, summary=summarize(rows, configurations=keys))
    args.save.write_text(json.dumps(data, indent=2) + "\n")

if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    elif sys.argv[1:] == ["--expand-worker"]:
        from expand_lab import worker as expand_worker
        expand_worker(BATCH)
    elif sys.argv[1:] == ["--composition-worker"]:
        from composition_bench import worker as composition_worker
        composition_worker(BATCH)
    elif sys.argv[1:] == ["--reuse-worker"]:
        from reuse_bench import worker as reuse_worker
        reuse_worker()
    elif sys.argv[1:] == ["--mutation-worker"]:
        from mutation_bench import worker as mutation_worker
        mutation_worker()
    elif sys.argv[1:] == ["--ordering-worker"]:
        from ordering_bench import worker as ordering_worker
        ordering_worker()
    elif sys.argv[1:] == ["--access-worker"]:
        from access_bench import worker as access_worker
        access_worker()
    elif sys.argv[1:] == ["--casts-worker"]:
        from casts_bench import worker as casts_worker
        casts_worker()
    elif sys.argv[1:] == ["--lanes-worker"]:
        from lanes_bench import worker as lanes_worker
        lanes_worker()
    elif sys.argv[1:] == ["--windows-worker"]:
        from windows_bench import worker as windows_worker
        windows_worker(BATCH)
    else:
        main()
