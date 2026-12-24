"""Paired builds of fresh exports. Run in a process separate from the counting profiler."""
from __future__ import annotations
from collections import Counter
from contextlib import nullcontext
import gc, json, os, platform, statistics, sys
from time import perf_counter_ns as now
import numpy as np
from cases import CASES, example, execute, fingerprint, validate
from prefix import reuse
from tinygrad import Tensor, Device
from tinygrad.codegen import to_program_cache, schedule_cache
from tinygrad.helpers import PARALLEL, SCACHE, CCACHE, SPEC, BEAM, CHECK_OOB


def run(case: str, size: int, mode: str, repeats: int) -> dict:
    schedule_cache.clear()
    to_program_cache.clear()
    gc.collect()
    out, expected = example(case, size)
    schedule_cache.clear()
    to_program_cache.clear()
    events: Counter[str] = Counter()
    with (nullcontext() if mode == "stock" else reuse(events if mode == "shadow" else None)):
        t0 = now()
        fn, ext = out.export()
        t1 = now()
        linear = Tensor.compile(fn)
        t2 = now()
    t3 = now()
    linked = Tensor.link(linear, ext)
    t4 = now()
    execute(linked, ext)
    times = []
    for _ in range(5):
        start = now()
        for _ in range(repeats): execute(linked, ext)
        times.append((now()-start) / repeats / 1e3)
    hashes = fingerprint()
    assert len(hashes["SOURCE"]) == len(hashes["BINARY"]) == len(to_program_cache) > 0
    validate(case, out, expected)
    return {"export_ms": (t1-t0)/1e6, "compile_ms": (t2-t1)/1e6, "link_ms": (t4-t3)/1e6,
            "run_us": statistics.median(times), "hashes": hashes, "events": dict(events)}


def summary(rows: list[dict]) -> dict:
    result = {}
    for key in (*CASES,"total"):
        subset = [r for r in rows if r["case"] == key or key == "total"]
        blocks = sorted({r["block"] for r in subset})
        def vector(mode: str, metric: str) -> np.ndarray:
            return np.array([sum(r[mode][metric] for r in subset if r["block"] == b) for b in blocks])
        a, b = (vector(mode, "compile_ms") for mode in ("stock","reuse"))
        # Independent resampling unit is a complete block. All six cases stay together for the total.
        ix = np.random.default_rng(1123).integers(len(a), size=(10000,len(a)))
        ratios = 100*(b/a - 1)
        lo, hi = np.percentile(np.median(ratios[ix], axis=1), [2.5,97.5])
        result[key] = {k: round(float(v), 3) for k,v in {
            "stock_ms": np.median(a), "reuse_ms": np.median(b), "change_pct": np.median(ratios),
            "low": lo, "high": hi, "export_ms": np.median(vector("stock","export_ms")),
            "link_ms": np.median(vector("stock","link_ms")), "run_us": np.median(vector("stock","run_us"))}.items()}
    return result


def main(blocks: int) -> None:
    assert not (PARALLEL or SCACHE or CCACHE or BEAM or CHECK_OOB) and SPEC.value == 1
    assert type(Device["CPU"].renderer).__name__ == "CPULLVMRenderer"
    meta = dict(python=platform.python_version(), affinity=sorted(os.sched_getaffinity(0)), upat=os.getenv("UPAT_COMPILE","1"))
    checks, rows = {}, []
    for case in CASES:
        a = run(case, 0, "stock", 2)
        b = run(case, 0, "shadow", 2)
        assert a["hashes"] == b["hashes"] and b["events"]["skips"] > 0
        checks[case] = b["events"]
    for block in range(blocks):
        for i in range(len(CASES)):
            case = CASES[(i+block) % len(CASES)]
            modes = ("stock","reuse") if (block+CASES.index(case)) % 2 == 0 else ("reuse","stock")
            pair = {m:run(case, block+1, m, 12) for m in modes}
            assert pair["stock"]["hashes"] == pair["reuse"]["hashes"], (case, block)
            pair["reuse"].pop("hashes")
            rows.append({"case":case, "block":block, "first":modes[0], **pair})
        print("block", block+1, "of", blocks, file=sys.stderr)
    print(json.dumps(dict(meta=meta, shadow=checks, summary=summary(rows) if rows else {}, pairs=rows), indent=2))

if __name__ == "__main__": main(int(sys.argv[1]))
