"""Time disjoint compiler stages and try reusing scheduler properties for one AST version."""
from __future__ import annotations
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import json, sys
from time import perf_counter_ns as now
from typing import Any, Iterator
from unittest.mock import patch
import numpy as np
import tinygrad.codegen as cg
import tinygrad.codegen.compile as cc
from tinygrad.codegen.opt.postrange import Scheduler
from tinygrad.renderer import Compiler
from tinygrad import Tensor
from cases import CASES, example, execute, fingerprint, validate
import gc

PROPERTIES = ("rngs","full_shape","reduceops","reduce_ranges","bufs")

def cached(name: str, shadow: Counter[str] | None) -> property:
    compute = getattr(Scheduler, name).fget
    def get(s: Scheduler):
        state = vars(s)
        if state.get("_observed_ast") is not s.ast:
            state["_observed_ast"], state["_answers"] = s.ast, {}
        answers = state["_answers"]
        if name not in answers:
            answers[name] = compute(s)
        elif shadow is not None:
            # Avoid calling a patched inner getter while checking the cached answer.
            shadow[name] += 1
            with patch.multiple(Scheduler, **ORIGINAL):
                fresh = compute(s)
            assert type(answers[name]) is type(fresh) and answers[name] == fresh
        # Preserve the original API. Mutations by consumers must not change the answer.
        return answers[name].copy()
    return property(get)

ORIGINAL = {name:getattr(Scheduler,name) for name in PROPERTIES}

@contextmanager
def timers() -> Iterator[Counter[str]]:
    times: Counter[str] = Counter()
    def wrap(func, label: str):
        @wraps(func)
        def f(*args, **kwargs):
            start = now()
            ret = func(*args, **kwargs)
            elapsed = now()-start
            times[label or "pass."+str(kwargs.get("name"))] += elapsed
            return ret
        return f
    with ExitStack() as stack:
        for mod,name,label in ((cc,"create_linear","schedule"),(cg,"full_rewrite_to_sink","kernel"),
                               (Compiler,"compile_cached","backend"),(cg,"apply_opts","opts"),(cg,"memory_coalescing","coalesce"),
                               (cg,"type_verify","verify_codegen"),(cg,"graph_rewrite",""),
                               (cg,"get_kernel_graph","rangeify"),(cg,"prepare_rangeify","prepare"),(cg,"create_schedule","schedule_kernels")):
            stack.enter_context(patch.object(mod,name,wrap(getattr(mod,name),label)))
        yield times

def trial(case: str, size: int, mode: str) -> dict[str, Any]:
    shadow: Counter[str] = Counter()
    changes: dict[str, Any] = {n:cached(n, shadow if mode == "shadow" else None) for n in PROPERTIES}
    gc.collect()
    out, expected = example(case, size)
    fn, ext = out.export()
    cg.to_program_cache.clear()
    cg.schedule_cache.clear()
    with (nullcontext() if mode == "stock" else patch.multiple(Scheduler, **changes)), timers() as times:
        start = now()
        linear = Tensor.compile(fn)
        elapsed = now()-start
    assert times["opts"] and times["kernel"] and times["backend"] and times["schedule"]
    assert elapsed >= times["kernel"] + times["schedule"] + times["backend"]
    hashes = fingerprint()
    assert hashes["BINARY"] and hashes["SOURCE"]
    execute(Tensor.link(linear,ext), ext)
    validate(case, out, expected)
    return dict(ms={k:v/1e6 for k,v in times.items()}, compile=elapsed/1e6, hits=shadow, hashes=hashes)


def main(blocks: int) -> None:
    rows, checks = [], {}
    for case in CASES:
        a, b = trial(case, 0, "stock"), trial(case, 0, "shadow")
        assert a["hashes"] == b["hashes"]
        checks[case] = b["hits"]
    for block in range(blocks):
        for j in range(len(CASES)):
            case = CASES[(j+block) % len(CASES)]
            order = ("stock","memo") if (block+CASES.index(case))%2 == 0 else ("memo","stock")
            pair = {key:trial(case,block+1,key) for key in order}
            assert pair["stock"]["hashes"] == pair["memo"]["hashes"]
            a, b = pair["stock"], pair["memo"]
            rows.append(dict(block=block, case=case, first=order[0], stock=a["compile"], memo=b["compile"],
                             opts=a["ms"]["opts"], memo_opts=b["ms"]["opts"], stages=a["ms"], hashes=a["hashes"]))
        print(block+1, file=sys.stderr)
    summary: dict[str, dict[str, Any]] = {}
    for case in (*CASES,"total"):
        subset = [r for r in rows if case == "total" or r["case"] == case]
        def series(key: str) -> np.ndarray:
            return np.array([sum(r[key] if key in r else r["stages"].get(key,0) for r in subset if r["block"] == b) for b in range(blocks)])
        s: dict[str, Any] = {}
        summary[case] = s
        for key in ("stock","memo","opts","memo_opts","schedule","kernel","backend","coalesce","verify_codegen"):
            s[key] = float(np.median(series(key)))
        for key,other in (("stock","memo"),("opts","memo_opts")):
            change = (series(other)/series(key)-1)*100
            ix = np.random.default_rng(1123).integers(blocks, size=(10000,blocks))
            lo, hi = np.percentile(np.median(change[ix],axis=1),[2.5,97.5])
            s[key+"_change_pct"] = [float(np.median(change)),float(lo),float(hi)]
    print(json.dumps(dict(summary=summary, checks=checks, rows=rows),indent=2))

if __name__ == "__main__": main(int(sys.argv[1]))
