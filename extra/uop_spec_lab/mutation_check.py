"""Compare live consumer maps, proof decisions, mixed tensor results and final program bytes."""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

from composition_check import digest
from incremental import GUARDED, KEYS, prepare
from mutation_bench import CASES, GROUP, OPS, WIDTH, check, exported, graph
from reuse_check import observe
from run import run, source_digest

def worker(policy: str) -> dict[str, Any]:
    import tinygrad
    from tinygrad import Tensor
    from tinygrad.codegen import to_program_cache
    from tinygrad.codegen.prepare import prepare_rangeify
    from tinygrad.uop.ops import Ops
    from tinygrad.uop.uir import render_uir
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    data: dict[str, Any] = {}
    for case in CASES:
        # Identical slots let us compare live outputs across mutation densities.
        before = graph(case, itertools.count(10000))
        after, trace = observe(lambda g=before: prepare_rangeify(g), policy)
        check(before, after, policy)
        trace["output"] = after.key.hex()
        counts, step = Counter(trace["counts"]), trace["passes"][0]
        assert step["changed"] == bool(case.changed)
        if policy in GUARDED:
            for op in OPS:
                expected = WIDTH//6 if case.op == "mixed" else WIDTH//2 if op == case.op else 0
                assert counts[op.upper()+"_merged"] == counts[op.upper()+"_skipped"] == expected, (case, counts)
            assert counts["full_scans"] == int(policy == "single")
            assert counts["order_reads"] == int(policy == "order" or (policy == "fused" and case.changed > 0))
            if policy == "incremental":
                assert counts["union_nodes"] - counts["retired"] == step["out"]
                assert counts["retired"] == (1 + 2*case.changed if case.changed else 0)
        data[case.key] = trace
        assert trace["output"] == data[case.op+"_0"]["output"]
        del before, after

    n = 7
    outputs, fn, bindings = exported(n)
    to_program_cache.clear()
    linear, trace = observe(lambda: Tensor.compile(fn), policy)
    if policy in GUARDED:
        for op in OPS:
            assert trace["counts"][op.upper()+"_merged"] == trace["counts"][op.upper()+"_skipped"] == 2, trace
    Tensor.run(linear, bindings)
    values = [out.tolist() for out in outputs]
    assert [o.shape for o in outputs] == [(4, 2, n), (2, 4, n), (2, n), (n, 2, 4)]
    for r,s,t in itertools.product(range(4), range(2), range(n)):
        i, j = (r*2+s)*n+t, (s*4+r)*n+t
        assert values[0][r][s][t] == 66000 + 4*(i+t+j)
        assert values[1][s][r][t] == 6000 + 2*j
        assert values[2][s][t] == 14000 + 2*t
        assert values[3][t][s][r] == 10000 + 2*j
    programs = [u for u in linear.toposort(enter_calls=True) if u.op is Ops.PROGRAM]
    hashes = {"values": digest(json.dumps(values)), "export": digest(render_uir(fn, color=False)),
              "instructions": [digest(render_uir(u, color=False)) for p in programs for u in p.src if u.op is Ops.LINEAR],
              "objects": [digest(u.arg) for p in programs for u in p.src if u.op is Ops.BINARY],
              "sources": [digest(u.arg) for p in programs for u in p.src if u.op is Ops.SOURCE]}
    assert programs and hashes["instructions"]
    return {"graphs": data, "compiled": trace, "sha256": hashes}

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    repo = args.repo.resolve()
    data: dict[str, Any] = {"source_sha256": source_digest(repo), "width": WIDTH, "group": GROUP}
    with TemporaryDirectory() as tmp:
        trees = prepare(repo, Path(tmp))
        for dev in ("PYTHON", "CPU:LLVM"):
            runs = {k: run(trees[k], "mutation_check.py", "--worker", k, dev=dev) for k in KEYS}
            for k, result in runs.items():
                stock = runs["handwritten"]["sha256"]
                hashes = result["sha256"]
                assert all(hashes[f] == stock[f] for f in ("values", "export"))
                if dev == "CPU:LLVM":
                    assert hashes["objects"] == stock["objects"] and hashes["objects"] and hashes["sources"]
                if k in GUARDED:
                    assert hashes == runs["single"]["sha256"], (dev, k)
                    for key, details in result["graphs"].items():
                        assert details["output"] == runs["single"]["graphs"][key]["output"]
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
