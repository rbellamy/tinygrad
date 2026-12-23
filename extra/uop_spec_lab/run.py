"""Differential test and controlled specification changes. No modification to the checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from generate import HERE, OUTPUT, SPEC, build
from integrate import REV, install

def env(root: Path, dev: str = "PYTHON") -> dict[str,str]:
    return {**os.environ, "PYTHONPATH":str(root), "DEV":dev, "SPEC":"1", "PARALLEL":"0",
            "PYTHONHASHSEED":"0", "SCACHE":"0", "CACHELEVEL":"0", "CCACHE":"0",
            "UPAT_COMPILE":"1", "DEBUG":"0", "VIZ":"0", "TRACK_MATCH_STATS":"0",
            "PYTHONDONTWRITEBYTECODE":"1", "PYTHONNOUSERSITE":"1"}

def run(root: Path, script: str, *args: str, dev: str = "PYTHON") -> dict[str, Any]:
    environment = env(root, dev)
    if script.startswith("test_"):
        environment["PYTHONPATH"] += os.pathsep + str(HERE)
        script = "tests/" + script
    p = subprocess.run([sys.executable, str(HERE / script), *args], cwd=root,
                       env=environment, text=True, stdout=subprocess.PIPE, check=True)
    return json.loads(p.stdout)

def source_digest(repo: Path) -> dict[str, str]:
    return {s:hashlib.sha256((repo / "tinygrad/uop" / s).read_bytes()).hexdigest()
            for s in ("ops.py", "spec.py", "movement.py", "upat.py")}

def experiment(repo: Path, scratch: Path, dev: str) -> dict[str, Any]:
    build(verify=True)
    original = SPEC.read_text()
    code = OUTPUT.read_bytes()
    stamp = source_digest(repo)
    control = run(repo, "exercise.py", "baseline", dev=dev)
    candidate = scratch / "candidate"
    patch = install(repo, candidate)
    if patch != (HERE / "integration" / "integration.diff").read_text():
        print("Warning: source context differs from tested integration.diff", file=sys.stderr)
    measured = run(candidate, "exercise.py", "generated", dev=dev)
    scratch_spec, dest = scratch / SPEC.name, scratch / OUTPUT.name
    build(SPEC, dest, eliminate_dead=False)
    unpruned = scratch / "unpruned"
    install(repo, unpruned, dest)
    prior = run(unpruned, "exercise.py", "generated", dev=dev)
    assert "v_a=" in prior["graphs"]["matcher"] and "v_a=" not in measured["graphs"]["matcher"]
    assert "len(uop.src[0].src) == 2" in measured["graphs"]["matcher"]
    assert {k:v for k,v in prior["graphs"].items() if k != "matcher"} == {
        k:v for k,v in measured["graphs"].items() if k != "matcher"}
    for key in ("output", "reshape_values", "export", "instructions", "events", "calls"):
        assert prior["tensor"][key] == measured["tensor"][key], key
    for _ in range(2):
        scratch_spec.write_text(original)
        build(scratch_spec, dest)
        assert dest.read_bytes() == code

    variants = {"restricted": original.replace("  requires", "  requires rank(s) <= 1\n  requires", 1),
                "disabled":original.replace("orient compose in movement_cleanup\n", "")}
    reports = {}
    for name, source in variants.items():
        scratch_spec.write_text(source)
        build(scratch_spec, dest)
        assert dest.read_bytes() != code
        isolated = scratch / name
        install(repo, isolated, dest)
        reports[name] = run(isolated, "exercise.py", name, dev=dev)
        scratch_spec.write_text(original)
        build(scratch_spec, dest)
        assert dest.read_bytes() == code

    errors = {}
    for name, source in {
        "unbound": original.replace("== RESHAPE(x, b)", "== RESHAPE(x, missing)"),
        "duplicate": original.replace("derives y.dtype", "derives y.shape"),
        "arity": original.replace("product(s)", "product(s, s)"),
        "type": original.replace("all_nonnegative(s)", "all_nonnegative(x)"),
        "cycle": original.replace("y.shape = s", "y.shape = y.shape"),
        "unknown": original.replace("product(s)", "mul_unknown(s)"),
        "guard": original.replace("valid(RESHAPE(x, a)) and ", ""),
        "syntax": original.replace(" -> ", " ?? "),
    }.items():
        scratch_spec.write_text(source)
        try:
            build(scratch_spec, dest)
        except ValueError as exc:
            errors[name] = str(exc)
        else:
            raise AssertionError(f"generator accepted {name}")
        assert dest.read_bytes() == code
    assert "unbound operand missing" in errors["unbound"]
    for alt in (measured, reports["disabled"]):
        for key in ("output", "reshape_values", "export"):
            assert alt["tensor"][key] == control["tensor"][key]
        for key in ("legal", "shapes_checked", "shared_branch_preserved", "bad_inner_traversal"):
            assert alt["graphs"][key] == control["graphs"][key]
    assert source_digest(repo) == stamp
    native = {}
    if dev == "CPU:LLVM":
        for key in ("llvm", "object_sha256"):
            native[key] = {k:v["tensor"]["native"][key] == control["tensor"]["native"][key]
                           for k,v in (("unpruned", prior), ("generated", measured), ("disabled", reports["disabled"]))}
            assert native[key]["unpruned"] and native[key]["generated"]
    return {"native_matches_baseline":native, "target_revision":REV, "source_sha256":stamp, "python":sys.version.split()[0],
            "baseline":control, "unpruned":prior, "generated":measured, **reports, "diagnostics":errors,
            "same_rendered_kernel_linear":control["tensor"]["instructions"] == measured["tensor"]["instructions"],
            "deterministic_and_restored": True}

def main() -> None:
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path, help="tinygrad source root")
    cli.add_argument("--save", type=Path, help="write full trace as JSON")
    cli.add_argument("--cpu", action="store_true", help="run the native CPU:LLVM backend instead of PYTHON")
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        report = experiment(args.repo.resolve(), Path(tmp), "CPU:LLVM" if args.cpu else "PYTHON")
    g = report["generated"]
    e = g["tensor"]["events"][0]
    print("Observed Tensor.compile stack:", " -> ".join(e["stack"]))
    print("Before:\n" + e["before"] + "\nAfter:\n" + e["after"])
    print("tinygrad compiled this match:\n" + g["graphs"]["matcher"])
    print("Generated calls:", g["tensor"]["calls"])
    print("Output:", g["tensor"]["output"])
    print("Kernel LINEAR render matches baseline:", report["same_rendered_kernel_linear"])
    print("Concrete shapes per implementation:", g["graphs"]["shapes_checked"], "legal:", g["graphs"]["legal"])
    for k in ("baseline", "unpruned", "generated", "disabled"):
        r = report[k]["graphs"]
        print(k, "| invalid inner, local:", r["bad_inner_root_only"], "| full:", r["bad_inner_traversal"],
              "| unresolved shape retained:", r["unknown_preserved"])
    print("Rank restriction:", report["restricted"])
    print("With composition disabled:\n" + report["disabled"]["graphs"]["chain_after"])
    print("Rejected", len(report["diagnostics"]), "broken specs, including:", report["diagnostics"]["unbound"])
    if args.cpu:
        print("Native matches:", report["native_matches_baseline"])
    print("PASS")
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")

if __name__ == "__main__":
    main()
