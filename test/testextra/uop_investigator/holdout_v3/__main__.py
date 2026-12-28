"""Sealed blind v3 mutation runner. Reuses the strict independent evaluator from heldout/verify.py."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir

from ..heldout.verify import assess, compare, read
from .faults import Fault, suite, verify_disjoint

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "v3.json"
CORE = "91bb7ed2e3902aceb4439c9d14071fa813d76699"
SEEDS = (613, 977)
BUDGET = 128
TYPES = ("weakint", "int8")
OPS = ("MAX", "ADD", "MUL", "CMPEQ", "CMPNE", "WHERE", "CMPLT", "DIV", "MOD", "AND", "OR", "XOR", "SHL", "SHR")
ENV = {"DEV": "CPU:LLVM", "SPEC": "1", "CHECK_OOB": "0", "UPAT_COMPILE": "1", "VIZ": "0", "PYTHONHASHSEED": "0"}


def sha(data: bytes) -> str: return hashlib.sha256(data).hexdigest()


def check_controls() -> dict[str, Any]:
  verify_disjoint()
  checks: dict[str, Any] = {}
  for f in suite():
    pair = []
    for u, expected in [(f.positive, "killed"), (f.negative, "neutral")]:
      text = render_uir(u, False)
      status, vs, bad = assess(f, read(text))  # type: ignore[arg-type]
      if status != expected or bad is None:
        raise ValueError(f"{f.name} expected {expected}, got {status} (input={text})")
      pair.append(dict(input=text, output=render_uir(bad, False), status=status, assignment=list(vs)))
    checks[f.name] = dict(site=f.index, controls=pair)
  return checks


def protocol() -> dict[str, Any]:
  return dict(
    version=3,
    compiler=CORE,
    environment=ENV,
    seeds=list(SEEDS),
    budget=BUDGET,
    types=list(TYPES),
    ops=list(OPS),
    controls=check_controls(),
    files={p.name: sha(p.read_bytes()) for p in sorted(HERE.glob("*.py"))},
  )


def run_capture(subject: Path, out: Path) -> dict[str, Any]:
  out.mkdir(parents=True, exist_ok=True)
  env = {**os.environ, **ENV, "PYTHONPATH": str(subject)}
  cmd = [
    sys.executable, "-m", "extra.uop_investigator", "fuzz",
    "--ops", *OPS, "--dtype", *TYPES,
    "--budget", str(BUDGET), "--oracle-limit", "256",
    "--report", str(out / "report.json"),
  ]
  for s in SEEDS:
    cmd += ["--seed", str(s)]
  res = subprocess.run(cmd, cwd=subject, env=env, text=True, capture_output=True)
  if not (out / "report.json").is_file():
    raise RuntimeError(f"capture failed ({res.returncode}): {res.stderr[-400:]}")
  data = json.loads((out / "report.json").read_text())
  return dict(
    subject=str(subject),
    exit_code=res.returncode,
    report_sha256=sha((out / "report.json").read_bytes()),
    targets=len(data["groups"]),
  )


def score_capture(out: Path) -> dict[str, Any]:
  data = json.loads((out / "report.json").read_text())
  faults = suite()
  by_seed: dict[str, list[str]] = {str(s): [] for s in SEEDS}
  first_witness: dict[str, dict[str, Any]] = {}
  counts: dict[str, dict[str, int]] = {}
  for f in faults:
    c: Counter[str] = Counter()
    for seed in SEEDS:
      skey = str(seed)
      found = False
      for key, grp in data["groups"].items():
        r = grp["runs"].get(skey)
        if not r: continue
        for ev in r["evidence"]:
          u = read(ev["uir"])
          status, vs, _ = assess(f, u)  # type: ignore[arg-type]
          c[status] += 1
          if status == "killed" and not found:
            by_seed[skey].append(f.name)
            first_witness.setdefault(f.name, {})[skey] = dict(target=key, probe=ev["probe"], values=list(vs))
            found = True
      counts[f.name] = dict(c)
  pooled = sorted({name for names in by_seed.values() for name in names})
  return dict(
    total=len(faults),
    pooled_detected=len(pooled),
    pooled=pooled,
    missed=sorted({f.name for f in faults} - set(pooled)),
    by_seed={k: sorted(v) for k, v in by_seed.items()},
    by_seed_counts={k: len(v) for k, v in by_seed.items()},
    first_witness=first_witness,
    counts=counts,
  )


def main() -> int:
  cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
  if cmd == "verify":
    plan = protocol()
    print(json.dumps(dict(sites=len(plan["controls"]), seeds=plan["seeds"], ops=plan["ops"]), indent=2))
    return 0
  if cmd == "freeze":
    if MANIFEST.exists(): raise ValueError("v3.json already frozen")
    MANIFEST.write_text(json.dumps(protocol(), indent=2, sort_keys=True) + "\n")
    print("froze", MANIFEST, sha(MANIFEST.read_bytes()))
    return 0
  if cmd == "capture":
    subject, out = Path(sys.argv[2]), Path(sys.argv[3])
    print(json.dumps(run_capture(subject, out), indent=2))
    return 0
  if cmd == "score":
    out = Path(sys.argv[2])
    print(json.dumps(score_capture(out), indent=2))
    return 0
  raise ValueError(f"unknown command: {cmd}")


_ = (Fault, Ops, PatternMatcher, sym, compare)
if __name__ == "__main__":
  raise SystemExit(main())
