# Benchmarks & Frozen Baselines

This page tracks the **current** evaluation baselines for `extra/uop_investigator`. Detailed pass-by-pass comparisons and raw timing tables from earlier iterations live in [`archive/`](archive/README.md) and the adjacent `coverage-*.json` files.

User guide: [README.md](../../../extra/uop_investigator/README.md) · Design: [DESIGN.md](../../../extra/uop_investigator/DESIGN.md) · Findings: [FINDINGS.md](../../../extra/uop_investigator/FINDINGS.md)

## Frozen manifests

All manifests pin Python 3.11, `DEV=CPU:LLVM`, `SPEC=1`, `CHECK_OOB=0`, `UPAT_COMPILE=1`, `PYTHONHASHSEED=0`, `VIZ=0`, and the upstream base compiler tree `7fddbdc19be8cb303b821841280d72b9785f3961`. **Do not modify frozen manifests or historical JSON files** — cut a new version when changing compilers or scoring rules.

| Suite | Manifest / data | Scope | Role |
| --- | --- | --- | --- |
| **v1** | [`bench/v1.json`](bench/v1.json) | 310 symbolic configs (80 regs, 9 opcodes, `weakint`/`int8`), seeds `29`/`71`, budget `128`, 16 mutations | Regression suite (mutations saturate at 16/16) |
| **v2** | [`heldout/v2.json`](heldout/v2.json), [`heldout/control.json`](heldout/control.json) | 20 symbolic mutation sites outside v1, fresh seeds `401`/`809`, budget `128` | Primary mutation holdout |
| **Attribution** | [`attribution/study.json`](attribution/study.json), [`coverage-attribution.json`](coverage-attribution.json) | 64-arm 2⁶ factorial (Structure, Vocab, Correlation, Width, Guidance, Replay) at budget `32`, plus 4-arm cold check at `128` | Mechanism ablation |
| **Guard census** | [`guard-census.json`](guard-census.json), [`coverage-inline.json`](coverage-inline.json) | First example per ordered action across 234 supported v1 configs (543 replays) | Viz branch-visibility audit |

## Current baseline (`tools/uop-inline-guards`, `56743d472`)

Measured **before** the compiler fixes on `fix/uop-investigator-and-compiler` (`fc2f6fb02`):

| Metric | Value |
| --- | ---: |
| Production code (`extra/uop_investigator/*.py`) | 9 modules, 2,805 physical / 2,436 handwritten lines |
| v1 configs called / replaced / equal / declined | 234 / 206 / 204 / 123 (of 310; 72 excluded, 4 unresolved) |
| v1 checked unit boundaries | 33 (34 including ablation arm `100110` witness at rule 136) |
| v1 accepted probes / unique UIR / typed topologies | 58,124 / 35,541 / 11,951 |
| v1 mutations detected | 16/16 (saturated across all arms) |
| v2 mutations detected (seeds `401` / `809` / pooled) | 18/20 / 19/20 / **19/20** (`select/unshifted-clamp` missed) |
| Viz guarded replays visible (`guard-census.json`) | **244/244 (100%)** vs. 46/244 (18.9%) before bytecode tracing |
| Attribution at budget `128` (unit boundaries) | 0 (neither) · 19 (guidance) · 27 (correlation) · **33 (both)** |

*(Note: CLI timing benchmarks from `archive/` showed −23.4% to +29.2% paired variance on identical workloads and are intentionally omitted from the headline baseline.)*

## Reproducing the suites

Run from a clean checkout with Python 3.11 and outputs placed outside the repo:

```sh
export DEV=CPU:LLVM SPEC=1 CHECK_OOB=0 UPAT_COMPILE=1 VIZ=0
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=""
root=$(mktemp -d)
pkg=test.testextra.uop_investigator

# v1 capture + score against a clean subject checkout
python3.11 -m "$pkg.bench" capture "$subject" "$root/v1" --jobs 4
python3.11 -m "$pkg.bench" score "$subject" "$root/v1" --jobs 4

# v2 holdout (verify synthetic controls, capture, pair against control)
python3.11 -m "$pkg.heldout" verify
python3.11 -m "$pkg.heldout" capture "$control" "$root/control-v2"
python3.11 -m "$pkg.heldout" capture "$candidate" "$root/candidate-v2"
python3.11 -m "$pkg.heldout" pair "$root/control-v2" "$root/candidate-v2" "$root/v2.json"

# 64-arm attribution & full-budget cross-check
python3.11 -m "$pkg.attribution.capture" "$root/attr" -j 6
python3.11 -m "$pkg.attribution.score" "$root/attr" -j 6
python3.11 -m "$pkg.attribution.crosscheck" "$root/full" -j 4

# Guard census check against a v1 capture directory
python3.11 -m "$pkg.guard_census" "$root/v1" | diff -u test/testextra/uop_investigator/guard-census.json -
```

## Notes for future benchmark cuts

- On `fix/uop-investigator-and-compiler` (`fc2f6fb02`), the compiler tree changed (fixing `EXPAND`, `RESHAPE`, empty `STACK`, the `bottom_up=True` loop, and `divandmod` unsimplified crashes), so `v1` and `v2` manifests should stay pinned to `7fddbdc19`. Cut a `v3` manifest if you run new head-to-head campaigns against the fixed compiler.
- **Line-count counting rule** (for historical comparison only): nonblank lines under `extra/uop_investigator/*.py`, excluding `#`-only comment lines and full AST docstring spans.
