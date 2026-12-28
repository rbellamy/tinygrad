# Benchmarks & Frozen Baselines

This page tracks the **current** evaluation baselines for `extra/uop_investigator`. Detailed pass-by-pass comparisons and raw timing tables from earlier iterations live in [`archive/`](archive/README.md) and the adjacent `coverage-*.json` files.

User guide: [README.md](../../../extra/uop_investigator/README.md) · Design: [DESIGN.md](../../../extra/uop_investigator/DESIGN.md) · Findings: [FINDINGS.md](../../../extra/uop_investigator/FINDINGS.md)

## Frozen manifests

All manifests pin Python 3.11, `DEV=CPU:LLVM`, `SPEC=1`, `CHECK_OOB=0`, `UPAT_COMPILE=1`, `PYTHONHASHSEED=0`, `VIZ=0`, and the unmodified upstream base compiler tree `7fddbdc19be8cb303b821841280d72b9785f3961`. **Do not modify frozen manifests or historical JSON files** — cut a new version when changing compilers or scoring rules.

| Suite | Manifest / data | Scope | Role |
| --- | --- | --- | --- |
| **v1** | [`bench/v1.json`](bench/v1.json) | 310 symbolic configs (80 regs, 9 opcodes, `weakint`/`int8`), seeds `29`/`71`, budget `128`, 16 mutations | Regression suite (mutations saturate at 16/16) |
| **v2** | [`heldout/v2.json`](heldout/v2.json), [`heldout/control.json`](heldout/control.json) | 20 symbolic mutation sites outside v1, fresh seeds `401`/`809`, budget `128` | Regression suite (retired from blind holdout after filling rule 100 gap) |
| **v3** | [`holdout_v3/v3.json`](holdout_v3/v3.json) | 14 unseen sites disjoint from v1/v2 across **14 opcodes** (adds `AND`/`OR`/`XOR`/`SHL`/`SHR`), fresh seeds `613`/`977`, budget `128` | **Active blind holdout** (do not tune generator on it) |
| **Attribution** | [`attribution/study.json`](attribution/study.json), [`coverage-attribution.json`](coverage-attribution.json) | 64-arm 2⁶ factorial (Structure, Vocab, Correlation, Width, Guidance, Replay) at budget `32`, plus 4-arm cold check at `128` | Mechanism ablation |
| **Guard census** | [`guard-census.json`](guard-census.json), [`coverage-inline.json`](coverage-inline.json) | First example per ordered action across 234 supported v1 configs (543 replays) | Viz branch-visibility audit |

## Baselines

This branch modifies **only** `extra/uop_investigator/` and `test/testextra/uop_investigator/` — `tinygrad/` remains at `7fddbdc19`.

| Metric | `tools/uop-inline-guards` (`56743d472`) | `tools/uop-investigator-docs` (`3cff70256`) |
| --- | ---: | ---: |
| Production code (`extra/uop_investigator/*.py`) | 9 modules, 2,805 physical / 2,436 handwritten lines | 9 modules, 2,823 physical / 2,447 handwritten lines |
| v1 configs called / replaced / equal / declined | 234 / 206 / 204 / 123 (of 310) | **234 / 206 / 204 / 123** (of 310) |
| v1 checked unit boundaries / legacy slot | 33 / 84 (34 with ablation arm `100110`) | **33 / 84** |
| v1 completed default / bottom-up traversals | 137 / 151 (fired: 137 / 156) | **139 / 153** (fired: 139 / 158) |
| v1 accepted probes / unique UIR / typed topologies | 58,124 / 35,541 / 11,951 | **58,124 / 35,537 / 11,962** |
| v1 target-equal wins / ordered errors / bottom-up errors | 25,998 / 117 / 28 | **26,005 / 117 / 30** |
| v1 mutations detected | 16/16 (saturated) | **16/16** |
| v2 mutations detected (seeds `401` / `809` / pooled) | 18/20 / 19/20 / **19/20** | **20/20** (`401`: 20/20, `809`: 20/20; `select/unshifted-clamp` killed on probe 0, even with `vocabulary=None`) |
| v3 blind holdout (seeds `613` / `977` / pooled, 444 targets) | 13/14 / 12/14 / **13/14** | **13/14** (`613`: 13/14, `977`: 12/14; `compare/lt-neg-const-flip` missed) |
| Viz guarded replays visible (`guard-census.json`) | **244/244 (100%)** vs. 46/244 (18.9%) before bytecode tracing | unchanged |
| Attribution at budget `128` (unit boundaries) | 0 (neither) · 19 (guidance) · 27 (correlation) · **33 (both)** | unchanged |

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

# v3 blind holdout (14 unseen sites, 14 opcodes, seeds 613/977)
python3.11 -m "$pkg.holdout_v3" verify
python3.11 -m "$pkg.holdout_v3" capture "$candidate" "$root/candidate-v3"
python3.11 -m "$pkg.holdout_v3" score "$root/candidate-v3"

# 64-arm attribution & full-budget cross-check
python3.11 -m "$pkg.attribution.capture" "$root/attr" -j 6
python3.11 -m "$pkg.attribution.score" "$root/attr" -j 6
python3.11 -m "$pkg.attribution.crosscheck" "$root/full" -j 4

# Guard census check against a v1 capture directory
python3.11 -m "$pkg.guard_census" "$root/v1" | diff -u test/testextra/uop_investigator/guard-census.json -
```

## Notes

- Because `select/unshifted-clamp` in `v2` informed the shifted-arm relation in `vocabulary.correlated()`, **`v2` is now a regression suite**. Reserve fresh, unseen mutation sites for a future `v3` blind evaluation.
- **Line-count counting rule** (for historical comparison only): nonblank lines under `extra/uop_investigator/*.py`, excluding `#`-only comment lines and full AST docstring spans.
