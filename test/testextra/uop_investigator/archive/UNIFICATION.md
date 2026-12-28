# Investigator consolidation against the 2,441-line control

The [candidate](https://github.com/rbellamy/tinygrad/commit/e2311c4e7780d92de3683bee94b024b8ead8e964)
removes **112 of the requested 319 lines** from the
[frozen control](https://github.com/rbellamy/tinygrad/commit/3ab488e6790fe3e09eb6ff55413282b37a39ba5c).
The 2,122-line target remains 207 lines away.

## What changed

The compiler hooks for device probes and workload inspection now share a
capture context. The property runner owns the partition, comparison and
direct primitive checks. Rule planning, guard studies and guided sampling
share dispatch and contrast scoring. The contrast index supplies the changed
axis, so scoring no longer searches the coordinates again. The sampler
computes topology on demand and records a parent's outcome once when it
queues related inputs. Corpus storage and fragment transfer live together.

The ten CLI commands and the documented Python entry points remain.
[Internal import paths](../../../../extra/uop_investigator/README.md#consolidated-search)
changed. The compiler, Viz, dependency set, bundled seeds and v1 evaluator
are unchanged.

| Production code | Values | Native | 2,599 | 2,441 | Candidate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python modules | 22 | 22 | 18 | 13 | 8 |
| Physical lines | 3,586 | 3,636 | 2,977 | 2,804 | 2,680 |
| Handwritten lines | 2,995 | 3,032 | 2,599 | 2,441 | 2,329 |

The [counting rule](CONSOLIDATION.md#size-and-design) includes production
Python under `extra/uop_investigator` and excludes blank lines, comment-only
lines and every line in an AST docstring. Tests, documentation and the
corpus are outside the count. The candidate removes 4.6% this pass and 23.2%
from native domains.

| Responsibility | Frozen control | Candidate | Removed |
| --- | ---: | ---: | ---: |
| Rules and guard search | 549 | 524 | 25 |
| Property runner and device checks | 306 | 278 | 28 |
| Graph inspection and compiler workloads | 357 | 336 | 21 |
| Vocabulary and corpus | 356 | 336 | 20 |
| Campaign | 135 | 128 | 7 |
| Structural solver and domains | 354 | 349 | 5 |
| CLI | 279 | 275 | 4 |
| Integer oracle | 105 | 103 | 2 |
| **Total** | **2,441** | **2,329** | **112** |

## Independent coverage and replay

Each of the five clean subjects was captured and scored again under
[frozen v1](COVERAGE.md). All four historical scores match the published
hashes. Each of the five candidate reports matches both recent controls after
removing only the revision ID. This checks probe order, rejected counts,
graphs, dispatch, checks and retention. The independent scores are identical
after removing source metadata.

Each configuration is a registration, opcode and preferred dtype. The union
combines the observed IDs across four controls and pools seeds 29 and 71.
Both endpoints of any credited contrast must still occur in the same run.
The [data file](../coverage-unification.json) includes set hashes, individual
missing IDs, per-seed changes, failure examples and all timed samples.

| Measure | Values | Native | 2,599 | 2,441 | Union | Candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Called | 234 | 234 | 234 | 234 | 234 | 234 |
| Replaced | 190 | 205 | 206 | 206 | 206 | 206 |
| Independently equal replacement | 188 | 204 | 204 | 204 | 204 | 204 |
| Declined | 123 | 123 | 123 | 123 | 123 | 123 |
| Checked one-slot contrast | 64 | 81 | 84 | 84 | 84 | 84 |
| Checked unit boundary | 31 | 32 | 33 | 33 | 33 | 33 |
| Completed default traversal with target firing | 101 | 93 | 137 | 137 | 137 | 137 |
| Completed bottom-up traversal with target firing | 132 | 114 | 151 | 151 | 151 | 151 |

No successful pooled configuration was lost. The candidate preserves 153
observed source orders, 39 result/parameter dtype combinations and six
distinct ordered error signatures. All subjects detected 12 numerical and
four priority mutations on each seed, confirming 32 first witnesses each.
These mutations now measure regression coverage.

The candidate matches the new control's 58,124 probes, 35,541 distinct UIR
inputs and 11,951 typed topologies summed by cohort. The differences against
the older graph inventories [remain](CONSOLIDATION.md#input-overlap).
Separate [offline replay](../replay_union.py) across all 232,004 historical
observations reconstructed 122,954 distinct configuration/input pairs and
reproduced every isolated action, ordered action and winner. Replay can add
stored values to a chart. It earns no cold-search credit.

### Where coverage is still incomplete

Of 310 configurations, 72 remain excluded and four remain unresolved.
The same 117 ordered errors and 28 bottom-up traversal errors occurred.
The extra MAX traversal from the earlier study again raised
`123/ZeroDivisionError` outside the v1 score.

The per-seed results match the 2,441-line control. Relative to the four-way
union, the candidate still lacks four checked unit and six checked one-slot
observations on particular seeds, plus 40 default and 56 bottom-up completed
target firings. It also lacks 17 pooled undefined and two over-limit
diagnostics. Neither earns equality credit.

## Additional checks

All 780 guard and vocabulary runs and all bitwise reports match native
domains and both newer controls. The oldest version has 12 additional
ordered skips. The original 614-case bitwise plan and the current 701-case
plan overlap on 320 cases. Replaying both plans reproduces their respective
summaries, coverage, serialized exploration results and traversals across
995 distinct registration/input combinations.

Both matcher modes passed 96 tests and 304 subtests each. Ruff and mypy
passed. The added test checks that repeated coordinates never produce a
contrast and that the source order selector never counts as an operand edit.

The additional comparison matched 11 JSON reports after removing the
synthesis revision and map timing sample. All 382 saved UIR files and
the standalone reproducer output matched exactly. These runs used CPU LLVM,
all seven primitive operations, two rounds of comparisons and partition
checks with seed 29, and one map workload measurement. The comparison
campaign returned status 1 on both versions with the same four witnesses
and 11 malformed arities accepted by the verifier.

## Timing

Median seconds for three fresh processes per cell. MAX covers 5,632 probes,
and Common covers 4,096 probes on 16 selections. Each timer includes imports
and campaign execution. Capture, offline scoring and replay are outside the
timed runs.

| Workload | Values | Native | 2,599 | 2,441 | Candidate | Change vs 2,441 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAX wall | 17.809 | 10.812 | 6.604 | 6.115 | 5.560 | -9.1% |
| MAX CPU | 17.715 | 10.780 | 6.585 | 6.087 | 5.530 | -9.2% |
| Common wall | 8.995 | 9.461 | 6.365 | 4.887 | 4.492 | -8.1% |
| Common CPU | 8.936 | 9.438 | 6.346 | 4.861 | 4.489 | -7.7% |

The first Values MAX process overlapped a separate comparison of the saved
reports for about 14 seconds. Its 17.809-second sample is included. The other
two Values MAX samples were 10.400 and 18.770 seconds. The control and
candidate timing runs started after that check had finished.

The separate head-to-head check ran four adjacent pairs per workload,
with the control first in pairs one and four. The candidate was faster in
2 of four MAX pairs and 3 of four Common pairs by wall time.

| Workload | 2,441 | Candidate | Change vs 2,441 |
| --- | ---: | ---: | ---: |
| MAX wall | 6.0350 | 5.6645 | -6.1% |
| MAX CPU | 6.0165 | 5.6435 | -6.2% |
| Common wall | 5.0710 | 4.4765 | -11.7% |
| Common CPU | 5.0605 | 4.4630 | -11.8% |

Both median comparisons favor the candidate. The individual pairs show
run-to-run variability, especially on MAX. These observations apply to these
two workloads on this machine.

## Reproduction

Start with the [v1 environment and original worktrees](COVERAGE.md#reproduce).
Use a clean checkout of this report for the evaluator. Use a new directory
for each capture. The measured candidate precedes this documentation commit.

```sh
git worktree add --detach "$root/consolidated" bd973cca5a637a22c7196a6775256dd225b1792c
git worktree add --detach "$root/control" 3ab488e6790fe3e09eb6ff55413282b37a39ba5c
git worktree add --detach "$root/candidate" e2311c4e7780d92de3683bee94b024b8ead8e964
for name in consolidated control candidate; do
  for mode in capture score; do
    python -m test.testextra.uop_investigator.bench "$mode" "$root/$name" "$root/$name-out" --jobs 4
  done
done
python -m test.testextra.uop_investigator.replay_union \
  "$root/values-out" "$root/native-out" "$root/consolidated-out" "$root/control-out"
```

Run the [full report comparison](REDUCTION.md#reproduction) on control and
candidate. For timing, run the [same timer](CONSOLIDATION.md#reproduction)
from each subject root with `PYTHONPATH=.`. For each workload, run in table
order, then reverse table order, then native, candidate, values, control,
consolidated. The head-to-head check follows the five-subject comparison.
