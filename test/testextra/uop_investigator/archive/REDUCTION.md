# UOp investigator reduction against the 2,599-line control

The [candidate](https://github.com/rbellamy/tinygrad/commit/da3571444de57e47851a4e3a846dd918b058d06d)
removes **158 of the requested 477 lines**. It produces the same five complete
cold reports as the [frozen control](https://github.com/rbellamy/tinygrad/commit/bd973cca5a637a22c7196a6775256dd225b1792c)
after excluding revision IDs. This includes every input, probe order, rejection
count, dispatch decision, oracle result and retention decision.

## Size

| Production Python | Values | Native | Control | Candidate |
| --- | ---: | ---: | ---: | ---: |
| Modules | 22 | 22 | 18 | 13 |
| Physical lines | 3,586 | 3,636 | 2,977 | 2,804 |
| Handwritten lines | 2,995 | 3,032 | 2,599 | 2,441 |

The [original count](CONSOLIDATION.md) excludes blank lines, comment-only
lines and full docstring spans in the Python AST. Only the investigator package
counts. The reduction is 6.1% this pass and 19.5% from native domains. Reaching
2,122 would require another 319 lines.

Grouping the old and new modules by responsibility shows where code was
actually removed. The vocabulary and integer module mergers together saved
only ten lines.

| Handwritten lines by responsibility | Control | Candidate | Removed |
| --- | ---: | ---: | ---: |
| CLI, graph inspection and pipeline | 682 | 636 | 46 |
| Device checks, property runner and partition | 339 | 306 | 33 |
| Structural synthesis and rule plans | 562 | 533 | 29 |
| Guards and sampling | 398 | 370 | 28 |
| Campaign and corpus | 234 | 222 | 12 |
| Vocabulary and relations | 275 | 269 | 6 |
| Integer evaluation and oracle | 109 | 105 | 4 |
| **Total** | **2,599** | **2,441** | **158** |

Rule plans and synthesis now consume one breadth-first stream of assignments.
Only rule plans request negative controls. The sampler keeps state local to
a guard search. Relation proposals share the vocabulary module. The finite
integer oracle evaluates shared subexpressions once per assignment and both
sides use the same parameter bindings. Comparison contracts and direct ALU
probes live alongside the comparison campaign. All ten CLI commands remain.
See the [module changes](../../../../extra/uop_investigator/README.md#consolidated-search)
for Python imports.

## Frozen coverage

The [v1 protocol](COVERAGE.md), compiler and seed files are unchanged.
The two original captures were rescored and the control and candidate were
captured and scored afresh. The [results](../coverage-reduction.json) include
tree IDs, per-set hashes, missing IDs, failures and individual timings.
For each metric, union the registration/opcode/preferred-dtype IDs from all
three earlier versions after pooling seeds 29 and 71. Each contrast still
requires both endpoints within one seed.

| Configuration measure | Values | Native | Control | Union | Candidate | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Called | 234 | 234 | 234 | 234 | 234 | 0 |
| Replaced | 190 | 205 | 206 | 206 | 206 | 0 |
| Independently equal replacement | 188 | 204 | 204 | 204 | 204 | 0 |
| Declined | 123 | 123 | 123 | 123 | 123 | 0 |
| Checked one-slot contrast | 64 | 81 | 84 | 84 | 84 | 0 |
| Checked unit boundary | 31 | 32 | 33 | 33 | 33 | 0 |
| Completed default traversal with target firing | 101 | 93 | 137 | 137 | 137 | 0 |
| Completed bottom-up traversal with target firing | 132 | 114 | 151 | 151 | 151 | 0 |

The candidate preserves all 39 realized result/parameter dtype combinations,
153 observed source orders and six ordered error signatures. All four versions
detect all 12 numerical and four priority mutations on each seed and confirm
all 32 first witnesses. These faults are now regression controls.

The control and candidate each ran 58,124 probes across 234 of 310 configurations.
There are 72 exclusions and four unresolved configurations at registration 79.
Each recorded 117 ordered errors and 28 bottom-up traversal errors. Each had
25,998 independently equal target wins, 3,966 over the assignment limit
and seven undefined. A separate bottom-up traversal of the generated MAX
input at 96/MAX/weakint, seed 71, probe 36, again raised `ZeroDivisionError`
at registration 123. It contributes no v1 credit.

### Limits of the union claim

All per-seed results match the new control. The older versions found some
observations on different seeds. Against the three-way union the candidate
still misses four seed-specific checked unit boundaries, six checked one-slot
contrasts and 40 default and 56 bottom-up completed target firings. Across
pooled configurations it lacks 17 earlier undefined and two over-limit
diagnostics. The benchmark grants neither diagnostic equality credit.

The candidate regenerates all of the control's 35,541 distinct UIR inputs
and 11,951 typed topologies, summed by cohort. The older graph inventories
differ, as detailed in the [earlier comparison](CONSOLIDATION.md#input-overlap).
In a separate replay after generation, all 122,954 distinct configuration/input
pairs from 173,880 historical probes passed admission, rebuilt exactly from
solver coordinates and reproduced isolated action, ordered action and winner.
Replay can extend the chart with recorded values. It earns no cold-search credit.

## Additional checks

The 780 guard and vocabulary runs and the full bitwise plan, metrics,
exploration and traversals match the control and native domains. The values
version's 12 additional ordered skips remain absent. Both UPat modes passed
95 tests and 304 subtests each. Ruff and investigator mypy passed.

An extra CPU LLVM comparison used seed 29, all seven supported primitive
operations and two rounds each of partition and comparison probes. Saved
reports match, including the comparison campaign's four witnesses and 11
invalid arities accepted by the verifier. Both versions returned status 1
for that campaign. The map workload reports match after excluding timing
samples. The CLI fixture scan covered 152 fixtures and 304 trials. Structural
synthesis for MAX, ADD and MUL produced 92 scalar and 26 other witnesses.

## Timing

Median seconds across three fresh processes per cell, including imports and
campaign execution. MAX used 5,632 probes. Common used 4,096 on the same 16
selections as v1. The offline scorer and replay are outside the timers.

| Workload | Values | Native | Control | Candidate | Change vs control |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAX wall | 12.264 | 10.627 | 7.238 | 7.715 | +6.6% |
| MAX CPU | 12.169 | 10.564 | 7.191 | 7.694 | +7.0% |
| Common wall | 9.705 | 10.114 | 6.904 | 5.231 | -24.2% |
| Common CPU | 9.665 | 10.094 | 6.877 | 5.217 | -24.1% |

Each workload ran sequentially in the order values/native/control/candidate,
candidate/control/native/values and native/candidate/values/control. With
three samples these are local measurements of two workloads.

## Additional timing check

The three MAX wall samples for the candidate ranged from 6.560 to 8.318 s.
To check sensitivity to run order, a separate measurement ran the same two
workloads with four adjacent pairs each. The control ran first in pairs one
and four. The candidate ran first in pairs two and three. These medians are
reported separately from the frozen comparison.

| Workload | Control | Candidate | Change vs control |
| --- | ---: | ---: | ---: |
| MAX wall | 7.1625 | 6.8400 | -4.5% |
| MAX CPU | 7.1240 | 6.8250 | -4.2% |
| Common wall | 5.6385 | 5.8290 | +3.4% |
| Common CPU | 5.6275 | 5.7950 | +3.0% |

Both workloads reverse direction between the two comparisons. The candidate
won two of four MAX pairs and one of four common pairs. These runs do not
establish a repeatable speedup or slowdown relative to the control.

## Reproduction

Use the pinned environment and original worktrees from [v1](COVERAGE.md).
Run the [timing script](CONSOLIDATION.md#reproduction) from each subject root.
The candidate commit precedes this report.

```sh
git worktree add --detach "$root/control" bd973cca5a637a22c7196a6775256dd225b1792c
git worktree add --detach "$root/candidate" da3571444de57e47851a4e3a846dd918b058d06d
for subject in control candidate; do
  for mode in capture score; do
    python -m test.testextra.uop_investigator.bench "$mode" "$root/$subject" "$root/$subject-out" --jobs 4
  done
done
python -m test.testextra.uop_investigator.replay_union "$root/values-out" "$root/native-out" "$root/control-out"
```

Compare the full reports independently of the scorer. Run with the same
`root` directory as above.

```sh
python - "$root" <<'PY'
import json, sys
from pathlib import Path
from test.testextra.uop_investigator.bench.score import FAMILIES
root = Path(sys.argv[1])
def report(subject, name, provenance):
  data = json.loads((root / (subject + "-out") / (name + ".json")).read_text())
  del data[provenance]
  return data
for family in FAMILIES:
  assert report("control", family, "revision") == report("candidate", family, "revision")
assert report("control", "result", "source") == report("candidate", "result", "source")
PY
```
