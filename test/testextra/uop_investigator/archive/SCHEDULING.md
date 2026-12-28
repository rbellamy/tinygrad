# Scheduling and validation against the 2,329-line control

The [frozen candidate](https://github.com/rbellamy/tinygrad/commit/4fbfd3a7df3959794a90329b58d6934d92b7e30e)
removes **30 of the requested 207 handwritten lines**. That leaves 177 to
reach 2,122. The [control](https://github.com/rbellamy/tinygrad/commit/3b61c8ca77d0942385f558a74ca596a7bdbff0c4)
and candidate both detected **16/16 on v1 and 19/20 on v2**. The expanded
coverage union and historical replay are intact.

| Production Python | Control | Candidate | Change |
| --- | ---: | ---: | ---: |
| Modules | 8 | 8 | 0 |
| Physical lines | 2,680 | 2,656 | −24 |
| Handwritten lines | 2,329 | 2,299 | −30 (1.3%) |

The [existing count](CONSOLIDATION.md#size-and-design) excludes blanks,
comment-only lines and AST docstrings. Tests, the comparison driver,
documentation and the corpus are outside production. No production code
was relocated to those files. The prior control already shared much of the
dispatch loop. Most of the remaining scheduling code controls which inputs
are proposed, and the ablations show that removing a source changes the set
of demonstrated capabilities.

## What changed

`rules.search` schedules replay, retained prefixes, projected mutations, constant-folding
controls and fresh search. `rules.campaign` selects the settings for the guard studies
and literal sweeps. The loop rejects duplicate points before counting attempts, then
checks duplicate graphs across charts. Only admitted observations go back to the
sampler. The projection and retained-input quotas still apply independently. The
scheduler keeps source labels, rejected inputs and unavailable replay entries separate.

The scalar checker handles division, shifts, extents and possible signed overflow
in one pass. The campaign can resolve imprecise overflow bounds by exhaustive
evaluation. Guard studies can still use the less restrictive checks. Restoration,
projection and probing share bounded, batch-local admissibility results. Graph
verification keys on the native bounds-check context. The same canonical UIR check
serves rule scoring, restoration and replay. These caches never supply proposals.

Both matcher modes passed 107 tests and 304 subtests apiece. The three new tests
cover interleaving, quotas and feedback, duplicate graphs across charts, and changes
to the native bounds-check setting. Ruff and mypy passed on production code.
The compiler, Viz, bundled corpus, dependency set and frozen evaluators are unchanged.

## Scope of the coverage claim

The control and candidate were captured afresh. Their five reports agree after
removing the revision and their independently scored results agree after removing
subject metadata. The four older reports were checked against their archived scores.
The 310 configurations include 72 exclusions and four unresolved cases. A checked
boundary requires a replacement and a decline a single unit apart in the same run,
with agreement on the entire defined grid for the replacement.

| Outcome | Standard v1, both versions | Including the ablations, both versions |
| --- | ---: | ---: |
| Target called | 234 | 234 |
| Target replaced | 206 | 206 |
| Independently equal | 204 | 205 |
| Target declined | 123 | 123 |
| Checked unit boundary | 33 | 34 |
| Failure signatures | 6 | 6 |
| v1 mutations detected | 16/16 | 16/16 |

The standard campaigns admitted 58,124 probes with 35,541 distinct UIR graphs
and 11,951 typed topologies. Checked single-slot edits covered
84 configurations. Completed default and bottom-up graph traversals reached
137 and 151 configurations respectively. The 117 ordered dispatch errors, 28
bottom-up errors and additional MAX traversal error persisted. Both subjects
confirmed all 32 first witnesses in v1, one per mutation per seed.

The [factorial design](ATTRIBUTION.md) compares all 64 settings at 32 probes
per configuration per seed and four cold settings at 128. The ordered input
hashes include attempt, projection, replay and mutation counts. The additional
[observations](../coverage-additions.json) at 136/MUL/int8 and 97/ADD/int8 were
found in arm `100110` with seed 137. They do not count toward the default v1
score. The extra ADD case still exercises only one branch.

Offline replay reconstructed 122,954 distinct configuration/input combinations
from 290,128 historical observations and reproduced all isolated actions, ordered
actions and winners. Replay can extend coordinates and earns no discovery credit.
The 780 guard and vocabulary trials matched the control. Replaying the 614-case
and 701-case bitwise plans reproduced their respective serialized summaries,
coverage, exploration and traversals across 995 distinct cases. The additional
11 JSON reports matched after removing the synthesis revision and the single
map timing sample. The 382 UIR files and standalone reproducer output matched.

The [historical differences](UNIFICATION.md#where-coverage-is-still-incomplete)
remain. Pooling across seeds preserves the demonstrated capabilities. Some IDs
still occur on different seeds than in older versions. The oldest version also
had 12 extra ordered skips, and 17 undefined and two over-limit diagnostics
in the pooled historical union remain absent. No such difference exists
between this candidate and the 2,329-line control.

## First use of the second mutation suite

The [candidate](https://github.com/rbellamy/tinygrad/commit/4fbfd3a7df3959794a90329b58d6934d92b7e30e)
was frozen on the fork before starting the [v2 evaluator](../heldout/v2.json).
The evaluator verified the [control capture](../heldout/control.json) and a fresh
candidate capture. Only after both were locked did the evaluator score either
subject. All five family hashes, status counts and first witnesses matched.

| Cold seed | Admitted probes per subject | Control | Candidate |
| --- | ---: | ---: | ---: |
| 401 | 29,068 | 18/20 | 18/20 |
| 809 | 29,068 | 19/20 | 19/20 |
| Pooled | 58,136 | 19/20 | 19/20 |

Only seed 809 detected `closure/false-assumption`. Both seeds missed
`select/unshifted-clamp` at registration 100. Across 6,432 inputs of the right
root opcode, 5,758 missed the pattern, 126 were preempted and 540 were declined.
The remaining eight activated the mutation, but the stock and mutated outputs
agreed on every checked assignment.

A future investigation should measure whether sampled values distinguish
reachable branches. Treat v2 as a regression suite if it informs development.
No v2 examples were put into
the generator or the corpus.

### Capture integrity

The first v2 capture failed the clean-checkout check before scoring. A
temporary file named `struct.py` shadowed the standard library and applied an old
experiment in the detached subject. The published commit was untouched. The
failed capture was discarded and the checkout restored to the exact frozen tree.
The successful v2 capture and paired scoring used that tree. The v1 capture,
scoring and legacy generation had already finished before the incident.
Historical replay, the older bitwise plan and the two extra observations ran
again on a separate clean checkout. All 25 potentially overlapping factorial
jobs, including a scheduling margin, were independently recaptured there.
Each file matched the corresponding frozen SHA-256. The full-budget runs
started after restoration. The reproduction driver checks checkout identity
as results arrive.

## Fresh-process timings

All coverage jobs finished before timing started. The timer includes imports
and runs one campaign in a new Python process each time. MAX exercises the
CLI with 5,632 probes on the current subjects. Common uses 16 configurations
and 4,096 probes. Both use seeds 29 and 71. Each table entry is a median
in seconds. The [data file](../coverage-scheduling.json) includes the individual
wall and process CPU times.

### Three runs per version and workload

| Version | MAX wall | MAX CPU | Common wall | Common CPU |
| --- | ---: | ---: | ---: | ---: |
| Values | 10.128 | 10.080 | 8.411 | 8.376 |
| Native | 8.946 | 8.927 | 7.804 | 7.790 |
| 2,599 | 6.497 | 6.469 | 5.180 | 5.176 |
| 2,441 | 5.885 | 5.857 | 4.762 | 4.747 |
| 2,329 | 5.659 | 5.582 | 4.441 | 4.431 |
| 2,299 | 5.040 | 5.026 | 4.395 | 4.364 |
| Change vs 2,329 | -10.9% | -10.0% | -1.0% | -1.5% |

### Four additional adjacent pairs per workload

The control ran first in pairs one and four. Change is the ratio of the
two medians minus one. The final column counts individual pairs where the
candidate took less time.

| Measure | Control | Candidate | Change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| MAX wall | 5.5195 | 5.2785 | -4.4% | 3/4 |
| MAX CPU | 5.5070 | 5.2650 | -4.4% | 3/4 |
| Common wall | 4.6960 | 4.6650 | -0.7% | 2/4 |
| Common CPU | 4.6790 | 4.6510 | -0.6% | 2/4 |

MAX improved by 4.4% in the paired comparison and won three pairs. In the
fourth pair the candidate took 6.360 seconds against 5.549 for the control.
Common improved by 0.7% and split the wins. I would treat Common as flat
and the MAX result as a modest improvement on this machine. These samples
cannot establish a general speedup.

## Reproduction

Use Python 3.11 and the [pinned environment](COVERAGE.md#reproduce). Run
from the report checkout. The original evaluator still checks its own control
tree. The [candidate driver](../compare_arms.py) checks the frozen candidate tree
and calls the original capture functions. All outputs go outside the checkouts.

```sh
export DEV=CPU:LLVM SPEC=1 CHECK_OOB=0 UPAT_COMPILE=1 VIZ=0
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=""
root=$(mktemp -d)
pkg=test.testextra.uop_investigator
driver=$PWD/test/testextra/uop_investigator/compare_arms.py
git worktree add --detach "$root/control" 3b61c8ca77d0942385f558a74ca596a7bdbff0c4
git worktree add --detach "$root/candidate" 4fbfd3a7df3959794a90329b58d6934d92b7e30e
git worktree add --detach "$root/evaluator" 8d803d5b359db38c899fc4fa1eff562f6361a9b3
(
  cd "$root/evaluator"
  for name in control candidate; do
    for mode in capture score; do
      python -m "$pkg.bench" "$mode" "$root/$name" "$root/$name-v1" --jobs 4
    done
    python -m "$pkg.heldout" capture "$root/$name" "$root/$name-v2"
  done
  python -m "$pkg.heldout" pair "$root/control-v2" "$root/candidate-v2" "$root/v2.json"
)
(cd "$root/candidate" && python -P "$driver" "$root/arms" -j 7)
(cd "$root/evaluator" && python -m "$pkg.attribution.score" "$root/arms/attribution" -j 5)
```

For historical inputs, use the [older checkouts](UNIFICATION.md#reproduction)
and the [additional commands](REDUCTION.md#reproduction). Run
`python -m test.testextra.uop_investigator.replay_union` from the candidate
with the Values, Native, 2,599, 2,441 and 2,329 v1 capture directories.
Use the [same timer](CONSOLIDATION.md#reproduction) from each subject with
`PYTHONPATH=.`. For each workload the six-version order was table order,
reverse order, then Native, candidate, Values, 2,329, 2,599 and 2,441.
The paired check ran after all six-subject trials.
