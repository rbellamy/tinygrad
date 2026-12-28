# UOp investigator consolidation

The [measured implementation](https://github.com/rbellamy/tinygrad/commit/d03d829bd83c45f7b103898b7caa12f989ed27a8)
retains the union of both versions' successful configuration-level observations.
It misses the size target. Individual seeds and graph inventories still differ.

## Size and design

| Measure | Value synthesis | Native domains | Consolidated |
| --- | ---: | ---: | ---: |
| Python modules | 22 | 22 | 18 |
| Physical lines | 3,586 | 3,636 | 2,977 |
| Handwritten lines | 2,995 | 3,032 | 2,599 |

Count nonblank Python lines under `extra/uop_investigator` after excluding
comment-only lines and the full AST spans of docstrings. Tests, documentation
and corpus files are outside the count. The 30% threshold from native domains
is 2,122 lines. This pass removes 433 lines (14.3%) and leaves 477 to go.

The native solver emits binding paths together with its constructed UOp.
The sampler, literal sweeps and replay use those coordinates. A single dispatch
path records the isolated and ordered outcomes and checks the live matcher.
Reports and corpus retention share the computed contrast pairs. The ten CLI
commands now use one parser. Internal module locations changed as described
in the [tool README](../../../../extra/uop_investigator/README.md).

## Cold discovery

Rescoring both original cold captures with the frozen v1 evaluator reproduced
the original results byte-for-byte. The consolidated version ran from a clean checkout with no corpus.
See [the v1 protocol](COVERAGE.md) for the compiler tree, original revision pins,
five cohorts, exclusions, mutation definitions and limits. The v1 cases have
informed this work. They now serve as regression controls.

A configuration is a registration, opcode and preferred dtype. The table
unions the two seeds within each subject, then compares actual member IDs
against the union of the two original subjects. A boundary always needs both
sides within the same seed. The [recorded results](../coverage-consolidated.json)
include set digests, additions, losses, first failure witnesses and raw timings.

| Configurations | Values | Native | Union | Consolidated | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Called | 234 | 234 | 234 | 234 | 0 |
| Replaced | 190 | 205 | 205 | 206 | 0 |
| Independently equal replacement | 188 | 204 | 204 | 204 | 0 |
| Declined | 123 | 123 | 123 | 123 | 0 |
| Skipped | 167 | 175 | 178 | 181 | 0 |
| Identity | 0 | 0 | 0 | 3 | 0 |
| One-slot contrast | 67 | 84 | 84 | 85 | 0 |
| Checked one-slot contrast | 64 | 81 | 83 | 84 | 0 |
| Checked unit boundary | 31 | 32 | 33 | 33 | 0 |
| Completed default traversal with target firing | 101 | 93 | 114 | 137 | 0 |
| Completed bottom-up traversal with target firing | 132 | 114 | 140 | 151 | 0 |

The search reached 153 of 203 source orders, 65 of 80 registrations and 117 of
155 registration/opcode pairs. It retained all 38 observed result/parameter
dtype combinations and added one. Of 310 configurations, 72 remain excluded
and four remain unresolved. Both preferences for CMPEQ and CMPNE at registration
79 are still unresolved. Undefined and over-limit evaluations earn no equality
credit. The independent scorer found 25,998 equal target wins, seven undefined
and 3,966 over-limit wins. It found no disagreement with an equality label.

The same seed does not always find the same evidence. Four of 65 previously
seen checked unit observations disappeared, all on seed 29. They are both
preferences for 101/MAX and the int8 preference for 45/MUL and 84/ADD.
One was added at 107/CMPLT/weakint on seed 71. Six checked one-slot
observations, two independent equalities and two declines also changed seeds
or disappeared on one seed. First-input traversal lost 40 default and 56
bottom-up configuration/seed observations, gaining 39 and 21 respectively.

## Faults and traversal

The consolidated version exposed all 12 numerical and four priority mutations
on both seeds. The investigator confirmed all 32 first witnesses. Both original
versions also scored 32/32, so these controls cannot rank the three versions.

There were 117 ordered errors across 58,124 probes. The same six distinct
signatures from the union reappeared. Registration 41 raised `TypeError` on
CMPEQ and CMPNE. Registration 123 raised both `AssertionError` and
`ZeroDivisionError` on DIV and MOD. The count includes repeated observations.

All 468 default first-input traversals returned. Bottom-up traversal reported
28 fixed-point errors. The value-synthesis baseline also encountered nine
bottom-up division errors on MAX in its first-input sample. The reduced
version encountered none in that sample. A **separate** bottom-up traversal
of generated MAX inputs reproduced `123/ZeroDivisionError` on 96/MAX/weakint,
seed 71, zero-based probe 36. This observation is excluded from the v1 score.

## Input overlap

| Per-cohort totals | Values | Native | Union | Consolidated | Also in union | New |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Typed topologies | 11,250 | 10,472 | 19,177 | 11,951 | 5,968 | 5,983 |
| Exact canonical UIR | 34,097 | 35,644 | 63,157 | 35,541 | 16,391 | 19,150 |

For each cohort, compare the sets of input UIR and the shapes returned by
`bench.reference.geometry`, then sum the counts. The search generated more
shapes than either original version in four cohorts. WHERE reached 1,609
against 1,737 and 1,364. The exact input union alone exceeds the probe budget.

After generation, [offline replay](../replay_union.py) reproduced all
94,640 distinct configuration/input combinations across 115,756 recorded
probes in 234 configurations, with no dispatch drift.

The replay check deduplicates graph text within each configuration. It rejects
disagreement between repeated observations, validates each UIR against the
current spec and pattern, and uses `coordinates(extend=True)` to admit stored
values into the solver's existing structural alternatives. It then rebuilds
the exact graph and checks isolated action, ordered action and winner against
the original observation. The check starts after the scored cold runs. Its
inputs never enter the search or the mutation suite.

The separate guard and vocabulary studies matched all 780 native run records.
The older values branch has 12 additional ordered skips. No isolated or ordered
replacement, decline, identity or contrast was lost in those studies. The
bitwise plan, exploration, summary and traversals matched native domains.
Both UPat modes passed 93 tests and 304 subtests each. Ruff and investigator
mypy passed. The compiler, benchmark, seed files and Viz are unchanged.

## Timing

Median seconds across three samples. A negative change means less elapsed time.

| Workload | Values | Native | Consolidated | vs values | vs native |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAX wall | 10.722 | 11.920 | 8.423 | -21.4% | -29.3% |
| MAX CPU | 10.626 | 11.903 | 8.384 | -21.1% | -29.6% |
| Common wall | 9.140 | 8.745 | 5.469 | -40.2% | -37.5% |
| Common CPU | 9.100 | 8.686 | 5.447 | -40.1% | -37.3% |

Both wall-time medians improved over both baselines in this run. Any speedup
claim is limited to these workloads and this machine.

Each workload ran in fresh Python 3.11 processes, with the subjects ordered
values/native/consolidated, consolidated/native/values and native/consolidated/values.
The timer includes imports and campaign execution. It excludes the offline scorer.
MAX runs all 28 CLI selections for 5,632 accepted probes. Common uses the same
16 MAX selections as v1 for 4,096 probes. Equal probe counts can involve
different numbers of rejected proposals and checked assignments.

## Reproduction

Use the clean controls and environment variables from [v1](COVERAGE.md).
Run from the checkout containing this report. The scored subject is pinned
before documentation was added.

```sh
git worktree add --detach "$root/reduced" d03d829bd83c45f7b103898b7caa12f989ed27a8
for mode in capture score; do
  python -m test.testextra.uop_investigator.bench "$mode" "$root/reduced" "$root/reduced-out" --jobs 4
done
python -m test.testextra.uop_investigator.replay_union "$root/values-out" "$root/native-out"
```

For the timing studies run the following script from each subject root with
`PYTHONPATH=.` and argument `max` or `common`.

```python
import runpy, sys, time
start, cpu = time.monotonic(), time.process_time()
if sys.argv[1] == "max":
  sys.argv = ["extra.uop_investigator", "fuzz", "--ops", "MAX", "--dtype", "weakint", "int8",
              "--seed", "29", "--seed", "71", "--budget", "128", "--oracle-limit", "256"]
  try: runpy.run_module("extra.uop_investigator", run_name="__main__")
  except SystemExit as exc:
    if exc.code: raise
else:
  import json
  from tinygrad.uop.symbolic import sym
  from tinygrad.uop.ops import Ops
  from extra.uop_investigator.campaign import run, targets, catalog, statistics
  from extra.uop_investigator.vocabulary import Vocabulary
  ids = {27, 46, 52, 79, 96, 101, 115, 124}
  chosen = [t for t in targets(sym, "symbolic", {Ops.MAX}, [], ["weakint", "int8"]) if t.index in ids]
  vocabulary = Vocabulary(catalog(sym, {Ops.MAX}), "combined")
  report, _ = run(sym, chosen, seeds=[29, 71], budget=128, limit=256, prior={}, vocabulary=vocabulary)
  print(json.dumps(statistics(report), sort_keys=True))
print(time.monotonic() - start, time.process_time() - cpu)
```
