# Native Viz replay and the disabled control

The [candidate](https://github.com/rbellamy/tinygrad/commit/00a531c995491f7c350811f69e9ad0897c815b18)
adds **93 handwritten Python lines** to the
[2,299-line control](https://github.com/rbellamy/tinygrad/commit/4fbfd3a7df3959794a90329b58d6934d92b7e30e).
The [same count](CONSOLIDATION.md#size-and-design) gives 2,392 lines in nine modules
and 2,756 physical lines. Only the CLI and a lazily imported module changed in
production. The compiler, Viz client and server, campaign, corpus, scorers and
dependencies are unchanged. [Measurements and hashes](../coverage-viz.json) refer
to the frozen candidate, before this documentation.

## What the replay shows

[Run the rule 136 example](../../../../extra/uop_investigator/README.md#see-why-a-rule-fired-or-declined).
A native `TrackedPatternMatcher` records a single root dispatch, checked against
the original matcher. Viz reconstructs the UOps, shows the winning UPat and
computes the rewrite diff. The second probe gets its own graph. The input
diff compares the canonical UIR from the two probes. Boolean returns are
observed only inside the selected ordered callback. A false return alone
does not establish causality for an arbitrary Python function.

For registration 136 the source uses `all(fits(...))`. Probes 1 and 25 both
reach 136 after 124 declines. Probe 1 returns a replacement and probe 25
short-circuits at the first out-of-range product. Independent replay of
the frozen [extra cases](../coverage-additions.json) confirmed both decisions,
all 15 assignments for the replacement and all 96 for the extra rule 97 case.

The Viz smoke check took the first example of each ordered action within
each supported v1 configuration, in saved seed and probe order. All 543
dispatches across 234 configurations produced serializable native graph and
decision responses. These included 206 replacements, 123 declines, 181
skips, 3 identity returns and 30 errors. Fifty views contained at least one
named boolean return. The sample measures renderer compatibility. It does
not estimate how many branch conditions were explained.

## Frozen comparisons with Viz disabled

No coverage or timing command passed `--viz`. All ran with `VIZ=0`. A separate
ordinary replay confirmed neither the adapter nor the Viz server was imported.
Python 3.11.18, CPU LLVM, SPEC=1, CHECK_OOB=0 and UPAT_COMPILE=1 were fixed.
Both matcher modes separately passed 114 tests with 304 subtests apiece.
Ruff and mypy passed.

| Independent measure | Control | Candidate |
| --- | ---: | ---: |
| v1 probes | 58,124 | 58,124 |
| Distinct input graphs | 35,541 | 35,541 |
| Typed topologies | 11,951 | 11,951 |
| Configurations called | 234 | 234 |
| Replaced / declined | 206 / 123 | 206 / 123 |
| Independently equal | 204 | 204 |
| Checked unit boundaries | 33 | 33 |
| Equal / boundaries including ablations | 205 / 34 | 205 / 34 |
| v1 mutations detected | 16/16 | 16/16 |
| v2 probes | 58,136 | 58,136 |
| v2 mutations detected | 19/20 | 19/20 |

The five v1 reports match after removing only the revision. Scores match
after removing subject metadata. All 32 v1 first witnesses were confirmed.
Existing failures include 117 ordered errors and 28 bottom-up errors.
Of 310 configurations, 72 remain excluded or failed and four unresolved.

The [v2 protocol](../heldout/v2.json) pins the 2,329-line control. We ran both
the 2,299-line control and this candidate against that pin. The input hashes,
outcome counts and first witnesses match. Seed 401 detected 18 mutations and
809 detected 19. Both missed `select/unshifted-clamp` as in the
[previous study](SCHEDULING.md#first-use-of-the-second-mutation-suite).
Both suites now serve as regression checks.

All 64 [factorial](ATTRIBUTION.md) captures and four full-budget cross-checks
matched their frozen hashes across 1,190,440 probes. Independent replay
reproduced the non-timing results. Offline replay recovered all 122,954
distinct configuration/input pairs from 348,252 observations across the six
preceding versions. Historical replay does not count as new discovery.
The 780 guard and vocabulary runs matched, as did the current and original
bitwise plan replays across 995 distinct cases.

## Fresh-process timing

The [timer](CONSOLIDATION.md#reproduction) includes imports. MAX invokes the
CLI for 5,632 probes on the two current subjects. Common fixes 16 configurations
and 4,096 probes. The controls and candidate ran sequentially after all
coverage work stopped. Times are medians in seconds.

### Three trials per version and workload

| Version | MAX wall | MAX CPU | Common wall | Common CPU |
| --- | ---: | ---: | ---: | ---: |
| Values | 13.984 | 13.940 | 9.130 | 9.103 |
| Native | 12.608 | 12.467 | 9.093 | 9.062 |
| 2,599 | 8.519 | 8.459 | 6.029 | 5.990 |
| 2,441 | 7.112 | 7.039 | 5.400 | 5.399 |
| 2,329 | 7.679 | 7.657 | 5.488 | 5.485 |
| 2,299 | 6.892 | 6.855 | 5.015 | 5.002 |
| Viz disabled · 2,392 | 6.621 | 6.586 | 5.406 | 5.392 |

### Four additional adjacent pairs per workload

The control ran first in pairs one and four. Change is the ratio of the medians minus one. Wins count faster candidate runs.

| Measure | 2,299 | Viz disabled | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| MAX wall | 5.6260 | 5.8715 | +4.4% | 3/4 |
| MAX CPU | 5.6140 | 5.8440 | +4.1% | 3/4 |
| Common wall | 5.0835 | 5.1630 | +1.6% | 2/4 |
| Common CPU | 5.0715 | 5.1475 | +1.5% | 2/4 |

The three-trial wall medians changed by −3.9% on MAX and +7.8% on Common.
In the paired series the MAX median moved the other way even though the
candidate was faster in three pairs. The two medians can come from different
pairs. Individual wall changes ranged from −8.8% to +10.4% on MAX and
−16.0% to +10.5% on Common. These samples leave the performance effect
inconclusive. The Common campaign imports no CLI code. The MAX command
parses two additional replay options when it builds the command parser.

## Reproduce

Use the [scheduling commands](SCHEDULING.md#reproduction) and original evaluator.
Keep the 2,329-line checkout as the v2 control. For v1 and timing use the
2,299-line subject and candidate linked above. Run a separate `heldout capture`
and `heldout pair` for each against the same v2 control capture. In a temporary
copy of [compare_arms.py](../compare_arms.py), set only `CANDIDATE` to
`f8b8e6d00c2aef3313316bb5120e1d39ac605012`. Run with six capture workers.
Use five workers for attribution scoring and the four-worker replay in
[crosscheck.py](../attribution/crosscheck.py) for the full-budget arms.
Compare all non-manifest data after removing the pooled CPU values and CPU effects.

For the historical replay, append the 2,299-line v1 capture to the six-subject
study's five earlier inputs. For each of the five opcode families run
`guards` and `vocabulary` with seeds 29 and 71, budget 128 and the checked-in
vocabulary catalog for the latter. Run `rules --plan` on Values and the control,
then compare `rules --replay` with `--save`, `--explore` and `--graphs` on both
subjects. The timing arrays preserve execution order and all individual wall
and process CPU readings.
