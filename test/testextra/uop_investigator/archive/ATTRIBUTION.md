# Which parts of the UOp investigator earn their place?

**Keep both correlated generation and guided sampling.** At the original budget they found
33 checked boundaries together. Disabling correlation lost 14 of them. Disabling guidance
lost six. The v1 mutation score stayed perfect even when both were disabled and all 33
boundaries disappeared.

The six-factor experiment and the separate four-arm replication admitted **1,190,440 probes**.
Neither scored the [second mutation suite](../heldout/v2.json). The two studies exposed two
capabilities outside the old full-budget baseline. Keep both in the next comparison.

## Full-budget check of the suspected overlap

All rows use the same 310 configurations, cold start, four structural solutions, vocabulary
mining, width expansion, seeds 29 and 71, and up to 128 probes per configuration per seed.
The enabled row reproduced the [archived control](UNIFICATION.md) exactly across all
58,124 input graphs in order. Its pooled ID sets match all seven measured v1 outcomes.

| Correlation | Guidance | Probes | Equal replacements | Declines | Checked boundaries | Failure signatures | v1 detected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | Off | 57,864 | 200 | 118 | 0 | 2 | 16/16 |
| Off | On | 57,864 | 198 | 118 | 19 | 4 | 16/16 |
| On | Off | 58,124 | 204 | 122 | 27 | 6 | 16/16 |
| On | On | 58,124 | 204 | 123 | 33 | 6 | 16/16 |

Of the 33 boundaries, **15** appeared with either mechanism alone, **12** with correlation
alone but not guidance alone, **4** with guidance alone but not correlation alone, and **2**
only with both (`84/ADD/int8` and `103/CMPLT/int8`). Both together retained every boundary
from the other arms. Correlation also exposed the DIV and MOD assertion failures at rule 123
that guidance alone missed. At this budget the interaction is −13 boundaries. The overlap
is real and incomplete.

## What changes at 32 probes?

The full factorial admitted 958,464 probes. In every arm 234 configurations filled both
32-probe budgets and 76 were unsupported or failed construction. No other arm preserved all
the pooled outcome IDs of the fully enabled cold arm. The same holds for the fully enabled
warm arm. The largest single boundary count was 20, versus 31 across all arms.

Mean change when each switch is enabled across the 32 matched contexts. The final column counts
boundary IDs that never appeared with that switch disabled. Several switches can be necessary
for the same observation. IDs here include the registration, opcode and preferred dtype.

| Switch | Checked boundaries | Equal replacements | Declines | Typed topologies | Boundary IDs only seen when enabled |
| --- | ---: | ---: | ---: | ---: | ---: |
| S · More structural solutions | −0.125 | +20.8125 | +1.90625 | +335.9 | 2 |
| V · Vocabulary mining | +0.875 | −5.875 | +3.65625 | +1,552.6 | 1 |
| C · Correlated generation | +2.125 | +3.125 | +3.71875 | +276.8 | 5 |
| B · Width expansion | +1.125 | 0 | +0.90625 | +52.1 | 3 |
| G · Guided sampling | +8.5 | −1.6875 | +0.40625 | −98.4 | 14 |
| R · Retained corpus replay | +5.75 | −0.125 | +5.96875 | +23.1 | 1 |

- **Structure** increased equal replacement coverage in all 32 pairs. Its near-zero mean
  boundary change conceals the 20 equal configurations lost by reducing the cold control to one solution.
- **Vocabulary** increased topology counts and reduced equal replacement counts in all 32 pairs.
  Removing it from the cold control gained seven equal configurations but swapped seven
  boundaries for six others. This is a candidate for changing how the budget is divided.
- **Replay** reduced the marginal gain of guidance from 12.75 cold to 4.25 warm. With all
  other switches on, warm and cold each found 18 boundaries. Two IDs went missing in each
  direction. Cold arms collectively reached 30 boundary IDs, warm arms 23.
- **Mutations** saturated at 16 in 56 arms. The fully enabled cold arm missed the v1 constant-WHERE
  priority mutation. Replay recovered it. Failure signatures and semantic boundaries still varied.

### All pairwise interactions on checked boundaries

| First switch | With V | With C | With B | With G | With R |
| --- | ---: | ---: | ---: | ---: | ---: |
| S | −0.25 | −0.5 | −0.25 | +0.25 | −0.25 |
| V | | +0.75 | +0.75 | +1.75 | −0.25 |
| C | | | +2.5 | +2.25 | −0.75 |
| B | | | | −0.75 | −0.75 |
| G | | | | | −8.5 |

The average C × G interaction was +2.25. Its seed-specific estimates were +3.25 and −1.4375.
With S, V and B on and R off, the pooled counts were 0, 15, 6 and 18 in the order of the
full-budget table above, giving −3. The replication changes both budget and seeds. The
difference between the two runs cannot be attributed to budget alone.

## Two additions to the preservation target

The 32-probe arm `100110` with seed 137 supplied both [saved observations](../coverage-additions.json).
These are independent replay fixtures. No example was added to the training or bundled corpus.

- **136/MUL/int8**. For x from 1 through 15, the original expression is (2x − 15) × k.
  At k = −4 the distributed expression passed all 15 assignments. At k = −5 the original still
  fits in int8, but distributing gives an intermediate of −150 at x = 15. The matcher declined.
  Only one of the 64 arms found this boundary.
- **97/ADD/int8**. The rewrite combining two selections under a shared predicate agreed on
  all 96 assignments. The predicate is always true over that grid. This establishes agreement
  for this input and leaves the other branch untested.

The combined observed target grows from **33 to 34 checked boundary IDs** and from **204 to
205 equal replacement IDs**. The other pooled targets remain 234 called, 206 replacing, 123
declining, six failure signatures and 16 v1 detections. Preserve the existing traversal, replay
and timing comparisons separately. For the next reduction, consolidate how proposals are
scheduled and checked while preserving each source of proposals and the cold versus warm split.

## Design and interpretation

[The control](https://github.com/rbellamy/tinygrad/commit/3b61c8ca77d0942385f558a74ca596a7bdbff0c4)
has 2,329 handwritten production lines under the [existing count](CONSOLIDATION.md#size-and-design).
Its full tree is `7899bf1445d3f0cced73cd7e2561c728225105be`. This experiment lives entirely
under tests. It leaves the 207-line reduction, compiler, Viz, bundled corpus and [v1](COVERAGE.md) unchanged.

[The protocol](https://github.com/rbellamy/tinygrad/commit/80016e58df42a1ee3c338d743ad4bd42e80c5350)
pins the factor definitions, scoring code and inventory. All 64 combinations used the same 155 symbolic
registration/opcode pairs across 80 registrations and nine opcodes, with weakint and int8 preferences.
A preference can fall back to another native dtype. Each of these 310 configurations got up to 32 admitted
probes per seed (137 and 251), a quarter of the v1 budget. Failed or unsupported configurations stay in
the denominator. Each cell ran in a fresh Python 3.11 process. The order was randomized once.

| Bit | Enabled | Disabled |
| --- | --- | --- |
| S | Up to four structural solutions | One solution. Both use native constraint synthesis. |
| V | Vocabulary mined from live patterns outside the selected family | Base terminals and growth only |
| C | Correlated projection, up to a quarter of the probes | No projected proposals |
| B | Add machine-width literal boundaries | Keep the base domain and neighborhoods of fixed pattern constants |
| G | Adaptive within-chart proposal order | Uniform sampling without replacement over the same fresh coordinates |
| R | Restore and replay retained inputs, up to a quarter of the probes | Discard the snapshot |

The chart rotation, closed-expression control, checks and overall budget remain in both G arms.
The R treatment measures reuse. Every warm arm reads the same immutable snapshot learned in one
cold `111110` run with seed 19 and 32 probes. Cells and measured seeds never teach each other.
Restoration can fail when a solution is disabled. All arms still run curation. Fragment transfer,
mutation of replay-only values, bundled inputs and persistent updates are off. Warm coverage
includes previously seen graphs. Cold results are the appropriate measure of discovery.

### Scoring

The capture keeps input UIR, provenance counts and resource measurements. Offline replay checks
canonical graphs against the native target pattern and compares dispatch with the stock matcher.
The [v1 reference](../bench/reference.py) checks scalar replacements with at most 256 assignments.
The primary outcome counts configurations with a checked unit boundary. The target has to replace
one input and decline another without a dispatch error. Both inputs must be in the same run, with
identical normalized typed structure and parameter sharing, differing by one unit in exactly one
literal or parameter endpoint. The replacement must agree over its whole defined grid. Pooling
takes a union of completed observations across the two seeds. It never pairs inputs across seeds.

Other outcomes count distinct called, replacing, independently equal and declining configurations,
v1 mutants detected, and failure signatures. A call may throw. An equal configuration needs one
checked replacement. Failure signatures include ordered errors and invalid or unequal target
replacements. A v1 detection can come from any admitted graph, even if aimed at another rule.
The four v1 priority faults measure order changes and the other twelve measure numerical errors.
This study does not measure every v1 outcome, such as whole-graph traversal or offline recovery.

A main effect averages the 32 matched on-minus-off differences. A two-factor interaction averages
the 16 differences of differences, with the other four switches held fixed in each group.
For C and G the signed interaction is both − C only − G only + neither. A negative count interaction
alone cannot establish redundant discoveries. Counts can saturate or trade one ID for another.
These are exact descriptive contrasts for these arms and seeds. The 64 arms share inputs and do
not provide 64 independent replications.

CPU seconds cover family selection, mining, generation, dispatch, oracle work, curation and extraction
of the input records. They exclude imports, snapshot creation and loading, final serialization and
offline scoring. Workers ran concurrently with other checks. Use these single samples as cost indicators.
Keep the [paired fresh-process timings](UNIFICATION.md#timing) for performance decisions.

### Data

[The factorial data](../coverage-attribution.json) includes input hashes, randomized run order,
per-cell timings and both the pooled and single-seed results. Arrays follow binary order from
`000000` to `111111` in SVCBGR order. For a metric, bit i of the hexadecimal mask identifies
entry i in that block's ID list, starting at the least significant bit. Each effect lists the mean,
positive contexts and negative contexts. The remaining contexts are ties. Topologies and UIR are
deduplicated across the entire cell. Their totals can differ from sums of per-family counts.
[The cold replication](../coverage-crosscheck.json) lists the IDs directly.

## Independent mutation holdout

[The sealed evaluator](https://github.com/rbellamy/tinygrad/commit/aa81c46c7a3e2f018d48a39cec09b010fdd9b094)
covers 20 distinct symbolic registrations outside the v1 mutation sites. Faults change one native
callback at a time, spanning reassociation, affine arithmetic, boolean logic, conditional
substitution, comparisons, casts, division and remainder. Its [manifest](../heldout/v2.json) pins
the Python sources, compiler, fresh cold seeds 401 and 809, the full 128-probe budget and 40
synthetic control graphs with expected outcomes. Each site has a discriminating input and one
that reaches the site yet masks the change. The matcher has to reach that registration in order.
A prior winner, an exception, a declined rule or an inconclusive check cannot kill the mutant.

The v2 scorer uses native matcher prefixes and a separate topological integer evaluator. It requires
a fully defined grid of at most 256 assignments for the input, stock output and mutated output.
It checks all intermediate nodes, including unselected branches. Stock must agree everywhere
and the changed result must disagree somewhere. It keeps inconclusive outcomes separate and
records first witnesses by seed. This is a stricter definedness policy than v1.

The [control input hashes](../heldout/control.json) pin the fresh v2 capture. No measured arm was
scored against v2. The runner checks both captures before revealing paired results. The suite
is held out by workflow, with readable sources on the fork. Keep its witnesses out of the
generator, training snapshot and development loop. After first use for tuning, treat it as a
regression suite.

## Reproduction

From this evaluation checkout, use Python 3.11 with the pinned compiler and production trees.
Put outputs outside the repository. Each command creates its own new output path.

```sh
export DEV=CPU:LLVM SPEC=1 CHECK_OOB=0 UPAT_COMPILE=1 VIZ=0
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=""
root=$(mktemp -d)
pkg=test.testextra.uop_investigator
python -m "$pkg.attribution.capture" "$root/run" -j 6
python -m "$pkg.attribution.score" "$root/run" -j 6
python -m "$pkg.attribution.crosscheck" "$root/full" -j 4
python -m "$pkg.heldout" verify
git worktree add --detach "$root/control" 3b61c8ca77d0942385f558a74ca596a7bdbff0c4
python -m "$pkg.heldout" capture "$root/control" "$root/control-inputs"
```

For the next comparison, freeze a separate, clean candidate checkout with the same compiler.
Set `candidate` to that checkout and run the following from this evaluator.

```sh
python -m "$pkg.heldout" capture "$candidate" "$root/candidate-inputs"
python -m "$pkg.heldout" pair "$root/control-inputs" "$root/candidate-inputs" "$root/pair.json"
```
