# UOp investigator

Investigate a tinygrad UOp, UPat, native specification, registered matcher, or compiler workload. Generate verified inputs, study callback decisions and graph changes, check values against independent references, observe actual device execution, and preserve replayable UIR. The previous `extra.rewrite_investigator` module is now `extra.uop_investigator`; corpus and campaign report formats are unchanged.

This is a developer tool under `extra/`, not a compiler pass. It installs no matcher, introduces no runtime dependency, and does not modify tinygrad. Run from the repository root with Python 3.11 or newer.

## Quick start

```sh
python -m extra.uop_investigator
python -m extra.uop_investigator inspect AFTER --list-cases
python -m extra.uop_investigator inspect --rule inline:1 --case deps/1/1
python -m extra.uop_investigator fuzz --ops WHERE --dtype weakint --list
python -m extra.uop_investigator fuzz --ops WHERE --dtype weakint --budget 128 \
  --seed 19 --seed 47 --seed 83 --bundled \
  --corpus /tmp/where-corpus.json --report /tmp/where-first.json
```

Start a second **process** with the same corpus, new seeds, and a new report path. The second run uses the retained examples, but always dispatches them again.

```sh
python -m extra.uop_investigator fuzz --ops WHERE --dtype weakint --budget 128 \
  --seed 113 --seed 137 --seed 173 \
  --corpus /tmp/where-corpus.json --report /tmp/where-second.json
```

Without `--corpus` or `--bundled`, each campaign starts cold. It reads and writes no saved examples.
`--bundled` fills missing target keys from [480 UIR graphs](seeds/learned.json) retained by earlier
searches. It replays those inputs against the current matcher and checks their results again.
Pass `--corpus PATH` to keep examples between processes. A requested report is separate from this file.

Use `--read-only` to compare policies against an immutable snapshot, and `--transfer` to project typed subgraphs from other opcode families. Cross-family transfer is opt-in: it did not add new distinctions in our held-out WHERE study. Restored same-target values are replay-only by default; use `--mutate-replay` to deliberately include them in fresh search. For a control without learned inputs, mined fragments, or relation proposals, omit both corpus options and use `--no-vocabulary --no-relations`. See [the architecture and independence audit](AUDIT.md).

### Reproduce a finding

A report includes the complete input UIR, the isolated and ordered replacement UIR, the selected stage and registration fingerprint, each decision, the winning registration, and an independent bounded scalar comparison. Coordinates are useful only within their report's space. UIR is the portable representation.

```sh
python -m extra.uop_investigator fuzz --rule 91 --dtype weakint --list

# Use an exact target key printed by --list or present in the report's groups.
python -m extra.uop_investigator replay /tmp/where-first.json \
  --target symbolic/91/WHERE/weakint/ddcfea015c34a5c9 --seed 19 --probe 0

# Inspect a standalone, trusted UIR graph through the full matcher in both orders.
python -m extra.uop_investigator inspect --uir graph.uir --pass symbolic
python -m extra.uop_investigator inspect --uir graph.uir --pass symbolic --repro
```

Replay recomputes the decisions and scalar checks. It refuses an index whose structural pattern no longer matches. The `inspect --repro` route emits Python using only native tinygrad, suitable for reducing a proposed regression to a standalone test.

### See why a rule fired or declined

Open a recorded root dispatch in tinygrad Viz with `replay --viz`. Add
`--compare-probe` to inspect another input for the same target and seed.
For example, this cold run finds a signed overflow boundary in rule 136.

```sh
report=$(mktemp -d)/mul.json
python -m extra.uop_investigator fuzz --rule 136 --dtype int8 --seed 137 --budget 32 \
  --no-vocabulary --no-relations --oracle-limit 256 --report "$report"
python -m extra.uop_investigator replay "$report" --target symbolic/136/MUL/int8/9a1724e4b6d86f7e \
  --seed 137 --probe 1 --compare-probe 25 --oracle-limit 256 --viz
```

Open the printed loopback URL, usually `http://127.0.0.1:8000`. Select
**symbolic · rule 136**. Set `PORT` to change the port. Ctrl+C stops the
server and returns the replay exit status.

| Select | What to look for |
| --- | --- |
| Probe 1 · replace | Press → for the replacement, its UIR diff and winning pattern. Press ← to return to the input. |
| Probe 25 · decline | The graph stays at the input. No rule won this dispatch. |
| Compare decisions | See isolated and ordered outcomes, actual callback order, winner, scalar check, drift, boolean returns and conditions. |
| Input diff | The only input change is the multiplier, from −4 to −5. |

Here the left summand ranges from 2 to 30. Distributing the multiply
would create an intermediate of 30 × −4 = −120 in the first probe and
30 × −5 = −150 in the second. Signed i8 spans −128 to 127. The second
`fits` call returns false at −150 and `all` stops. That leaves two
unexecuted checks. The first probe's replacement agrees on all 15 inputs.

Each graph records one ordered root dispatch. If an earlier rule wins,
the graph shows that winner and the selected rule can be skipped. A
single probe has a **Decision** step. Compared probes print a JSON array
in the requested order. Both contribute to the exit status.

**Condition** rows follow executed Python branches. Read them in order
within each probe. Short-circuiting can skip an operand, and the matcher
can retry with different bindings. Each link of a chained comparison gets
its own result. Viz shows the tested value before an outer `not` and
normalizes specialized null tests to `is None`. Some branches choose an
output rather than deciding whether the rule applies.

**Bool return** rows show named helpers in the callback's file. A helper
can return a boolean while converting data. That alone cannot explain a
decision. Viz follows the selected callback and, when it has no conditional
jump, its directly called named functions in the same file. Cached results,
native code and deeper calls can leave no condition to show. If a debugger
or profiler is attached, Viz leaves its hooks alone. Missing evidence stays
`unknown`. No predicate is re-evaluated to fill gaps.

#### Inline example with an operand retry

```sh
report=$(mktemp -d)/max.json
python -m extra.uop_investigator fuzz --ops MAX --dtype weakint int8 \
  --seed 29 --seed 71 --budget 128 --oracle-limit 256 --report "$report"
python -m extra.uop_investigator replay "$report" --target symbolic/101/MAX/int8/6985556bd3baa5b2 \
  --seed 71 --probe 85 --compare-probe 119 --oracle-limit 256 --viz
```

In **Compare decisions**, rule 101 returns `x` when `x.vmin >= y.vmax`.
Here `x` ranges from 2 to 7. Probe 85 simplifies `max(x, 2)` to `x`
because 2 ≥ 2. In probe 119 the constant increases to 3. Both 2 ≥ 3 and
the reversed check 3 ≥ 7 fail. **Call order** shows 101 declining twice.

The native trace includes observation time. See the [guard census and
disabled comparisons](../../test/testextra/uop_investigator/INLINE.md)
for measurements with `VIZ=0` and without `--viz`.

## What the tool does

| Command | Purpose |
| --- | --- |
| `inspect` | Inventory native groups, registered rules, UPat bindings, use slots, graph-level observation and fixed-point rewrites in both traversal orders. Accepts opcodes, `PASS:INDEX`, UIR and built-in fixtures. |
| `fuzz` | Generate a scalar search space from registered UPats, mine vocabulary, vary numeric boundaries and relationships, prioritize sparse observed outcomes, and preserve one-slot contrasts. |
| `replay` | Replay saved inputs with drift and independent scalar checks. Use `--viz` for graphs, guard calls and probe comparisons. |
| `synthesize` | Construct native structural witnesses from pass or spec registrations, with explicit unresolved/domain coverage. |
| `rules` | Generate structural hits and near misses, save a plan before dispatch, score isolated and ordered dispatch, explore contrasts and traversal order. |
| `guards` | Compare uniform versus guided search for matching callbacks that replace versus decline. |
| `vocabulary` | Mine typed fragments from registered patterns and named compiler workloads; compare vocabulary policies. |
| `primitives`, `comparisons`, `partition` | Property campaigns using actual Tensor execution, independent references, captured preparation graphs, and reduced witnesses. |

Typed scalar campaigns, root replay and graph inspection run with no NumPy or device compiler, including `python3.11 -B -S -m extra.uop_investigator fuzz ...`. The optional workload and property modes need the usual tinygrad test/runtime dependencies and a supported device (tested on CPU LLVM).

### Constraint-directed UOp synthesis

`domains.construct`, `assignments` and `synthesize` are the common bounded
structural solver for rule plans, search spaces, pattern-vocabulary mining
and direct witness synthesis. The inputs are live native UPat clauses:
opcodes, dtypes, arguments, names, lengths, source permutations, disjunctions
and repetitions. A hole is an equivalence class of native obligations.
Named occurrences are unified before materialization, including wildcard /
compound pairs and corresponding children of repeated compound bindings.
Unconditional constraints propagate before alternatives are selected; spec
registration names are local to each occurrence, not global bindings.

Native GroupOp arities and the compatible native spec clauses constrain the
source layout. The solver explores actual alternative clauses, permissible
types, permutations and bounded variable source counts. Failed choices
queue siblings with their concrete decision prefix; no flat 16-variant guess
is needed. UOps are assembled with native constructors only. Rule-plan
values are branches of the same bounded decision traversal, not numbered
profiles. The scalar campaign accepts a structural witness only if it
matches, verifies and belongs to the independent scalar oracle domain.

Scalar fuzzing admits up to four distinct structural/value-domain solutions
per target (`--solutions 1` for the former first-witness policy, or up to 16).
Each chart has its own native template, tied axes and typed value domains.
A single construction bound of 128 assignments covers all solutions; charts
may be fewer than requested when generation exhausts that bound or native
target choices do not branch. A witness graph alone does not identify a
chart: the same graph can have different free or fixed coordinates.

All charts share the per-target, per-seed probe budget, rejection cap and
mutation/replay quotas. The fresh scheduler reserves one eighth of its
attempts for alternatives while the original chart is active, and redistributes
unused quota. Exact duplicate UOps are never dispatched twice in the same run.
One-coordinate contrasts require both observations to belong to the same chart;
structural changes are not reported as value-boundary contrasts. Reports with
multiple charts include their base UIR, axis sizes and per-chart probe counts.
Reports and corpora still replay exact UIR, not coordinate indices. Native dtype limits, dyadic scalar domains, fixed UPat literals and operand interval endpoints supply value constraints. Native GroupOp productions and spec signatures determine compatible growth, comparison, shared-binding and nesting candidates. Projections are generated lazily as native assignments; only admitted endpoints extend the seed-local chart. Conditional projections check actual predicate feasibility. Fresh relations and optional donor pairs share one admission routine. Parallel substitution does not recursively replace an already chosen binding. Historical
guard and vocabulary ablations default to one chart; opt into multi-solution
search with `--solutions`.
Mandatory unsupported native opcodes and Invalid constants are excluded
conservatively before scalar search; alternatives and optional repeats are
not rejected just because one branch is unsupported.
Rule plans predict before matching and retain explicit near-miss controls.

Use the direct synthesis command for structural evidence beyond integer
rewrite campaigns. For example:

```sh
python -m extra.uop_investigator synthesize --ops MAX ADD MUL --dtype weakint int8
python -m extra.uop_investigator synthesize --stage tensor \
  --ops RESHAPE EXPAND PAD SHRINK STACK INDEX CAST BITCAST LOAD STORE \
  --report /tmp/spec-witnesses.json
```

`--stage` selects a pass or a native tensor/program/full specification;
`--spec` can independently select the verifier. `--limit` bounds attempted
assignments per target (default 128, including failures). Each result is a
losslessly serialized native graph whose target pattern matches, whose
selected spec accepts it and whose shape is accessible, or an explicit
unresolved result with an attempt count and first failure. A direct witness
is not executed and is not a semantic proof. The broader search includes
float/Boolean defaults and pure terminal forms including the empty native
shape STACK. Reports distinguish scalar-oracle domain membership from
other witnesses; no semantic verdict is issued by this command.

Only native structural information is used to direct generation. No rewrite
callback source or learned finding is consulted. The chosen native
specification's procedural callbacks are evaluated at admission, not
inverted. The independent scalar oracle and device property checks remain
separate. This is bounded constraint search, not an SMT solver or an
exhaustive compiler proof: limits include 256 holes, 32 sources per hole,
4,096 propagated obligations and up to two extra sources on unconstrained
arity. Native argument constructors, procedural shape/effect constraints
and semantics outside the existing independent oracles remain limitations.
An unresolved report means no witness was found in the search, not UNSAT.
A single witness establishes neither coverage of every admissible shape
nor validity of an operation's arbitrary memory or numeric effects.

### Coverage and budget

The target is one stage, registration, root opcode and preferred integer dtype. `--ops` selects all registrations with an intersecting root set, including mixed-op registrations; `--rule` selects by index. `--dtype` influences construction and literal boundaries but does not override explicit UPat dtype constraints. Unsupported patterns and exhausted domains are reported, not omitted.

The budget applies independently to every target and seed. Each admitted input is a distinct verified graph that structurally matches the selected pattern. An attempt cap of 24 times the budget prevents rejection loops. A tiny finite space may finish earlier. Each admitted input invokes isolated and ordered dispatch; the recorder cross-checks both outcomes against uninstrumented dispatch. Replay costs probes, as do all admitted mutations. Candidate relations and projections do not call the target matcher and have separate attempt counts.

* **replace:** the target returned a different UOp.
* **decline:** all tried bindings of the target returned no replacement.
* **identity:** at least one tried binding returned its input and none returned a replacement.
* **skipped:** the target did not execute (including earlier winners).
* **error:** that dispatch path raised an exception.

A contrast requires a one-coordinate edit and an actual ordered replacement/decline pair, not an earlier winner. Reports count replacements, declines, contrasts, unsupported targets, rejections, exhausted probes and dispatch errors separately. A rule can have multiple distinct guard boundaries; the generic contrast count is not a claim of complete callback branch coverage.

The finite oracle checks integer and Boolean root replacements using independent Python arithmetic across the input's bounded parameter domain, up to `--oracle-limit` assignments per replacement (default 4096). It distinguishes equal, mismatch, unsupported, unchecked, ambiguous-binding, identity, no replacement and output validation/typing failures. Distinct parameter nodes with the same binding name or slot are not treated as independent coordinates: such inputs retain structural coverage but cannot earn semantic equality credit. A bound variable uses its declared value. If an intermediate leaves the declared signed range, including `weakint`, the checker withholds equality credit. An undefined assignment does not stop the search for a discrepancy in other assignments. Values are not compared by the compiler under test. It does not prove equivalence outside the checked domain; it does not model arbitrary UOps or independently prove tinygrad's verifier. The assignment count counts both paths, including shared outcomes. An isolated callback may be inapplicable when earlier rules normally win, so its error is kept separate from the ordered result.

### Persistence

The version-1 JSON snapshot stores UIR pairs/singles and source labels under stage/index/op/preferred-dtype/pattern-hash keys. It stores no trusted decisions. Before each run, compatible prior graphs are reconstructed and re-verified. Reconstruction may extend the axes, but the fresh-search domain is frozen first. Only exact replay normally consumes those historical extensions. Unavailable inputs are counted. Up to one quarter of each probe budget replays prior inputs, pairs kept together. Relations, shared-value inputs and optional transferred fragments use one mutation planner and get at most another quarter across all charts. Remaining probes explore the live domains. Every seed forks the structural chart, solves its native value projections, then freezes its fresh sizes before prior graphs are restored. Each run records its own fresh sizes. The group chart summary describes the first seed; exact UIR remains the portable representation. In-memory dtype, topology and cardinality memoization contains no rewrite outcomes or persistent state.

The curator keeps observed contrast participants before topology compaction and reruns existing pairs before retaining them as confirmed. All seeds in one batch see the same initial snapshot. Writes use atomic replacement and reject a stale writer or lock collision. No corpus update is made after a dispatch error or an oracle discrepancy. Corpus and report must be separate paths; reports are never overwritten. An interrupted write may leave a .lock file: remove it only after checking that no writer is active.

The bundled `seeds/learned.json` contains **480 target-specific graphs** (32 each for 15 targets), from the two preceding experiments:

* [Persistent CMPLT and DIV/MOD corpus](https://github.com/rbellamy/tinygrad/tree/experiment/persistent-fuzz-corpus/extra/uop_spec_lab/investigate/corpus_study): 192 target-specific graphs.
* [Historical WHERE relation corpus](https://github.com/rbellamy/tinygrad/tree/experiment/blind-corpus-transfer/extra/uop_spec_lab/investigate/blind_transfer): 288 target-specific graphs.

The UIR and pair ordering are preserved; only keys were renamed and assigned structural fingerprints at fork master `7fddbdc19be8cb303b821841280d72b9785f3961`. The source branches were `2ea9b6d6f5f599be89eb55461723cc9d26b8e6b4` and `b9e2b049247ee17050244b9fc06f1fad41d934b2`. The additional `seeds/vocabulary.json` is the old 61-fragment harvested catalog; specify it with `--catalog` to use it instead of the live non-target pattern miner. The historical logs and manually labeled observations are not imported into normal runs. The audit found ambiguous bindings in 48 of the 480 stored graphs; the original corpus is preserved, not silently rewritten. Nine of the ten earlier WHERE contrasts have unambiguous branch-feasibility evidence in the original replay prefix. The tenth is reproduced cold with distinct bindings.

### Exit codes

* 0: campaign ran with no monitored discrepancies or dispatch errors.
* 1: dispatch/verification/value discrepancy, replay decision drift, or failed corpus write; inspect the report.
* 2: invalid invocation or no exercised targets.

Unsupported domains are not failures when other selected targets were exercised. A zero exit does not mean all selected rules or all assignments were covered.

## Python API

```python
from tinygrad import UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.uop_investigator import Case, investigate
from extra.uop_investigator.campaign import run, targets

x = UOp.const(3)
p = UPat(Ops.ADD, src=(UPat.var("x"), UPat.var("x")))
report = investigate(p, cases=[Case("shared", x+x, ("simple",))])
print(report.coverage())

# An isolated custom matcher with an intentionally false rewrite.
pm = PatternMatcher([(p, lambda x: x)])
chosen = targets(pm, "custom", {Ops.ADD}, [], ["weakint"])
evidence, corpus_update = run(pm, chosen, seeds=[19], budget=32, prior={}, vocabulary=None)
```

The generic graph investigator accepts a native UOp, Ops, UPat or opcode name; a custom `Case` may provide its own independent oracle. For context-dependent passes, use the pass's normal preparation workload rather than assuming an arbitrary graph is valid in that phase. Use trusted local UIR; this is not a sandbox.

## Tests

```sh
export PYTHONPATH=. DEV=CPU:LLVM SPEC=1 CHECK_OOB=0 PYTHONHASHSEED=0
UPAT_COMPILE=1 python -m pytest -q test/testextra/uop_investigator
UPAT_COMPILE=0 python -m pytest -q test/testextra/uop_investigator
python -m mypy extra/uop_investigator --follow-imports=silent
python -m ruff check extra/uop_investigator/*.py test/testextra/uop_investigator/*.py
```

The synthetic tests detect intentionally wrong rewrites, stale writers, bad corpus data, missing inputs, unsupported graphs, shadowed callback errors, and decision drift. The CMPLT/DIV/MOD regression verifies all 19 exact historical pairs within the first ten probes of each target on three seeds. The WHERE regression independently scores the ten previously established branch-feasible contrasts over the replay prefix on six seeds. Historical experiments remain in their original fork branches. Neither changes the compiler source. Device and compiler-graph observations use scoped in-process hooks and check replay against native execution.

## Consolidated search

The scheduler in `rules.search` handles replay, retained prefixes, projected
mutations, controls and fresh proposals in that order. Uniform studies and
literal sweeps enter the same loop through `rules.campaign`. Each point is
tried once. Distinct points can build the same graph, so the scheduler also
checks graph identity across charts. Only admitted graphs consume probe slots
and contribute feedback. A dispatch error is an observation. A rejected
input is counted separately. Replay and retained prefixes share a quarter
of the budget. Projections can propose up to another quarter. An archived
pair needs space for both previously untried points.

The `guards` and `vocabulary` commands share their study runner and save
concrete contrast UIR under `witnesses`. The literal sweep in
`rules --explore` uses the same loop with a single axis.
`vocabulary.Curator` owns retention. Search rankings and outcomes stay
local to each run. The campaign shares scalar admissibility checks across
projection, restoration and dispatch in one batch.

The in-memory caches for rendering, canonical round trips, scalar validation
and topology hold up to 4,096 entries each. Scalar validation also keys on
`CHECK_OOB`. The integer checker uses the same bound for its parameter,
range, cardinality, support and predicate queries. Cached results supply no
examples to a new search. The checker shares intermediate values between
both sides of a comparison for one assignment only.

The package entry point exposes all ten commands. The Python API examples
above still apply. Code importing internal helpers from the 2,441-line control
needs the following import updates.

| Previous module | Current location |
| --- | --- |
| `pipeline` | Import `trace`, `harvest` and workload helpers directly from `extra.uop_investigator`. |
| `guards` | `rules` owns search spaces, guard studies and dispatch. |
| `corpus` | `vocabulary` owns `Entry`, `Corpus`, `Curator` and fragment transfer. |
| `partition` | `fuzz.partition`, `fuzz.Partition`, `fuzz.PartitionResult` and `fuzz.check_partition`. |
| `comparisons` | `fuzz.comparisons`, `fuzz.check_comparison`, `fuzz.audit` and `fuzz.fill_gaps`. |

Structural synthesis and rule plans both enumerate `domains.assignments`.
Only rule plans request negative controls. See the
[five-version comparison](../../test/testextra/uop_investigator/UNIFICATION.md)
for pooled coverage, per-seed differences, exact replay and timings.
The [scheduling comparison](../../test/testextra/uop_investigator/SCHEDULING.md)
also covers the factorial study and the second mutation suite.

### Interpreting inspection signals

- **oracle-changed:** Compare the witness with an independent execution of the original and rewritten graphs.
- **scalar-changed:** Compare the two traversal orders and execute a typed consumer on both backends.
- **dtype-changed:** Test a downstream operation that exposes promotion or intermediate rounding.
- **shape-changed:** Compare the address coordinates and fallback shape. Check a same-shape control.
- **volatile-access-lost:** Inspect emitted loads and stores with volatility on and off.
- **write-count-decreased:** Read every destination after execution. Compare direct and grouped dependencies.
- **unprotected-local-path:** Check the participating lanes and aliasing, then inspect emitted fence and workgroup instructions.
- **invalid-shape-erased:** Determine whether the pass requires validated input. Try to reach this graph from the Tensor API.
- **shape-error-introduced:** Compare the input and output shape requirements and isolate a valid public input.
- **tensor-check-lost:** Verify the intended output phase before treating a tensor check failure as a regression.
