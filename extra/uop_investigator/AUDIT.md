# Architecture and independence audit

Control: `tools/rewrite-investigator`, commit `67480b037e1b0bc310ea23ca6245b0293c86f745`.
No changes to the compiler, dependency set, bundled corpus, or native matcher callbacks.

## Architecture

The source of truth for graph structure is the live UPat and UOp, not a parallel
IR or manually compiled rule table. Construct a native template once, using distinct
placeholders for independent slots and a shared placeholder for tied bindings.
Instantiation uses `UOp.substitute`; normalized topology uses the native
`UOp.topovisit`. Slot reconstruction, one-coordinate contrast discovery, and
isolated/ordered dispatch now have one implementation each. A projection index
finds opposite observations without scanning every pair. The corpus curator uses
the same contrast index as the report and retains exact UIR, not a verdict.

The evaluator is intentionally *not* a native rewrite or interval evaluator.
It uses independently expressed Python arithmetic over declared parameter domains.
The native verifier and dispatcher remain necessary for structural admission and
actual callback evidence, not for computing the oracle's expected value.

## Assumption leaks

- **Binding identity:** 48/480 bundled graphs contain distinct PARAM nodes with
  the same name or slot in the same address space. Previously the oracle assigned
  independent values to them. Native symbolic inference uses one named input;
  runtime scalar arguments also bind by slot. Such historical graphs remain
  replayable as structural observations. Replacements on them get
  `ambiguous-binding`, not `equal`. No guessed renaming of existing UIR is used.
  Fresh independent variables have bounds-qualified identities; deliberately
  shared variables still use the same UOp. A bound variable has one permitted value.
- **Joint branch feasibility:** evaluating a WHERE predicate alone did not check
  for colliding bindings elsewhere in the graph. The feasibility filter now checks
  the full root for binding ambiguity. A gate with an ambiguous root is not credited
  as a proven varying guard. This is still a bounded gate check, not a proof of all
  reachable program states.
- **Historical input leakage:** exact corpus reconstruction used to append axis
  values that the random sampler freely recombined. Fresh search now has its own
  prefix of each axis, frozen before restoration. Historical observations may
  still guide exploration of valid fresh points. Exact replay consumes its original
  quota; `--mutate-replay` opts into the former recombination capability.
  Explicit cross-family transfer excludes ambiguous donor graphs.
- **Finding-specific certification:** a signed-overflow relaxation previously
  recognized only the earlier self-subtraction finding, and generation depended
  on locating a wide parameter in the historical corpus. Correlated input
  construction now derives that parameter from its dtype. Any interval-only
  overflow rejection can be reconsidered by a complete bounded independent
  evaluation; zero-denominator, shift, and extent exclusions remain in force.
- **Coverage accounting:** mixed identity/decline callbacks are identities, not
  declines. A replacement wins over either. An undefined assignment is not
  evidence of equality, nor does it hide a discrepancy in another defined assignment.

## Controls

The corpus is unmodified. All 19 previously classified CMPLT/DIV/MOD positive
witnesses were replayed with the independent oracle at a 4,096-assignment cap
(seed 19): all 19 replacements scored equal. All ten prior WHERE distinctions
still replay structurally; nine have binding-unambiguous branch-feasibility
evidence within the historical 19-probe prefix across the original six seeds.
The remaining `both` distinction is recovered cold by rule 91 within six
accepted probes at seeds 29 and 71, with the replacement independently checked.
See `test_where.py`; the old structural expectation and corrected expectation are
both asserted rather than erasing an unfavorable result.

The synthetic independence tests use no learned corpus, production rule
registration, or mined vocabulary for their reference. They compare a separate
Python Cartesian grid against the scalar evaluator, rename variables
metamorphically, plant deliberately incorrect callbacks at unseen thresholds,
check correct controls, compare the contrast index with a brute-force scan,
and ensure history-only axis values cannot appear in default fresh probes.
Tests also cover bound variables and ambiguous named/slot parameters.

## Matched-budget cold comparison

For each cohort, run both the control and the reduced tool with a fresh process,
same tinygrad revision, and no corpus, transfer, or bundled input:

```sh
UPAT_COMPILE=1 python -m extra.uop_investigator fuzz \
  --ops MAX --dtype weakint int8 --seed 29 --seed 71 \
  --budget 128 --oracle-limit 256 --report /tmp/max.json
```

Repeat replacing MAX with ADD MUL, CMPEQ CMPNE, WHERE, and CMPLT DIV MOD.
Compare target keys and the sets of (target, seed) with ordered replacement,
decline and contrast, not only aggregate counts. Unsupported constructions
remain explicit; the comparison does not prove universal coverage.

| Cohort | Targets | Exercised | Probes each | Ordered contrast targets, control → reduced |
| --- | ---: | ---: | ---: | ---: |
| MAX | 28 | 16 | 4,096 | 7 → 7 |
| ADD / MUL | 90 | 54 | 13,340 | 8 → 10 |
| CMPEQ / CMPNE | 54 | 26 | 5,856 | 6 → 6 |
| WHERE | 40 | 22 | 4,832 | 6 → 6 |
| CMPLT / DIV / MOD | 98 | 58 | 13,796 | 25 → 27 |
| Total | 310 | 176 | 41,920 | 52 → 56 |

No ordered replacement, decline or contrast target/seed coverage lost.
Four additional target keys and ten additional target/seed pairs have contrasts.
All 41,920 fresh inputs have unambiguous bindings. Both versions report zero
ordered dispatch errors and zero monitored value discrepancies; both report 20
isolated-callback errors in the CMPLT/DIV/MOD cohort. These errors are not hidden
or treated as successful ordered rewrites.

For a stricter generator control, use `--no-vocabulary --no-relations` with
neither corpus option. Explicitly supplied catalogs and transfer are not blind
controls. The archived graph decisions are always recomputed.

## Remaining limits

- Unsupported alternative patterns, variable arities, non-scalar graphs, and
  non-integer semantic domains remain explicit coverage gaps; separate device
  property campaigns are available for some of them.
- The oracle is finite, conservative about signed overflow, and does not prove
  arbitrary rewrite correctness. It tests scalar values, not memory effects.
- Instrumented root dispatch is cross-checked with stock dispatch. This executes
  callbacks twice and assumes pure callbacks or read-only context. Stateful
  callbacks require a separate isolated-context harness.
- Both UPat implementation modes share callbacks and assumptions; agreement is
  a useful check, not an independent proof. The synthetic reference and device
  property tests are intentionally separate from the compiler under test.
- The cold comparison is limited to the specified two seeds, nine root opcodes,
  and two preferred dtypes; it is not a claim about every tinygrad registration.

## Size

Counted physical Python source lines, excluding tests, bundled corpus, and Markdown:
3,280 → 3,263. Excluding blank lines, standalone comments and docstrings:
2,786 → 2,760. The net line reduction is modest because the refactor also adds
binding checks, explicit history isolation and an independent cold control. The
primary reduction is in separate implementations of graph construction,
coordinate reconstruction, dispatch and contrast enumeration; retaining a
separate value oracle is intentional.

## Second architectural pass

Control: fork commit `ea7637eae383612a7a96f9e756af8215bcf28c6a`
(`tools/rewrite-investigator-reduced`). This pass retains every documented
command, but removes separate execution paths for the older studies.

- The uniform/guided and ranked policies, original-prefix preservation,
  atomic corpus replay and mutation proposals use one probe loop and one
  adaptive scheduler. The prefix/ranking ablations remain available to
  `sampling.search`. The experimental `sample`, `productive` and
  `corpus.probe` adapters are gone; the tests now exercise the production
  scheduler and curator directly.
- A literal sweep of an existing plan graph is a one-axis Space, not an
  independent rewrite engine. Structural predictions and the two traversal
  orders remain separate observations. `guards` and `vocabulary` share a
  study runner. The diagnostic reports include concrete contrast UIR.
- The graph inspector and traversal study share the native registration-entry
  observer. Property campaigns and workload mining share a scoped pass
  observer. The former is coupled to the native PatternMatcher entry layout;
  traversal and stock-dispatch cross-checks are retained.
- Instantiate templates with native UOp.topovisit using preseeded axis
  bindings. Each accepted graph is verified and checked for lossless UIR
  exactly once before dispatch. Curation reuses that verified graph/text
  rather than building and verifying it again. An independent regression
  compares native substitution with the preseeded traversal, including
  tied bindings and separately editable literal occurrences.
- Compute topology IDs and novelty data within each scheduler invocation;
  eliminate repeated full-shape construction during queue ranking. Keep the
  cache local to the invocation. Release native input references after
  curation or witness recording. Hard undefined-input checks are still
  distinct from interval overflow and independent finite certification.

### Code size

| Version | Physical Python lines | Nonblank lines | Handwritten code excluding standalone comments/docstrings |
| --- | ---: | ---: | ---: |
| Original investigator | 3,280 | 2,890 | 2,786 |
| First reduction | 3,263 | 2,861 | 2,760 |
| Second reduction | 3,111 | 2,705 | 2,609 |

Count all 24 production Python modules under this directory; exclude tests,
Markdown and bundled data. The second reduction removes 151 code lines
(5.47%) from the control, 177 (6.35%) from the original. The separate
reference evaluators, input contracts, device property workloads and
coverage reporting are not duplicated search machinery and remain in place.

### Coverage and runtime

Use the five matched cold cohorts above. All 310 target groups, including
unsupported targets, are equal to the control in the JSON output
(`groups` and `summary` compared structurally, not only counts), with the
same 41,920 probe records, independent-oracle results, rejection counts,
contrast witnesses and retained corpus sizes.

Separately compare the legacy structural and guided studies: 518 bitwise
plan cases, identical generation, coverage, confusion metrics and both
traversal-order results; all prior literal-sweep contrast targets still have
contrasts, although one selected pair changes and rechecked inputs are no
longer counted as a cached decision. Across 780 guard and vocabulary
target/seed/policy runs (five cohorts, seeds 29 and 71, budget 128, saved
vocabulary), no previously observed replacement, decline or one-slot contrast
is lost in either isolated or ordered dispatch. The guided policy is now a
shared scheduler policy, so its exact probe trajectories are not identical
to the older experiment.

Matched MAX benchmark: Python 3.11, CPU:LLVM environment, SPEC=1,
CHECK_OOB=0, PYTHONHASHSEED=0, UPAT_COMPILE=1; the same cold campaign command
above, without --report, alternating control and candidate in fresh
processes. All runs completed successfully and had identical summaries.

| Version | Wall seconds, three trials | Median |
| --- | --- | ---: |
| Control | 10.000, 9.523, 9.639 | 9.639 s |
| Second reduction | 5.855, 5.947, 5.879 | 5.879 s |

39.0% less investigator wall time (1.64x throughput for this fixed
workload). This is not a claim about tinygrad's generated kernel speed or
every campaign shape. The original compiler and corpora are unchanged.

63 tests and 304 subtests passed in each UPat implementation mode.
Mypy and Ruff pass. The existing held-out history and cold-independence
tests remain, and the new slot/validation regression tests the optimization
against native substitution rather than historical outcomes.

## Native structural derivation and naming pass

Control: fork commit `6cddb7f50c933da1da5acf109e8b4d2dc1fcb2b5`
(`tools/rewrite-investigator-core`). The tool is now
`extra.uop_investigator` because its boundaries include specification,
graph inspection, execution and compiler workloads, not only rewrites.
For the historical control commands above, use the previous module path
`extra.rewrite_investigator`. Report and corpus formats, both checked-in
corpora, and tinygrad compiler source are unchanged.

The input-domain module now owns native UPat construction, path identities,
binding constraints and device-value domains. Native GroupOp arities and
spec_tensor source patterns provide arity/dtype suggestions; explicit
target source layouts supply minimum arity for other operations. Fixed
arguments and native constructors handle argument-bearing operations.
Disjunctions, permutations and repeated sources are bounded native
structural choices, rather than unsupported categories. Mandatory named
leaf constraints intersect; the selected UPat derivation and subtree
aliases determine the search axes, rather than walking an unselected
alternative again. A bounded type/alternative fallback verifies prospective
base graphs and removes repeated failed candidates. The miner uses native
subpattern traversal even through disjunctions and repeats.

This is not an inversion of procedural spec predicates, an exhaustive
constraint solver or a semantic oracle. Native constraints are construction
suggestions checked by the verifier and live pattern. Structural planning
does not call the target matcher. The independent reference and deliberately
malformed arity controls are unchanged. Tests include an unseen native
spec registration with an intentionally forbidden callback, a mixed
disjunction, a source prefix/repeat, conflicting and tied leaf bindings,
tied compound subgraphs and a non-ALU structural witness.

### Matched cold campaigns

Same five cohorts, two seeds, two preferred dtypes, 128 probes per
target and seed, 256 oracle assignments per replacement, no corpus:

| Cohort | Targets | Exercised, core → native | Accepted probes, core → native | Ordered contrast targets |
| --- | ---: | ---: | ---: | ---: |
| MAX | 28 | 16 → 22 | 4,096 → 5,632 | 7 → 7 |
| ADD / MUL | 90 | 54 → 70 | 13,340 → 17,436 | 10 → 13 |
| CMPEQ / CMPNE | 54 | 26 → 38 | 5,856 → 8,928 | 6 → 6 |
| WHERE | 40 | 22 → 28 | 4,832 → 6,368 | 6 → 6 |
| CMPLT / DIV / MOD | 98 | 58 → 76 | 13,796 → 18,404 | 27 → 27 |
| Total | 310 | 176 → 234 | 41,920 → 56,768 | 56 → 59 |

52 gained targets had previously unsupported alternative/repeated-source
patterns; two had a missing Boolean source constraint on an unconstrained
WHERE; four had incompatible default operand dtypes, resolved by the same
bounded derivation fallback. Unsupported targets fall from 134 to 76.
All prior isolated and ordered target/seed replacement, decline, identity,
and contrast observations are preserved. 158 of 176 previously exercised
target reports are structurally identical; 18 WHERE reports change due to
the live vocabulary. The observed ordered replacement/decline/contrast
target counts are 131/97/56 → 170/119/59; target/seed counts are
260/193/109 → 338/237/115. Both versions have zero ordered dispatch
errors and zero monitored oracle discrepancies; both retain 20 isolated
errors. No ambiguous bindings in the cold runs.

Across the same 780 legacy guard/vocabulary target/seed/policy runs, no
previously reached replacement, decline, identity or contrast disappears.
The bitwise structural plan moves from 518 to 614 cases, preserving all
old input/expectation pairs and both traversal-order observations. There
are 298 independently predicted structural hits and 316 near misses,
all correctly classified by live UPat matching in that cohort.

### Matched performance

Python 3.11, CPU:LLVM, SPEC=1, CHECK_OOB=0, PYTHONHASHSEED=0,
UPAT_COMPILE=1. Alternate versions in fresh processes; same full MAX
campaign as above, omit --report. The larger campaign is not a fixed
amount of work, so also use the same 16 exercised target keys on both
versions, selected by the prior control report. For that separate
benchmark, call the public campaign run/targets API, mine the live
non-MAX vocabulary, with identical seeds/limit/budget and empty prior.

| Workload | Core seconds (three trials) | Native seconds (three trials) | Medians |
| --- | --- | --- | --- |
| Full MAX | 5.971, 6.903, 6.395 | 7.799, 7.220, 7.151 | 6.395 → 7.220 |
| Same 16 targets | 6.775, 5.687, 6.578 | 6.522, 6.701, 5.750 | 6.578 → 6.522 |

Full campaign wall time rises ~12.9% with 37.5% more probes, increasing
accepted-probe throughput by ~21.8%. The common-target workload has
identical summaries across all six trials and effectively unchanged
runtime. These are investigator timings, not generated-kernel timings.

67 tests and 304 subtests pass in each UPat mode. Mypy and Ruff pass.

### Size

24 production modules: physical Python lines 3,111 → 3,193;
nonblank lines 2,705 → 2,777; handwritten code excluding standalone
comments and docstrings 2,609 → 2,679. This pass **adds 70 lines**
(2.68%) overall. It eliminates per-operation source type special cases
and duplicates of target structural traversal, while adding the generic
alternative, binding and fallback derivation support that exercises
58 more targets. The larger structural domain is a capability gain,
not a net line-count reduction. Independent reference code was not
collapsed into the compiler under test to make the count smaller.


## Constraint-directed synthesis pass

Control: fork commit `91f067c0aa19e25613a583abdb7ae8a0068fc76c`
(`tools/uop-investigator`). The module and prior commands retain their names;
the direct `synthesize` command adds structural witnesses without target
rewrite dispatch. No compiler, dependency, corpus, report replay format or
independent numeric evaluator changes.

### Architecture and independence

The forward constructor and its special case for repeated leaf bindings are
replaced by a bounded constraint solver over native UPat clauses. Union of
hole equivalence classes intersects opcode, dtype, argument and length
constraints and unifies corresponding child classes. Unconditional target
clauses propagate before disjunction/permutation choices. Native spec
clauses have scoped names. Concrete choice prefixes, rather than a guessed
mixed-radix ordinal, determine bounded backtracking; failures count against
the assignment limit. The same construction mechanism feeds rule plans,
guard/fuzz slots, vocabulary mining and structural synthesis. Profiles
and negative controls remain explicit sampling policies, not facts about
target callback correctness. The semantic evaluator is unchanged. The
scalar campaign excludes mandatory unsupported native constraints before
solving and checks the concrete scalar domain before expensive UIR admission;
disjunctions and optional repeated children are conservatively retained.

New synthetic tests cover wildcard/compound equality with nested aliases,
propagation across a nominal 2^15 disjunction product in one assignment,
spec-clause alternatives with forbidden construction-time callbacks,
cyclic and conflicting result constraints, admission into the scalar
domain after a non-scalar alternative, independent spec name scopes and
shape-oriented terminal synthesis with independently constrained rank-zero
PAD/SHRINK witnesses. These do not use either bundled corpus.

### Direct structural coverage

The same 310 target keys (symbolic nine-op cohorts, weakint and int8)
were examined. For the control, call its public campaign domain constructor
and classify the admitted base graph by oracle domain. For the candidate,
use `synthesize --ops MAX ADD MUL CMPEQ CMPNE WHERE CMPLT DIV MOD --dtype weakint int8`.
This adds a broader pure terminal/type search and selected native spec
clauses; it is a capability comparison against the old scalar-domain
constructor, not a fixed number of construction attempts.

| Status | Control | Constraint synthesis |
| --- | ---: | ---: |
| Native structural witness in scalar oracle domain | 234 | 234 |
| Native structural witness outside scalar oracle domain | 64 | 72 |
| Unresolved | 12 | 4 |
| Total witnesses | 298 | 306 |

No previously admitted target key loses a witness. The eight gained target
configurations are MUL registrations 53, 132, 133 and 134 (two preferred
dtypes), containing RECIP and requiring compatible floating structural
inputs. The four unresolved configurations are rule 79 with CMPEQ/CMPNE,
whose explicit weakint result restriction conflicts with the Boolean
result derived by native UOp construction. Unresolved remains a bounded
search result and not a general proof of unsatisfiability. The separate
direct tensor spec command in the README finds witnesses for all 28
selected registrations/operation/preferred-type configurations,
including movement, CAST, BITCAST, INDEX, LOAD and STORE. Those witnesses
are not executed or credited as numeric or effect-correctness tests.

### Matched semantic campaigns and legacy coverage

Repeat the five matched cold campaigns described above (two seeds, 128
accepted probes per target/seed, oracle-limit 256). All 234 previously
supported target groups are identical, including axes, input UIR, exact
probe order, isolated/ordered evidence, curation, rejection and oracle
records. The live vocabulary and input corpus hashes are equal for each
cohort. The 76 scalar-unsupported target diagnostics are now allowed to
differ. No corpus was loaded or written.

| Cohort | Targets | Exercised (both) | Probes (both) | Ordered replace / decline / contrast targets (both) |
| --- | ---: | ---: | ---: | ---: |
| MAX | 28 | 22 | 5,632 | 17 / 12 / 7 |
| ADD / MUL | 90 | 70 | 17,436 | 50 / 31 / 13 |
| CMPEQ / CMPNE | 54 | 38 | 8,928 | 22 / 20 / 6 |
| WHERE | 40 | 28 | 6,368 | 26 / 8 / 6 |
| CMPLT / DIV / MOD | 98 | 76 | 18,404 | 55 / 48 / 27 |
| Total | 310 | 234 | 56,768 | 170 / 119 / 59 |

Both total 1,991,678 recorded oracle assignments, 20 isolated dispatch
errors (same CMPLT/DIV/MOD cohort), zero ordered dispatch errors, zero
monitored discrepancies and no ambiguous binding observations. The
CMPLT/DIV/MOD command correctly exits nonzero because of the isolated
errors. The 780 matched legacy target/seed/policy runs retain every
observed isolated/ordered replacement, decline, identity and contrast.
The bitwise structural plan is unchanged as a set of UIR/expectation
pairs (298 true positives, 316 true negatives), as are its old traversal
observations and reached literal contrast targets.

76 tests and 304 subtests pass in each UPat compile mode. Core and tool
Mypy and repository-wide Ruff pass. Both bundled seed blobs are unchanged.

### Matched performance

Python 3.11, DEV=CPU:LLVM, SPEC=1, CHECK_OOB=0, PYTHONHASHSEED=0,
UPAT_COMPILE=1; alternating fresh processes, no concurrent campaigns or
tests during the timings. Use the full MAX cohort above, without report
writes, and the same prior 16 common MAX target keys for a second run.
In the common-target benchmark, use `campaign.targets` and filter to the
16 supported MAX keys from the core-control report; mine live non-MAX
vocabulary and call `campaign.run` with seeds 29,71, budget 128, limit 256,
empty prior. Both versions run exactly the same work and produce equal
summaries in all six trials of each workload.

| Workload | Control seconds (three trials) | Synthesizer seconds (three trials) | Medians |
| --- | --- | --- | --- |
| Full MAX (5,632 probes) | 8.704, 7.418, 7.087 | 7.460, 7.505, 8.063 | 7.418 → 7.505 |
| Common 16 MAX targets (4,096 probes) | 6.206, 6.893, 6.791 | 5.873, 5.879, 6.439 | 6.791 → 5.879 |

The initial synthesis version, before conservative scalar domain
pre-exclusion, had a full MAX median of 7.705s versus 6.868s for the
control (12.2% slower). The final full run is 1.2% slower, effectively
flat within trial variance; the matched common workload is 13.4%
faster by median. These are investigation-tool timings, not kernel
timings. Trial-to-trial variation precludes stronger conclusions.

### Code size

24 production Python modules (excluding tests, Markdown and seeds):
physical source lines 3,193 → 3,491; nonblank 2,777 → 3,046;
handwritten excluding blank lines, standalone comments and docstrings
2,679 → 2,931 (+252, 9.4%). The generalized constraint solver, admission
and explicit synthesis command are an architectural capability addition,
not a net line reduction. The older fixed-space sampling policies still
operate on one admitted structural witness per scalar target; the direct
synthesizer likewise reports the first admitted witness. Enumerating
multiple structural solutions under a shared sampling budget is a
remaining direction for replacing more of that scaffolding.

## Multi-solution synthesis under one probe budget

Control: `tools/uop-synthesizer`, fork commit
`6a39ddb24e190384db1e4f43e4cb19449ee5144c`. No changes to tinygrad's
compiler, seed files, or dependency set.

The structural solver yields admitted assignments under one 128-assignment
limit. Each distinct template and its tied/free axes forms a chart. Identical
witness roots need not encode identical charts: a literal required by one
alternative can be a free value in another. The chart union shares one
accepted-input limit, one 24x attempted-coordinate limit, and one mutation
and replay quota. Exact duplicate UOps are rejected globally before dispatch.
Within-chart scheduling, validation and contrast ranking are unchanged.
A contrast is never inferred by comparing unrelated coordinates in two charts.
The initial structural assignment retains seven eighths of fresh scheduling
attempts while alternatives are available; the remaining attempts rotate
among alternatives. Exhausted charts relinquish their share. The policy is
bounded and does not guarantee complete constraint enumeration or optimal
allocation. Native spec callbacks admit candidates procedurally, not
symbolically. Overlapping chart domains can make a genuine value contrast
unobserved if its common input was already credited to another chart; exact
UIR replay is still independent of chart identity.

The shared-cancellation and relation proposals and optional corpus fragment
transfer are prepared by one mutation planner per target. Their fresh domains
are frozen before restoring history, and the mutation projection attempts
are capped across charts. The explicit replay quota and corpus format are
unchanged. No history is visible to a cold run; the mutation vocabulary
and bounded arithmetic profiles are still handwritten policies, not a
complete solver for arbitrary tinygrad inputs.

### Matched cold campaigns

Same command and settings as the previous comparison (weakint/int8, seeds
29 and 71, budget 128, oracle limit 256, no corpus, bundled data or transfer).
The candidate uses the default four solutions, the control one.

| Cohort | Targets | Exercised | Accepted probes control → multi | Ordered replace / decline / contrast targets control → multi |
| --- | ---: | ---: | ---: | --- |
| MAX | 28 | 22 | 5,632 → 5,632 | 17 / 12 / 7 → 19 / 12 / 7 |
| ADD / MUL | 90 | 70 | 17,436 → 17,800 | 50 / 31 / 13 → 56 / 35 / 18 |
| CMPEQ / CMPNE | 54 | 38 | 8,928 → 9,364 | 22 / 20 / 6 → 28 / 20 / 8 |
| WHERE | 40 | 28 | 6,368 → 6,368 | 26 / 8 / 6 → 26 / 8 / 6 |
| CMPLT / DIV / MOD | 98 | 76 | 18,404 → 18,480 | 55 / 48 / 27 → 61 / 48 / 28 |
| Total | 310 | 234 | 56,768 → 57,644 | 170 / 119 / 59 → 190 / 123 / 67 |

Both have 76 unsupported target groups. No (target, seed, phase, outcome)
observation of replacement, decline, identity or contrast is lost; 125
additional observations are reached. The candidate builds 382 charts across
115 multi-chart targets and accepts 4,437 non-primary-chart probes. The
accepted counts differ because the formerly exhausted single-chart domains
can now provide more unique legal inputs within the **same maximum** probe
budget. All 780 legacy guard/vocabulary target/seed/policy reports match
exactly with `--solutions 1` (default for those ablations). All 614 bitwise
structural UIR cases, coverage, literal exploration and traversal results
match exactly. The candidate records 2,209,523 oracle assignments versus
1,991,678; both have zero ambiguous inputs and zero monitored numerical
discrepancies. Dispatch errors are 20 isolated / 0 ordered versus 44 isolated /
25 ordered, not numerical oracle comparisons.

The additional dispatch errors include two directly reproduced failure
classes. Both examples pass `validated(u)` (native spec, scalar shape,
UIR roundtrip) and fail `sym.rewrite(u)` without the investigator:

```python
from tinygrad.uop.symbolic import sym
from extra.uop_investigator import read_uir
from extra.uop_investigator.rules import validated

for text in [
  "%0 = cmpeq [] []",
  "%0 = param [] slot=-1 dtype=weakint vmin_vmax=[4 15] name=v1_9 addrspace=ALU\n"
  "%1 = or %0 %0\n%2 = add 0 %1\n%3 = div %2 2",
]:
  u = read_uir(text)
  validated(u)
  try: sym.rewrite(u)
  except Exception as e: print(type(e).__name__, str(e))
```

The empty operand comparison raises TypeError (missing self in stack);
the nonzero denominator division raises ZeroDivisionError (integer modulo
by zero). These are spec-admitted structural reproducers, not evidence of
reachability from a public Tensor workload. No compiler fix is included.

78 investigator tests plus 304 subtests pass in each UPat compilation mode,
including new synthetic controls for different arities, same witness with
different value domains, exact replay, global budget and exclusion of
cross-chart contrasts. Core and tool Mypy and repository-wide Ruff pass.
Both bundled seed blobs unchanged.

### Code size

Production Python modules 24 → 23; physical lines 3,491 → 3,617;
nonblank lines 3,046 → 3,159; handwritten lines excluding blanks,
standalone comments and docstrings 2,931 → 3,034 (+103, 3.5%).
This is a bounded multi-solution capability addition and mutation-engine
consolidation, not a net LOC reduction. No functionality was deleted to
achieve a more attractive count. The remaining hand-designed scalar
vocabulary and relation generation policies are candidates for future
constraint-directed value synthesis.

### Matched performance

Repeat the previous alternating fresh-process MAX benchmarks on the final
implementation, Python 3.11, DEV=CPU:LLVM, SPEC=1, CHECK_OOB=0,
PYTHONHASHSEED=0, UPAT_COMPILE=1; no report writes or concurrent campaigns.
The 16 common keys are the historically supported registrations 27, 46,
52, 79, 96, 101, 115 and 124, each with weakint and int8.

| Workload | Control seconds | Multi-solution seconds | Medians |
| --- | --- | --- | --- |
| Full MAX (5,632 probes) | 12.300, 11.222, 10.926 | 14.924, 10.890, 11.104 | 11.222 → 11.104 |
| Common 16 MAX (4,096 probes) | 8.973, 9.811, 7.625 | 8.563, 9.187, 10.068 | 8.973 → 9.187 |

Full MAX is 1.1% faster by median; common 16 is 2.4% slower. Trial variation
is larger than these median differences. The probe counts are matched, not
the exact witness or oracle workload: full MAX oracle assignments increased
165,297 → 186,158, and common MAX 162,737 → 183,574. The common run also
reaches an additional replacement target (13 → 14). All three common trials
per implementation have identical summaries within that implementation.

## Native value-constraint projections

Control: `tools/uop-multisolution`, fork commit
`6d4c9b61c645e9049cb31d29cdbe30f6b204ec3c`. No compiler, dependency,
corpus, or visualization changes.

A structural chart's fixed native integer literals now constrain adjacent
free literal values. Native operand interval endpoints similarly project
equality and adjacent inequalities onto compatible symbolic literal slots.
These are finite value-domain constraints, not recovered callback predicates.
Novel fixed literals outside the ordinary scalar seed lattice receive
explicit joint projections; synthetic controls at 137, 1009 and 65521
recover a contrast cold under a 32-probe limit. They use neither production
rules nor learned inputs. Native conditional branch feasibility is imposed
only on the actual root predicate, not on every nested Boolean expression.
The latter would incorrectly exclude valid constant-condition subgraphs.

Static and transferred projections now share the same admission and quota
routine. A transferred paired edit has two accepted endpoints and an
independent-context control; the two endpoints are inseparable for quota
purposes. The controls are admission checks, not observed target outcomes.
The optional fragments are filtered and decoded only once, with no unbounded
method cache retaining old fragment collections. Fresh domains are frozen
before history is restored. A per-seed temporary admissibility memo shares
input checks between projection and campaign, not decisions between seeds.
The result consumers use the actual validated transient UIR, rather than
reconstructing it from potentially stale coordinates.

`domains.instantiate` performs parallel native topological substitution
for charts, vocabulary binding and donor renaming. A trial using recursive
`UOp.substitute` on concrete literals collapsed two intended bindings
(2 → 3, 3 → 4 became 2 → 4, 3 → 4); the coverage comparison exposed
that change. The parallel instantiation preserves both mappings and the
old vocabulary exactly, with an independent regression. This is a case
where a seemingly idiomatic native helper has different semantics from
the desired simultaneous substitution, not a tinygrad defect.

An initial broader machine-integer relational expansion lost coverage
under the matched budget and was rejected. The final implementation keeps
the existing bounded symbolic affine and machine-integer edge domains.
It does not claim general arithmetic constraint solving, inversion of
procedural spec callbacks, or complete value coverage. Further reduction
requires replacing more of the retained finite vocabulary and correlated
templates, not deleting working coverage.

### Cold matched comparison

The same five symbolic cohorts, weakint/int8, seeds 29 and 71, budget 128,
oracle limit 256, default four structural solutions, no history or transfer.

| Cohort | Exercised | Accepted probes (both) | Ordered replace / decline / contrast targets (both) | Projection attempts before → after |
| --- | ---: | ---: | --- | ---: |
| MAX | 22 | 5,632 | 19 / 12 / 7 | 1,402 → 1,402 |
| ADD / MUL | 70 | 17,800 | 56 / 35 / 18 | 4,988 → 4,989 |
| CMPEQ / CMPNE | 38 | 9,364 | 28 / 20 / 8 | 2,338 → 2,338 |
| WHERE | 28 | 6,368 | 26 / 8 / 6 | 42,880 → 5,156 |
| CMPLT / DIV / MOD | 76 | 18,480 | 61 / 48 / 28 | 9,086 → 9,113 |
| Total | 234 | 57,644 | 190 / 123 / 67 | 60,694 → 22,998 |

76 of 310 groups remain unsupported on both. No previously observed
(target, seed, phase, replace/decline/identity/contrast) is lost; two
additional isolated observations are reached. The 780 legacy guard and
vocabulary reports, 614 bitwise plan cases, coverage, literal exploration
and traversal results are unchanged. The accepted probe totals match,
while attempted coordinates decrease 61,568 → 61,513 and oracle
assignments differ (2,209,523 → 2,192,316); numerical discrepancies and
ambiguous bindings remain zero. One additional ordered dispatch error
is a MOD instance of the already reproduced internal modulo-by-zero
failure class. The tool does not treat errors as successful value checks.

### Deferred education and visualization

Use native tinygrad Viz as the presentation of investigation evidence:
explicitly selected probes, real before/after UIR, source registration and
guard-boundary contrast pairs. Keep distinct probe inputs separate from
actual rewrite transitions, so a diff does not falsely claim that one
input rewrites to the other. Do not add a parallel renderer or turn on
capture during normal benchmark campaigns. No Viz implementation change
is included in this pass.

### Performance and code size

Compare the immediate predecessor (`tools/uop-multisolution`) and this pass
in alternating fresh Python processes, with matching CPU:LLVM, SPEC=1,
CHECK_OOB=0, UPAT_COMPILE=1, PYTHONHASHSEED=0, seeds 29/71 and budget 128.

| Workload | Accepted probes | Control wall seconds | Candidate wall seconds | Median |
| --- | ---: | --- | --- | --- |
| All MAX targets | 5,632 | 14.405, 9.496, 11.093 | 9.675, 10.982, 9.341 | 11.093 → 9.675 |
| Common 16 MAX targets | 4,096 | 7.886, 7.986, 13.997 | 8.897, 11.056, 11.957 | 7.986 → 11.056 |

The all-target median improves 12.8%, but the common-subset wall median
regresses 38.4%; variability is considerable. The common subset has the
same target, probe, attempt and ordered-outcome totals; it makes 183,574
versus 183,582 oracle assignments, with 70 additional equal classifications
and 70 fewer unchecked classifications. Projection attempts are a work
count, not end-to-end timing.

Excluding tests and seed data, Python modules decrease 23 → 22; physical
lines 3,617 → 3,586; nonblank lines 3,159 → 3,119; handwritten code (excluding
comments and docstrings) 3,034 → 2,995 (39 lines, 1.3%). This is consolidation
with additional constraint coverage, not yet the desired large reduction.

Both UPAT_COMPILE modes: 83 tests and 304 subtests pass; Ruff, tool mypy
(22 files), and tinygrad mypy (220 files) pass. Seed files are unchanged.

A second set of three paired common-subset runs, reversing the process
order on alternate pairs and measuring process CPU time rather than wall
time, yields control 9.709, 10.160, 7.954 s and candidate 10.649, 10.446,
8.768 s. Median CPU time is 9.709 → 10.446 s (+7.6%); the candidate is
slower in each pair. Thus the projection-work improvement does not resolve
the common-case performance regression; this remains a refinement target.

## Native value-domain experiment

Immediate control: `tools/uop-value-synthesis`, fork commit
`17e1e0dfe4e9004734535c9f2cf23b933ae95a34`. This branch is an experiment,
not an accepted replacement: net handwritten code increased, and one pooled
scalar outcome and two instances of an existing error class were not
recovered. Do not substitute aggregate gains for those losses.

### Architecture

- Numbered construction profiles are gone. Native decision paths now also
  explore scalar witnesses, distinct/repeated bindings, terminal forms and
  associative nesting. Primary structural admission and the independent
  evaluator are unchanged.
- The explicit interval table and expression recipes are replaced by bounded
  dyadic/sign partitions and native GroupOp-derived growth/comparison
  productions. The exploration scale (16) and limited interval families are
  still handwritten policies, not constraints proved from arbitrary callbacks.
  The domain geometry is intentionally close to the control so the comparison
  is meaningful; it is not a claim of complete scalar constraint solving.
- Eager per-chart 64-context expression banks are gone. A bounded stream of
  native UOp assignments composes equality/adjacency, local interval,
  repeated-operand, and type-compatible production constraints. Native binary
  productions at machine boundaries are sampled independently to propose
  invariant terms; neither the samples nor native range inference constitute
  oracle evidence. Independent admitted endpoints and donor controls share
  the same projection routine. These relation families remain handwritten
  solver policy, not an arbitrary constraint-expression interpreter.
- Each seed forks the structural charts, admits its own projections, freezes
  fresh coordinate sizes, and only then restores its explicit prior graphs.
  No seed sees another seed's extended domains. The report carries run-local
  sizes; group chart geometry describes the first seed. Replay uses exact UIR.
  Native topology/cardinality and dtype-domain memoization is process-local
  and contains no historical findings.
- No Viz, upstream compiler, bundled seed, or dependency changes.

### Matched cold comparison

Same five symbolic cohorts, weakint/int8, seeds 29 and 71, per-target budget
128, oracle limit 256, default four structural solutions, no history/transfer.

| Cohort | Exercised (both) | Accepted probes before → after | Ordered replace / decline / contrast before → after | Projection attempts before → after |
| --- | ---: | ---: | --- | ---: |
| MAX | 22 | 5,632 → 5,632 | 19 / 12 / 7 → 19 / 12 / 7 | 1,402 → 1,408 |
| ADD/MUL | 70 | 17,800 → 17,876 | 56 / 35 / 18 → 61 / 35 / 23 | 4,989 → 5,562 |
| CMPEQ/CMPNE | 38 | 9,364 → 9,500 | 28 / 20 / 8 → 32 / 20 / 12 | 2,338 → 2,348 |
| WHERE | 28 | 6,368 → 6,432 | 26 / 8 / 6 → 26 / 8 / 6 | 5,156 → 7,794 |
| CMPLT/DIV/MOD | 76 | 18,480 → 18,672 | 61 / 48 / 28 → 67 / 48 / 36 | 9,113 → 9,019 |
| Total | 234 | 57,644 → 58,112 | 190 / 123 / 67 → 205 / 123 / 84 | 22,998 → 26,131 |

76 unsupported of 310 selections on both. The per-seed
(target, seed, phase, replace/decline/identity/contrast) comparison loses
7 observations and gains 126; pooling seeds loses one (isolated decline
on symbolic/109/CMPLT/weakint) and gains 67. This is not a strict
coverage-preserving reduction. Attempts 61,513 → 62,620, oracle assignments
2,192,316 → 1,912,606, zero detected numerical discrepancies and zero
ambiguous bindings on both. Dispatch errors 70 → 96 (isolated 44 → 40,
ordered 26 → 56). The existing missing-stack-self error class has 48
instances in both, assertion errors 20 → 48, and two earlier internal
modulo-by-zero errors are not reached on the candidate. Errors and unchecked
oracle assignments are not successful checks.

All 780 legacy guard/vocabulary run keys and their observed outcome sets
are retained (385 deserialized reports equal).
The bitwise structural plan has 614 → 701 cases; the same registration 37
lacks an ordered predicted hit, with no additional missing registrations.
Literal contrast exploration still finds three pairs. The recorded cases
and traversal totals differ because inputs differ.

### Performance and size

Adjacent fresh processes, CPU:LLVM, SPEC=1, CHECK_OOB=0, UPAT_COMPILE=1,
PYTHONHASHSEED=0; alternate execution order, measure wall and process CPU
seconds. Same MAX and common 16 MAX target benchmark as the preceding pass.

| Workload | Control wall | Candidate wall | Control CPU | Candidate CPU |
| --- | --- | --- | --- | --- |
| All MAX (5,632 probes) | 9.153, 9.212, 8.282 | 8.863, 9.724, 8.586 | 9.088, 9.179, 8.248 | 8.835, 9.653, 8.558 |
| Common MAX (4,096 probes) | 9.010, 7.911, 7.820 | 8.208, 7.055, 6.973 | 8.971, 7.879, 7.804 | 8.186, 7.040, 6.941 |

Median wall MAX 9.153 → 8.863 s (-3.2%); common 7.911 → 7.055 s
(-10.8%). Median common CPU 7.879 → 7.040 s (-10.6%). The candidate
is faster on each common pair. Projection attempts increase 13.6% and
oracle assignments decrease 12.8%; these are not equal-work timings.
No general speedup is established.

22 Python modules on both; physical lines 3,586 → 3,636; nonblank
3,119 → 3,166; handwritten (excluding comments/docstrings, tests and
seed data) 2,995 → 3,032 (+37, +1.2%). The desired substantial reduction
has not been achieved. The original branch remains the conservative
comparison control, with this experiment separately available for review.

Final validation: both UPat compile modes pass 84 tests and 304 subtests;
Ruff, investigator mypy (22 files), and core mypy (220 files) pass.
The added seed-order control compares complete per-run reports with
forward, reverse and individual seed execution. No upstream or Viz changes.

## Independent coverage baseline

The [frozen v1 evaluation](../../test/testextra/uop_investigator/COVERAGE.md) replays
both value-domain versions against the same compiler. It supersedes the aggregate
coverage interpretation above. It records actual winners, independent arithmetic,
unit boundaries, graph traversal, mutation sensitivity, failure signatures and updated
timing samples. All evaluation code lives under the test tree.

## Consolidation against the v1 union

The solver now returns the source paths of each free binding alongside its UOp.
The sampler uses those paths directly. Distinct variables that happen to start
at the same interned constant remain independent, while repeated names share
one edit. Search, literal sweeps and replay use the same dispatch evidence.
The curator and the report consume the same contrast pairs. Replayed graphs
must survive a canonical UIR round trip.

The scalar search spends more of its existing budget on fresh inputs. It uses
native algebraic identities, interval relations and shared predicate controls
to expose masking and arithmetic edge cases. The evaluator and its example
failures stay outside search. The independent comparison has informed the
design, so v1 now measures regression coverage.

The implementation fell from 22 to 18 modules and from 3,032 to 2,599
handwritten lines. This leaves 477 lines above the 30% target. See the
[comparison and reproduction steps](../../test/testextra/uop_investigator/CONSOLIDATION.md)
for timing, coverage by configuration, and the remaining gaps.

## Frozen 2,599-line control

The new control is `bd973cca5a637a22c7196a6775256dd225b1792c`. The next pass
shares the bounded assignment stream across rule plans and synthesis, keeps
sampling inside the guard search and checks both sides of a rewrite in one
fresh environment per assignment. A completed binding enters the peer pool
after its children. Inserting it when construction starts changes the order
of choices under a finite budget. There is a synthetic test for that invariant
and a separate control for empty shape operands in the scalar evaluator.

The implementation now has 2,441 handwritten lines in 13 modules. The
[comparison](../../test/testextra/uop_investigator/REDUCTION.md) checks the
complete cold reports and the three-way union of earlier evidence. The
frozen scorer, compiler, Viz and bundled inputs remain unchanged.

## Frozen 2,441-line control

The next control is `3ab488e6790fe3e09eb6ff55413282b37a39ba5c`. The
[follow-up study](../../test/testextra/uop_investigator/UNIFICATION.md)
compares all five clean subjects, then separately replays the four
historical captures and checks the earlier bitwise plans.

The sampler keeps its priority data local to the search. The contrast
index groups points by source order and by all coordinates except the
one being compared. Ranking uses that coordinate directly. A synthetic
test covers repeated points and different source orders. Compiler hooks
collect native graph pairs within a context. The workload check still
compares generated code with tracing off and on and validates execution
against the independent NumPy reference.

The implementation totals 2,329 handwritten lines across eight modules.
The 2,122-line target remains open. The original v1 evaluator and the
historical measurement reports remain unchanged.
