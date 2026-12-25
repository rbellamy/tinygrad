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
UPAT_COMPILE=1 python -m extra.rewrite_investigator fuzz \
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
