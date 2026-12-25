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
