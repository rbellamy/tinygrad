# Independent UOp investigator comparison, v1

This benchmark evaluates discovery by a fixed-budget cold search. Each subject runs its own
unchanged CLI in a clean checkout. The evaluator only reads its saved reports after generation.
No mutation, positive control, graph from another generator, or score is supplied to search.

[The frozen manifest](../bench/v1.json) binds the scorer source hashes, compiler tree, symbolic
registration inventory, mutation IDs and campaign settings. Its SHA-256 is
`e890e297edb63c34fc162d4c60aa222a6e48a75bc42fbc336ede1ec284c1f8da`.
The pre-comparison freeze is `2b5be62c46cd3876d7d0ee7166efed12ef3eb968` on
`rbellamy/tinygrad`. For a changed compiler, mutation set or scoring policy, keep v1 for replay
and cut a separately identified benchmark. Once used to tune search, these cases are regression
controls. Reserve fresh cases for the next blind evaluation.

## Reproduce

Use Python 3.11 from the repository root on the benchmark branch. These pins are the two
original fork commits. The path passed as the subject must be clean and share the pinned
`tinygrad/` tree. The new output directories belong outside the subject trees.

```sh
root=$(mktemp -d)
git worktree add --detach "$root/values" 17e1e0dfe4e9004734535c9f2cf23b933ae95a34
git worktree add --detach "$root/native" a76b568e171e3f8737da9c0461b9e5687959d75c
export DEV=CPU:LLVM SPEC=1 CHECK_OOB=0 PYTHONHASHSEED=0 UPAT_COMPILE=1 VIZ=0
for mode in capture score; do
  for subject in values native; do
    python -m test.testextra.uop_investigator.bench "$mode" "$root/$subject" "$root/$subject-out"
  done
done
```

`capture.json` records Python, compiler/tool provenance, complete source tree and per-report
hashes. Normal investigator failures can produce a nonzero status. The runner requires a
complete report with a matching denominator and recorded failure counts in that case.
`result.json` contains the observed sets and their per-seed members, separate error signatures,
first killing inputs with UIR, counterexample values in parameter traversal order, and the
subject's independent confirmation of those witnesses. Compare set differences in both
directions. A cardinality increase can hide a lost member.

## Reading the scores

- **Denominator.** All symbolic registrations whose root admits any selected opcode.
  Count each registration once, then each registration/opcode pair once. Preferred dtype
  is a search request. Realized root and parameter dtypes come from the input graph.
  Construction failures and exclusions stay in the denominator. The structural inventory
  counts matching root source orders, including commutative permutations. It does not
  enumerate all nested combinations. Multiple orders can match the same graph.
- **Dispatch.** Parse and verify each canonical input. Replay native entries in registration
  order, cross-check the output or exception against stock dispatch, and distinguish a
  skipped target, an earlier exception, a decline, identity, replacement and target error.
  Charge a thrown exception to the registration that threw it. Credit a replacement only
  when the target wins. An input can match the target and be preempted.
- **Values.** Use a separate integer interpreter over the complete Cartesian product of
  declared input bounds up to 256 assignments. Reject ambiguous bindings and invalid
  outputs. A mismatch requires one defined counterexample. Equality requires every
  assignment to be defined and equal. This covers finite scalar fragments only.
- **Boundaries.** Pair an ordered target replacement with an ordered decline in the same
  target, preference and seed, excluding dispatch errors. For a unit boundary the graphs
  must have the same typed tree, parameter sharing and binding kinds after alpha renaming.
  Exactly one scalar literal occurrence or parameter bound differs by one. Checked
  boundaries require a verified replacement. The legacy single-slot diagnostic uses
  generator coordinates and is reported separately. Neither proves a complete guard.
- **Diversity.** Count exact canonical UIR, exact UIR per registration/opcode, and distinct
  typed topologies with repeated parameter references preserved. The normalized input
  count retains literal values and bounds. Repeated seeds stay separate for repeatability.
- **Traversal.** Follow the first accepted input per configuration and seed through native
  graph rewriting in both orders. Attribute firings by registration ID. A completed
  firing requires that the traversal returned. Compare the enclosing graph separately.
  This sample covers symbolic graph traversal only. Device execution remains a separate study.
- **Fault sensitivity.** Replay each seed's generated roots against single changes to real
  symbolic registrations. A numerical kill requires a checked clean result and a defined
  mismatch from the changed registration. A priority kill requires a switch to the other
  original registration ID with checked equal values. These are different signals.
  Each fault has a separate positive witness and the clean matcher is a negative control.
  The investigator's own checker or tracer rechecks the first independent kill per seed
  after scoring. This measures offline sensitivity of the generated inputs, without
  letting a fault guide further generation. Known DIV/MOD failures are tracked separately.

## First frozen comparison

[Machine-readable baseline](../coverage-v1.json). The control is `tools/uop-value-synthesis`
and the candidate is `tools/uop-native-domains`. The evaluator ran on clean worktrees
with Git trees `b48631f4` and `633b4250`. Local commit IDs differ from the fork commits.
The report records the matching trees and published pins. The compiler was identical.
Both used Python 3.11.18, seeds 29 and 71, weakint and int8 preferences, four solutions,
128 accepted probes per configuration per seed, no prior corpus, and live vocabulary
with the target family excluded. No device workload or compiler code was changed.

| Measure | Control | Candidate |
| --- | ---: | ---: |
| Matching root source orders | 153/203 | 153/203 |
| Registrations called | 65/80 | 65/80 |
| Registration/opcode pairs called | 117/155 | 117/155 |
| Pairs with at least one target replacement | 99 | 107 |
| Pairs with at least one independently equal target replacement | 98 | 106 |
| Pairs with replace and decline one generator slot apart | 41 | 49 |
| Pairs with checked one-slot contrast | 40 | 48 |
| Pairs with checked unit boundary | 20 | 21 |
| Registrations with checked unit boundary | 16 | 16 |
| Completed default traversal with target firing, pairs | 58 | 54 |
| Completed bottom-up traversal with target firing, pairs | 75 | 67 |
| Accepted probes | 57,644 | 58,112 |
| Distinct canonical UIR | 34,097 | 35,644 |
| Distinct UIR per registration/opcode | 37,107 | 38,558 |
| Distinct typed topologies | 11,250 | 10,472 |
| Ordered dispatch errors | 26 | 56 |
| Numerical faults exposed per seed | 12/12 | 12/12 |
| Priority changes exposed per seed | 4/4 | 4/4 |

All 64 fault/seed/subject detections were confirmed by the corresponding subject on replay.
The mutation set saturates. It detects some regressions but cannot rank these versions.
No winning ID, dispatch outcome or ordered output disagreement was observed on replay.
A total of 72 configuration exclusions and four unresolved constructions per version remain
outside the 234 configurations with accepted inputs. These are gaps in the scalar campaign.

**Gains and losses.** All eight added checked slot pairs came from registration 96.
The one new checked unit pair was 67/DIV. The candidate lost 107/CMPLT under the
weakint preference but still found it under int8. At the configuration/seed level it
lost three checked unit observations and gained ten. Completed default traversal
lost ten pairs and gained six. Bottom-up lost eleven and gained three. These are
first-input samples across 468 runs per order. They do not measure every generated
graph. Typed topology counts fell in every cohort, most in WHERE (1,737 to 1,364).

**Failures.** In the cold search the control found DIV and MOD `ZeroDivisionError`
in rule 123 from probes targeting rule 122. The candidate missed both and found
`AssertionError` in rule 123 for DIV and MOD. Both versions encountered the same
CMPEQ and CMPNE `TypeError` in rule 41. The historical failures still trigger with the
positive controls. The baseline stores exact first failing inputs separately from
the generated test cases. They must never enter the benchmark as search seeds.

**Cross-checks.** Each of the ten raw reports reproduced the prior run's complete
probe groups and summaries. The older guard and vocabulary studies retained the
replacement, decline, identity and contrast sets across 780 run keys. Twelve keys
lost an ordered skip and two gained one. The bitwise plan grew from 614 to 701 cases
with the same missing predicted hit on registration 37. These studies use their own
selectors and are separate from v1.

The baseline `coverage` arrays count registrations, pairs and configurations in that order.
`confirmed` entries give the generating selection/seed, zero-based probe index, original
winner, changed winner and counterexample parameter tuple. Per-set digests hash each
sorted JSON list serialized with `separators=(",",":")`. The full per-input evidence
and per-seed sets are regenerated by the commands above.

### What the independent checks caught

The reference accepted 24,900 control and 26,632 candidate target wins as equal. It
disagreed with 204 control equality labels and zero candidate labels. The frozen reference
checks the declared signed range at every weakint operation. The subject treats weakint
intermediates as arbitrary-precision Python integers. For example, adding a negative value
to `dtypes.weakint.min` crosses the nominal lower bound. In a post-run diagnostic, removing
only the weakint intermediate bound check made all 204 equal. The frozen figures retain
these as undefined. They are a difference in interpretation, with no demonstrated
numerical mismatch.

The first-input graph samples reproduced directly with the stock symbolic matcher.
Bottom-up traversal reported `infinite loop in fixed_point_rewrite` on 14 control and
29 candidate trials, or 7 and 23 distinct canonical input graphs. Nine control trials
also raised `ZeroDivisionError` on two distinct MAX graphs. Default traversal completed
all 468 trials per subject. These counts describe discovered inputs on the same
compiler. They do not count independent compiler bugs. One short candidate reproducer
is shown below. The default traversal returns a cast of zero.

```python
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import graph_rewrite
from tinygrad.uop.symbolic import sym

x = UOp.param(300001, dtypes.int8, (), vmin_vmax=(1, 15))
graph_rewrite((x * 4) * 0, sym, bottom_up=True)
```

### Companion timing runs

Fresh processes after scoring, in control/candidate, candidate/control, control/candidate
order. The all-MAX CLI includes all 28 preferred-type selections (5,632 accepted probes).
The prior common benchmark calls the campaign on both preferences for MAX registrations
27, 46, 52, 79, 96, 101, 115 and 124 (4,096 probes). Both retain the campaign settings above.
Timings exclude the offline scorer. Samples are seconds in chronological order.

| Workload | Control | Candidate | Median change |
| --- | --- | --- | ---: |
| MAX wall | 16.444, 12.679, 12.399 | 16.577, 21.515, 11.933 | +30.7% |
| MAX CPU | 16.300, 12.592, 12.379 | 16.426, 21.309, 11.895 | +30.4% |
| Common wall | 14.347, 12.167, 9.937 | 11.042, 12.326, 7.982 | −9.2% |
| Common CPU | 14.309, 12.127, 9.923 | 10.986, 12.251, 7.948 | −9.4% |

The timing samples are noisy and the workload rankings differ. Keep performance open.
Both UPat modes passed 89 tests and 304 subtests each. The investigator remains
3,032 handwritten Python lines excluding tests, blank lines, comments and docstrings.
