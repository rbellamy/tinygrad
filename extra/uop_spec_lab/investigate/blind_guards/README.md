# How close can black-box guard discovery get to a manual investigation?

**The guided search found paired witnesses for every manually demonstrated conditional registration and opcode on all three seeds.** It fell short inside the most complex callback. Across seeds, it reached 9 of 12 successful return sites exercised by the manual probes. Uniform sampling reached 7.

[Implementation](../guards.py) · [Protocol](protocol.md) · [Saved probes](frozen/runs.json) · [Witnesses in UIR](witnesses.json) · [Manual record](manual.md) · [Scoring](audit.json) · [Value checks](values.json)

## What counts as a discovery?

A structural match can call a guard that returns no replacement. We want a graph where that happens alongside one where the **same registration** replaces the root. The graphs must differ in one independent input slot. When a pattern reuses a name, changing all its occurrences together counts as one edit. A prior rule winning, an identity return, an error or a structural miss earns no credit as a decline. The recorder checks the original matcher result by object identity. We measure one root dispatch, before any traversal can change the input.

Consider the pair found on seed 19 for the general division callback. Let `v` be a weak integer from 1 through 15. The original and rewritten expressions below are algebraic shorthand for the observed UOps.

| Input | Target 123 | Interpretation after opening the results |
|---|---|---|
| `9 // (v * 3)` | Replaces | Both operands share a factor of 3. The first rewrite gives `3 // (v * 1)`, equivalent to `3 // v`. |
| `8 // (v * 3)` | Declines | The numerator no longer shares that factor. |

The search saw the acceptance decision. It had no instruction to look for a common factor. The explanation came from inspecting the source after the run. These two observations do not imply a global threshold. For example, common divisibility can recur.

## Results

All 11 symbolic registrations with root sets contained in DIV and MOD were included. Two cover both operations. Of the 13 combinations, seven have unconditional callbacks after binding. The other six admitted manual pairs. With seeds 19, 47 and 83, this gives 18 conditional trials per method. The methods used the same finite vocabulary, shuffled starting sequence per seed, and limit of 128 distinct admissible matches per combination. Small domains exhausted early. The two methods each scored 3,348 inputs including controls. Each method gets one observation per rule, graph and seed. Counts include repetitions across seeds and methods.

| Metric | Guided | Uniform |
|---|---:|---:|
| Saw both decisions somewhere in ordered dispatch | 18/18 | 18/18 |
| One-slot pairs with target isolated | 18/18 | 15/18 |
| One-slot pairs in ordered dispatch | **18/18** | **11/18** |
| Pairs by probe 32 in ordered dispatch | 16/18 | 6/18 |
| Pairs differing by exactly one integer unit | 12/18 | 0/18 |
| False boundaries on unconditional controls | 0/21 | 0/21 |
| Ordered input cases bypassing the target, including controls | 663 | 1,405 |
| Conditional trials with a pair on the first 16 probes | 12/18 | 5/18 |

The key difference was isolating a change. Uniform sampling saw both outcomes in every trial. Seven times, it could not relate them with a one-slot edit. Across the 18 guided trials, the median first pair took 14 probes. The slowest took 102. These counts measure distinct admissible probes. Each involves multiple matcher invocations. No compiler speedup is inferred.

### First paired probe in normal order

A dash means no pair within 128 probes. Each cell is a one-based probe count.

| Registration | Guided 19 | Guided 47 | Guided 83 | Uniform 19 | Uniform 47 | Uniform 83 |
|---|---:|---:|---:|---:|---:|---:|
| 102 DIV | 11 | 102 | 28 | — | — | 113 |
| 121 DIV | 25 | 34 | 13 | — | — | — |
| 122 DIV | 5 | 14 | 16 | 85 | — | 12 |
| 122 MOD | 5 | 14 | 16 | 85 | — | 12 |
| 123 DIV | 2 | 22 | 2 | 16 | 41 | 17 |
| 123 MOD | 2 | 22 | 2 | 16 | 35 | 10 |

Guided rejected 423 proposed inputs and uniform rejected 683. These comprised 276 and 536 possible zero divisors respectively, plus 144 nonpositive range extents and three possible signed overflows each. Every admitted graph passed tensor verification, exact UIR round trip and target matching. There were no unsupported combinations or dispatch errors. The two matcher modes produced [identical bytes](frozen/manifest.json). The same random seed across structurally similar patterns can produce correlated results. These are descriptive observations on one family.

## The gap hidden by full rule coverage

The [manual investigation](manual.json) predicted 49 isolated outcomes correctly. It supplied 21 positive and negative pairs and seven unconditional controls. In the blind data, rule 102 exposed the outer divisor's sign, but the default weak integers missed the int8 product overflow seen manually. Rule 121 yielded opposite decisions with both signs of the inner divisor. Rule 122 yielded contrasts at positive and negative divisors for DIV and MOD.

After disclosure, we [replayed](audit.py) the frozen ordered cases for rule 123 and recorded the line returning from the outer [fold_divmod_general](../../../../tinygrad/uop/divandmod.py) call. Nested calls were excluded. We counted each opcode and source line once, across seeds. A check mark means that the search reached the manual return site and found at least one single-slot decline partner within the same run.

| Successful path | Guided DIV | Guided MOD | Uniform DIV | Uniform MOD |
|---|---|---|---|---|
| Constant quotient for remainder | N/A | ✓ | N/A | ✓ |
| Nested modulus | Miss | Miss | Miss | Miss |
| Exact division | ✓ | N/A | Miss | N/A |
| Congruence | Miss | ✓ | Miss | Miss |
| Factor decomposition | ✓ | ✓ | ✓ | ✓ |
| Common divisor | ✓ | ✓ | ✓ | ✓ |
| Factor out quotient terms | ✓ | ✓ | ✓ | ✓ |

The wildcard expression vocabulary used addition and multiplication. It could not create a nested modulus under the broad rule. The manual DIV congruence example combined a narrow interval with a multiplier that was unavailable together in this domain. Both automated methods also reached the negative-range decline on line 78. Every manual decline for this function used line 87. Return sites measure which code executed. They cannot establish that all logical conditions inside that code have been tested.

**The most useful next change is to borrow small typed subgraphs from other native patterns and actual compiler traces.** Combine the same constructors across variable bounds and widths. This can unlock unfamiliar graph shapes while keeping the generator independent of the callback implementation.

## Independent value check and upstream lead

[Independent Python integer evaluation](values.py) compared all 1,023 distinct ordered successes for the six conditional targets across both samplers and all seeds. It enumerated every assignment in each graph's bounded weak-integer domain. All 36,425 comparisons agreed. Each replacement was independently verified by the tensor spec. The check covers these replacements and their finite domains. It makes no assertion about rejected transformations, machine-width arithmetic, generated kernels or untested shapes.

The [comment on rule 121](../../../../tinygrad/uop/divandmod.py#L94) describes two positive divisors. The code tests the outer sign, and a negative inner divisor works in the manual and generated witnesses. For integer offset `a`, nonzero `c` and positive integer `d`, flooring `x / c` before adding `a` and floor-dividing by `d` gives the same result as flooring `(x + a*c) / (c*d)`. The fractional part discarded at the first floor cannot cross the next multiple of positive `d`. A comment clarification and a negative-inner-divisor regression case would be useful upstream. This is a documentation finding. We found no incorrect value.

## How the search works

1. Build a scalar skeleton with the existing UPat constructor. Tied bindings share a coordinate. The finite choices include small literals around powers of two, interval variables and simple arithmetic. Denominator and range checks constrain admissibility independently of callback behavior.
2. Draw a shuffled starting point. Uniform sampling continues with that shuffle. Guided search changes coordinates around starts where the ordered target actually ran. It samples adjacent and more distant siblings. When two integer values produce opposite outcomes, it proposes intermediate values from the finite vocabulary. No assumption of monotonicity is needed.
3. Compare every pair within the same run. Save the first discovery cost and a preferred witness by integer distance, then interval endpoint distance, then other one-slot changes. The preferred pair can appear later than the first discovery.
4. Recheck uninstrumented parity. The saved probes contain the coordinate vector, isolated decision, ordered decision and winning registration in that order. `Space.build(tuple(point))` reconstructs an input. Saved score indices are zero-based, while the first-probe field and readable witnesses are one-based.

The builder supports bounded scalar integer patterns. It chooses a single structural derivation. It does not search all types, permutations or expression depths. A run without a pair is inconclusive unless a separate source audit establishes unconditional behavior.

## Blindness and reproduction

One investigator knew the pattern inventory and had seen elementary self-folds in earlier work. We [registered the protocol](https://github.com/rbellamy/tinygrad/commit/c1c944d981fab8cc75780d87946201d8775ffacd), [froze the search](https://github.com/rbellamy/tinygrad/commit/75f2ff7b60dc23d070e0dd6287af9a24d2f14dbc) and [sealed both modes](https://github.com/rbellamy/tinygrad/commit/2edb7f2fa2610ad3f26a1afcabab4df528fb4f6c) before reading the target callbacks for this study. The [manual predictions](https://github.com/rbellamy/tinygrad/commit/ebbba13f96a7821c9d1dbe682c87c5fe6d5f6b71) and [manual results](https://github.com/rbellamy/tinygrad/commit/1884156c86f3d8ffd1fae619948149ce8b747869) preceded disclosure. Return-line attribution and value checking were separate follow-ups.

Use Python 3.11 on this branch at the fork root. The search requires no new runtime dependency or production compiler changes.

```bash
export PYTHONPATH="$PWD" PYTHONHASHSEED=0 SPEC=1 CHECK_OOB=0 PARALLEL=0
inv=extra.uop_spec_lab.investigate
study=extra/uop_spec_lab/investigate/blind_guards
tmp=$(mktemp -d)
for mode in 0 1; do
  UPAT_COMPILE=$mode python3.11 -m "$inv.guards" --ops DIV MOD \
    --budget 128 --seeds 19 47 83 --save "$tmp/mode$mode.json"
  cmp "$tmp/mode$mode.json" "$study/frozen/runs.json"
done
python3.11 -m "$inv.blind_guards.manual" > "$tmp/manual.json"
cmp "$tmp/manual.json" "$study/manual.json"
python3.11 -m "$inv.blind_guards.audit" > "$tmp/audit.json"
cmp "$tmp/audit.json" "$study/audit.json"
python3.11 -m "$inv.blind_guards.values" > "$tmp/values.json"
cmp "$tmp/values.json" "$study/values.json"
python3.11 -m pytest -q extra/uop_spec_lab/tests/test_guards.py "$study"
```

The audit regenerates the readable [witness file](witnesses.json). To try a single case family, use `--rule 123 --seeds 19` in place of the opcode and seed options. Rule indices and source lines refer to the [pinned revision](https://github.com/rbellamy/tinygrad/commit/f6a6ca3713a5f7ae245c967b27f25b43fd3aca5a).
