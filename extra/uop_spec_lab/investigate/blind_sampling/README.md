# Can a bounded UPat search recover the manual guard investigation?

**The full sampler found 15 of 16 manual contrasts across three seeds. The previous combined sampler found 13.** Both found all six rules with an ordered replacement and decline on every seed. The improvement was in the precision of the examples. The new sampler found a one-unit change of a literal in all 18 trials, up from 13.

For the next fresh family I would use **priority and dtype boundaries from the first probe** (`no_retain`). This matched the full policy's 15 contrasts and halved its median cost to the first ordered pair. Save retention for runs with actual prior examples. Three seeds on one family give limited evidence for this choice.

[Protocol](protocol.md) · [Reusable sampler](../sampling.py) · [Runner](run.py) · [Manual examples](manual.py) · [Full-policy UIR witnesses](examples.json) · [Scores](scores.json) · [Scorer](audit.py)

## What was blind

One investigator selected eight late integer patterns by structure, including both operand orders of the negated comparison. The family was new to the study. Earlier symbolic work and the pattern structures were known. The sampler had access to the previous [catalog](../blind_vocab/frozen/catalog.json), the target UPat, validated UOp inputs and observed callback outcomes. No archived target cases were used. No changes to production tinygrad.

The local commit sequence was preserved on the fork. [Protocol](https://github.com/rbellamy/tinygrad/commit/80c184df9daa964adab8bdf2eccacc85c23908d8) → [frozen implementation](https://github.com/rbellamy/tinygrad/commit/f2fe01cd1f3c7bb15a23740b619d82c268add8a9) → [sealed probes](https://github.com/rbellamy/tinygrad/commit/f37da5fd2b8390f60b71aa1c6f9d03acc0597ae8) → [manual cases](https://github.com/rbellamy/tinygrad/commit/52ca40f1d17ea1191e8c55df381ee00e9f8151f3) → [manual outcomes and scoring criteria](https://github.com/rbellamy/tinygrad/commit/6835f898e75317fa0cbd5219d2343b5115feab89) → [disclosure and scoring](https://github.com/rbellamy/tinygrad/commit/d29f5a7e2d6ff73bb4be671f5d132724e0bc77a8). The manual source review followed sealing. The [manual criteria](manual.md) preceded inspection of the sampled outcomes. Manual labels describe evidence in the generated pairs. Inferring the source-level reasons still took a reader.

Run on Python 3.11.18 with CPU Clang and fast integer division explicitly enabled, using the [late matcher order and renderer context](../../../../tinygrad/codegen/__init__.py#L364) at [366f9f0](https://github.com/rbellamy/tinygrad/commit/366f9f05225e01c4e4db29446b175497f0806869). These are root dispatches. Earlier passes and recursive rewrites could change which graphs occur in a full compile. The shared constructor now infers a comparison operand's dtype when the typed variable comes second. This was fixed before dispatch for all policies. The historical CMPLT vocabulary and DIV/MOD guard runs still reproduce byte for byte.

## How the three changes work

1. **Retention.** Reserve up to a quarter of the budget. Rebind previously productive UIR examples to the new domain by graph identity, starting with complete pairs. Revalidate them, rerun the callbacks and charge each probe. Fill unused slots from the old fixed-domain guided search. With no archive, the blind run used this last step alone.
2. **Priority.** Alternate one discovery attempt with two mutations when both are available. Rank a pool of up to 20 candidates by visits to the graph structure and its operands. Mutate reached callbacks with rare isolated decision, ordered decision and winner combinations first. Try neighboring literals, signs, other literals in the graph and random one-slot changes. A bypass contributes coverage but does not seed mutations.
3. **Typed boundaries.** Extend raw integer constants with representable neighbors of the operand's limits, zero and positive and negative powers of two. Preserve old indices. In particular a Boolean comparison result does not determine the width of its data operands.

## Equal budgets

Each policy received 128 distinct verified graphs per registration per seed (19, 47, 83). That is 3,072 per policy and 18,432 across six policies. Split 64 unsigned and 64 signed 8-bit graphs, interleaving unsigned first for cost accounting. Rule 5 takes 128 unsigned cases. One probe covers isolated and ordered dispatch, including an uninstrumented parity check. Verifier failures, duplicates and rejected arithmetic candidates do not spend verified probes. Preemptions do. The [two matcher modes](frozen/manifest.json) produced identical files with zero dispatch errors. Replaying a mode supplies no additional evidence.

An ordered pair changes one binding within a dtype and seed. The target callback must execute on both sides and return a replacement on one and a decline on the other. The [manual review](manual.json) found six rules with such pairs and two whose negative cases were handled earlier. This gives 18 ordered trials. Median costs cover successes only. The one-unit metric allows an integer literal or range endpoint. All observed one-unit pairs here were literal edits.

| Policy | Pairs by 32 | Pairs by 128 | One-unit pairs | Median first pair | Distinct manual contrasts across seeds | Contrasts by seed 19 / 47 / 83 |
|---|---:|---:|---:|---:|---:|---:|
| Previous fixed | 16 | 17 | 10 | 12 | 11/16 | 10 / 9 / 8 |
| Previous combined | 17 | 18 | 13 | 6.5 | 13/16 | 10 / 13 / 13 |
| Without retention | 16 | 18 | 18 | 6 | 15/16 | 11 / 14 / 13 |
| Without priority | 16 | 17 | 13 | 12 | 14/16 | 11 / 11 / 12 |
| Without typed boundaries | 16 | 18 | 13 | 12 | 13/16 | 11 / 13 / 9 |
| All three | 16 | 18 | 18 | 12 | 15/16 | 11 / 14 / 12 |

The manual reference separates 11 ordered mechanisms from five preemptions, each repeated over three seeds. The full policy gained two distinct limit cases but reproduced the signed narrow-interval behavior less consistently. Only 11 of its 15 recovered contrasts occurred on every seed.

| Policy | Ordered mechanisms /33 | Preemptions /15 | Isolated pairs /24 | Structures | Outcome combinations | Earlier winners | Rejected before dispatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous fixed | 22 | 5 | 19 | 60 | 58 | 963 | 123 |
| Previous combined | 30 | 6 | 21 | 604 | 58 | 583 | 215 |
| Without retention | 30 | 8 | 22 | 772 | 64 | 602 | 292 |
| Without priority | 28 | 6 | 20 | 523 | 65 | 729 | 227 |
| Without typed boundaries | 27 | 6 | 21 | 657 | 62 | 744 | 273 |
| All three | 29 | 8 | 22 | 697 | 66 | 710 | 244 |

Structures ignore literal values and bounds, keeping operation trees and parameter sharing. Outcomes distinguish isolated status, ordered status and winner. Both counts are stratified by registration and dtype. The full policy recorded 1,017 ordered replacements and 1,345 declines. Its rejected inputs comprised 167 possible signed overflows and 77 possible zero divisors. The budget equalizes verified graphs, not elapsed time or candidate attempts.

## Which evidence changed

Each count is the number of seeds showing the specified manual contrast. Local indices in [late decomposition](../../../../tinygrad/codegen/decomp/op.py#L89) have global offset 84. Rows with two numbers give separate counts in the order shown.

| Local rule and contrast | Previous combined | All three |
|---|---:|---:|
| 4 multiply, 5 unsigned divide, 6 signed divide by a power of two | 3 each | 3 each |
| 6 unsigned positive preempted by 5 | 3 | 3 |
| 7 and 8 negative dividend possible | 3 / 3 | 3 / 3 |
| 7 and 8 negative divisor | 3 / 3 | 3 / 3 |
| 7 and 8 multiplier exceeds the next width | 2 / 3 | 3 / 3 |
| 11 minimum preemption, unsigned / signed | 3 / 0 | 3 / 1 |
| 12 maximum preemption, unsigned / signed | 0 / 0 | 1 / 0 |
| 13 signed interval with gap two compared to gap one / three | 2 / 2 | 1 / 1 |

**A concrete win.** For unsigned `p` in [0,63], take `x = p + p*5` with 8-bit wrapping. The generated witness changed only the divisor of `TRUNCDIV(x,d)`. At 255 the fast division rule rewrote it. At 254 the callback declined. The manual witness used 6 and 7 on a full-width parameter. These are different examples of the same multiplier-width limit. The sampler never read the multiplier formula.

**The missing contrast.** Seed 83, probe 104 reached the signed maximum in `!(127 < x)`. Global 67 folded it before late rule 12. The sampler never tried another threshold on that expression. After disclosure a single edit to 126 let global 96 win. That additional probe earns no blind credit. A useful next experiment is to give a new earlier winner one neighboring mutation when the isolated target changed its decision.

**A separate missing output path.** All policies exercised three of the four manual quotient shapes for rules 7 and 8, for six of eight controls. All missed the pre-shift. For unsigned `x` in [0,15] the manual divisor 14 lets the optimizer shift before multiplying. The available positive even divisors were powers of two and 126 or 254. A [separate census](followup.json) checked all 4,008 candidate rule/input combinations with nonnegative dividends and positive even divisors in the expanded space. None produced this path. Test a small number of even composites such as twice an odd literal before increasing the budget.

## Follow-ups outside the blind result

* **Warm replay.** [Reusing the fixed run](followup.py) replayed all 177 archived graphs inside 3,072 probes. The median first pair took four probes and ordered mechanisms rose to 32/33. One-unit pairs fell to 17/18. The earlier run needed to build the archive is additional work.
* **Older studies.** [Retrospective calibration](transfer.json) used each policy on the same four guarded CMPLT registrations and on DIV/MOD rule 123, with the new common arithmetic filter. Every policy recovered two of seven comparison mechanisms and nine of twelve division/remainder return sites. Without retention, DIV line 48 replaced MOD line 64 in the set. The gain on late lowering did not transfer to these totals.
* **Semantics.** The [Python evaluator](values.py) used integer arithmetic, truncation toward zero, arithmetic right shift, unsigned wrapping and signed range checks. All 4,368,726 assignments for 3,959 distinct ordered (rule, graph) wins across the six blind runs agreed with the rewritten expression. The 24 manual positive examples and controls also agreed on 2,352 assignments. [Counts by rule](values.json). These are finite UOp checks. They establish neither universal correctness nor generated C semantics, latency or throughput. There was no demonstrated compiler defect.

## Reproduce

From the fork root with Python 3.11. The audit regenerates scores and examples in this directory. The raw reports stay unchanged. Each row in a frozen group stores axis coordinates, isolated status, ordered status and global winner. Use [groups()](audit.py) to reconstruct its native graphs.

```bash
set -eu
export PYTHONPATH=. DEV=CPU:CLANG DISABLE_FAST_IDIV=0 PARALLEL=0 SCACHE=0 CCACHE=0 CACHELEVEL=0
export SPEC=1 CHECK_OOB=0 BEAM=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mod=extra.uop_spec_lab.investigate.blind_sampling
study=extra/uop_spec_lab/investigate/blind_sampling
tmp=$(mktemp -d)
for mode in 1 0; do
  UPAT_COMPILE=$mode python3.11 -m "$mod.run" --save "$tmp/$mode"
  for arm in fixed combined no_retain no_priority no_edges all; do
    cmp "$tmp/$mode/$arm.json" "$study/frozen/$arm.json"
  done
done
export UPAT_COMPILE=1
python3.11 -m "$mod.manual" > "$tmp/manual.json"
python3.11 -m "$mod.audit"
python3.11 -m "$mod.values" > "$tmp/values.json"
python3.11 -m "$mod.run" --methods fixed --save "$tmp/warm" --keep
python3.11 -m "$mod.run" --methods all --save "$tmp/warm" --archive "$tmp/warm/fixed-archive.json"
python3.11 -m "$mod.followup" "$tmp/warm" > "$tmp/followup.json"
DEV=CPU:LLVM python3.11 -m "$mod.transfer" > "$tmp/transfer.json"
for name in manual values followup transfer; do cmp "$tmp/$name.json" "$study/$name.json"; done
python3.11 -m pytest -q extra/uop_spec_lab/tests/test_sampling.py "$study"
```
