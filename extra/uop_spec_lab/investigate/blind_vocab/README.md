# Does learning graph shapes close the gap with a manual guard investigation?

**Compiler traces improved the blind result from two of seven manual behaviors to three.** Combining the two sources produced 483 distinct graph shapes and recovered two behaviors. The principal gap is deciding where to spend probes. Three of the seven manual behaviors also need numbers beyond the current literal vocabulary.

A separate exhaustive replay reached all 12 previous division and remainder return sites. It also exposed a stock tinygrad assertion and a root-first rewrite cycle. See the [reproducer and tested candidate patch](findings.md).

[Miner](../vocabulary.py) · [Protocol](protocol.md) · [Catalog](frozen/catalog.json) · [Manual observations](manual.md) · [Blind pairs](holdout-pairs.json) · [Independent scoring](test_vocabulary_evidence.py)

## Blind comparison

We took every symbolic UPat whose root opcode set contains only CMPLT. Rules 33 and 108 are unconditional after binding. The [other four](../../../../tinygrad/uop/symbolic.py#L310) admit both outcomes. Across three seeds that yields 12 conditional trials per method. One investigator had previously studied public comparisons, seen the UPat inventory and read some adjacent symbolic code.

[Protocol committed](https://github.com/rbellamy/tinygrad/commit/733820f5f402bb3fe0f30bd3019fd1c2147217eb) · [Implementation and catalog frozen](https://github.com/rbellamy/tinygrad/commit/5b46727f753b6e676edb8bba60bd1f5159ebfcc8) · [Search reports sealed](https://github.com/rbellamy/tinygrad/commit/98fa068dd82785639e2f34396db7852c9149eb8d) · [Manual predictions](https://github.com/rbellamy/tinygrad/commit/c4e2043789d41ed1f7723afd99d11529b2f459d4) · [Manual results before disclosure](https://github.com/rbellamy/tinygrad/commit/4c38e9d8d712e62fe2aa38af4b12262304b1693a)

The 16 manual inputs produced all predicted individual and ordered decisions. We compared against seven distinct conditions demonstrated by the manual pairs. For a search pair to count, one independently adjustable slot must change, with the same callback actually replacing one root and declining the other in normal dispatch. Earlier winners and structural misses receive no credit. A slot can contain an entire expression. A one-slot pair may change several internal properties.

| Guided search inputs | Shapes | Target callback reached | Pairs by 32 probes | Pairs by 128 probes | Manual behaviors |
|---|---:|---:|---:|---:|---:|
| Original | 32 | 789 | 2/12 | 4/12 | 2/7 |
| Original plus UPats | 426 | 1,133 | 2/12 | 5/12 | 2/7 |
| Original plus compiler traces | 234 | 1,098 | 3/12 | **6/12** | **3/7** |
| Original plus both | 483 | 1,145 | 2/12 | 5/12 | 2/7 |

Each method scored 1,929 verified inputs, including controls, with seeds 19, 47 and 83. Each of five registrations had 128 inputs per seed. The sixth, self-comparison, exhausted its three Boolean candidates. Shapes count distinct expression trees up to parameter renaming, ignoring bounds and literal values but retaining input sharing. Callback reach counts inputs where the target was called at least once, including controls. No method produced an adjacent integer boundary or a false boundary on the controls. The [saved probe records](frozen/holdout.json) and [audit](holdout-audit.json) distinguish isolated and ordered callbacks. The [manifest](frozen/manifest.json) shows byte-identical compiled and interpreted results.

### Which cases got closer?

- **104, division by a constant.** All methods isolated a sign change. Each augmented method succeeded on three seeds. The original succeeded on one.
- **107, scaled comparisons.** Every method distinguished a scaled term from an unscaled input. Only trace additions alone exposed the effect of a residual interval. None isolated the multiple-term common-factor condition within budget.
- **103 and 109, signed limits.** All methods missed the upper and lower shifted-constant checks and the negated minimum. Their scalar literals run from −17 to 17, so even the largest difference has magnitude 34. The manual investigation used int8 endpoints and a shared expression whose real range is tighter than its inferred range.

The [trace pair](holdout-pairs.json) on seed 47 illustrates the new behavior. On one side, `(4 + x) + 5*y < 7`, with x from −1 to 1 and y from 0 to 1, reduces to `y < 1`. The residual is between 3 and 5. Every possible residual implies the same integer cutoff. The other side, `4*x + y < 7` with x from 0 to 63 and y from 1 to 63, cannot use one cutoff because the residual crosses it. The search changed the whole left operand. The manual pair was more precise because it kept the expression fixed and changed the threshold.

### Independent value audit

After disclosure [Python integer evaluation](values.py) covered every assignment of 1,796 distinct successful rewrites at the four conditional registrations, deduplicating across sources and seeds. All **6,053,415 defined assignments** agreed. An additional 933,205 assignments across 328 graphs overflowed a signed input intermediate and received no correctness credit. All 27,865 assignments of the nine manual replacements agreed. The [counts](values.json) describe finite input boxes. Verifier acceptance alone does not guarantee that every assignment is defined. These symbolic observations do not establish hardware performance or universal equivalence.

## Transfer to the previous division and remainder study

This secondary test reused the same catalog, including DIV and MOD donors. We replayed registration 123 with the same three seeds and 128 probes per opcode per seed. Every one of the 768 probes per method was scored under the same conditions as the [previous study](../blind_guards/README.md). We required the same successful outer function return line and a decline partner in the same run. The previous nine-site baseline reproduced.

| Additional vocabulary | Shapes | Paired return sites at fixed budget | Paired sites when exhausted |
|---|---:|---:|---:|
| None | 31 | 9/12 | 9/12 |
| UPats | 386 | 4/12 | **12/12** |
| Compiler traces | 287 | 8/12 | 10/12 |
| Both | 470 | 9/12 | **12/12** |

[Transfer scores](transfer-audit.json) · [Return-site examples](transfer-pairs.json) · [Exhaustive census](census.json)

**The last column came after disclosure.** The [census](census.py) enumerated the combined space once and projected it onto each subset. It allowed a decline anywhere in the same vocabulary with one coordinate changed. It checked 29,241 combinations per opcode, of which 14,535 per opcode had a possible zero divisor. The new domain can represent the missing nested modulus and congruence outcomes. The same budget spreads probes over many more shapes and denominator candidates.

The census also exhausted rule 107 separately. Among its 3,933 combined combinations all three manual conditions could be paired. The original 1,127 combinations could express only the coefficient contrast. A larger domain and a better search policy are separate questions.

## Construction and limits

The miner instantiates scalar subpatterns with the existing UPat constructor. It excludes patterns mentioning CMPLT and skips donor nodes depending on CMPLT. The six existing CPU audit workloads supplied 352 named compiler pass inputs. We recorded pre-rewrite graphs, checked the output against NumPy, and compared emitted source and binary fingerprints with uninstrumented compilation. Compiler runs may execute the held-out rules normally. Their callback decisions and results do not select donors.

The catalog holds 46 UPat shapes and 21 trace shapes with six shared, yielding 61 distinct native UOp templates. Nine candidate constructions failed due to weak-float parameters or incompatible WHERE conditions. The miner cuts expressions to one or two binary levels and at most two independent leaves. It preserves sharing and literal equality, replaces source values with placeholders, and records donor registrations or workload and pass names. It never embeds a captured buffer or load. The generator binds up to two variants per template using the requested integer type and existing interval vocabulary. It adds candidates only at variable slots. On the int8 and weak-integer slots the union contributed 122 expressions. The union uses the same instantiations as the individual sources.

The next experiment should reserve a share of the old probes, sample distinct operator structures before adding variants and prioritize valid denominators. Independently vary literal values around the operand dtype limits. Measure the result on a new family with the same budget. No policy was tuned on these blind scores.

## Reproduction

Use Python 3.11 from the [pinned fork](https://github.com/rbellamy/tinygrad/commit/09acfba31a19ba9bf22fef0741d7fa8aab1c67af) with this branch's lab code. Live mining depends on the compiler and backend. The frozen catalog allows identical search inputs without compiling the audit workloads again.

```bash
export PYTHONPATH="$PWD" SPEC=1 CHECK_OOB=0 PYTHONHASHSEED=0 PARALLEL=0 DEV=CPU:LLVM
export CACHELEVEL=0 SCACHE=0 CCACHE=0 BEAM=0
inv=extra.uop_spec_lab.investigate
study=extra/uop_spec_lab/investigate/blind_vocab
tmp=$(mktemp -d)
python3.11 -m "$inv.vocabulary" --ops CMPLT --mine "$tmp/catalog.json"
for mode in 0 1; do
  UPAT_COMPILE=$mode python3.11 -m "$inv.vocabulary" --ops CMPLT \
    --catalog "$study/frozen/catalog.json" --save "$tmp/holdout.json"
  UPAT_COMPILE=$mode python3.11 -m "$inv.vocabulary" --ops DIV MOD --rule 123 \
    --catalog "$study/frozen/catalog.json" --save "$tmp/transfer.json"
  cmp "$tmp/holdout.json" "$study/frozen/holdout.json"
  cmp "$tmp/transfer.json" "$study/frozen/transfer.json"
done
python3.11 -m "$inv.blind_vocab.manual" > "$tmp/manual.json"
cmp "$tmp/manual.json" "$study/manual.json"
python3.11 -m "$inv.blind_vocab.audit"
python3.11 -m "$inv.blind_vocab.census"
python3.11 -m "$inv.blind_vocab.values" > "$tmp/values.json"
cmp "$tmp/values.json" "$study/values.json"
python3.11 -m pytest -q extra/uop_spec_lab/tests/test_vocabulary.py "$study"
```

The audit and census commands regenerate the adjacent JSON reports. Frozen rows use the [guard search format](../blind_guards/README.md). The census stores coordinates in the combined space for all subsets. For any recorded point use the pinned registration, opcode and `Space(pattern, op, Vocabulary(catalog, arm)).build(tuple(point))`.
