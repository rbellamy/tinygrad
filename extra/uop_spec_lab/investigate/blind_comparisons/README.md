# Can a second property family find a public error?

**Yes, with an independent reference.** The generated masks and both conditional programs agreed with one another on every lane. All three still gave the wrong answer for inclusive comparisons with NaN. A separate manual audit found the same discrepancy and a verifier gap outside the generated domain.

[Protocol](protocol.md) · [Frozen adapter](https://github.com/rbellamy/tinygrad/commit/9948c8ebc9985c09c6672eacab948e0f3957232c) · [Sealed evidence](frozen/runs.json) · [Manual record](manual.md) · [Scoring tests](test_evidence.py)

## What was blind?

The same investigator chose the operation family, inputs and invariants. We froze the adapter before inspecting the target implementation. We saved four stock CLI reports and four full generated campaigns before the manual audit. We committed the independent NumPy results and source-level interpretation before opening the reports. The [manifest](frozen/manifest.json) pins the exact bytes. An earlier broad ALU scan had touched comparisons. This was a first dedicated property study for the family. The investigator knew the hypotheses throughout.

The finding is independent of the manual results. The tool did not invent the property, and upstream already has a [NaN TODO](../../../../test/runtime/test_ops.py#L336). This experiment measures automated counterexample discovery within an authored input domain.

## The counterexample

Seed 23 reduced one vector to `0 <= NaN`. Seed 71 also found `NaN >= 0`. Both seeds reduced shared operands to `NaN <= NaN` and `NaN >= NaN`. Here is a standalone version of the first case.

```python
from tinygrad import Tensor, dtypes

x = Tensor([0.], dtype=dtypes.float32).realize()
y = Tensor([float("nan")], dtype=dtypes.float32).realize()
print((x <= y).tolist())                # observed [True], expected [False]
print((x <= y).where(7, -3).tolist())   # observed [7], expected [-3]
```

[The public operators](../../../../tinygrad/mixin/elementwise.py#L331) decompose `x <= y` into `not (y < x)`. With NaN, neither strict inequality is true, and equality is false too. Negating the reverse comparison admits the unordered case. [tinyspec.tex](../../../../spec/tinyspec.tex#L205) prescribes the same decomposition. A checker generated solely from that recipe would reproduce the discrepancy. The captured graph already contains the negation on entry to the observed pass. WHERE correctly follows the wrong predicate.

## Results per backend

Each seed runs three rounds of all six public relations, across float32 and int32, with shared or independently allocated operands. Inputs include both signs of zero, infinities, NaN and seeded integers. Each case compares an independently executed Boolean mask, a selection with that predicate in the same expression, and the equivalent reversed relation with swapped operands in separate buffers. The runner normalizes the results to branch labels 7 and −3. The oracle uses Python scalar arithmetic. The scorer rechecks every label with NumPy.

| Seed | Cases | Cases with a mismatch | Input lanes | Wrong lanes per path |
|---|---:|---:|---:|---:|
| 23 | 72 | 12 | 576 | 18 |
| 71 | 72 | 12 | 576 | 14 |
| Total | 144 | 24 | 1,152 | 32 |

CPU LLVM and PYTHON reproduced identical counts on the same inputs. The three paths disagreed with the reference at exactly the same positions. These are repeated observations of one mechanism. All 32 bad lanes involved NaN with <= or >=. No other generated lanes were flagged. The seeded edge cases deliberately oversample unusual values. Their frequency does not estimate prevalence in workloads.

| Evidence | What the tool found | What the manual audit added |
|---|---|---|
| Public numerical discrepancy | Both inclusive relations, shared and separate operands, float32 | Same problem in float16, broadcasting, scalar zero and equal copies |
| Branch selection | Wrong result follows the wrong predicate | All 32 standalone WHERE control lanes passed, including signed-zero bits |
| Inequality | Public inequality values passed | Direct primitive CMPNE and public inequality passed all seven checks. They use different graphs |
| Raw verifier | No malformed graphs generated | 11 malformed Boolean nodes passed tensor verification and failed scalar evaluation |
| Original inventory | Four subject scans produced no new comparison-specific signal | Their shape and volatile-access flags belonged to old memory-access fixtures |

The manual matrix covered 1,080 comparison lanes per backend. Of those, 32 float32 and 32 float16 lanes disagreed with NumPy. All 240 integer lanes passed. These are different inputs from the generated suite. The two counts of 32 float32 discrepancies are coincidental.

## Coverage and limitations

Every campaign captured all 216 requested executions at the actual `earliest rewrites` preparation boundary. Each had 120 distinct replays keyed by execution path and graph. In every campaign, 90 of the 120 contained CMPEQ, 60 contained CMPLT, 72 contained WHERE, and **zero contained CMPNE**. Counts overlap. The public inequality expression uses equality followed by Boolean negation. The separate stock fixture inventory did exercise CMPNE. None of the 120 preparation graphs changed at this boundary. This is evidence of observation and replay, with no attribution of the defect to that pass.

After disclosure, we added per-opcode counts and a changed-graph count to multi-op campaigns. The original aggregate completeness check missed the absent primitive. The new coverage summary is the only additional field compared with the original CPU seed 23 report. The archived pre-change runs also reproduced byte for byte with UPat compilation enabled and disabled.

The [post-disclosure diagnostic](confirm.py) reruns the original inputs and substitutes strict order OR equality for the two inclusive floating-point predicates. It confirms all eight reduced witnesses on each backend. Across 192 generated float32 inclusive lanes per backend, original discrepancies fell from 32 to zero. This is a control experiment. A production change would need to handle mixed dtypes, preserve the cheap integer path and measure generated code and performance. No compiler code was changed. GPU behavior was not tested.

## How much was reusable?

The frozen runner owns random seed handling, observation, native UIR replay, result comparison, coverage gaps, deduplication, shrinking, stability checks, CLI and saved reports. The adapters own the distribution, reference semantics, equivalent programs, relevant compiler pass and legal simplifications. A family still requires domain judgment.

| Python source | Physical lines including comments and blanks |
|---|---:|
| Original standalone partition campaign | 152 |
| Shared runner at freeze | 138 |
| Partition adapter | 82 |
| Comparison adapter | 86 |
| Shared runner after coverage improvement | 153 |

The new family used the same 138-line runner without changes. That is 62% of the two files needed for this campaign at freeze, excluding pre-existing lab and tinygrad dependencies. Both adapters plus the shared runner totaled 306 lines at freeze, 154 more than the single original campaign. After the coverage change they total 321 lines. The evidence supports reuse and preserved behavior. It does not establish overall line savings. The three previous reduction runs reproduced all 219 report and UIR files byte for byte.

## Reproduce

From the fork root with Python 3.11 and NumPy installed, use a fresh output directory. The comparison CLI exits 1 for observed mismatches. A missing capture yields exit 2. Structural harness errors abort the campaign.

```bash
export PYTHONPATH="$PWD" DEV=CPU:LLVM SCACHE=0 PARALLEL=0 CCACHE=0 CACHELEVEL=0
export SPEC=1 CHECK_OOB=0 BEAM=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UPAT_COMPILE=1 PYTHONHASHSEED=0
lab=extra.uop_spec_lab.investigate
study=extra/uop_spec_lab/investigate/blind_comparisons
out=$(mktemp -d)
python3.11 -m "$lab.comparisons" --seed 23 --rounds 3 --save "$out/first"
python3.11 "$study/capture.py" "$out/all"
python3.11 "$study/manual.py" > "$out/manual-CPU.json"
DEV=PYTHON python3.11 "$study/manual.py" > "$out/manual-PYTHON.json"
python3.11 "$study/confirm.py"
DEV=PYTHON python3.11 "$study/confirm.py"
python3.11 -m pytest -q -n12 extra/uop_spec_lab/tests "$study" extra/uop_spec_lab/investigate/blind_reductions
```

For exact reproduction of the original report schema use the frozen adapter commit above. The current branch retains the original files alongside the expanded coverage reporting.
