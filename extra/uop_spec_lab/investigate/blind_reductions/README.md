# How well did the investigator handle an unseen family?

The stock investigator mapped **REDUCE** through five workloads. It never encountered **ALLREDUCE**. Neither operation had a matching built-in probe. Manual testing found an exact integer sum that changes when the input is split across devices. The tool detected it only after we supplied a graph, the relevant matcher and a numerical reference.

[Protocol](protocol.md) · [Sealed reports](frozen/tool.json) · [Run settings and digest](frozen/manifest.json) · [Manual findings](manual-notes.md) · [Assisted replay](assisted.json)

## How the comparison worked

We chose sum, product and maximum outside the original 13 UOps and the [historical calibration](../README.md). We recorded the protocol, ran the existing tool, saved the full results without reading them, then recorded independent manual investigations before opening the reports. The same investigator knew the tool and had seen a previous broad scan. This is one masked family comparison. It gives no estimate of general recall.

The code under test is [a3e098b](https://github.com/rbellamy/tinygrad/commit/a3e098bcfce9ff07483fdea2b180e0612e24e47c). All additions live in this directory. The tool and tinygrad stayed unchanged.

## What the tool found unaided

| Observation | REDUCE | ALLREDUCE |
|---|---:|---:|
| Default invocation plus six workloads | 7 | 7 |
| Direct references in tinyspec.tex | 4 | 0 |
| Tensor verifier located | [line 167](../../../../tinygrad/uop/spec.py#L167) | [line 176](../../../../tinygrad/uop/spec.py#L176) |
| Workloads with observed matches | 5 of 6 | 0 of 6 |
| Recorded pass boundaries containing the operation before or after | 122 | 0 |
| Matching built-in graphs | 0 | 0 |
| Focused rewrite trials | 0 | 0 |

All six workloads passed their NumPy checks with both filters. Instrumentation preserved the source and binary fingerprints. The REDUCE trace covered window, softmax, matmul, symbolic and conv. It showed six transitions to zero matches in `remove reduces`, including two for softmax. A drop in the outer graph during kernel splitting can also mean a node moved into a kernel body. These counts describe visibility, not distinct tests of the operation.

None of the workloads used sharding. The specification index also missed the [allreduce decomposition](../../../../spec/tinyspec.tex#L422) written as example code. There were no automatic defect signals or false alarms. With zero focused trials, a clean bill of health and a precision score would both be unwarranted.

## What manual investigation added

| Observation | Unaided detection | What the tool could do after disclosure |
|---|---|---|
| **M1. Public wrong value** on a sharded reduction with explicit accumulation dtype | Missed | Flagged a changed value with the right input, pass and oracle |
| **M2. REDUCE verifier** accepted axis counts −1 and 2 for a rank-one input, then shape evaluation failed | Missed | Recorded both input shape errors when given the graphs. No change flag |
| **M3. ALLREDUCE verifier** accepted a single-device source that the constructor rejects and lowering declines | Missed | Needed an independent comparison with those entry points |
| **M4. Duplicate axes** succeeded on extent 1 and raised on extent 3 for all three reductions | Missed | The relevant decisions precede the graph supplied to the investigator |

M2 and M3 concern hand-built malformed graphs. M4 concerns invalid public arguments. Only M1 demonstrated incorrect execution on valid input.

### Minimal reproducer for M1

Run on CPU LLVM with two logical devices on one host. The source values are exactly representable in float16 and the entire sum is exact in int32.

```python
from tinygrad import Context, Tensor, dtypes

x = Tensor([2048, 1], dtype=dtypes.half, device="CPU").realize()
y = x.shard(("CPU", "CPU:1"), axis=0).realize()
for setting in (1, 0):
    with Context(ALLREDUCE_CAST=setting, SCACHE=0):
        print(setting, x.sum(dtype=dtypes.int32).item(), y.sum(dtype=dtypes.int32).item())
```

| Test | Expected | Local | Two shards, default | Two shards, narrowing off |
|---|---:|---:|---:|---:|
| Sum of 2048 and 1 into int32 | 2049 | 2049 | **2048** | 2049 |
| Product of 41 and 51 into int32 | 2091 | 2091 | **2092** | 2091 |
| Sum of 2048, 1, −2048, 1 into int32 | 2 | 2 | **1** | 2 |
| Same terms ordered 2048, −2048, 1, 1 | 2 | 2 | 2 | 2 |

On each of [CPU LLVM](manual-CPU.json) and [PYTHON](manual-PYTHON.json), all 30 ordinary checks passed. In a separate set of 21 deliberately selected precision cases, 8 default sharded results disagreed with exact arithmetic, four each for explicit int32 and float32. All 21 local results and all 21 with collective narrowing disabled agreed. Two additional limit cases, including a NaN, are [reported separately](manual-notes.md). These are the same inputs on both backends. This experiment measures neither population frequency nor GPU behavior or speed.

[Tensor.sum and prod](../../../../tinygrad/mixin/reduce.py#L19) let callers choose the accumulation dtype. [reduce_multi](../../../../tinygrad/codegen/multi.py#L98) recognizes a cast from half or bfloat16, casts the local partial result back to that original dtype, performs the collective, then restores the requested dtype. This affects integer destinations too. The final cast can restore the type while losing the value. Materializing the int32 cast before the sum also restored 2049. The existing [copy-width tests](../../../../test/null/test_allreduce.py#L35) explain why preserving the traffic optimization matters when considering a fix.

## Isolating the missing capability

After opening the reports we ran [assisted.py](assisted.py) through the same public investigator API. The 10 supplied graphs went through six standard matchers in both traversal orders. All 120 trials completed with zero change flags. A pre-existing error can be visible in the input without becoming a rewrite-induced discrepancy.

Next we supplied the same pre-lowering graph to the real `multi_pm` matcher and observed both traversal orders independently.

| Narrowing | Numerical reference | Root type and shape before and after | Reference before → after | Flags |
|---|---|---|---|---|
| On | Absent | int32 scalar | Unmeasured | None |
| Off | Absent | int32 scalar | Unmeasured | None |
| On | Supplied | int32 scalar | 2049 → 2048 | `oracle-changed` in both orders |
| Off | Supplied | int32 scalar | 2049 → 2049 | None |

The NumPy reference models this single two-rank sum with one element per rank. It interprets the casts and collective in each graph. The public Tensor runs independently confirm the numerical effect. The reference is a diagnostic written after discovery. It earns no blind credit.

## What to change next

1. Report fixture coverage, observed pass coverage and value checks separately. Mark an unexercised operation explicitly.
2. Capture inputs from a small sharded workload at the multi-device rewrite. Keep the actual pass and its preconditions with the graph.
3. Test partition invariance for small exact integer reductions. Compare local, sharded and independently calculated results with and without an explicit promotion. Include controls that should stay identical. Avoid a blanket equality requirement for floating-point reassociation.
4. Keep this example for regression. Evaluate the improved investigator on a different untouched family before claiming discovery gains.

## Reproduce

From the repository root, use Python 3.11 with NumPy and the CPU LLVM backend available. The original runs used Python 3.11.18 and NumPy 2.4.6. The capture script requires a fresh output path. The assisted replay reads the saved CPU fixture to keep its input fixed.

```bash
export PYTHONPATH="$PWD" SPEC=1 CHECK_OOB=0 UPAT_COMPILE=1 PARALLEL=0 DEV=CPU:LLVM
export CCACHE=0 SCACHE=0 CACHELEVEL=0 BEAM=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
lab=extra/uop_spec_lab/investigate/blind_reductions
out=$(mktemp -d)
python3.11 "$lab/capture.py" "$out/frozen"
python3.11 "$lab/manual.py" > "$out/manual-CPU.json"
DEV=PYTHON python3.11 "$lab/manual.py" > "$out/manual-PYTHON.json"
python3.11 "$lab/assisted.py" > "$out/assisted.json"
UPAT_COMPILE=0 python3.11 "$lab/assisted.py" > "$out/interpreted.json"
diff -u "$out/assisted.json" "$out/interpreted.json"
python3.11 -m pytest -q -n12 "$lab" extra/uop_spec_lab/tests/test_investigate.py
```

The comparison tests verify the original snapshots and their counts. They do not require the bug to persist on future revisions. Inspect new results separately. Machine-specific compiler fingerprints can differ.
