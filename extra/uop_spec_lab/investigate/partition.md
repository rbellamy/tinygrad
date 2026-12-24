# Seeded partition fuzzing

**Changing how an exact integer computation is partitioned should preserve its value.** The [blind investigation](blind_reductions/README.md) identified a collective precision problem. This campaign tests whether we can reproduce that mechanism with fresh inputs, reduce failures to small examples and extract a regression for stock tinygrad. It is a targeted follow-up. No case is counted as a new blind discovery.

## Run it

From the fork root, use Python 3.11. The save directory must be new. The stock run exits 1 when it finds a mismatch. A completed run exits 2 if a sharded execution lacked a matching pass capture, even when arithmetic agrees. Look at the mismatch counts separately. Exceptions such as a failed UIR round trip abort the run.

```bash
export PYTHONPATH="$PWD" DEV=CPU:LLVM PARALLEL=0 SPEC=1 CHECK_OOB=0 UPAT_COMPILE=1
export CCACHE=0 SCACHE=0 CACHELEVEL=0 BEAM=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
lab=extra.uop_spec_lab.investigate
out=$(mktemp -d)
python3.11 -m "$lab.partition" --seed 0 --rounds 6 --save "$out/cpu"
```

Each round draws exact integer inputs for sum, product and maximum from a private seeded generator. Each operation sees the same inputs stored as float16 and float32, with an int32 reduction. Lengths cycle through 4, 2 and 8. The product bounds keep every partial product within the finite float16 range. Inputs and int32 calculations are exact. This avoids treating ordinary floating-point reassociation as evidence of a defect.

Each case compares Python integer arithmetic with three public Tensor executions. Run locally, split across two logical devices with `ALLREDUCE_CAST=1`, then repeat with it disabled. Every result must be an int32 scalar. The harness records the affected paths and shrinks the first discrepancy for each operation, source dtype and set of failing paths. It reruns the original and reduced witnesses without instrumentation. Pair deletion preserves equal shard sizes. Greedy magnitude reduction does not guarantee a global minimum.

## Inspect the pass

[Input](results/product.before.uir) · [Original output](results/product.after.uir) · [Guarded output](results/product.guarded.uir)

The observer wraps `tinygrad.codegen.prepare.graph_rewrite` during the selected call and restores it on exit. A capture needs REDUCE on entry and ALLREDUCE on exit. It retains the surrounding graph, including stores. Each distinct input and output pair is round-tripped through plain UIR and replayed with the actual matcher under the observed cast setting. The graph must reproduce the original output by UOp identity. This checks faithful replay. The separate end-to-end execution checks values.

`report.json` maps each original case and cast setting to saved graph IDs. Seed 0 case 7 multiplies −25 by 137. Graph 14 carries the promoted integer through a float16 collective, rounding −3425 to −3424. Graph 15 keeps int32 throughout. Reproduce these rewrites independently of the execution harness.

```bash
ALLREDUCE_CAST=1 python3.11 -m "$lab" REDUCE --pass multi --uir "$out/cpu/14.before.uir"
ALLREDUCE_CAST=0 python3.11 -m "$lab" REDUCE --pass multi --uir "$out/cpu/15.before.uir"
```

Both structural replays report `rewrite-observed`. The input graph carries external slots. Their contents live in the generated case. An isolated UIR rewrite cannot establish numerical agreement.

## What changed with the candidate guard?

The [standalone patch](../upstream/upstream-allreduce.diff) adds a five-line public regression and restricts the existing narrowing optimization to floating-point local results. It is stored as a diff. The fork still runs the original compiler.

| Backend | Seed | Cases | Stock sharded mismatches | Guarded sharded mismatches |
|---|---:|---:|---:|---:|
| CPU LLVM | 0 | 36 | 3 | 0 |
| CPU LLVM | 1 | 36 | 3 | 0 |
| PYTHON | 0 | 36 | 3 | 0 |

All local and narrowing-disabled controls agreed. Every mismatch involved float16 input. Both seeds produced errors in sums and products. No maximum failed. For example, seed 0 case 12 shrank from eight values to [−1239, −1224]. The exact answer is −2463 and the sharded result was −2464. The same inputs on a second backend are a replication. Counts describe these generated cases only.

Each 36-case run covered 72 sharded executions with 36 distinct pass replays and zero missing observations. For seed 0, both backends produced identical reports and UIR across compiled and interpreted UPat modes within each compiler variant.

The new regression failed on the stock compiler. With the guard, all 11 tests in `test/runtime/test_allreduce.py` and `test/null/test_allreduce.py` passed, including the existing half and bfloat16 copy-width checks. On CPU LLVM, the earlier [manual suite](blind_reductions/manual.py) retained all 30 ordinary results and corrected the four int32 mismatches. Four explicit float32 discrepancies and the two additional limit cases remain. The patch leaves floating-point narrowing policy unchanged.

The measurements used [the blind baseline](https://github.com/rbellamy/tinygrad/commit/4b245b379a65acb58e0a3a88cfc08548690346ae), Python 3.11.18 and two logical devices on one host. No GPU or performance measurements were made. Carrying int32 in place of float16 can increase collective traffic. The generalization test is a fresh family with a different invariant.

## Check the patch in a separate worktree

```bash
fork=$PWD
git worktree add --detach "$out/guard" HEAD
cd "$out/guard"
export PYTHONPATH="$PWD"
candidate=extra/uop_spec_lab/upstream/upstream-allreduce.diff
git apply --include='test/*' "$candidate"
python3.11 -m pytest -q test/runtime/test_allreduce.py -k int_accumulation
# The new test should fail here on the pinned compiler.
git apply --include='tinygrad/*' "$candidate"
python3.11 -m pytest -q test/runtime/test_allreduce.py test/null/test_allreduce.py
python3.11 -m "$lab.partition" --seed 0 --rounds 6 --save "$out/guarded"
cd "$fork"
```
