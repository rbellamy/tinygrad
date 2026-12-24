# From a missing opcode to an executed check

The [blind comparison study](blind_comparisons/README.md) exercised public inequality without observing primitive CMPNE in those programs. This follow-up preserves the original public inputs and separately executes the absent primitive. It also compares the documented decomposition, a scalar reference and the public Tensor result.

[Measured results and a full CMPNE example](results/guidance.json) · [Comparison campaign](comparisons.py) · [Primitive generator](primitives.py) · [Tests](../tests/test_guided.py)

## Reproduce

Use the fork root, Python 3.11 and a fresh output path.

```bash
export PYTHONPATH="$PWD" DEV=CPU:LLVM PARALLEL=0 SCACHE=0 CCACHE=0 CACHELEVEL=0
export SPEC=1 CHECK_OOB=0 BEAM=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UPAT_COMPILE=1 PYTHONHASHSEED=0
lab=extra.uop_spec_lab.investigate
out=$(mktemp -d)
python3.11 -m "$lab.comparisons" --seed 23 --rounds 3 --save "$out/public"
```

This run exits 1 on the pinned compiler. The known inclusive comparison failures and accepted malformed inputs are both findings. The output includes `report.json`, before/after UIR for each public pass capture, and separate files such as `CMPNE-f32-0.before.uir`. Repeat with seed 71 and with `DEV=PYTHON`, each in a new directory. Exit 2 indicates an incomplete comparison audit or missing directed observations. An exception during a public campaign can still abort it.

To exercise individual primitives without the public sweep, run the following commands.

```bash
python3.11 -m "$lab.primitives" CMPNE --seed 23 --save "$out/inequality"
python3.11 -m "$lab.primitives" CMPEQ CMPLT CMPNE WHERE AND OR XOR --seed 23 --save "$out/all"
python3.11 -m pytest -q extra/uop_spec_lab/tests/test_guided.py
```

## Three sources of evidence

The [contract check](contracts.py) uses Python scalar comparisons as the external reference, a separate transcription of the [documented formulas](../../../spec/tinyspec.tex#L175), and values read back from actual tinygrad programs. The transcription covers the two primitive relations and four decompositions. The checker requires the corresponding primitive definitions and exact decomposition expressions in this checkout. A missing or changed expression makes the audit unavailable pending review. Only these six relations are scored. The correspondence check cannot prove the specification correct.

| Classification | Meaning |
|---|---|
| agree | All three give the same answer |
| shared_discrepancy | The program follows the documented recipe and both differ from the reference |
| implementation_only | The recipe agrees with the reference, the program differs |
| specification_only | The program agrees with the reference, the recipe differs |
| three_way_disagreement | All three answers differ |

The comparison adapter keeps the evidence per lane, using branch labels 7 and −3 to put masks and conditional results in the same units. Inspect `specification.comparisons` for the direct mask, `all_paths` for all three paths, and `examples` for representative discrepancies. Agreement with an oracle depends on the oracle and input domain.

On each backend, the two seeds produced 1,152 mask lanes. Tinygrad and the documented recipes agreed on every one. They disagreed with the reference on 32 lanes, all involving NaN with <= or >=. No fused selection differed from its mask. Those 32 discrepancies appear on three paths and represent one semantic issue. For example, the recipe for 0 <= NaN negates NaN < 0. It returns true, where the ordered comparison returns false. The comparison implementation cannot be validated independently by that recipe alone.

## What the generator can infer

| Native source | Automatically reused | Remaining judgment |
|---|---|---|
| [GroupOp](../../../tinygrad/uop/__init__.py#L97) | Operand count for all 28 ALU operations, including 7 unary, 19 binary and 2 ternary | Valid semantic combinations and operation-specific exceptions |
| [Verification patterns](../../../tinygrad/uop/spec.py#L60) | Fixed source patterns for six ALU operations. A singleton constraint supplies the Boolean predicate of WHERE | Unconstrained slots try a common strong dtype. The generator does not solve arbitrary Python predicates |
| [DType](../../../tinygrad/dtype.py#L56) and the active renderer | Host formats, signed bounds, integer extrema and floating precision limits | Choice of sampling distribution, exceptional inputs and comparison policy |
| [Native UOp and Tensor](../../../tinygrad/tensor.py#L148) | Construct the requested opcode, check the tensor graph, observe the real preparation boundary and replay its matcher | Independent scalar references for the seven supported operations |

The [domain generator](domains.py) uses aligned and rotated input columns. Floating inputs include signed zeros, infinities, NaN, finite extrema and exact integer boundaries. Datatypes must be advertised by the renderer and have a host format. The tested CPU LLVM renderer included float16 in this intersection. The PYTHON renderer did not. Additional formats such as bfloat16 and FP8 are outside this run. The campaign covers equal-length one-dimensional inputs. Mixed promotion, arbitrary broadcasting and unrestricted pattern synthesis remain separate work.

## What coverage means

The public sweep observes CMPLT, CMPEQ and WHERE. Public inequality decomposes into equality and Boolean negation. The runner identifies zero hits for CMPNE, then calls the primitive generator only for that gap. It keeps the original coverage intact. `directed.initial` and `directed.combined` distinguish the two evidence sources. A graph earns directed coverage only after the target appears at pass entry and replay succeeds. Value failures and incomplete probes are reported separately. `checked` counts observed cases that also matched the reference.

| Seed 23 direct execution | CPU LLVM | PYTHON |
|---|---:|---:|
| CMPNE dtype cases generated automatically | 12 | 11 |
| CMPNE lanes checked | 258 | 222 |
| Standalone seven-op cases, including CMPNE | 75 | 71 |
| Standalone value checks | 1,482 | 1,338 |
| Standalone mismatches or missing captures | 0 | 0 |

Seed 71 also closed the same gap on both backends. The standalone sweep includes the automatically selected CMPNE cases. Do not add those totals. The tests ran on a single host. There are no GPU or speed claims.

A separate structural pass varied Boolean source counts from one through four. All four valid controls passed. Eleven malformed nodes passed tensor verification, and a one-input WHERE raised IndexError. These malformed nodes were never executed. Their admission is a verifier discrepancy, separate from numerical correctness.

The public reports preserved every original field from all four sealed comparison campaigns and all 960 corresponding UIR files. All 219 report and UIR files from the three saved partition campaigns also matched byte for byte. All four comparison runs also matched byte for byte across both UPat modes. This follow-up uses a known case to evaluate the tooling.
