# CAST and BITCAST on fresh UOp graphs

[Commands](../README.md#cast-and-bitcast) · [Timing samples](casts-fresh.json) · [Checks and coverage](casts-trace.json) · [Upstream candidates](../upstream/README.md#cast-and-bitcast)

## What a consumer proves

A consumer is a UOp that uses another UOp as an operand. The optional [single_consumer check](../consumer.py) asks whether the matched outer node is the sole distinct direct parent of the inner node in this pass. The scope is the selected sink and the traversal's call-body policy. Nodes outside the traversal are invisible.

The [test](../tests/test_composition.py) uses a RESHAPE view of a six-element parameter. Both graphs pass tinygrad's tensor verifier. Both positions refer to the same view and the same underlying storage.

| Graph | Distinct parents of v | Operand uses | What the positions mean |
| --- | ---: | ---: | --- |
| `ADD(v, v)` | 1 | 2 | Both operands supply a value |
| `STORE(v, v)` | 1 | 2 | Operand 0 names the target, operand 1 supplies the value |
| `SINK(ADD(v, v), RESHAPE(v, s))` | 2 | 3 | Two uses in ADD and one in RESHAPE |

A pass can use the parent count to avoid duplicating a view. It cannot infer exclusive ownership, alias freedom or the safety of destructive updates. For a rewrite sensitive to effects, identify each use by producer, consumer and operand position. Relate each such use to a storage base and buffer state when the operation actually touches memory. Distinct views can share storage. The same parent can have multiple roles.

The [scheduler](../../../tinygrad/codegen/__init__.py) already tracks readers, overwritten buffer states and dependencies in `create_schedule`. A reader of the old state must finish before a conflicting write. Proving that condition would be useful to an in-place rewrite. A read-ahead decision governs when to fetch data. A copy-on-write policy governs whether a write must get separate storage. LIFO governs order. These decisions can coexist. Adding them as alternatives to a single consumer-kind field would lose information. The present guard needs only cardinality. It imposes no extra tracking cost on CAST or BITCAST.

## What is shared

The [type declarations](../spec/types.tdecl) give eight types including the sequence type and 49 signatures. The [metagrammar](../spec/metagrammar.ebnf) describes the grammar language. The [operation grammar](../spec/rules.ebnf) describes type declarations, operations and laws. The [bootstrap test](../tests/test_grammar.py) begins with the Python engine, seed tables and two grammar files in a clean directory. Python runs with site packages disabled. Regenerated tables must match byte for byte, then the parser reads the declarations and all nine operation files. The reference reader agreed on all 1,920 token deletions, including 1,819 shared rejections and 101 matching trees. All 16 generated operation modules matched.

The [shared typed generator](../typed.py) checks the declared signatures, derived fields, required predicates and observable values. It emits direct matcher predicates, structure hooks and guarded callbacks. The [host primitives](../type_ops.py) use tinygrad's dtype and shape semantics. [STACK and INDEX](../variadic.py) still need lane-specific equations. [CAST and BITCAST](../conversions.py) still need conversion-specific ones. The generator checks supported proof forms and rejects unrecognized changes. It cannot prove arbitrary new laws from signatures alone.

| Handwritten Python | Before | After |
| --- | ---: | ---: |
| EBNF reader | 201 | 201 |
| Main generator | 749 | 788 |
| Verification | 142 | 141 |
| STACK and INDEX | 157 | 104 |
| Shared typed generator | 0 | 66 |
| CAST and BITCAST | 0 | 77 |
| Runtime type helpers | 0 | 39 |
| **Total** | **1,249** | **1,416** |

Counts include template bodies and exclude blank lines, full-line comments, generated modules, staging scripts and tests. The baseline is the [STACK and INDEX tree](https://github.com/rbellamy/tinygrad/commit/7754dbd03d182b5d328fe514cacb5e70800b7909). The generator alone grew by 128 lines. Including the runtime helpers gives a net increase of 167. The 53-line reduction in the variadic module includes extraction. The language also gained 57 declaration lines, 10 additional grammar lines and 36 lines in the two new specifications.

The [execution trace](casts-trace.json) records distinct source lines reached during warmed generation. CAST touched 274 lines and BITCAST touched 277. They shared 266 of 285 distinct lines (93%). Of those 285 lines, 214 (75%) also ran while generating STACK or INDEX. All four used the same 41 executed lines of the typed generator. This measures overlap in generator execution. It cannot establish lines saved or runtime cost.

## Verification boundaries

- [CAST](../spec/cast.tspec) preserves the shape, converts values to the target dtype and commits intermediate rounding or wrapping. A nonconstant round trip requires proof of lossless conversion from tinygrad. A raw constant passing through uint8 and back to int32 must wrap 257 to 1.
- [BITCAST](../spec/bitcast.tspec) preserves storage bytes. The last dimension rescales when element width changes. Composition checks both intermediate and final layouts and excludes boolean intermediates. Unknown divisibility blocks the fold. Shape inference retains the existing symbolic expression.
- [The generated implementation](../casts_lab.py) replaces dtype and shape hooks, structural verification and the selected rules in `sym_simple`. The structural hook intentionally accepts the same operations as tinygrad. It does not establish all rewrite obligations. The matcher checks arity before the callback. The identity rule compares dtypes before requesting a layout, so an ineligible identity cannot force an invalid intermediate shape. A composition must establish inner validity first.
- Python and CPU LLVM ran the two conversions independently of the previous seven operations and with all nine installed together. Tensor checks covered integer wrapping, signed zero and other float bit patterns, differently sized views and round trips. The layout test enumerated 320 combinations of source, intermediate and target width and shape. See the [two upstream observations](../upstream/README.md#cast-and-bitcast) for the counterexamples and limits.

## Fresh graph timings

The [worker](../casts_bench.py) times `graph_rewrite(graph, sym_simple, bottom_up=True)` in three separate staged tinygrad packages. Stock uses the pinned compiler. Fixed applies only the [handwritten conversion patch](../upstream/upstream-conversions.diff). Generated installs both specs. Every graph has fresh parameter IDs and uncached conversion nodes. Graph construction, garbage collection, and checking identity, dtype and shape are outside the timer. Checked adds `type_verify` before cleanup. Known incorrect stock results are excluded from timing.

CPython 3.11.18 ran on an Intel Xeon Platinum 8573C, pinned to logical CPU 3. Each of 12 independent interpreter blocks ran one warmup and all six orders of the three variants. Times are medians of block medians in microseconds per graph. Relative results are medians of paired block differences with 95% bootstrap intervals. A negative change means shorter elapsed time. These statistics can differ from ratios of the displayed medians.

| Graph | Stock | Fixed | Generated | vs stock | vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAST identity | 28.01 | 28.04 | 22.69 | -23.5% [-25.3, -16.5] | -18.8% [-26.6, -9.3] |
| CAST hit | 33.54 | 34.25 | 29.67 | -14.2% [-25.5, +1.3] | -12.9% [-23.8, -5.7] |
| CAST miss | 43.09 | 40.84 | 40.59 | -3.8% [-9.5, +16.5] | -1.0% [-11.1, +20.1] |
| CAST checked | 46.97 | 47.34 | 48.08 | +9.1% [-6.7, +20.9] | -8.8% [-15.5, +18.1] |
| CAST wide | 899.30 | 969.38 | 928.43 | +0.5% [-15.0, +5.2] | -9.5% [-20.7, +11.8] |
| BITCAST identity | 25.84 | 26.11 | 19.19 | -23.7% [-29.7, -13.9] | -24.9% [-32.4, -8.5] |
| BITCAST hit | 36.35 | 34.19 | 30.78 | -14.6% [-21.2, +2.1] | -9.3% [-20.5, +11.0] |
| BITCAST miss | 26.18 | 28.82 | 20.18 | -24.9% [-31.5, -13.1] | -24.7% [-36.4, -17.6] |
| BITCAST checked | 54.19 | 53.18 | 43.93 | -11.5% [-23.6, -0.7] | -12.8% [-24.1, +1.4] |
| BITCAST wide | 1082.52 | 1182.48 | 979.46 | -14.4% [-19.7, +8.8] | -20.5% [-29.5, -9.1] |
| BITCAST resize | 31.04 | 46.85 | 45.55 | +42.1% [+18.2, +55.0] | -8.7% [-18.7, +15.9] |

A CAST hit goes from int16 through float32 and back. A miss begins at int32 and cannot prove the round trip lossless. A BITCAST hit reinterprets float32 through uint32 and back. Its miss is a single conversion to a different dtype. Resize goes from 32 uint8 elements through eight uint32 elements and back. Wide graphs contain 32 independent hit chains. Batch sizes are 96 for identity, hit, miss and resize, 64 for checked, and four for wide.

**Interpretation.** Identity folds took about 24% less time than stock. The CAST miss interval includes zero after reordering guards. The ordinary round-trip intervals also include zero, so these results establish no general speedup. Width-changing BITCAST took 42% more time than stock. The difference from the checked handwritten control is inconclusive. Both checked versions establish intermediate layout validity, which the original fold skips. The comparison does not isolate the cost of each individual check. These compiler microbenchmarks use warmed matchers. End-to-end training and inference remain unmeasured.

The next useful experiment is to reuse a successful divisibility proof from existing layout inference. A cached symbolic expression such as `n // 4` alone does not prove that `n` was divisible by four. Test the unknown and disproved cases before measuring that optimization.
