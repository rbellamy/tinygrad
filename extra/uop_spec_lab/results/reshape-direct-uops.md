# Generating RESHAPE matcher predicates directly as UOps

**Direct lowering preserved the generated checks and produced smaller matcher graphs. It showed no clear speed advantage over generated UPat.** On fresh shared graphs, direct lowering took 0.12% more time than generated UPat and 14.02% more than handwritten tinygrad in paired comparisons. When the caller requested the replacement shape immediately after inference and rewriting, direct lowering took 15.91% less time than handwritten tinygrad. Both generated paths could reuse the verified shape.

These measurements compare three isolated copies of [rbellamy/tinygrad at 7fddbdc](https://github.com/rbellamy/tinygrad/commit/7fddbdc19be8cb303b821841280d72b9785f3961) with CPython 3.11.18. The lab runs only when explicitly staged. [Reproduce the experiment](../README.md#direct-predicate-uops).

## What changed

[reshape.tspec](../spec/reshape.tspec) supplies the operation, constraints, shape and dtype equations, two laws and their ordering. The [generator](../generate.py) checks those declarations once per build. It can emit either ordinary UPat objects or [Python functions that build UOp graphs](../generated/reshape_transitive_uop.py) on first use. Both targets use the same transitive proof strategy.

```mermaid
flowchart TD
  S["Typed RESHAPE specification"] --> P["Generated UPat"]
  P --> C["_get_clause"]
  C --> G["Predicate UOps"]
  S --> D["Generated predicate builder"]
  D --> G
  G --> M["pm_proc and pm_renderer"]
  M --> F["Compiled Python matcher"]
  S --> A["Checked rewrite callback"]
  F --> A
  T["Tensor UOp graph"] --> F
  A --> R["Rewritten tensor graph"]
```

The [staged adapter](../integration/integration-uop.diff) selects the direct builder at the entrance to tinygrad's existing matcher compiler. The rule supplies the opcode, early rejection set and source location needed by PatternMatcher. The direct path constructs no RESHAPE UPat. Tinygrad still uses its own patterns internally. The direct rules require compiled matching.

For the composition law, the builder emits an ordered conjunction. It checks both opcodes and arities, then supplies bindings for the original two reshapes, the input tensor and the final target. Each parent arity test precedes any access to its children. A repeated name produces another STORE for tinygrad to turn into an identity test. The matcher graph describes how to recognize a pattern. The original tensor graph is its input at runtime.

Here is the generated builder for `RESHAPE(RESHAPE(x, a), b)`. Its argument is a symbolic reference to the candidate node. The builder runs during matcher compilation. The resulting matcher can run on many different tensor graphs.

```python
def _lower_pattern_compose(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        *_node(uop, Ops.RESHAPE, 2),
        _bind("root", uop),
        *_node(uop.index(0), Ops.RESHAPE, 2),
        _bind("inner1", uop.index(0)),
        _bind("v_x", uop.index(0).index(0)),
        _bind("v_b", uop.index(1)),
    ))
```

Each `_node` emits an opcode check and an arity check. Each `_bind` produces a STORE. The callback reads the intermediate shape through `inner1`, so it needs no separate binding for `a`. On the sample tensor, the compiled matcher finds two nested reshapes from [6] to [2, 3] to [3, 2]. The checked callback can then replace this use with a single reshape from [6] to [3, 2].

| Rule | Predicate nodes via UPat | Direct predicate nodes |
|---|---:|---:|
| Structure | 17 | 13 |
| Composition | 33 | 27 |
| Identity | 20 | 16 |

Counts are unique UOps within each graph before `pm_proc`, including call bodies. The direct builder eliminates nested conjunctions and redundant wildcard predicates. After rendering, the UPat versions contain an extra `and True`. In CPython 3.11 all three pairs have matching disassembled instructions, resolved operands and literal bindings. The raw bytecode differs in constant indexes. This explains why a smaller predicate graph can reduce matcher construction time while providing little reason to expect faster execution of the finished matcher.

## Results

Times are medians across processes. Changes are medians of within-round percentage changes with 95% bootstrap intervals. Negative means less time. Taking ratios before aggregation can give different numbers from dividing column medians. Intervals are per metric, without multiple-comparison correction.

### Compilation and startup in milliseconds

| Workload | Handwritten | Generated UPat | Direct UOp | Direct vs hand | Direct vs UPat |
|---|---:|---:|---:|---:|---:|
| Compile three rules | 2.181 | 2.168 | 1.876 | -11.89% [-21.35, +14.75] | -9.60% [-27.40, +11.52] |
| First Tensor.compile, unprimed | 127.135 | 127.474 | 130.663 | +0.35% [-6.07, +12.87] | +2.91% [-10.79, +11.25] |
| Import through first compilation | 517.614 | 525.904 | 517.442 | -0.85% [-6.60, +6.46] | -2.86% [-8.64, +3.97] |
| Tensor.compile after microbenchmarks | 104.621 | 99.279 | 100.118 | -5.44% [-8.68, -1.99] | +2.44% [-5.75, +4.72] |
| Tensor.compile, 16 chains | 37.063 | 40.437 | 40.364 | +2.17% [-1.48, +13.11] | -2.62% [-7.85, +11.11] |

- **Three rules.** One call per rule to `upat_compile` after import, with three verified cache misses. This includes lazy UOp building and rendering. It excludes module initialization and offline source generation. The handwritten structural rule also covers EXPAND, so direct versus generated UPat isolates the backend change most closely.
- **First use.** A separate group of fresh processes imported tinygrad, constructed and exported the example, and called `Tensor.compile` without priming the matcher. The combined measure starts at the tinygrad import. Interpreter startup and tensor execution are excluded.
- **After microbenchmarks.** The direct single-chain sample took 5.44% less time than handwritten here. Both generated paths performed similarly. The first-use study did not reproduce that advantage. Treat this result as specific to the setup.
- **16 chains.** The second compilation in each main worker sums 16 independent inputs reshaped from six elements to (2, 3) and then (3, 2). The instrumented direct run confirmed 16 successful composition callbacks. Compare columns within this row. The earlier call warmed compiler infrastructure, so comparing rows as a scaling curve would be misleading.

In a preliminary 24-round run before widening the adapter's type annotations, compiling the rules took 16.3% less time with direct lowering than with generated UPat. The final estimate was 9.6% less time, with an interval spanning both gains and losses. The tables and raw samples cover the final adapter. Neither first-use compilation nor the 16-chain workload established a speedup.

### Graph work in microseconds

| Workload | Handwritten | Generated UPat | Direct UOp | Direct vs hand | Direct vs UPat |
|---|---:|---:|---:|---:|---:|
| Fresh shared graph | 53.220 | 61.700 | 60.685 | +14.02% [+9.55, +19.07] | +0.12% [-7.17, +7.94] |
| Changing sizes and targets | 73.024 | 79.586 | 77.973 | +5.86% [+1.65, +8.85] | -1.81% [-3.70, +2.95] |
| Inference, rewrite, read result shape | 29.642 | 25.340 | 25.138 | -15.91% [-17.95, -7.82] | +2.96% [-4.86, +9.87] |
| Inference and rewrite | 20.870 | 24.600 | 25.285 | +21.95% [+11.91, +27.67] | -0.70% [-4.64, +4.68] |
| Inference only | 16.278 | 19.321 | 19.533 | +25.29% [+17.04, +31.45] | +0.85% [-0.32, +4.70] |
| Warm shared graph | 25.331 | 26.041 | 26.749 | +7.84% [+4.83, +10.41] | +3.62% [-0.89, +5.62] |
| Warm local composition | 1.006 | 1.380 | 1.414 | +35.43% [+30.39, +44.06] | +1.56% [-3.79, +5.55] |
| Single reshape, no match | 0.602 | 0.596 | 0.598 | +0.22% [-3.87, +2.61] | +0.46% [-3.71, +4.12] |
| Structural check | 0.409 | 0.397 | 0.424 | +5.83% [-1.40, +9.93] | +5.26% [-3.18, +14.35] |
| Unresolved symbolic case¹ | 1.010 | 1.173 | 1.222 | +22.04% [+13.08, +28.77] | +4.82% [+0.37, +7.93] |

¹ The handwritten matcher collapses this symbolic chain. Both generated matchers decline it. This row compares different decisions. It is a diagnostic only.

A fresh shared sink uses the intermediate reshape separately. Handwritten cleanup infers the inner and replacement shapes. Both generated implementations verify the inner and outer nodes and derive the replacement shape. This pays off when the caller reads the result shape. The extra checks still cost time on an already warm local composition. The direct vs UPat interval for fresh shared graphs crosses zero.

The next experiment should hold the direct predicate fixed and vary how the callback obtains evidence. Time validation, binding checks and shape-cache access separately. Comparing against handwritten cleanup alone cannot isolate the cost of verification because it changes the callback and the set of shapes inferred.

## Verification boundary

- The [checker](../strategy_check.py) blocks `_get_clause` while compiling each direct rule. It compares dispatch metadata, disassembly, literals, callback instructions and shape inference profiles. The successful compilation trace independently shows all three builders running during real Tensor compilation.
- Each implementation passed 2,343 single-shape cases. Each generated path passed 3,675 nested cases against an independent integer oracle, including 146 legal chains. The tests cover zero size, symbolic uncertainty, malformed arities, repeated bindings, missing or foreign evidence and shared consumers.
- Proven invalid inputs raise. Unresolved composition premises prevent proof transfer. The default law needs two certifications. An extra input/output rank relation outside the derivation engine's capabilities triggered three. The proof covers the declared shape obligations. The law itself and logical ordering are supplied assumptions. Proof tokens rely on immutable use of interned UOps and the private shape cache.
- The Python and LLVM examples returned `[[11, 12], [13, 14], [15, 16]]`. All three produced identical LLVM source and native object hashes on that example. The lab passed 18 tests. Upstream matcher, export and range movement suites passed 58 tests with one skip per implementation. The full upstream suite was outside this experiment. The direct staging adapter widens the matcher type annotations to accept predicate builders. Both core and staged direct packages passed mypy.

## Protocol and data

Both timing studies used 24 rounds, each with a fresh process per implementation. Each of the six orders ran four times, for 144 processes across both studies. Workers ran sequentially on logical CPU 3 of a Xeon Platinum 8573C. The harness sets `DEV=PYTHON`, `SPEC=1`, `UPAT_COMPILE=1`, zero hash seed and disabled schedule caching. Packages started without bytecode caches. Microbenchmark process medians use nine shuffled batches. Graph construction and output assertions are outside those timers. Changing targets vary the logical cardinality and both shapes every time. Each compilation metric is sampled once per worker. Intervals resample 24 paired rounds 10,000 times. Results characterize this host and workload. Native and GPU throughput are outside the timing study.

[Main samples](backend-timing.json) · [First-use samples](backend-first-use.json) · [Matcher graphs, profiles and verification traces](backend-trace.json) · [Benchmark harness](../strategy_bench.py)
