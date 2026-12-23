# Compiling RESHAPE verification through UOps

**The new verifier kept the checks. The two fresh-graph studies leave performance parity unresolved.** On fresh shared graphs the paired time difference against handwritten tinygrad was −3.41% initially and +11.06% in the focused repeat. With changing input sizes and targets, the differences were +0.86% and +1.65%. All four intervals include zero. The most useful measured gain came when the caller immediately read the inferred replacement shape.

[Reproduce the experiment](README.md#uop-verification) · [Specification](reshape.tspec) · [Verifier compiler](verification.py) · [Generated module](reshape_transitive_verified.py) · [Integration patch](integration-verified.diff)

## What runs where

The fourth backend compiles three ordered programs from the typed RESHAPE declarations. The shape verifier has 49 unique UOps, the identity guard has 18 and the composition guard has 37, including native bodies. The [trace](verification-trace.json) records every node, its inputs and the Python emitted before and after specialization under `verification.programs`.

| Specification | Host UOps | Runtime effect |
|---|---|---|
| `all_nonnegative(s)` | A dimension loop with CMPLT | Check each dimension for a negative value |
| `product(x.shape) == product(s)` | Two REDUCE operations with MUL, then CMPNE | Check the source and target element counts |
| Each possible violation | STORE, IF, ENDIF, LINEAR and calls to resolve | Distinguish proved, invalid and unresolved in source order |
| `valid(inner) and valid(outer)` | OR for each proof lookup and fallback, ordered AND | Stop at the first unresolved premise |
| Transfer to `RESHAPE(x,b)` | INDEX and identity tests | Check that proofs apply to these exact operands |
| `RESHAPE(x,x.shape) == x` | AND and CMPEQ over shape tuples | Remove an identity reshape |

Tinygrad's `graph_rewrite` specializes the verifier at generation time. The lab extends `pm_renderer` with arithmetic and a small statement emitter for Python control flow. The loop, cache, resolver, identity and error primitives use the host-side NATIVE/CALL convention. Structural matcher UOps still compile lazily through tinygrad. The generated callbacks run ordinary Python, with no verifier graph construction per tensor.

For example, the product check emits the following code.

```python
bad = prod(x_shape) != prod(s)
if (bad is not False and resolve(bad, True)):
    if resolve(bad, False):
        raise ValueError(f"bad reshape: {x_shape} -> {s}")
    complete = False
```

A literal false violation proves that requirement immediately. A symbolic value still goes through tinygrad's resolver. An unresolved requirement leaves the result unproved and the remaining clauses still run, so a later known violation can raise. Products lower to Python's `math.prod` over shape tuples. The guard and shape programs remain inspectable even though both ultimately execute as Python.

## Fresh graphs and matching

The columns give median microseconds per operation. The two comparisons give paired percentage changes with 95% bootstrap intervals. Negative means less time. Within-round ratios are computed before taking the median, so they can differ from the ratio of the displayed medians.

| Workload | Handwritten | Generated UPat | Direct UOps | Verified UOps | Verified vs hand | Verified vs direct |
|---|---:|---:|---:|---:|---:|---:|
| Fresh shared graph | 72.396 | 79.979 | 78.320 | 68.749 | -3.41% [-7.64, +14.98] | -11.46% [-18.32, -0.42] |
| Changing sizes and targets | 97.605 | 102.942 | 106.647 | 101.042 | +0.86% [-6.30, +6.38] | -5.29% [-13.10, +2.92] |
| Infer shapes | 20.019 | 24.870 | 23.435 | 18.853 | -5.54% [-11.16, +3.91] | -25.09% [-30.21, -15.45] |
| Infer and rewrite | 24.727 | 33.478 | 31.553 | 24.974 | +2.61% [-3.29, +17.36] | -19.01% [-26.54, -9.67] |
| Infer, rewrite, read result | 38.468 | 31.934 | 31.372 | 25.651 | -27.82% [-32.52, -21.77] | -11.17% [-20.92, -0.97] |
| Warm shared graph | 33.730 | 33.636 | 33.255 | 33.475 | +5.17% [-1.76, +14.55] | +5.35% [-1.46, +17.40] |
| Warm composition | 1.286 | 1.919 | 1.801 | 1.843 | +35.83% [+27.43, +58.53] | +3.49% [-7.14, +16.21] |
| Single reshape, no match | 0.740 | 0.720 | 0.779 | 0.750 | +3.69% [-3.95, +17.61] | -1.42% [-8.88, +0.96] |
| Structural check | 0.505 | 0.512 | 0.523 | 0.512 | +1.75% [-3.21, +9.37] | +3.03% [-15.20, +12.09] |
| Unresolved symbolic case¹ | 1.225 | 1.502 | 1.445 | 1.515 | +21.51% [+14.74, +29.69] | +8.18% [+1.13, +14.27] |

¹ Handwritten cleanup collapses the unresolved chain. The generated implementations decline it. That row measures different decisions and is diagnostic only.

The primary graph has a fresh input and uncached reshapes from (6,) through (2, 3) to (3, 2). A second consumer keeps the intermediate reshape alive. The input shape is known and target constants can be shared. The second row varies cardinality, input and both targets each time. Graph construction and result assertions are outside the timers. The result-read row explicitly includes reading the new shape. That row measures a local rewrite, separate from full traversal.

The first two rows place the new backend close to handwritten tinygrad by point estimate. Both intervals cross zero. The initial shared-graph interval permits up to a 15% slowdown. The stronger result here is the 27.82% reduction when the caller reads the new shape, which reuses the transferred proof. A warm composition on its own still costs 35.83% more than handwritten. On the fresh shared fixture, the handwritten implementation inferred the intermediate and the replacement. All generated paths certified the intermediate and outer nodes and derived the replacement.

### Focused repeat on fresh graphs

The initial wall times varied considerably across successive processes. This follow-up retains every sample and switches between implementations more often. The [probe](fresh_probe.py) uses ten independent blocks, each with five new interpreter processes. Each worker primes both workloads once. Each block interleaves ten balanced rounds. A turn measures 160 new shared graphs and 160 changing-target graphs, recording both elapsed and process CPU time. This yields 16,000 measured graphs of each type per configuration. The summary resamples paired block medians to account for shared process state within a block.

| Workload | Handwritten | Generated UPat | Direct UOps | Verified UOps | Verified vs hand | Verified vs direct |
|---|---:|---:|---:|---:|---:|---:|
| Fresh shared, elapsed | 98.742 | 110.507 | 98.589 | 102.517 | +11.06% [-0.14, +19.38] | +4.89% [-16.45, +12.28] |
| Fresh shared, CPU | 98.494 | 110.442 | 97.783 | 102.445 | +12.38% [-0.13, +20.34] | +5.72% [-15.84, +12.41] |
| Changing targets, elapsed | 108.426 | 144.879 | 120.627 | 123.156 | +1.65% [-16.80, +12.17] | -13.46% [-14.92, +5.52] |
| Changing targets, CPU | 108.393 | 144.792 | 120.576 | 123.114 | +1.63% [-16.77, +12.19] | -13.47% [-14.90, +5.56] |

| Workload | Original hook | Bound hook | Original hook vs direct | Bound vs original hook | Verified vs UPat |
|---|---:|---:|---:|---:|---:|
| Fresh shared, elapsed | 100.169 | 102.517 | +4.75% [-5.61, +18.04] | -2.51% [-17.48, +14.57] | -5.23% [-17.32, +0.66] |
| Fresh shared, CPU | 99.975 | 102.445 | +4.54% [-5.79, +18.58] | -2.58% [-17.48, +16.02] | -5.43% [-17.14, +0.33] |
| Changing targets, elapsed | 130.367 | 123.156 | +6.00% [-3.28, +20.53] | -9.65% [-22.01, -2.83] | -9.44% [-33.14, -3.88] |
| Changing targets, CPU | 130.343 | 123.114 | +5.96% [-3.27, +20.56] | -9.66% [-22.00, -2.84] | -9.45% [-26.21, -3.89] |

| Workload | Handwritten | Generated UPat | Direct UOps | Verified UOps | Verified vs hand | Verified vs direct |
|---|---:|---:|---:|---:|---:|---:|
| Fresh shared, elapsed | 98.742 | 110.507 | 98.589 | 102.517 | +11.06% [-0.14, +19.38] | +4.89% [-16.45, +12.28] |
| Fresh shared, CPU | 98.494 | 110.442 | 97.783 | 102.445 | +12.38% [-0.13, +20.34] | +5.72% [-15.84, +12.41] |
| Changing targets, elapsed | 108.426 | 144.879 | 120.627 | 123.156 | +1.65% [-16.80, +12.17] | -13.46% [-14.92, +5.52] |
| Changing targets, CPU | 108.393 | 144.792 | 120.576 | 123.114 | +1.63% [-16.77, +12.19] | -13.47% [-14.90, +5.56] |

| Workload | Original hook | Bound hook | Original hook vs direct | Bound vs original hook | Verified vs UPat |
|---|---:|---:|---:|---:|---:|
| Fresh shared, elapsed | 100.169 | 102.517 | +4.75% [-5.61, +18.04] | -2.51% [-17.48, +14.57] | -5.23% [-17.32, +0.66] |
| Fresh shared, CPU | 99.975 | 102.445 | +4.54% [-5.79, +18.58] | -2.58% [-17.48, +16.02] | -5.43% [-17.14, +0.33] |
| Changing targets, elapsed | 130.367 | 123.156 | +6.00% [-3.28, +20.53] | -9.65% [-22.01, -2.83] | -9.44% [-33.14, -3.88] |
| Changing targets, CPU | 130.343 | 123.114 | +5.96% [-3.27, +20.56] | -9.66% [-22.00, -2.84] | -9.45% [-26.21, -3.89] |NOTE

[Focused samples](verification-fresh.json)

### Isolating the integration hook

The control runs the same generated verifier with the previous hook in `ops.py`. The benchmark checks that the module contents match the fourth path byte for byte and that the patched core files match the third path. The bound hook imports the helper once and supplies the input shape already available to tinygrad. The helper checks its identity against the actual parent before publishing evidence. Times are in microseconds.

| Workload | Original hook | Bound hook | Original hook vs direct | Bound vs original hook | Verified vs UPat |
|---|---:|---:|---:|---:|---:|
| Fresh shared graph | 82.808 | 68.749 | +3.81% [-3.22, +12.28] | -12.81% [-20.11, +0.30] | -9.36% [-17.39, -2.21] |
| Changing sizes and targets | 111.422 | 101.042 | +4.08% [-5.19, +18.02] | -7.37% [-16.08, -0.25] | -8.71% [-13.08, +3.55] |
| Infer shapes | 22.269 | 18.853 | -3.12% [-11.88, +6.50] | -18.33% [-24.21, -12.80] | -22.79% [-28.15, -15.67] |
| Infer and rewrite | 29.730 | 24.974 | -6.59% [-12.42, -2.58] | -10.35% [-19.73, -0.77] | -19.40% [-26.21, -11.86] |
| Infer, rewrite, read result | 31.251 | 25.651 | -0.60% [-7.10, +3.95] | -11.12% [-21.60, -3.21] | -17.63% [-23.01, -8.51] |

Holding the old hook fixed, the new verifier alone shows no clear fresh shared-graph improvement over the previous direct backend. Changing the hook reduces inference time by 18.33% in this run. The original-to-bound change includes both import placement and parent-shape reuse. The verifier change includes a new product primitive and a concrete Boolean shortcut, so these measurements cannot attribute a speedup to the graph representation alone.

### Compilation and startup

These medians are milliseconds. Timing starts after offline generation. Building the three rules covers uncached matcher compilation in an imported process. The first-use study uses separate interpreters with no preliminary graph exercises. Import through first compile includes setup and export. The 16-chain compilation follows an earlier compilation in each main worker. Instrumentation confirmed 16 successful compositions. The workloads have different starting states.

| Workload | Handwritten | Generated UPat | Direct UOps | Verified UOps | Verified vs hand | Verified vs direct |
|---|---:|---:|---:|---:|---:|---:|
| Compile three rules | 2.163 | 2.669 | 2.600 | 2.391 | +7.93% [-10.62, +34.80] | +0.01% [-8.14, +25.02] |
| First unprimed Tensor.compile | 211.448 | 210.016 | 220.403 | 220.592 | -1.51% [-16.38, +14.40] | +3.23% [-7.45, +9.10] |
| Import through first compile | 915.093 | 851.592 | 879.779 | 796.229 | -10.25% [-17.58, +1.32] | -7.29% [-14.77, +1.56] |
| Compile after microbenchmarks | 164.706 | 144.035 | 134.212 | 143.783 | -6.61% [-22.77, +4.85] | +4.96% [-8.43, +19.34] |
| Compile 16 chains | 54.970 | 58.588 | 58.211 | 52.711 | +1.10% [-19.52, +14.66] | -4.58% [-20.14, +11.16] |

For an unprimed Tensor.compile the point estimate was 1.51% less time than handwritten, with the interval reaching from 16.38% less to 14.40% more. Neither first use nor the 16-chain compilation establishes a repeatable compilation speedup. The three structural matchers still have the same resolved bytecode instructions across generated backends. The composition callback changed.

## What was verified

- Every configuration passed 2,343 single-shape cases, including 465 legal shapes. Each generated configuration passed 3,675 nested cases against an independent integer oracle, including 146 legal chains. All preserved the shared intermediate.
- The previous generated verifier, the new unspecialized graph and the specialized verifier agreed across 340 additional shape pairs. They cover zero dimensions, ranks, negative extents, values above machine integer range and symbolic bounds. A graph mutation test changes CMPNE into CMPEQ and checks that the emitted comparison changes.
- Missing or foreign tokens force revalidation. An unknown first premise prevents the second guard from running. Invalid inputs raise without publishing proof. A changed rank constraint that the proof engine cannot derive restores the replacement check. The observed count increases from two certifications to three.
- All paths produced the same tensor output, exported example, linear instructions, LLVM source and native object hash for the example. These are fixture-level checks. All 24 lab tests passed. The matcher, export and range-movement suites passed 58 tests with one skip in each configuration. The core and staged verifier passed mypy. The full upstream suite was outside this experiment.

The proof engine still derives equality paths in Python. It assumes the declared laws and the logical ordering of RESHAPE, and relies on immutable use of interned UOps and the private shape cache. Inference, proof-token storage and rewrite construction still have Python glue. This experiment checks declared obligations and behavior on the tested domain. It does not establish general semantic equivalence or measure accelerator throughput.

## Method and data

The base is [the fork's master at 7fddbdc](https://github.com/rbellamy/tinygrad/commit/7fddbdc19be8cb303b821841280d72b9785f3961). CPython 3.11.18 on Xeon Platinum 8573C, logical CPU 3. Workers ran sequentially with DEV=PYTHON, SPEC=1, UPAT_COMPILE=1, disabled schedule caching and a fixed hash seed. The host was shared. Some checks ran on other logical CPUs during the main study.

Each block of ten rounds balanced all five configurations by position and predecessor. The main study ran 30 rounds and first use ran 20, for 250 fresh interpreters. Microbenchmarks use the median of nine shuffled batches per worker. Each compilation measurement runs once per worker. Intervals resample paired rounds 10,000 times per comparison, with no multiple-comparison adjustment. Near-zero estimates with wide intervals leave the magnitude uncertain.

[Main samples](verification-timing.json) · [First-use samples](verification-first-use.json) · [Trace and validation results](verification-trace.json) · [Tests](test_verification.py) · [Harness](strategy_bench.py)

## When to generate part of the matcher compiler

The generator already produces matchers and verifier programs. Tinygrad's own matcher compiler still processes and renders the structural predicates. The remaining handwritten pieces include the lowering from typed clauses, primitive operations and control-flow rendering. A useful next experiment would describe one of those lowerings declaratively, generate it using the existing compiler as the bootstrap, and compare regenerated output, failure behavior, executable code and compile costs. Try it against a second movement operation before generalizing the compiler.
