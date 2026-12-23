# PAD and SHRINK from the same verifier

**Keep the stock merge policy for now.** Verified SHRINK stayed close to handwritten tinygrad on the 32-chain graphs. Adding PAD composition cost 79% more cleanup time than the same generated verifier with that rule disabled. Its full compilation result was inconclusive. The strongest immediate upstream candidates are two independent input-validation fixes.

[PAD specification](../spec/pad.tspec) · [SHRINK specification](../spec/shrink.tspec) · [Generated PAD](../generated/pad_verified.py) · [Generated SHRINK](../generated/shrink_verified.py) · [Reproduction](../README.md#pad-and-shrink)

## What the compiler shares

Both operations take a tensor, an offset vector and a final size vector. A raw SHRINK consumes sizes. The public Tensor API accepts end positions and subtracts the starts. Public padding takes widths and can crop first when a width is negative. The following constraints apply after that conversion.

| Obligation | PAD | SHRINK |
| --- | --- | --- |
| Rank | Three equal vector lengths | Same |
| Signs | Input size, output size and offset nonnegative | Same |
| Per-axis containment | `offset + input_size <= output_size` | `offset + output_size <= input_size` |
| Source coordinate at output `i` | `i - offset`, invalid outside the input | `i + offset` |
| Two operations of the same kind | Add the offsets and use the outer size | Same |

The two specifications express the direction using `fits(o, x.shape, s)` and `fits(o, s, x.shape)`. The [generator](../generate.py) checks the types, required premises, direction, output attributes and value equation. The [verifier](../verification.py) lowers the obligations to host UOps. A strict zip enforces equal lengths. A false premise raises, an unresolved premise permits shape inference but withholds proof, and only proven premises can authorize composition.

[Tracing](window-trace.json) recorded **292 distinct generator lines and 81 verifier lines** for each specification. The two sets were identical in each file after warmup. Line coverage can include different branches on a single Python line. There is a second measure. Stripping blank and full-comment lines from the two generated modules and replacing `PAD` and `SHRINK` and their lowercase spellings with the same name leaves **132 of 134 lines identical**. The differences are the order of the two sizes and the direction of the coordinate calculation. The emitted functions and their evidence tokens remain separate.

Relative to [the previous lab](https://github.com/rbellamy/tinygrad/commit/961bb3d1f2a2e08bb91c8b67af382a30c3ea69ff), the handwritten generator grew from 647 to 729 lines and the verifier from 134 to 142, using the same convention. The net increase for those two files was 90 lines for the pair. This excludes the staging harness, tests, outputs and specifications. Neither EBNF file changed.

### Why the merge is legal

For two PADs with offsets `a` and `b`, input size `x`, middle size `m` and output size `s`, the constraints give `a + x <= m` and `b + m <= s`. Substitution gives `a + b + x <= s`. For two SHRINKs the premises are `a + m <= x` and `b + s <= m`, giving `a + b + s <= x`. The coordinate maps compose in the same direction. All statements are per axis.

The generator accepts this specific law with both validity premises. It checks graph bindings before reusing the result shape and publishing evidence for integer sums. Symbolic sums take the conservative path through replacement validation. These arguments assume the lab's immutable UOps and trusted symbolic resolver. The value equation is an executable test oracle. Mixing PAD and SHRINK creates no new rewrite. Cropping out the original window undoes padding, but padding a crop cannot restore discarded values.

## Fresh graph measurements

The [installer](../windows_lab.py) changes only the two window operations and the hooks for direct predicates in disposable packages. Stock performs SHRINK composition only. **Matched** generates both verifiers and keeps that choice. **Both** also merges adjacent PADs. The difference between Both and Matched isolates the extra PAD rule. Stock versus Matched includes different matcher, shape and proof implementations.

| Operation and workload | Stock | Matched | Both | Matched vs stock | Both vs stock | Both vs Matched |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PAD inference (µs) | 48.29 | 56.41 | 58.89 | +20.24% [+6.95, +34.12] | +28.11% [+24.30, +40.22] | +6.96% [-7.23, +20.37] |
| PAD sole consumer (µs) | 119.33 | 132.50 | 182.41 | +15.88% [+2.05, +27.24] | +64.15% [+48.51, +74.23] | +39.94% [+25.29, +50.91] |
| PAD shared (µs) | 125.00 | 130.21 | 194.93 | +3.23% [-3.85, +15.92] | +70.79% [+56.67, +84.87] | +58.14% [+45.31, +67.15] |
| PAD 32 chains (ms) | 2.69 | 2.77 | 5.36 | +0.70% [-2.97, +13.90] | +91.63% [+66.95, +100.23] | +79.00% [+61.45, +100.07] |
| PAD compilation (ms) | 114.62 | 116.62 | 111.39 | -4.44% [-6.58, +14.31] | -7.91% [-11.80, +3.67] | -2.29% [-10.98, +10.09] |
| SHRINK inference (µs) | 47.28 | 56.06 | 60.32 | +29.06% [+20.21, +33.61] | +27.98% [+14.36, +42.76] | +0.64% [-6.68, +12.83] |
| SHRINK sole consumer (µs) | 174.69 | 175.49 | 185.41 | +4.10% [-3.49, +10.06] | +4.16% [-0.25, +11.87] | -0.68% [-7.07, +9.88] |
| SHRINK shared (µs) | 206.61 | 197.99 | 207.89 | -6.60% [-10.43, -0.39] | -6.86% [-8.77, -3.03] | -1.78% [-5.14, +4.55] |
| SHRINK 32 chains (ms) | 4.73 | 4.90 | 5.12 | +4.73% [-7.65, +9.03] | +0.87% [-5.08, +6.79] | +0.56% [-5.87, +10.37] |
| SHRINK compilation (ms) | 51.39 | 50.72 | 55.38 | -0.05% [-8.83, +3.94] | -2.52% [-10.99, +4.48] | +1.49% [-9.18, +6.01] |

Values are medians of within-block medians. Changes are medians of paired block percentages, so they can differ from ratios of the displayed medians. Brackets give per-comparison 95% percentile intervals from 10,000 paired block resamples. Positive changes mean slower. Intervals are exploratory and unadjusted for multiple comparisons.

With the same merge policy as stock, the generated pair cost 20% more for PAD inference and 29% more for SHRINK inference in this run. The isolated cost did not translate into a clear full-compile regression. For shared SHRINK cleanup, the final paired result favored Matched by 6.60%, but the [first run](window-initial.json) measured only a 0.60% reduction with an interval spanning zero. Treat this as a lead for further work. A concrete explanation to test is that generated composition reuses the size operand and transfers existing proof instead of building its replacement through `_mop`.

PAD compilation is the other caution. The first 12-block run used a single indexed triple in the generated bounds loop. It showed a 4.37% compilation reduction for enabling PAD composition, with an interval of 1.51% to 8.14% faster. A type check flagged reuse of the scalar loop variable for this triple. The final implementation unpacks three names and was retimed from scratch. Only six of twelve paired blocks favored enabling composition for PAD compilation, while all twelve showed more work in shared cleanup. The two runs use different generated code and are reported separately. There is no demonstrated kernel speedup.

### Timing protocol

[Raw measurements](window-fresh.json) · [Harness](../fresh_probe.py) · [Workloads](../windows_bench.py)

- CPython 3.11.18, Intel Xeon Platinum 8573C, logical CPU 3, CPU LLVM, `SPEC=1` and compiled matchers. The baseline was [fork master 7fddbdc](https://github.com/rbellamy/tinygrad/commit/7fddbdc19be8cb303b821841280d72b9785f3961). Workers shared a remote host. Some validation work overlapped the run.
- Twelve independent interpreter blocks. Each warmed all workloads and ran all six orders of the three workers, one worker at a time. Each configuration saw 72 measured batches per workload. The script records wall and process CPU time.
- Shape reads force inference of both nested views. Cleanup uses `graph_rewrite` with `bottom_up=True` and reads the requested result shapes. Each shape or small cleanup case used 11,520 fresh graphs per operation and configuration. The wide case used 360 fresh sinks with 32 chains each and shared half the intermediate views.
- Every chain has a unique parameter slot within its interpreter. The source shape is ready, the first extent and offset vary, and both movement nodes start without cached shape, movement argument or proof. Construction, assertions and collection run outside the micrograph timer.
- The compile case timed 72 calls to `Tensor.compile` per operation and configuration on newly exported two-output functions. Public construction and export can already populate shapes. Input sizes were 12 through 17 per block. The program cache was cleared and disk compilation caches disabled. Timings exclude export, device execution and first matcher use. These are compiler measurements.

## Verification and upstream candidates

[Tests](../tests/test_windows.py) · [Execution traces](window-trace.json) · [Upstream review](../upstream/README.md#pad-and-shrink)

- Per operation, the checks covered 343 scalar triples, 24 unequal rank triples, scalar rank zero, 1,332 one- and two-axis NumPy embeddings and 125 integrated compositions with a shared intermediate. Mutations changed bounds, types, observations, operands and validity premises. Additional tests exercised unknown signs, foreign evidence and malformed operands.
- Both backends produced the expected values for shared exports, distinct nested fills, negative padding, empty crops and both directions of a crop/pad round trip. For the 17-element export fixture, the two binaries per operation matched stock byte for byte within each backend. Merge counts in the trace refer only to generated callbacks. A separate 18-element graph exercised all five generated movement operations and checked each proof token.
- The lab passed 51 tests and 84 subtests. Stock and each generated package passed 139 tests in the five focused upstream suites, with one skip and seven expected failures. These suites cover the matcher, symbolic tensors, UOp graphs, export and range movement. The full upstream suite was outside this experiment.
- The [strict zip patch](../upstream/upstream-window-rank.diff) catches silently truncated raw operands. The [pair validation patch](../upstream/upstream-window-args.diff) rejects malformed public axis pairs. Their regression tests failed independently on unmodified upstream and passed with the respective fixes. Neither patch was part of the timed packages.
