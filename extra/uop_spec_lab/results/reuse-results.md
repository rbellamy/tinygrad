# Reusing movement consumers across compiler passes

**Reuse pays during preparation when the preceding pass preserves the graph.** For 128 shared chains, recording parents during the existing traversal reduced preparation time by 10.03% for RESHAPE and 9.58% for EXPAND compared with the previous independent scan. The mixed case improved by 7.36%. A full compile on a separate graph with 16 chains showed no clear improvement. Inlining changed that graph, so it required the slower path through the completed rewrite order.

Keep the [previous composition recommendation](composition-results.md) for now. Stock already combines RESHAPEs, even on shared paths where a local saving from skipping composition can cost more work later. Stock skips EXPAND composition. On 128 private EXPAND chains, even the fastest guarded policy took 48.55% longer than stock in preparation. Saving the consumer scan does not remove the cost of constructing the merged axes.

## How much of the guard cost remains?

Private means that the intermediate has one distinct consumer. Every generated policy in this table performs the same valid merges. Always performs the proof checks without consulting consumer counts. Each column gives a paired median wall-time change with a 95% interval. Positive means slower.

| Private chains | Scan vs Always | Order vs Always | Fused vs Always | Fused vs stock |
|---|---:|---:|---:|---:|
| RESHAPE × 1, private | +13.72% [+8.45, +22.48] | +12.27% [+4.47, +14.17] | +6.42% [+2.82, +9.21] | -1.49% [-2.85, +1.21] |
| RESHAPE × 16, private | +9.89% [+4.75, +18.60] | +6.53% [-3.67, +12.33] | +4.51% [-3.99, +11.22] | -9.54% [-12.83, -5.19] |
| RESHAPE × 128, private | +5.02% [+1.52, +9.36] | +2.85% [+0.52, +9.11] | +1.81% [-1.36, +6.90] | -10.86% [-16.95, -7.91] |
| EXPAND × 1, private | +13.74% [+8.95, +17.42] | +12.58% [+8.07, +15.91] | +4.02% [+1.60, +6.40] | +50.02% [+46.38, +53.89] |
| EXPAND × 16, private | +8.95% [+5.46, +15.28] | +6.53% [+1.99, +9.11] | +2.66% [+0.36, +4.66] | +51.85% [+44.23, +60.90] |
| EXPAND × 128, private | +12.33% [+6.08, +25.82] | +5.23% [+2.58, +9.76] | +3.54% [-0.38, +7.21] | +48.55% [+37.66, +56.42] |

The single-chain baseline here includes inlining and the rest of preparation. The earlier experiment timed a narrower section. Compare within this run. At width 128, Fused left a measured premium of 1.81% for RESHAPE and 3.54% for EXPAND over Always. Both intervals include zero. Width alone did not consistently lower EXPAND overhead when a separate scan was required.

## Isolating the cost of the map

This separate [diagnostic](../reuse_cost.py) times the inline pass and supplying the ownership map on stable graphs. The baseline runs the same pass without collecting consumer information. Each method uses fresh inputs in the same staged Fused interpreter. Measurement covers 48 paired rounds, using all 24 orders twice, with one pinned CPU. The independent reference traversal and correctness assertions are outside the timer. The full compiler timings above include the cost of the validity checks, the lookup in the guard and the rewrite itself.

Values are paired median differences in **microseconds per chain** of CPU time. Each of the first three columns subtracts the baseline. The last column directly subtracts Fused from Scan within each round. The small negative RESHAPE estimate is consistent with timing noise. These are diagnostics from one process, without independent block intervals.

| Workload | Scan | Order | Fused | Savings from Fused vs Scan |
|---|---:|---:|---:|---:|
| RESHAPE × 1, private | 9.41 | 4.10 | 1.00 | 7.51 |
| RESHAPE × 16, private | 3.69 | 1.15 | 0.39 | 3.31 |
| RESHAPE × 128, private | 3.66 | 1.12 | -0.04 | 3.49 |
| RESHAPE × 128, shared | 4.65 | 1.53 | 0.21 | 4.31 |
| EXPAND × 1, private | 7.71 | 4.46 | 1.31 | 5.84 |
| EXPAND × 16, private | 4.48 | 1.57 | 0.27 | 3.74 |
| EXPAND × 128, private | 4.04 | 1.13 | 0.19 | 4.07 |
| EXPAND × 128, shared | 6.75 | 1.31 | 0.73 | 5.97 |
| Mixed × 128, half shared | 4.64 | 1.03 | 0.45 | 3.94 |

The separate scan became cheaper per chain as graphs grew, but the cost did not vanish. Each additional chain adds edges to visit. Reusing the completed order avoided the sort while still visiting edges. Fusing parent recording with the existing traversal removed that second edge walk on stable graphs. For the 128-chain mixed case, the paired saving was 3.94 microseconds per chain. [Diagnostic samples](reuse-cost.json)

## What the compiler reuses

The [staged driver](../reuse.py) connects the existing inline calls pass to earliest rewrites in prepare_rangeify. The [handoff](../consumer_reuse.py) belongs to one invocation. The generator still emits the same validity tests and binding checks before consulting single_consumer. The new code changes where the consumer information comes from.

| Policy | Where the consumer information comes from |
|---|---|
| Stock | Handwritten tinygrad, with unconditional RESHAPE composition and no EXPAND composition |
| Always | Both verified merges enabled without a consumer guard |
| Scan | Prior verified single-consumer implementation, with a lazy topological traversal |
| Order | Reuses the preceding rewrite's completed replacement map. Reads the order only on the first verified candidate |
| Fused | Records the first parent, or a shared marker, in the producer's existing scheduling lookup. Uses Order if the producer changes the root |

With no bottom-up matcher, tinygrad's unified rewrite finishes each surviving parent after its dependencies. Reading the resulting dictionary in reverse therefore visits the output root before its children. When the graph changed, the algorithm marks reachable children starting at that root. This prevents a removed parent still present in the replacement history from turning a live private edge into a shared one. The code falls back to Scan for incompatible traversal modes, mismatched roots or different CALL boundaries. The order can retain the prior graph until the consuming pass ends. No ownership is cached on UOps.

The scheduling map must distinguish a repeated edge from a second distinct consumer. Union-Find answers a different question about connectivity. A chain and a fork can have the same connected component while requiring opposite merge decisions. The mixed compilation produced four rewrite aliases, all pointing directly to their final representatives. The observed replacement paths had no additional hops to compress.

## Wall times

Medians in milliseconds **per graph**, including the preceding pass, earliest rewrites and output shape reads. Only the last row times a full Tensor.compile. Each comparison uses the same fresh inputs across policies within its row.

| Workload | Stock | Always | Scan | Order | Fused | Order vs Scan | Fused vs Scan |
|---|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE × 1, private | 0.132 | 0.125 | 0.138 | 0.135 | 0.132 | -4.81% [-7.94, -1.08] | -5.19% [-10.82, -3.11] |
| RESHAPE × 16, private | 1.155 | 0.989 | 1.084 | 1.040 | 1.042 | -4.34% [-7.87, -1.73] | -2.93% [-10.29, -1.87] |
| RESHAPE × 128, private | 8.485 | 7.387 | 7.790 | 7.499 | 7.431 | -1.65% [-7.21, +2.51] | -1.92% [-9.96, +1.57] |
| RESHAPE × 128, shared | 9.780 | 9.124 | 7.634 | 7.194 | 6.799 | -7.81% [-12.39, -2.37] | -10.03% [-14.82, -5.65] |
| EXPAND × 1, private | 0.075 | 0.110 | 0.124 | 0.123 | 0.115 | -1.84% [-5.02, +2.35] | -6.65% [-12.22, -4.79] |
| EXPAND × 16, private | 0.637 | 0.944 | 1.008 | 0.995 | 0.979 | -4.87% [-7.07, -1.54] | -5.68% [-12.65, +0.66] |
| EXPAND × 128, private | 4.871 | 6.921 | 7.857 | 7.309 | 6.981 | -5.71% [-15.66, +0.03] | -8.90% [-12.82, -4.75] |
| EXPAND × 128, shared | 5.844 | 8.368 | 6.979 | 6.570 | 6.313 | -5.25% [-10.15, -2.82] | -9.58% [-13.03, -7.21] |
| Mixed × 128, half shared | 7.531 | 8.103 | 7.961 | 7.418 | 7.341 | -6.02% [-13.70, -0.17] | -7.36% [-13.71, -2.29] |
| Mixed × 128, no pairs | 3.725 | 3.695 | 3.603 | 3.554 | 3.659 | -1.76% [-8.50, +4.20] | -0.55% [-6.24, +5.81] |
| Compile Mixed × 16, half shared | 144.814 | 133.218 | 139.651 | 145.036 | 146.191 | +1.14% [-7.98, +8.74] | +0.19% [-6.38, +8.48] |

The 16-chain compile had a paired Fused change of +0.19% relative to Scan (95% interval −6.38% to +8.48%). The compile sampled a different workload from the width sweep. Its three output kernels ran correctly. Preparation gains on a synthetic graph do not imply faster compilation or execution on an application.

## Verification

The [trace driver](../reuse_check.py) checked the reused map against an independent traversal of the actual output and compared the guarded rewrites. Both new implementations reproduced the earlier guarded graph hashes for every preparation case. These counts are from the CPU:LLVM trace of Fused.

| Graph | Input nodes | Output nodes | Merged | Skipped |
|---|---:|---:|---:|---:|
| RESHAPE × 1, private | 10 | 8 | 1 | 0 |
| RESHAPE × 16, private | 70 | 53 | 16 | 0 |
| RESHAPE × 128, private | 518 | 389 | 128 | 0 |
| RESHAPE × 128, shared | 646 | 646 | 0 | 128 |
| EXPAND × 1, private | 8 | 8 | 1 | 0 |
| EXPAND × 16, private | 68 | 53 | 16 | 0 |
| EXPAND × 128, private | 516 | 389 | 128 | 0 |
| EXPAND × 128, shared | 644 | 644 | 0 | 128 |
| Mixed × 128, half shared | 583 | 520 | 64 | 64 |
| Mixed × 128, no pairs | 389 | 389 | 0 | 0 |

On the mixed 16-chain tensor function, inlining changed 90 nodes to 93. The prior pass recorded 97 entries, including four aliases. Both reuse variants recovered the live owners without another topological sort. Each merged four pairs and kept four shared pairs per operation. The verifier checked both premises and the result proof for every accepted merge.

For each device, the three guarded strategies matched exactly on exported IR, linear instructions, sources, binaries and results. All five policies agreed on tensor values and the three CPU object files. Compared with stock, the guarded LLVM trace labeled one range with slot [0 0] instead of 0. Only the corresponding loop labels differed in LLVM source. The raw hashes are retained. A separate check verifies that exact label substitution. The execution test used nonuniform data and checked all 126 output elements against independent formulas.

[Tests](../tests/test_reuse.py) cover a chain and a fork, stale consumers, introduced parents, duplicate uses, opaque calls, invalid dimensions, symbolic uncertainty, one-shot scope, unsupported traversals and 128 seeded graph transformations per reuse variant. They also rerun the previous proof and scope cases.

The lab passed 34 tests. All five trees passed 139 focused upstream tests each, with one skip and seven expected failures. The selected suites cover matching, symbolic tensors, UOp graphs, export and range movement. The full upstream suite was outside this experiment. Ruff passed, and mypy passed for the original package and both new staged packages.

## Method

- The [main harness](../fresh_probe.py) ran CPython 3.11.18 and CPU:LLVM on logical CPU 3 of a shared Xeon Platinum 8573C host. SPEC and compiled matching were enabled. The schedule and disk caches were disabled. Five new interpreters per block each primed the fixtures before ten balanced rounds. There were ten independent blocks.
- The [width sweep](../reuse_bench.py) used 139,000 fresh preparation graphs in total. Each graph had distinct parameter slots within its interpreter, known source shapes, cold movement shape and proof caches and shared constant axis operands. A NEG user kept each output alive. Batches held 128, 8 or 1 graphs for widths 1, 16 and 128. The mixed case used 64 chains of each operation with half shared. The no-pair control had 128 individual movements. Fixture construction and assertions were excluded.
- The separate 500 full compilations each used eight chains of each kind with half shared, an elementwise sum over all outputs and two additional sums over shared intermediates. The final axis varied from 12 to 21 within a block. Export and execution were outside the timer. The program cache was cleared for each compile. The untimed functional trace used a final axis of seven.
- Each reported time is the median of block medians. Percentage comparisons use within-block ratios and can differ from ratios of the displayed times. Intervals are 95% paired percentile estimates from 10,000 block resamples without multiple-comparison adjustment. Treat small differences as exploratory.

[Raw timing samples](reuse-fresh.json) · [Correctness traces](reuse-trace.json) · [Reproduction instructions](../README.md)

## Process time cross-check

Milliseconds per graph.

| Workload | Stock | Always | Scan | Order | Fused | Order vs Scan | Fused vs Scan |
|---|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE × 1, private | 0.132 | 0.125 | 0.138 | 0.135 | 0.132 | -4.79% [-7.97, -1.10] | -5.19% [-10.79, -3.08] |
| RESHAPE × 16, private | 1.154 | 0.988 | 1.083 | 1.040 | 1.041 | -4.29% [-8.02, -1.80] | -3.01% [-10.39, -1.95] |
| RESHAPE × 128, private | 8.481 | 7.379 | 7.786 | 7.492 | 7.422 | -1.66% [-7.22, +2.52] | -1.98% [-9.97, +1.48] |
| RESHAPE × 128, shared | 9.776 | 9.108 | 7.629 | 7.190 | 6.795 | -7.80% [-12.40, -2.28] | -10.00% [-14.84, -5.65] |
| EXPAND × 1, private | 0.075 | 0.110 | 0.124 | 0.123 | 0.115 | -1.84% [-5.03, +2.37] | -6.63% [-12.22, -4.79] |
| EXPAND × 16, private | 0.636 | 0.943 | 1.008 | 0.995 | 0.973 | -4.88% [-7.02, -1.55] | -6.36% [-12.65, +0.57] |
| EXPAND × 128, private | 4.868 | 6.915 | 7.829 | 7.305 | 6.976 | -5.41% [-15.65, +0.02] | -8.89% [-12.83, -4.76] |
| EXPAND × 128, shared | 5.840 | 8.364 | 6.974 | 6.566 | 6.309 | -5.25% [-10.15, -2.83] | -9.62% [-13.04, -7.25] |
| Mixed × 128, half shared | 7.527 | 8.099 | 7.955 | 7.414 | 7.337 | -6.03% [-13.68, -0.18] | -7.37% [-13.68, -2.29] |
| Mixed × 128, no pairs | 3.721 | 3.692 | 3.599 | 3.550 | 3.655 | -1.79% [-8.48, +4.22] | -0.57% [-6.23, +5.81] |
| Compile Mixed × 16, half shared | 142.357 | 133.205 | 139.636 | 145.018 | 146.182 | +1.14% [-8.43, +8.19] | +0.19% [-6.37, +8.48] |
