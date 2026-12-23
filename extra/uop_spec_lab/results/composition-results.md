# Does a single-consumer guard pay for itself?

**Keep the verified RESHAPE merge enabled and leave EXPAND composition opt-in.** This matches the fork's current composition choices. For the generated version of this policy (Mixed), paired median compile times ranged from 3.21% faster to 1.40% slower than stock. All four intervals include zero. This result does not establish equivalence or a speed advantage over stock.

The two operations benefit from different policies. In particular, skipping shared RESHAPE merges gave up downstream savings. For EXPAND, the replacement can require a new shape operand that offsets the reduction in node count.

## Full compilation

Median wall time per exported function in milliseconds. Positive percentages mean slower. Each row compares policies on the same inputs. The sizes and number of outputs differ between rows.

| Workload | Stock | Never | Always | Mixed | Single | Single vs always | Single vs never |
|---|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE, one consumer | 25.692 | 26.820 | 24.654 | 25.543 | 25.815 | +2.15% [-3.58, +8.62] | -6.23% [-10.33, -0.93] |
| RESHAPE, shared | 45.386 | 47.262 | 45.151 | 43.523 | 47.142 | +2.65% [+1.48, +6.15] | +0.26% [-3.24, +4.84] |
| EXPAND, one consumer | 71.907 | 70.835 | 74.220 | 71.217 | 72.655 | -3.16% [-6.48, +0.05] | +1.20% [-1.00, +4.46] |
| EXPAND, shared | 105.570 | 105.135 | 105.674 | 105.050 | 106.002 | -1.30% [-2.42, +2.63] | +0.39% [-1.11, +2.47] |

| Workload | Mixed vs stock | Single vs stock | Always vs never |
|---|---:|---:|---:|
| RESHAPE, one consumer | +1.40% [-4.05, +5.83] | -1.76% [-4.17, +2.96] | -5.58% [-13.09, -2.69] |
| RESHAPE, shared | -3.21% [-5.28, +0.11] | +3.99% [-1.28, +6.41] | -4.82% [-7.77, +1.58] |
| EXPAND, one consumer | +0.32% [-1.22, +2.27] | +1.42% [-2.66, +2.71] | +3.41% [-0.06, +10.38] |
| EXPAND, shared | +0.15% [-2.77, +3.05] | +0.96% [-2.16, +2.86] | +0.63% [-0.15, +2.05] |

The comparison that isolates the value of the rewrite itself is Always versus Never. Both use the same generated verification. On one-consumer RESHAPE, merging reduced compile time by 5.58% with a 95% interval of 2.69% to 13.09% faster. Stock already performs that merge. On shared RESHAPE, Single took 2.65% longer than Always. Neither EXPAND workload shows a clear compile-time benefit from merging.

## Where the work goes

Each cell gives **reachable nodes after earliest rewrites / subsequent PatternMatcher.rewrite calls** in one CPU:LLVM trace. The last column counts input nodes visited by the extra ownership scan. Matcher calls count dispatches, including misses. They have varying costs. The trace also records the number of later graph rewrites and entries in their replacement maps.

| Workload | Never | Always | Single | Nodes scanned by Single |
|---|---:|---:|---:|---:|
| RESHAPE, one consumer | 15 / 934 | 13 / 820 | 13 / 820 | 16 |
| RESHAPE, shared | 21 / 1,687 | 21 / 1,577 | 21 / 1,687 | 23 |
| EXPAND, one consumer | 15 / 1,178 | 15 / 1,177 | 15 / 1,177 | 16 |
| EXPAND, two axes per prefix, one consumer | 18 / 1,449 | 16 / 1,444 | 16 / 1,444 | 19 |
| EXPAND, shared | 23 / 2,155 | 24 / 2,156 | 23 / 2,155 | 25 |
| EXPAND, two axes per prefix, shared | 26 / 2,535 | 26 / 2,534 | 26 / 2,535 | 28 |

- For one-consumer RESHAPE, bypassing the intermediate also removes its target shape operand. Later matcher calls fall by 114. On the shared chain, the intermediate survives but the other path is flatter. Always saves 110 calls and eight later rewrite invocations even at the same node count.
- For one-axis EXPAND, the input prefixes are scalars. The merged axes require a new STACK. With one consumer this offsets the eliminated movement node. With sharing it adds a node. The two-axis follow-up starts with two STACKs, so merging the private chain saves two nodes. That changes only five later matcher calls.
- Across all six examples, all five policies produced identical output data, export and linear instruction hashes within each device. LLVM source and CPU object hashes also matched for each example. No runtime speedup is claimed.

## Fresh cleanup and output shapes

Median wall time per graph in microseconds. This is a separate workload. Its timings cannot be subtracted from the full compile timings.

| Workload | Stock | Never | Always | Mixed | Single | Single vs always | Single vs never |
|---|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE, one consumer | 40.649 | 39.934 | 51.670 | 51.415 | 69.509 | +33.10% [+29.12, +40.41] | +73.38% [+68.36, +76.42] |
| RESHAPE, shared | 58.290 | 41.137 | 55.925 | 57.209 | 65.538 | +19.22% [+6.63, +26.39] | +60.08% [+51.34, +66.59] |
| EXPAND, one consumer | 26.383 | 30.168 | 48.562 | 28.942 | 64.392 | +32.36% [+28.58, +36.65] | +119.99% [+105.98, +129.44] |
| EXPAND, shared | 28.052 | 31.097 | 51.247 | 30.983 | 50.594 | -4.75% [-6.50, -0.10] | +59.77% [+50.54, +75.48] |

Single pays for discovering consumers and testing the guard. On private chains it performs exactly the same merge as Always and adds about one third to cleanup latency. On shared EXPAND, skipping composition recovers 4.75% relative to Always but still costs 59.77% over Never. The 4.75% interval barely excludes zero across many comparisons.

A better next experiment would reuse consumer information from an existing traversal and test many candidate chains in a single graph. The present micrographs pay for discovery once per candidate. A further useful control is an EXPAND policy based on the existing axis operands, evaluated on multi-axis workloads before introducing another graph-wide scan.

## What changed

The experiment stages the same two [operation specifications](../README.md) together. The [grammar](../spec/rules.ebnf) accepts an optional clause on the orientation of a law.

~~~text
orient compose in movement_cleanup if single_consumer
~~~

The [generator](../generate.py) accepts this policy for verified, two-node composition. It emits the [extra UOp check](../verification.py) after the validity and binding checks, before allocating a replacement. The same transitive proof must still succeed. The decision about using a valid equality stays separate from the justification for that equality.

| Policy | Inference and proofs | RESHAPE composition | EXPAND composition |
|---|---|---|---|
| Stock | Fork as checked in | Always | Never |
| Never | Generated | Never | Never |
| Always | Generated | Always | Always |
| Mixed | Generated | Always | Never |
| Single | Generated | One consumer | One consumer |

"Always" means whenever the rule is legal. Every generated tree retains both identity rules. Stock lacks the empty-prefix EXPAND identity and accepts some invalid raw prefixes that the generated verifier rejects. All timed inputs are valid and contain nonidentity chains. Mixed follows the stock composition choices. Comparing Single to Always on sole consumers isolates the cost of discovering ownership and guarding a merge that both perform. On shared inputs this comparison also includes the work saved by skipping the merge.

[Staging](../composition.py) changes only temporary packages. Only Single adds [consumer discovery](../consumer.py) to the rewrite driver. The first verified candidate in a pass triggers a traversal of the input graph. Both operations share the resulting map. A candidate qualifies if its inner node has the matched outer node as its only distinct parent. Counting respects the pass's CALL boundary. One parent referenced twice still counts once. The snapshot is local to that rewrite and is restored after nested calls and exceptions. Direct matcher calls without a graph and new edges synthesized during that pass cannot authorize composition. A deeper chain can require another pass.

## Measurement

The [interleaved harness](../fresh_probe.py) ran on CPython 3.11.18, Xeon Platinum 8573C, logical CPU 3, CPU:LLVM, SPEC=1, UPAT_COMPILE=1, PYTHONHASHSEED=0. Each of 12 blocks launched five new interpreters. After priming all cases, ten balanced rounds put each policy in each position twice. Workers took turns. The process clock provides a cross-check on wall time. This is a shared host.

- **Cleanup** used 160 newly allocated graphs per batch with distinct parameter slots, known source shapes and cold movement shape and proof caches. RESHAPE changed (6,) to (2, 3) to (3, 2). EXPAND prepended (2,) then (4,) to (6,). A shared sink also consumed the intermediate. The timer covered bottom-up movement cleanup, any consumer discovery and reading all output shapes. It excluded fixture construction and assertions. Each workload and policy had 19,200 graphs.
- **Compilation** timed Tensor.compile on a separate exported function per round. Each final result adds 10 and becomes contiguous. Shared cases also export the intermediate plus 20. RESHAPE maps (2n,) through (2, n) to (n, 2). EXPAND maps (n,) through (2, n) to (4, 2, n). Within a block n ranges from 12 to 21 plus a fixed offset per case, identical across policies. The schedule and disk caches were disabled and the in-memory program cache cleared before each compile. Export, execution and assertions were outside the timer. Each workload and policy had 120 timed compiles.
- **Statistics** use the median of the 12 block medians. Percentage changes are medians of within-block ratios, so they can differ from ratios of displayed medians. Brackets give unadjusted 95% percentile intervals from 10,000 paired block resamples. Treat small differences as exploratory. These timings measure compiler latency. They say nothing about kernel throughput.
- **Traces** ran separately in fresh interpreters per policy, workload and device. Each warmed up with a different size before tracing n = 3. The two extra EXPAND cases prepend (2, 3) and then (4, 5). They were added to examine the effect of multi-axis operands and have no timing rows.

[Raw samples and intervals](composition-fresh.json) · [Trace and hashes](composition-trace.json) · [Timing fixtures](../composition_bench.py) · [Trace driver](../composition_check.py) · [Reproduction](../README.md)

## Process time cross-check

Full compilation in milliseconds.

| Workload | Stock | Never | Always | Mixed | Single | Single vs always | Single vs never |
|---|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE, one consumer | 25.688 | 26.809 | 24.651 | 25.539 | 25.804 | +2.14% [-3.56, +8.79] | -6.11% [-10.34, -0.93] |
| RESHAPE, shared | 45.380 | 47.249 | 45.146 | 43.518 | 47.025 | +3.11% [+1.96, +6.16] | +0.28% [-3.32, +4.65] |
| EXPAND, one consumer | 71.902 | 70.828 | 74.209 | 71.209 | 72.651 | -3.16% [-6.47, +0.05] | +1.20% [-1.00, +4.46] |
| EXPAND, shared | 105.558 | 105.127 | 105.647 | 105.036 | 105.991 | -1.55% [-2.42, +2.63] | +0.39% [-1.12, +2.48] |

Cleanup and output shapes in microseconds.

| Workload | Stock | Never | Always | Mixed | Single | Single vs always | Single vs never |
|---|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE, one consumer | 40.602 | 39.851 | 51.631 | 51.375 | 69.470 | +33.12% [+29.14, +40.46] | +73.62% [+68.42, +76.50] |
| RESHAPE, shared | 58.261 | 41.103 | 55.879 | 57.101 | 65.468 | +19.15% [+6.60, +26.44] | +60.07% [+51.27, +66.65] |
| EXPAND, one consumer | 26.359 | 30.136 | 48.534 | 28.918 | 64.363 | +32.38% [+28.59, +36.67] | +120.13% [+106.34, +129.57] |
| EXPAND, shared | 28.028 | 30.995 | 51.221 | 30.958 | 50.565 | -4.76% [-6.50, -0.07] | +59.82% [+50.58, +78.63] |

## Checks and limits

[Guard tests](../tests/test_composition.py) exercise 30 ordered pairs of RESHAPE targets and 400 EXPAND prefix pairs, each with a private and a shared intermediate. They also cover unknown proofs, invalid dimensions, opaque CALLs, new edges, nested scopes, a mixed graph, and specification mutations. The lab passed 33 tests. Each of the five trees passed 139 targeted upstream tests with one skip and seven expected failures across matcher, symbolic tensor, UOp graph, export, and range movement suites. The full upstream suite was outside this experiment.

Ruff and mypy passed, including a type check of the guarded package. The saved timing digests describe the exact trees measured. A subsequent mypy fix added an explicit TypeAlias annotation inside TYPE_CHECKING in the four generated trees' ops.py and upat.py. Removing just that typing import and annotation reproduces the original source hashes. All other measured module hashes matched directly. The runtime syntax trees were unchanged. The guarded tree passed the targeted tests again after the fix, and all 60 traces reproduced byte-for-byte.
