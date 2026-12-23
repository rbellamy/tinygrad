# Tracking live consumers during inlining and generating PERMUTE

**The incremental index preserved every tested rewrite decision and eliminated a second walk on changed graphs. The full compile did not show a clear wall-time gain.** On the 12-chain mixed tensor function, Incremental took 302.4 ms, compared with 317.4 ms for Fused and 291.8 ms for handwritten tinygrad. Across paired blocks that is −2.00% against Fused (95% interval −7.21% to +0.25%) and +3.92% against stock (−0.27% to +13.19%). The CPU-time comparison with stock was +3.09% (+0.27% to +13.19%).

I would keep the simpler Order implementation as a comparison for changing graphs and Fused for stable graphs. The new index avoids a full walk even when just one parent disappears. Recording all shared parents still costs time and storage. We have no evidence yet that the extra complexity earns its keep across full compiles.

## What the measurements distinguish

| Policy | How the guard finds consumers |
|---|---|
| Stock | Handwritten rules compose RESHAPE and PERMUTE on these inputs, even when shared. EXPAND stays nested. |
| Scan | The first guarded match requests a separate traversal of the live graph. The raw data labels this policy single. |
| Order | Recover reachable parent edges from the previous pass's completed rewrite order. |
| Fused | Track a single owner during the original traversal. If the graph changes, fall back to Order. |
| Incremental | Track the distinct parents of shared values during traversal, then retire obsolete edges when the output is known. |

The last four policies share generated validation, proof transfer and the same merge policy. Their differences measure how they obtain consumers. Comparisons with stock also change which pairs merge and which shapes get computed. Those comparisons cannot isolate the cost of validation.

- **PERMUTE** used 27–35% less preparation time than stock across the three mutation densities. It also saved 6–11% against Scan. Every comparison with Fused included zero. The main result is that a third specification works with the same guard and proof infrastructure.
- **RESHAPE** used 19–24% less preparation time than stock. With one group changed, Incremental saved 5.48% against Fused. This was the only preparation comparison with Fused whose unadjusted interval excluded zero.
- **EXPAND** took 27–37% longer than stock in preparation. Stock avoids building merged prefixes. Tracking ownership more efficiently does not recover that work.
- **Mixed graphs** took 15–17% less time to prepare than stock. When every group changed, Incremental took 4.90% longer than Order. The narrower preparation measurement and the full compile use different fixtures. Neither predicts inference throughput.

The next useful control is a generated PERMUTE with the same merge policy as stock, alongside the guarded version. Vary sharing while keeping the operator, proof logic and input tensors fixed. That would separate the savings from skipping shared merges from the cost of generating and checking a composed axis order.

## Wall time

Times are milliseconds per fresh graph. The last three columns give paired changes for Incremental, with 95% intervals. Negative values mean less time. The group count measures how many of 12 groups lost consumers during inlining.

| Workload, changed groups | Stock | Scan | Order | Fused | Incremental | vs Fused | vs Order | vs Scan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE, 0 | 13.489 | 11.800 | 10.688 | 10.391 | 10.183 | -4.77% [-7.04, +2.53] | -3.97% [-9.00, +0.63] | -12.48% [-17.67, -6.01] |
| RESHAPE, 1 | 13.278 | 10.667 | 10.814 | 11.321 | 10.503 | -5.48% [-10.09, -1.94] | -0.22% [-1.79, +12.32] | -0.25% [-4.44, +5.17] |
| RESHAPE, 12 | 14.857 | 11.969 | 11.068 | 10.852 | 11.005 | -1.97% [-10.32, +11.20] | -0.71% [-4.75, +11.02] | -7.09% [-16.62, +6.03] |
| EXPAND, 0 | 8.399 | 10.449 | 9.167 | 10.414 | 10.413 | -0.77% [-9.11, +8.39] | +2.17% [-9.82, +12.71] | -2.49% [-23.16, +12.18] |
| EXPAND, 1 | 8.046 | 10.774 | 10.602 | 10.009 | 10.260 | +3.09% [-7.20, +14.33] | -1.53% [-9.72, +14.40] | -3.61% [-12.75, +6.59] |
| EXPAND, 12 | 7.807 | 11.423 | 10.446 | 10.478 | 10.865 | +4.13% [-8.71, +8.37] | +6.92% [-2.99, +13.79] | -4.63% [-10.54, +2.66] |
| PERMUTE, 0 | 18.265 | 14.868 | 13.285 | 13.453 | 13.744 | -0.23% [-16.68, +10.27] | +4.24% [-8.68, +7.41] | -10.94% [-13.05, -0.51] |
| PERMUTE, 1 | 18.821 | 14.554 | 13.330 | 13.875 | 13.598 | -0.68% [-13.35, +6.31] | -3.20% [-7.54, +5.52] | -5.94% [-11.90, -0.51] |
| PERMUTE, 12 | 19.064 | 16.370 | 14.195 | 13.379 | 15.008 | -2.33% [-7.21, +12.56] | +1.57% [-13.49, +6.64] | -8.39% [-16.12, -4.65] |
| Mixed, 0 | 14.246 | 12.409 | 11.976 | 12.217 | 12.501 | +1.58% [-6.98, +14.02] | +8.11% [-4.73, +14.63] | -6.23% [-10.70, +10.30] |
| Mixed, 1 | 15.282 | 12.145 | 10.759 | 12.467 | 11.409 | -4.83% [-9.81, +6.53] | +0.98% [-3.72, +6.28] | -5.92% [-13.30, -1.55] |
| Mixed, 12 | 14.935 | 12.309 | 11.925 | 12.784 | 12.809 | +1.55% [-3.39, +5.05] | +4.90% [+1.42, +6.66] | -1.45% [-8.96, +3.64] |
| Full compile, 12 chains | 291.797 | 320.890 | 321.675 | 317.437 | 302.417 | -2.00% [-7.21, +0.25] | -1.31% [-3.30, +11.25] | -1.78% [-4.54, +1.87] |

## Isolating the cost of consumer information

The [diagnostic](../mutation_cost.py) times just the inlining pass and delivery of a usable consumer map. All four modes run in the same staged Incremental interpreter. The baseline runs the same rewrite without a map. The other modes add Scan, Order or Incremental. Each case uses 48 paired rounds, covering every execution order twice. Each map was checked against an independent scan for all live movement inputs.

Values are additional **microseconds of process CPU time per 96-chain mixed graph** over the baseline. The last two columns give paired savings from switching to Incremental. Negative savings indicate additional cost. Each difference is a separate median. These diagnostic rounds share one interpreter and have no independent block intervals.

| Changed groups | Scan | Order | Incremental | Saved vs Scan | Saved vs Order |
|---|---:|---:|---:|---:|---:|
| 0 | 625.8 | 193.3 | 179.5 | 498.5 | 5.2 |
| 1 | 601.2 | 209.7 | 203.0 | 508.0 | -13.9 |
| 3 | 772.3 | 306.5 | 123.4 | 547.7 | 140.8 |
| 6 | 732.7 | 98.9 | 226.1 | 522.3 | -201.0 |
| 9 | 547.6 | 178.6 | 267.5 | 229.5 | -245.5 |
| 12 | 650.4 | 226.4 | 728.3 | 63.6 | -332.3 |

With one changed group, Incremental saved 508 µs over a separate Scan. Order had already captured essentially all that saving. With all twelve groups changed, Incremental saved only 64 µs over Scan and cost 332 µs more than Order. Recording both versions of parent edges and retiring them can consume the time saved by avoiding the walk. The intermediate cases are noisy and nonmonotonic, so these measurements do not establish a switching threshold.

There were no multi-hop replacement chains in the recorded traces. Union-Find path compression would have had nothing to shorten here. The difficult query was which distinct parents survived after a consumer disappeared. A shared value can become private again, which requires retaining enough information to identify that parent.

## The new operation

The [PERMUTE specification](../spec/permute.tspec) introduces a typed axis order. Each output axis selects an input axis. The rank can be known even when the input dimensions are symbolic. The verifier requires a bijection over that rank.

~~~text
operation PERMUTE(x: Tensor, p: Axes) -> y: Tensor {
  requires permutation(p, rank(x.shape))
  derives y.shape = reorder(x.shape, p)
  derives y.dtype = x.dtype
  preserves row_major_sequence(y) == reindex(x, p)
}
~~~

Two valid permutations preserve rank. The inner order indexed by the outer order is another bijection, so the generator transfers the proof to the composed node after checking the bindings. For example, inner order (2, 0, 1) followed by outer order (2, 1, 0) gives (1, 0, 2). Reversing the composition would give (0, 2, 1). On a 2 × 2 × 2 tensor the shapes are identical but the elements move to different positions. Inverse orders return the input directly.

The [generated code](../generated/permute_verified.py) targets the transitive verified backend. The generator checks the exact shape, dtype, observable and composition equations it can justify. It rejects extra premises it cannot prove for this rule. Raw PERMUTE UOps require a constant integer STACK with at least two axes, matching the fork's tensor representation. Public identity orders are elided by tinygrad. The staged compiler adds the same single-consumer guard to the three composition rules, leaving the validity checks first.

## How incremental tracking works

The previous Fused implementation recorded a sole parent or a shared marker while visiting the input graph. When the root changed, the shared marker could not tell us which consumer survived. Fused discarded that information and recovered live owners from the completed rewrite order.

The new [parent index](../consumer_delta.py) uses the existing traversal's scheduling lookup. It stores the first parent directly and allocates a set only when a second distinct parent appears. Repeated references from one parent count once. The [staged driver](../incremental.py) registers replacement roots as tinygrad schedules them. The index temporarily holds the union of original and replacement edges.

When inlining finishes, the index protects the output root and removes any other scheduled roots with no parents. Removing an obsolete parent can leave one remaining consumer, or none. In the latter case the child joins the retirement queue. Because the graph is acyclic, every unreachable component has a parentless root. The algorithm visits edges of retired parents and does not need a second walk over every live vertex. It still pays for recording extra parents during the original traversal. A retired root with many children can be expensive.

The handoff is local to the adjacent passes. A different root, incompatible CALL boundary or unsupported walk falls back to the earlier discovery path. No consumer information is stored in the per-node proof cache. The consuming pass still uses a snapshot of its input. Maintaining those counts throughout that second pass is outside this experiment.

## What actually changed

Each synthetic preparation graph contains 96 nested pairs, arranged into 12 groups of eight. Half of the intermediates have an independent live consumer. A changed group includes a real inline CALL whose body leaves four arguments unused. Before inlining, those four values appear shared. After inlining, they each have exactly one consumer. The stable case has the same final graph with no calls. The benchmark therefore changes the amount of work needed to find the same merge decisions. It is a controlled stress test of disappearing edges.

| Groups changed | Removed consumer edges | Obsolete nodes retired | Pairs merged | Pairs kept |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 48 | 48 |
| 1 | 4 | 3 | 48 | 48 |
| 12 | 48 | 25 | 48 | 48 |

On the exported tensor function, inlining transformed 84 input nodes into 88 output nodes. The union held 93 nodes. Five were retired. The incremental path performed neither a fresh topological scan nor a reverse walk over the completed order. The guard combined two pairs and skipped two per operation.

## Verification

- The [checks](../mutation_check.py) compared every incremental owner against a fresh traversal of the output graph. The [randomized tests](../tests/test_incremental.py) used independent sets of parents on 512 changing graphs, plus the prior 128 movement graph cases. Tests cover repeated inputs, collapsed sharing, dead parents, opaque calls and exceptions. The randomized reductions replace nodes with operands so each rewrite terminates. An earlier test with arbitrary substitutions reached the rewrite stack limit in both stock and experimental compilers. These checks concern terminating rewrites only.
- All 1,232 tested pairs of axis orders agreed with two NumPy transposes and with tinygrad's input-index projection. Inputs included repeated dimensions, singleton axes and empty tensors. Tests also cover symbolic extents, identity cancellation, malformed orders, foreign proof tokens, swapped composition and missing premises.
- Four guarded policies agreed on every prepared graph, the complete exported function, linear instructions, sources, binary hashes and all 182 tensor elements within each device. The execution oracle uses nonuniform integer ramps and independently calculates the expected position of every element. It ran on PYTHON and CPU:LLVM.
- Against stock, the generated policies changed index arithmetic and range naming in the first of four programs. The Python backend's serialized program differed. LLVM produced identical CPU object bytes for all four programs. All five policies returned identical values. The program hashes apply to the traced example at final extent seven.

The lab passed 37 tests and 45 subtests. Each of the five staged packages passed the same 139 upstream tests and 10 subtests, with one skip and seven expected failures. The suites covered the matcher, symbolic tensors, UOp graphs, export and range movement. This was a targeted run. Repository lint, lab undefined-name and syntax checks, and type checks of the stock, Order and Incremental packages passed.

## Measurement protocol

The experiment ran in an isolated remote Debian 13 x86-64 workspace on a shared Intel Xeon Platinum 8573C, with CPython 3.11.18, NumPy 2.4.6 and LLVM 19.1. A local checkout supplied the staged packages. Timed workers were pinned to logical CPU 3. The host exposed logical CPUs 0 through 8 to the process. Each policy used a separate temporary package from the fork at [7fddbdc](https://github.com/rbellamy/tinygrad/commit/7fddbdc19be8cb303b821841280d72b9785f3961) with the experiment layered on [b12537e](https://github.com/rbellamy/tinygrad/commit/b12537e5b588c8045c9612abb02eb7c09300b0ef). No default compiler files were edited.

The [harness](../fresh_probe.py) launched five interpreters in each of ten blocks. Each warmed all cases, then took turns in ten balanced rounds. Each policy occupied every position twice per block. The [fixtures](../mutation_bench.py) rotated case order across rounds. SPEC and compiled matching were enabled, and schedule and disk caches disabled. Matcher startup, input construction, tensor execution, output assertions and profiler instrumentation were excluded from timed regions.

- Preparation timed prepare_rangeify, including inlining, consumer bookkeeping, earliest rewrites and reading output shapes. Inputs used distinct parameter slots, shared axis constants and cold shape and proof caches on each movement pair. The 6,000 measured preparation graphs contained 576,000 pairs.
- The 500 full Tensor.compile calls each compiled a separate 12-chain mixed function, with four pairs of each operation and two shared intermediates per operation. Output extents varied from 12 through 21 in each block. The in-memory program cache was cleared for each compile. Neither the width nor the inputs match the synthetic preparation graphs, so the times cannot be subtracted.
- Each time is a median of ten block medians. Percentages are medians of paired within-block changes and can differ from ratios of displayed times. Brackets show unadjusted 95% percentile intervals from 10,000 paired block resamples. The many comparisons and shared host warrant caution. None of the measurements estimates kernel throughput.
- The timing file retains the hashes of the exact packages measured. The generated PERMUTE module subsequently dropped an unused import of resolve. The timed functions were unchanged. Both devices reproduced the complete trace byte-for-byte with the final sources.

[Reproduction](../README.md) · [Raw samples](mutation-fresh.json) · [Trace and hashes](mutation-trace.json) · [Isolated cost samples](mutation-cost.json)

## Process CPU time

The same comparisons in milliseconds of process CPU time per graph follow. This clock excludes time that the process spent descheduled. It still reflects cache and CPU frequency variation.

| Workload, changed groups | Stock | Scan | Order | Fused | Incremental | vs Fused | vs Order | vs Scan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RESHAPE, 0 | 13.474 | 11.767 | 10.683 | 10.382 | 10.170 | -4.71% [-6.98, +2.50] | -3.98% [-9.15, +0.66] | -12.50% [-17.68, -6.01] |
| RESHAPE, 1 | 13.265 | 10.662 | 10.809 | 11.312 | 10.494 | -5.51% [-10.08, -1.94] | -0.24% [-1.77, +12.31] | -0.25% [-4.50, +5.18] |
| RESHAPE, 12 | 14.852 | 11.929 | 11.044 | 10.847 | 10.865 | -3.23% [-10.35, +9.87] | -1.43% [-5.11, +10.25] | -7.48% [-15.83, +6.03] |
| EXPAND, 0 | 8.393 | 10.444 | 9.162 | 10.409 | 10.408 | -0.77% [-9.11, +8.40] | +2.17% [-9.83, +12.71] | -2.49% [-23.16, +12.18] |
| EXPAND, 1 | 8.036 | 10.768 | 10.598 | 10.004 | 10.252 | +3.09% [-7.42, +14.34] | -1.53% [-9.75, +14.40] | -3.62% [-12.74, +6.71] |
| EXPAND, 12 | 7.802 | 11.416 | 10.441 | 10.472 | 10.859 | +4.12% [-8.71, +8.37] | +6.90% [-3.03, +13.79] | -4.63% [-10.56, +2.66] |
| PERMUTE, 0 | 18.261 | 14.863 | 13.275 | 13.448 | 13.733 | -0.24% [-16.66, +10.25] | +4.22% [-8.68, +7.41] | -10.96% [-13.05, -0.51] |
| PERMUTE, 1 | 18.809 | 14.544 | 13.311 | 13.721 | 13.577 | -0.67% [-12.27, +6.32] | -3.23% [-7.51, +5.53] | -5.96% [-11.83, -0.52] |
| PERMUTE, 12 | 19.052 | 16.331 | 14.188 | 13.370 | 15.002 | -2.34% [-7.21, +12.57] | +1.67% [-13.46, +6.65] | -8.38% [-16.13, -4.11] |
| Mixed, 0 | 14.240 | 12.402 | 11.966 | 12.211 | 12.494 | +1.58% [-7.00, +14.02] | +8.18% [-4.73, +14.63] | -2.81% [-10.09, +10.32] |
| Mixed, 1 | 15.277 | 12.138 | 10.754 | 12.450 | 11.404 | -4.64% [-10.15, +6.54] | +0.81% [-3.89, +6.28] | -5.91% [-13.46, -1.55] |
| Mixed, 12 | 14.929 | 12.304 | 11.921 | 12.777 | 12.803 | +1.55% [-3.46, +5.11] | +4.83% [+1.42, +6.66] | -1.52% [-8.16, +3.65] |
| Full compile, 12 chains | 290.457 | 320.830 | 321.645 | 317.363 | 302.338 | -2.04% [-7.23, +0.23] | -1.35% [-3.43, +11.34] | -1.79% [-4.59, +1.86] |
