# Which facts survive a tinygrad compiler pass?

Audited [rbellamy/tinygrad at f1303404](https://github.com/rbellamy/tinygrad/commit/f1303404e9c1ec1ae37f7cc5ac2f6cf3a02aae25) on the native-spec-semantics experiment. All changes live in this directory. The compiler under test uses the fork's ordinary UOps, UPat rules, scheduler and renderers. The two patches are separate, opt-in experiments.

**Start with verification policy.** A cached program can satisfy a request for stronger verification without running the requested checks. This reproduced both in one process and across processes. Decide what a stronger request guarantees and add a regression test.

**For speed, start inside the scheduler.** Reusing five properties until the scheduler changes its AST reduced time inside `apply_opts` by 35.4%. The stage only occupied about 2.2% of the instrumented baseline. Neither reuse experiment established a reduction in total compile time. The conditional alignment experiment produced different device source but no observed CPU binary improvement.

| Experiment | Evidence | Decision |
|---|---|---|
| Cache verification policy | 0 final program traversals on a weaker cache hit, 1 on a fresh compile and after key partitioning | Propose the policy test first |
| Reuse scheduler properties | 566 direct hits rechecked, 72 pairs with identical source and binary | Try a small scheduler-local change |
| Reuse failed symbolic matches | 1,512 skipped prefixes validated, 106 suffix rewrites still needed | Drop the general Python side table |
| Infer alignment at a conditional | 4 scalar loads became 1 vector load in a controlled case, 0 of 8 ordinary kernels changed | Require workload evidence before pursuing |

## Where the facts live

The unit of reuse is a specific claim with its assumptions. A node can retain its dtype across a rewrite yet gain a consumer or move under a different guard. The latter facts have different lifetimes. These links point at the code in the audited tree.

| Boundary | Existing fact and downstream use | What must stay true |
|---|---|---|
| [Export, compile and link](../../tinygrad/tensor.py#L191) | Export separates the computation from external arguments. The compiled LINEAR can later be linked to fresh storage. | A proof over parameter shape and dtype says nothing about concrete addresses, overlap or alignment at link time. |
| [Preparation](../../tinygrad/codegen/prepare.py#L260) and [rangeification](../../tinygrad/codegen/rangeify.py#L74) | `count_uses` uses distinct staging contexts, including movement, broadcast and reduction boundaries. Staging, range insertion and kernel splitting then alter the graph. | Reuse consumer information until the root or relevant edges change. A count of distinct consumers, an edge count and an access order answer different questions. |
| [Scheduling](../../tinygrad/codegen/__init__.py#L630) and [memory planning](../../tinygrad/codegen/memory.py#L19) | Schedule order gives storage lifetimes. Copy lanes have separate handling. | Recompute lifetimes after reordering, inserting copies, changing aliases or changing storage. One logical user alone cannot authorize an in-place write. |
| [Kernel optimization](../../tinygrad/codegen/__init__.py#L281) and [scheduler](../../tinygrad/codegen/opt/postrange.py#L24) | Split ranges, simplify them, choose axes, expand reductions. The scheduler asks for the same range order, reductions, buffers and shape while choosing a transformation. | Keep values per scheduler and exact AST in a fixed context. Invalidate on AST replacement. An axis number alone cannot identify a range after a split. |
| [Broadcast and lane expansion](../../tinygrad/codegen/__init__.py#L110) through [symbolic simplification](../../tinygrad/uop/symbolic.py#L353) | Index expressions and guards recur after `devectorize2`. The same index can have different values under different path conditions. | Carry the expression, guard, integer semantics and simplifier options. A result under guard G applies under H only if H implies G and the arithmetic still agrees. |
| [Coalescing](../../tinygrad/codegen/late/coalesce.py#L108) and [index verification](../../tinygrad/uop/spec.py#L9) | Consecutive displacements and divisibility enable wider loads. The verifier accounts for the access length when checking a SHRINK. | Check available width, active lanes, buffer extent, element size, target, volatility, access flags and dependency depth. Widening changes the bounds obligation. |
| [Index lowering and decomposition](../../tinygrad/codegen/__init__.py#L345) | Weak integers become concrete, guards move and backend-supported operations replace unsupported ones. | Transfer an equality only with a proof about width, sign, overflow, division and invalid values. Preserve the placement of `pm_prepare_alu` after final symbolic simplification. Earlier simplification can remove a divisor guard. |
| [Effects and control flow](../../tinygrad/codegen/__init__.py#L255) | Local read-after-write barriers follow AFTER dependencies. Loop write-after-read barriers depend on loads, stores and live loop ranges. | A barrier elimination requires a proof about aliases, loop iterations and ordering over the resulting graph. No barrier was removed. |
| [Program formation](../../tinygrad/codegen/__init__.py#L511), [rendering](../../tinygrad/renderer/llvmir.py#L227) and [execution](../../tinygrad/engine/realize.py#L228) | Estimation and emission each linearize the graph. Packed arguments or instruction selection can change the graph in between. | All 8 traced CPU kernels had different node sequences even excluding the final sink. Check the actual graph and ordering before sharing a linearization. Recheck target assumptions at dispatch. |

The [interning and property machinery](../../tinygrad/uop/ops.py#L193) already gives an effective lifetime for intrinsic facts. Use the existing node as the identity for these. Keep graph-dependent results local to the graph that established them.

## What the trace actually saw

[Raw observations by workload and phase](results/facts.json) come from [facts.py](facts.py). The six initial workloads produced eight kernels. Their profiles cover `Tensor.compile` after warming lazy matcher compilation, with schedule and program hits disabled. The profiler was removed for the paired timings.

A repeat means that the same query was seen earlier in that workload on the same live UOp objects with the recorded arguments. Cross-phase means the immediately preceding observation came from a different enclosing phase label. This can include another kernel of the same workload. Counts include nested calls. Summing rows would double count work. A repeated call is a candidate for analysis. Use the separate timers to estimate cost.

| Query | Calls | Repeats | Cross-phase subset |
|---|---:|---:|---:|
| `Scheduler.reduceops` | 590 | 569 | 0 |
| `Scheduler.reduce_ranges` | 554 | 533 | 0 |
| `Scheduler.rngs` | 417 | 396 | 0 |
| `Scheduler.full_shape` | 192 | 176 | 0 |
| `Scheduler.bufs` | 28 | 20 | 0 |
| Full `simplify` graph rewrites | 590 | 167 | 54 |
| `uop_given_valid` | 117 | 32 | 29 |
| `simplify_valid` | 32 | 13 | 13 |
| `parse_valid` | 268 | 234 | 22 |
| `op_in_backward_slice_with_self` | 316 | 149 | 77 |
| Ungated `toposort` | 325 | 78 | 64 |
| `divides` | 934 | 634 | 9 |
| `get_valid` | 2,885 | 2,514 | 9 |
| `no_overflow` | 191 | 124 | 1 |
| Symbolic `resolve` | 128 | 0 | 0 |
| Tensor-spec matcher visits | 429 | 50 | 33 |
| Kernel-graph matcher visits | 54 | 0 | 0 |
| Program-spec matcher visits | 1,550 | 49 | 0 |

Three observations narrow the search.

* **The best recurring guard boundary was early symbolic to extra symbolic.** It accounted for 20 of the 29 cross-phase `uop_given_valid` calls, 7 of 13 `simplify_valid` calls and 44 of 77 backward-slice membership queries. Coalescing and image conversion sit in between. Preserve only answers on unchanged operands and premises.
* **The scheduler is a local problem.** Of the 634 repeated divisibility calls just 7 went from `apply_opts` to coalescing. Many perfectly identical questions recur inside one pass. The scheduler rows overlap because `full_shape` asks for `rngs`, which asks for `reduce_ranges`, which asks for `reduceops`.
* **The verifier name matters.** Ignoring which specification ran gives 150 cross-phase repeat visits. Only 33 repeated the tensor specification between scheduling and kernel lowering. The others cross specification boundaries. Even those 33 need identical verification context before reuse.

The bodies for dtype (13,629), shape (7,442), ranges (2,976), min/max (1,702) and ended ranges (2,995) each had **zero repeated evaluations on the same live node** in this trace. Property reads can be common while recomputation is rare. The trace cannot detect all equivalent expressions built as different nodes.

## A correctness finding that is independent of performance

The fork carries `SPEC` and `CHECK_OOB` to [compiler workers](../../tinygrad/codegen/compile.py#L40). Neither setting participates in the [program key](../../tinygrad/codegen/__init__.py#L530), [schedule key](../../tinygrad/codegen/__init__.py#L626) or [compiled LINEAR key](../../tinygrad/codegen/compile.py#L99). A cache hit can return before a requested verifier runs.

[policy.py](policy.py) exports the map once per process. It tests changing `SPEC` from 0 to 1 with bounds checking off and, independently, changing `CHECK_OOB` from 0 to 1 with `SPEC=1`. Both transitions produced the following counts on the stronger call. No unchecked program was executed by this probe.

| State before the stronger request | Tensor traversals | Kernel graph | Final program | Calls to `validate_index` |
|---|---:|---:|---:|---:|
| Empty cache | 2 | 1 | 1 | 10 |
| Full compiled LINEAR retained | 0 | 0 | 0 | 0 |
| Program retained, schedule caching disabled | 1 | 1 | 0 | 0 |
| Only the uncompiled schedule retained | 1 | 0 | 1 | 10 |
| Each transition with partitioned keys | 2 | 1 | 1 | 10 |

With `SCACHE=2` and a private database, a second Python process requesting stronger checks took a disk hit and ran zero traversals. With [policy.patch](policy.patch) it missed, ran the fresh checks and populated a separate entry. A third process at that same stronger level hit disk in both versions. [Stock memory](results/stock.json) · [patched memory](results/patched.json) · [stock disk](results/stock-disk.json) · [patched disk](results/patched-disk.json)

This is a reproducible loss of verification coverage if the contract is that a request must meet at least its selected policy. It does not establish a wrong result or an out-of-bounds access. An entry into `validate_index` can immediately succeed when checks are off or the case is exempt. The map needed no solver calls. The patch covers these traversal paths. Interned UOps can separately bypass construction checks at `SPEC>1`. A program traversal checks a lowered sink before final emission, so even complete traversal coverage leaves later transformations to verify.

**Proposed upstream change.** First agree on the cache contract and test a weak request, a stronger request and a repeat. Exact key partitioning is simple and can duplicate artifacts and key fields. A later alternative is to retain which obligations were actually discharged for the exact artifact and check only missing ones. Until that machinery exists, rebuild when a prerequisite graph is unavailable. Neither a successful compilation nor an early return from an exempt check is a bounds proof.

## Where compilation time went

Median milliseconds per block of six workloads from the [instrumented run](results/stages.json). These timers are inclusive. In particular, the backend is inside linearize/render and the individual rewrites are inside kernel lowering. The medians come from different distributions and should not be added.

| Measured region | Baseline ms |
|---|---:|
| Full `Tensor.compile` | 1,919.91 |
| Scheduling through `create_linear` | 140.55 |
| Kernel lowering through `full_rewrite_to_sink` | 1,172.23 |
| ↳ `devectorize2` | 255.76 |
| ↳ Early symbolic | 115.45 |
| ↳ Lower all index dtypes | 89.05 |
| ↳ Extra symbolic | 73.22 |
| ↳ Coalescing | 51.16 |
| ↳ `apply_opts` | 42.46 |
| Linearize/render | 465.24 |
| ↳ Backend `compile_cached` | 322.55 |

### Reuse inside one scheduler

[stages.py](stages.py) retains only the last AST per scheduler. It checks identity on access, discards all five answers on a change and returns fresh containers so a consumer cannot corrupt the next answer. In a separate run the probe restored the original getters and recomputed every cache hit. The 566 comparisons covered ranges (212), full shape (176), reduction ranges (137), reductions (21) and buffers (20). The smaller hit count compared with the profile is expected because a successful outer lookup avoids nested calls.

| Interval measured | Stock median | Reuse median | Paired result and 95% interval |
|---|---:|---:|---|
| `apply_opts` | 42.46 ms | 24.56 ms | **35.4% less time** (17.3% to 51.0% less) |
| Whole compile | 1,919.91 ms | 1,815.89 ms | Inconclusive, 0.3% less (10.3% less to 2.3% more) |

The medians above summarize each arm independently. The paired result uses the median of twelve within-block percent changes. This is why dividing the displayed medians gives a different number. Even eliminating this entire stage would have a small effect on these runs. Try the same technique on kernels with many optimization choices before adding a standing cost.

### Reuse across symbolic passes

[prefix.py](prefix.py) checks the exact ordered UPat and callback identities at the front of nine matchers. The reusable prefix is either `symbolic_simple` (79 entries) or `symbolic` (125). For arithmetic, cast and bitcast nodes, failure of the complete matcher records that its leading rules produced no rewrite. A subsequent visit to the same node in that kernel can skip only the known prefix. The remaining rules always run. This assumes deterministic, effect-free prefix behavior under unchanged relevant context. It does not authorize reuse of arbitrary Python callbacks.

* 1,512 of 5,188 eligible visits skipped a prefix (29.1%). The largest per-kernel table held 1,375 entries.
* 660 skips went from final symbolic to early decompositions, 236 from final symbolic to late decompositions and 311 from early to extra symbolic.
* **106 of the skipped visits still rewrote the node in a later rule.** Skipping the entire matcher would have missed those opportunities. The final rewrite starts with `pm_commit_weak`, so it was excluded.
* Shadow execution replayed each omitted prefix with zero disagreements. The [interpreted UPat run](results/interpreted.json) reproduced the same counts. Timings use compiled UPat only.

| Workload | Baseline compile ms | Baseline warm run µs | Paired compile time with prefix reuse | 95% change interval |
|---|---:|---:|---|---:|
| Broadcast map | 148.64 | 69.75 | Inconclusive | −13.3% to +4.2% |
| Masked window reduction | 97.83 | 65.29 | Inconclusive | −15.8% to +16.3% |
| Softmax | 219.47 | 815.29 | Inconclusive | −6.5% to +5.5% |
| Matrix multiply | 327.62 | 191.76 | Inconclusive | −14.5% to +11.8% |
| Symbolic reduction | 90.53 | 75.22 | **4.5% more time** | +2.6% to +15.6% |
| Padded convolution | 713.64 | 131.18 | Inconclusive | −7.9% to +6.5% |
| Six-case block | 1,566.71 | 1,532.87 | Inconclusive, 0.02% less | −6.4% to +5.4% |

[Paired rows and shadow observations](results/bench.json) come from the separate run without stage timers. Negative percentages mean less time with reuse. The per-workload observations are exploratory, with no multiple-comparison adjustment. The general side table costs a lookup and dispatch and leaves graph traversal intact. The data give no case for deploying it.

## A proof that changes emitted code

The existing [divisibility helper](../../tinygrad/uop/ops.py#L1031) can construct a quotient for constants, additions and products. A conditional with two aligned branches can also guarantee divisibility. Coalescing only needs the yes/no answer.

For an integer width `w > 0`, if `w` divides each of `a`, `b` and `d`, it divides `WHERE(c, a, b) + d`. Selecting either branch gives the sum of two multiples of `w`. [alignment.patch](alignment.patch) takes the GCD of the two known factors once per eligible group and combines it with the current displacement. It falls back to the existing check when the proof is insufficient. It is limited to ungated grouped loads with weak integer conditional roots, excludes invalid subexpressions and requires bounded nonnegative offsets. Existing grouping constraints remain in force.

[alignment.smt2](alignment.smt2) was checked independently with Z3 4.13.3.0. Both counterexample searches were unsatisfiable. Three deliberately weakened claims were satisfiable. [Solver output](results/smt.json)

1. For widths 2, 4 and 8 the divisibility implication holds for either branch under the stated premises.
2. The controlled kernel reads four elements starting at `r < n//2 ? 4*r : 4*(2*n-1-r)` and writes four starting at `4*r`. For every `0 <= r < n`, lane 0 through 3 and `1 <= n <= 268435455`, these are in bounds for input length `8*n` and output length `4*n`. The input start is divisible by four.
3. An unaligned alternative branch breaks the first claim. So does a displacement of one. A buffer of five elements permits a scalar access at four but a four-lane access starting there escapes.

The solver models integer arithmetic. It assumes accurate factor information and proves neither its extraction from Python nor machine-level address alignment, alias safety, target arithmetic, or the semantics of the whole compiler. The implementation still depends on tinygrad's existing memory and lowering rules. Its added scan of the backward slice and temporary list have unmeasured costs.

| Target | Stock | With the proof | What was measured |
|---|---|---|---|
| CPU LLVM | 4 scalar loads | 1 four-float load | Each of three pairs had identical 704-byte binaries |
| CUDA PTX, sm_80 | 4 `ld.global.f32` | 1 `ld.global.v4.f32` | Rendered offline |
| AMD LLVM, gfx1100 | 4 `load float` | 1 `load <4 x float>` | Rendered offline |

[CPU controls and timings](results/alignment.json) · [Device source and ordinary kernel comparison](results/offline.json)

The lane controls produced one group of four for aligned branches, two groups of two with a branch offset of two and four scalars for the odd-offset, volatile and masked cases. CPU outputs matched NumPy at 4,096, 65,536 and 1,048,576 groups. All three 32-block runtime intervals included zero. Treat timing differences between identical binaries as noise. On the ordinary six initial workloads, comparing both coalescers on exactly the same input changed **zero of eight** CPU kernel graph keys. There was no GPU execution, assembly inspection or bandwidth measurement.

## What to do next

1. **Make the verification guarantee testable.** Submit the cache reproducer and agree on expected behavior before selecting the fix. Extend coverage to worker pools, construction checks and a deliberately failing bounds case. Never cache “skipped” as “proved”.
2. **Keep scheduler reuse small.** Start with ranges, full shape and reduction ranges. Compare against consolidating the repeated queries in their callers. Include AST changes, scheduler copies, mutable results, more kernels and optimization search. Require a measurable win at the intended scope.
3. **Target the expensive boundary.** Measure exclusive time for guard-aware simplification between lane expansion, early symbolic and extra symbolic. Try retaining an answer only for an unchanged `(guard, expression, try_simplex)` in the same arithmetic context. Shadow every reuse. Drop it at weak integer lowering unless a separate transfer proof applies. Compare that with avoiding scalar expansion when a legal contiguous vector is already known. The 255.76 ms figure covers all of `devectorize2`, so it is not an estimate of recoverable time.
4. **Require evidence at each layer.** For a real vectorization candidate, capture a workload where it fires, validate values, check the final target instructions and measure synchronized runtime and compiler cost. For correctness, attach an independent local obligation to each changed rewrite and track unverified transitions through lowering, code emission and linking. This audit supplies two such arithmetic proofs and empirical equivalence checks. It does not establish end-to-end compiler correctness.

## Reproduction

The recorded run used CPython 3.11.18, NumPy 2.4.6, Debian 13, Intel Xeon Platinum 8573C, the CPU LLVM renderer and one compiler worker. Timed processes had affinity to logical CPU 3. Use an allowed CPU on your machine. The scripts are outside the tinygrad package and use no additional runtime dependency. Use the fork with its normal Python and CPU LLVM environment. Z3 is optional for replaying the separate arithmetic checks.

```bash
# From the repository root, in a Python 3.11 environment
export PYTHONPATH="$PWD" DEV=CPU:LLVM PARALLEL=0 CCACHE=0 SCACHE=0 CACHELEVEL=0
export SPEC=1 CHECK_OOB=0 BEAM=0 PYTHONHASHSEED=0 UPAT_COMPILE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
dir=extra/compiler_audit
tmp=$(mktemp -d)
python3.11 "$dir/facts.py" > "$tmp/facts.json"
taskset -c 3 python3.11 "$dir/bench.py" 12 > "$tmp/bench.json"
taskset -c 3 python3.11 "$dir/stages.py" 12 > "$tmp/stages.json"
UPAT_COMPILE=0 python3.11 "$dir/bench.py" 0 > "$tmp/interpreted.json"

# Compare each patch independently in disposable copies
for name in policy alignment; do
  mkdir "$tmp/$name"
  cp -R tinygrad "$tmp/$name/"
  (cd "$tmp/$name" && git apply "$PYTHONPATH/$dir/$name.patch")
done
python3.11 "$dir/policy.py" > "$tmp/stock.json"
python3.11 "$dir/policy.py" --disk > "$tmp/stock-disk.json"
PYTHONPATH="$tmp/policy" python3.11 "$dir/policy.py" --expect-partition > "$tmp/patched.json"
PYTHONPATH="$tmp/policy" python3.11 "$dir/policy.py" --expect-partition --disk > "$tmp/patched-disk.json"
alt="$tmp/alignment/tinygrad/codegen/late/coalesce.py"
taskset -c 3 python3.11 "$dir/alignment.py" "$alt" > "$tmp/alignment.json"
python3.11 "$dir/alignment.py" "$alt" --offline > "$tmp/offline.json"
z3 "$dir/alignment.smt2"  # expected unsat, unsat, sat, sat, sat
```

[Input construction and NumPy oracles](cases.py) use seeded float32 multiples of 1/8 and exact comparison except softmax (relative tolerance 1e-5 and absolute tolerance 1e-7). There is one warmup size followed by 12 timed sizes. Row count is `64 + 8*i` and convolution height is `16 + i`. The order rotates across blocks and each workload alternates which implementation runs first. Each arm gets new tensor inputs and a fresh export, with the same data and shape within the pair. Process state, lazy matchers and UOp interning stay warm. Schedule and compiler caches are disabled and the in-memory program dictionary cleared. The profile, shadow checks and paired runs are separate.

Both timing experiments independently compared 72 pairs. Each pair matched source and binary hashes and both outputs passed the oracle. The prefix experiment also measures export, link and warm synchronized execution through `run_linear(wait=True)`, including dispatch. Its run samples are medians of five batches of 12 calls. The scheduler experiment instruments nested regions on both arms. Compare arms within the same experiment. The 95% intervals resample complete paired blocks 10,000 times with a fixed seed and use median percent time changes. They describe this small workload and host sample. They cannot establish general speedups across other shapes, training workloads, machines, GPU backends, parallel workers or BEAM.

Additional validation in independent patched copies used `python3.11 -m pytest -q -n12` with caching enabled. The two schedule-cache files (`test/null/test_schedule_cache.py`, `test/runtime/test_schedule_cache.py`) had 11 passes with the policy patch. The alignment patch ran `test/null/test_uops.py`, `test/null/test_postrange.py` and `test/runtime/test_custom_kernel.py` with 179 passes, 16 skips and one expected failure. These are focused checks. The entire upstream suite was not run.
