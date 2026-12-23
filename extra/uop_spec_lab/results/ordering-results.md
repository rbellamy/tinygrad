# AFTER and BARRIER on fresh graphs

We reproduced a dropped store during call inlining and a missing workgroup barrier during local memory lowering. Each has a [standalone regression and patch](../upstream/README.md#after-and-barrier). Both fixes are independent of the generator. The lab checkout keeps tinygrad unchanged.

## What the specifications say

Both [AFTER](../spec/after.tspec) and [BARRIER](../spec/barrier.tspec) start with the same imports.

```text
import "types.tdecl";
import "ordering.tdecl";
```

The [shared declarations](../spec/types.tdecl) provide `DType`, `Bool` and `void_type()`. The [ordering declarations](../spec/ordering.tdecl) introduce a general `Node` for existing UOps and a typed sequence `Node*`. A dependency might be a store, a range, a control node or a value. An effect can have no shape. The lab uses Python and tinygrad primitives for these queries. It creates no parallel graph representation.

| Property | AFTER | BARRIER |
|---|---|---|
| Sources | First source supplies the value. Remaining sources are dependencies. | Every source is a dependency, including the empty sequence. |
| Result | Forward the first source's dtype and optional shape. | Void, with no shape. |
| Ended ranges | Concatenate dependency ranges in order. Exclude the forwarded value. | Concatenate every source's ended ranges in order. |
| Scope | No synchronization implied by the edge alone. | In local-memory lowering, default denotes a workgroup barrier. The system form is a fence. Scope lives in `arg`. |

For example, `AFTER(x, SINK(store_x), store_y)` has two dependency edges. Inlining the output resolves the first one. The tail must still reach the returned value. In the [generated matcher](../generated/after_verified.py), `inline_output` reuses tinygrad's existing unique-store lookup. An ambiguous return remains unchanged. The symbolic cleanup rule retains effects, loads, ranges and other specified boundaries, preserves a reduction's ended body and eliminates repeated dependency nodes in first-occurrence order.

The [generated barrier module](../generated/barrier_verified.py) supplies two insertion rules. A local AFTER needs synchronization when at least one incoming dependency path reaches a local store without crossing a workgroup barrier. A system fence stays on that path. An END or BACKEDGE needs synchronization when a repeating loop writes local storage that the body reads and the body lacks a final workgroup barrier. The loop rule follows tinygrad's existing conservative buffer and range analysis. It does not prove arbitrary aliasing, lane uniformity or race freedom.

The [lowerer](../ordering.py) accepts the supported equations and premises. The [host primitives](../ordering_ops.py) implement graph queries and transformations. Proof mutations test that changing a scope, losing a dependency, dropping a premise or moving a rule to the wrong pass fails generation. The [installer](../ordering_lab.py) replaces the relevant hooks in disposable packages. Tinygrad still compiles and dispatches matcher predicates. After generation there is no runtime import of the grammar, declaration files or generator.

## Execution and rendering evidence

The [trace](ordering-trace.json) records the original compiler, a handwritten build with both small fixes, the generated pair, and a fourth integration build with all 13 lab specifications. Both PYTHON and CPU LLVM executed the inlining witness. Both produced a stale second buffer on stock tinygrad and the correct value in all three other builds.

| Witness | Handwritten | Fixed and generated |
|---|---|---|
| Two direct stores | 7, 5 | 7, 5 |
| Return store inside a SINK, second store outside | 7, 0 | 7, 5 |
| Cross-lane read after system fence | Fence | Fence, group barrier |
| Repeating loop with a system fence at each boundary | Fence, fence | Fence, group barrier, fence, group barrier |

Each lane stores to its own slot and reads the next lane's slot. The loop also needs protection before a new iteration overwrites the slot. We varied the first boundary across implicit, explicit group, and system forms. We tested a straight-line kernel and three loop-end forms. Each of the 12 kernels was lowered and rendered for both PTX sm_80 and AMD LLVM gfx1100 per build and host configuration. The checks assert ordered scope sequences and actual instruction text. No GPU kernel executed. The experiment tested PTX and AMD LLVM offline. The additional CUDA C renderer was unavailable because the host lacked NVRTC.

## Fresh graph timings

[Raw observations](ordering-fresh.json) and [benchmark fixtures](../ordering_bench.py) cover the pinned lab base [7fddbdc](https://github.com/tinygrad/tinygrad/tree/7fddbdc19be8cb303b821841280d72b9785f3961). We tested the standalone regressions separately on [upstream d7cce01](https://github.com/tinygrad/tinygrad/tree/d7cce01a1796b5a0bea1888c22c3986f1e64c043). No wrong-result fixture contributed to a speed comparison.

Times are wall microseconds per graph. Negative paired changes mean lower time. Brackets give paired 95% bootstrap intervals. Absolute times are medians of per-block medians. Paired changes are medians of within-block ratios, so their signs can differ from a ratio of the displayed absolute times.

| Pass and workload | Stock µs | Fixed µs | Generated µs | Generated vs stock | Generated vs fixed |
|---|---:|---:|---:|---:|---:|
| AFTER direct | 74.35 | 79.36 | 64.00 | -19.1% [-27.7, -1.2] | -3.9% [-36.4, +21.2] |
| AFTER simplify | 96.56 | 98.47 | 85.52 | -20.9% [-34.8, -6.4] | -18.1% [-31.1, +6.5] |
| AFTER inline | 34.96 | 28.75 | 27.12 | -8.1% [-45.7, +29.8] | -3.3% [-33.8, +23.5] |
| AFTER checked | 167.52 | 180.42 | 158.51 | -3.3% [-23.9, +3.3] | -14.0% [-22.5, +5.4] |
| AFTER wide | 1861.17 | 1974.45 | 1736.86 | -17.8% [-26.1, -15.5] | -21.3% [-29.2, -11.0] |
| BARRIER RAW | 128.12 | 120.79 | 86.42 | -26.8% [-37.3, -18.8] | -26.9% [-36.3, -13.9] |
| BARRIER protected | 75.91 | 72.88 | 78.68 | -10.7% [-27.9, +8.0] | -12.3% [-25.2, +9.8] |
| BARRIER loop | 336.46 | 368.23 | 350.88 | +1.6% [-6.0, +14.8] | -3.3% [-9.3, +4.3] |
| BARRIER checked | 122.90 | 128.59 | 108.95 | -9.7% [-18.3, +2.6] | -12.8% [-40.1, +1.9] |
| BARRIER wide | 3365.62 | 3416.80 | 2582.89 | -25.2% [-31.9, -20.1] | -27.0% [-32.9, -20.3] |

The strongest evidence is on 32-site graphs. Generated AFTER normalization took 17.8% less time than stock and the generated barrier pass took 25.2% less. A single unprotected local read also improved. Loop, protected-read, inlining and both verification-inclusive comparisons against stock had intervals spanning zero. These measurements cover compiler passes. They do not predict runtime kernel speed.

The generated cleanup precomputes its retention set, fast-paths an already canonical single dependency and deduplicates while collecting operands. The local write search exits at the first witness and avoids building a synthetic sink and a full topological ordering. The fixed control changes correctness only. The timing comparison therefore includes algorithmic changes. An upstream performance experiment should isolate the early-exit traversal behind the same handwritten matcher before attributing the gain to generation.

### Protocol

- CPython 3.11.18, Linux, Intel Xeon Platinum 8573C, logical CPU 3. The workers used `DEV=PYTHON`, `SPEC=1`, `UPAT_COMPILE=1`, `PYTHONHASHSEED=0` and `CHECK_OOB=0`.
- Twelve independent blocks, each with three new interpreters and all six worker orders. Each interpreter ran a warm-up outside measurement. Each timed batch used new slots and cold roots. Setup, result assertions and explicit garbage collection occurred outside timing.
- Each batch used 48 direct, simplification, inline, raw or protected graphs per case, 32 checked graphs, 24 loop graphs or three wide graphs with 32 sites each. Every result was checked by identity or by reconstructing the full expected graph after timing.
- AFTER direct leaves a sole store unchanged. Simplify deduplicates the same store under a SINK and as a direct dependency. Inline resolves one return. Checked runs `type_verify` plus simplification. Wide repeats simplification.
- BARRIER raw inserts a group barrier. Protected already has one. Loop adds the end barrier with the initial read protected. Checked verifies a protected graph before running the pass. Wide repeats raw insertion.
- We resampled paired interpreter blocks 10,000 times. The JSON includes process CPU measurements, hashes, order and batch samples. Intervals describe this host run and have no multiple-comparison adjustment.

## Reuse and verification

The [generation trace](ordering-trace.json) recorded 288 distinct generator lines per operation. Of 310 lines across the pair, 266 ran for both and 198 also ran for earlier specifications. These counts include parsing and vocabulary resolution. They measure execution overlap, not source lines saved.

The parser reached a byte-identical bootstrap fixed point. On both declaration files and 13 specifications the old and self-hosted readers agreed on 3,146 single-token deletions, with 180 identical accepted trees and 2,966 shared rejections. All 20 operation modules regenerated byte for byte. These are syntax checks. Contract mutation tests and staged compiler tests check semantics separately.

See the [reproduction commands](../README.md#after-and-barrier) and [unit and integration tests](../tests/test_ordering.py).
