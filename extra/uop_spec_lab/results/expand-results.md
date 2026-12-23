# EXPAND from the RESHAPE generator

**The generator transferred well. The new cleanup rule had a measurable cost.** Of 490 Python source lines executed while generating EXPAND, 466 also ran for RESHAPE. On fresh shared graphs with the same checks and merge, the verifier UOp backend took 6.87% more time than the handwritten control with fixed prefixes and 3.18% more with changing prefixes. Unmodified tinygrad leaves the chain intact and was substantially faster.

[Spec](../spec/expand.tspec) · [Generator](../generate.py) · [Generated UPat](../generated/expand_upat.py) · [Direct UOps](../generated/expand_uop.py) · [Verifier UOps](../generated/expand_verified.py) · [Reproduction commands](../README.md#expand)

## Why the baseline matters

The pinned [tinyspec](../../../spec/tinyspec.tex) defines EXPAND by prepending axes. The [tensor API](../../../tinygrad/mixin/movement.py) handles target-shape alignment, singleton axes, `None` and `-1` before constructing that UOp. The [indexer](../../../tinygrad/codegen/indexing.py) drops the corresponding leading indices. A prefix of `(1,)` adds an axis. Only the empty prefix is an identity.

The fork's [movement cleanup](../../../tinygrad/uop/movement.py) has no rule for nested EXPANDs. It can traverse the graph without checking either prefix or constructing a replacement. Stock shape inference also accepts negative raw prefixes. We therefore measured three distinct comparisons.

- **Stock tinygrad** gives the cost of the current behavior.
- **Stock rules with generated inference** isolate the cost of checking the prefixes while keeping the same cleanup policy. All paths use the same stock movement patterns in these rows. Generated inference still publishes evidence.
- **The [handwritten control](../expand_control.py)** implements the same new checks, composition and identity laws as the generated paths. It was written for this experiment. The three generated paths use the same bound shape hook, preventing import placement from confounding the backend comparison.

## What the proof establishes

For a source of shape `(3,)`, an inner prefix of `(2,)` and an outer prefix of `(4,)`, the final shape is `(4, 2, 3)`. The composition law in the specification is

```
EXPAND(EXPAND(x, a), b) == EXPAND(x, concat(b, a))
```

The compiler checks prefix order and input identity. Nonnegativity of both prefixes implies nonnegativity of their concatenation. The generated callback reads the axis operands directly from the matched nodes. It can reuse the original output shape and avoid validating the replacement a third time. It declines mixed nonempty prefix dtypes and unresolved premises. A new constraint such as `rank(p) <= 1` restores a third check and prevents merging two individually legal one-axis prefixes.

This is a different derivation from RESHAPE's element-count equality. EXPAND repeats the source sequence and increases rank. The proof covers declared shape obligations. The semantic laws and the private cache conventions remain trusted. Tests check the value equation, index projection and movement of a sharded axis. They do not prove arbitrary compiler passes correct.

## Reuse

We measured two different things across the Python parser, generator and verifier compiler.

| File | Prior lines retained | Executed by EXPAND | Also executed by RESHAPE |
|---|---:|---:|---:|
| grammar.py | 94 / 94 | 60 | 60 |
| generate.py | 551 / 589 | 360 | 336 |
| verification.py | 136 / 141 | 70 | 70 |
| **Total** | **781 / 824** | **490** | **466** |

The shared execution fraction is 95.1%. This is the intersection of distinct Python line numbers reached during ordinary builds across all three generated backends, after warmup. It counts a line once even when called many times. For the generator module alone the fraction is 336 / 360, or 93.3%.

Source retention is 94.8% relative to the [previous RESHAPE experiment](https://github.com/rbellamy/tinygrad/commit/e1fa6c7f783d41565648c336f81c54161cfbbe02). A line diff found 781 unchanged lines across the three files, including comments and blank lines. Their size grew from 824 to 915 lines. The execution and retention measures exclude the EBNF file, operation declarations, staging, tests, benchmark code and generated products. Neither percentage measures development effort or predicts how much a third operation would reuse.

[Measurement script](../measure_reuse.py) · [Counts](expand-reuse.json)

The parser, type checking framework, capture elimination, UPat emission, direct predicate construction, verifier rendering, ordered guards, proof tokens, cache publication and fallback mechanism serve both operations. The grammar gained `empty()`. EXPAND needed typed concatenation, sequence repetition, prefix construction and a proof about concatenating nonnegative sequences. The shape and law adapters still explicitly recognize the supported equations. Adding a third operation may require more primitive semantics and code generation.

## Fresh graph measurements

Wall times below are median microseconds per graph. Negative percentages mean less time. Percentage changes are medians of within-block ratios with 95% bootstrap intervals, so they can differ from ratios of table medians.

| Workload | Stock | UPat | Direct | Verified | Handwritten control | Verified vs stock | Verified vs control |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infer both shapes | 13.037 | 15.492 | 15.274 | 15.431 | 15.365 | +21.85% [+4.49, +26.68] | +5.37% [-3.97, +13.06] |
| Single expansion, cleanup and shape | 15.770 | 17.284 | 17.682 | 17.392 | 17.671 | +12.16% [+1.82, +16.81] | -3.03% [-8.04, +2.48] |
| Nested, cleanup only | 13.409 | 55.438 | 52.452 | 55.832 | 53.422 | +307.84% [+287.92, +333.84] | +3.72% [-1.96, +11.75] |
| Nested, cleanup and both shapes | 27.703 | 55.504 | 55.201 | 55.531 | 52.471 | +104.40% [+90.67, +107.74] | +6.87% [+0.24, +9.97] |
| Changing prefixes, cleanup and both shapes | 41.114 | 84.423 | 88.859 | 89.415 | 86.155 | +120.35% [+93.76, +138.28] | +3.18% [-2.08, +8.69] |
| Stock rules, both shapes | 28.698 | 27.152 | 27.693 | 30.211 | 29.317 | +10.26% [-3.43, +16.67] | +0.87% [-7.66, +9.91] |
| Stock rules, changing prefixes | 39.811 | 47.769 | 47.570 | 46.017 | 45.721 | +20.37% [+16.50, +23.68] | -1.87% [-7.94, +2.38] |

With stock movement rules, the verified backend took 10.26% more time for fixed prefixes and 20.37% more for changing prefixes. Only the changing-prefix interval excludes zero. With the new merge enabled, it took 104.40% and 120.35% more time than stock respectively. Those comparisons include work that stock skips.

Within the verified backend, enabling the two cleanup laws added 88.77% for fixed prefixes and 84.40% for changing prefixes relative to its own stock-rule runs. Those are paired medians of the ratios of block medians. The merge constructs a new axis operand and a new EXPAND. The intermediate must also survive for its other consumer. This fixture specifically tests that shared case.

Compared with the handwritten control doing the same checked merge, the verified backend took 6.87% more time on the fixed workload (95% interval +0.24% to +9.97%). The changing-prefix interval spans both gains and losses. The three generated approaches have no consistent winner. Given the extra work and identical compiled example, keep composition opt-in. A useful next test would select only single-consumer chains and verify a reduction in downstream work before proposing a default cleanup rule.

### CPU time

| Workload | Stock | UPat | Direct | Verified | Handwritten control | Verified vs stock | Verified vs control |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infer both shapes | 13.013 | 15.462 | 15.208 | 15.344 | 15.335 | +21.67% [+4.48, +26.19] | +4.19% [-4.36, +13.08] |
| Single expansion, cleanup and shape | 15.670 | 17.259 | 17.654 | 17.350 | 17.513 | +12.17% [+2.36, +16.81] | -3.05% [-8.07, +4.10] |
| Nested, cleanup only | 13.384 | 55.407 | 52.426 | 55.803 | 53.379 | +308.33% [+288.47, +334.50] | +3.72% [-1.98, +11.67] |
| Nested, cleanup and both shapes | 27.677 | 55.473 | 55.178 | 55.502 | 52.442 | +104.51% [+90.75, +107.07] | +6.86% [+0.24, +9.97] |
| Changing prefixes, cleanup and both shapes | 41.064 | 84.394 | 88.834 | 89.386 | 86.123 | +120.42% [+93.85, +138.37] | +3.16% [-2.08, +8.70] |
| Stock rules, both shapes | 28.674 | 27.129 | 27.664 | 30.182 | 29.293 | +10.18% [-3.90, +16.68] | +0.89% [-9.31, +9.91] |
| Stock rules, changing prefixes | 39.786 | 47.740 | 47.504 | 45.970 | 45.693 | +20.32% [+16.49, +23.68] | -1.88% [-7.95, +2.69] |

## Method

The [harness](../fresh_probe.py) staged five isolated trees on [the fork's master](https://github.com/rbellamy/tinygrad/commit/7fddbdc19be8cb303b821841280d72b9785f3961) and ran one worker at a time. Each of 16 independent blocks started five new interpreters, primed all cases and then ran ten balanced rounds. Within a block, each implementation occupied each position twice. Each batch used 160 new inputs. That gives 25,600 fresh graphs per workload per configuration. All seven workloads used different graphs. Each graph had a distinct parameter slot and both shape and proof caches were empty on the expansion nodes. Matchers were warm.

Fixed cases use a known three-element source and shared constant prefixes `(2,)` and `(5,)`. Changing cases create a new two-axis inner prefix and a new one-axis outer prefix for every input. The nested sink consumes both the outer and intermediate results. The timing excludes graph construction and assertions. The cleanup-only row defers output shape reads. The other traversal rows time reading the resulting shapes as well.

CPython 3.11.18, Xeon Platinum 8573C, logical CPU 3, DEV=PYTHON, SPEC=1, UPAT_COMPILE=1, fixed hash seed. For each metric the harness computes a median per block and resamples paired blocks 10,000 times. Intervals are per comparison and are unadjusted for multiple testing. These are host-side compiler timings on a shared host. They do not measure kernel throughput or startup.

[Raw timings, source digests and intervals](expand-fresh.json) · [Fixtures](../expand_lab.py) · [Staged integration](../integration/integration-expand.diff)

## Verification

- All five configurations ran 2,304 prefix pairs across scalar, vector, matrix and empty inputs. The generated paths and handwritten control accepted 1,764 legal pairs, rejected 540 negative-prefix pairs and preserved the shared consumer. Stock raw UOp inference accepted all 540 negative cases. The stricter validation is an explicit lab policy.
- Tests cover empty and singleton axes, malformed operands, symbolic uncertainty, missing and foreign proofs, swapped prefixes, altered constraints, public broadcasting and shape-cache reuse.
- The exported tensor example ran one composition per checked implementation, and zero in stock. It produced identical tensor data, exported graph, linear instructions, LLVM source hash and CPU object hash across all five. The matching native object gives no evidence of a runtime benefit from this rewrite for this example.
- All 30 lab tests passed. Each configuration passed 139 upstream tests with one skip and seven expected failures in the matcher, symbolic tensor, UOp graph, export and range-movement suites. The full upstream suite was outside the experiment. The original package and the staged verified package passed mypy. All six previously generated RESHAPE files reproduced byte-for-byte.

[Trace and hashes](expand-trace.json) · [Differential checks](../expand_check.py) · [Spec mutation tests](../tests/test_expand.py)
