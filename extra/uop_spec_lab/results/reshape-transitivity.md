# RESHAPE proof derivation on fresh graphs

**Transitive proof reuse took 12.7% less time than fact reuse alone and 9.2% more time than handwritten tinygrad on fresh shared graphs.** Changing the input size and both target shapes on every iteration produced a similar result. The rule still checks both original operations, including the outer reshape that handwritten cleanup can discard before validation.

These results use CPython 3.11.18 and [rbellamy/tinygrad at 7fddbdc19be8](https://github.com/rbellamy/tinygrad/commit/7fddbdc19be8cb303b821841280d72b9785f3961). All five implementations were measured again on that base.

## Median time

| Workload | Handwritten | Independent | Local CSE | Fact reuse | Transitive |
|---|---:|---:|---:|---:|---:|
| Fresh shared graph (µs) | 55.691 | 73.754 | 71.854 | 69.692 | 61.423 |
| Changing sizes and targets (µs) | 74.540 | 92.088 | 93.209 | 89.096 | 79.298 |
| Inference + rewrite + result shape (µs) | 30.954 | 37.560 | 36.364 | 34.752 | 25.665 |
| Inference + rewrite (µs) | 20.825 | 26.853 | 25.947 | 24.803 | 25.285 |
| Inference only (µs) | 16.491 | 19.747 | 19.010 | 19.244 | 19.670 |
| Warm local rewrite (µs) | 1.040 | 3.177 | 2.712 | 1.214 | 1.345 |
| Warm shared graph (µs) | 25.532 | 29.283 | 28.657 | 26.784 | 25.929 |
| Tensor.compile (ms) | 109.649 | 111.373 | 108.293 | 109.184 | 107.323 |

CSE means common subexpression elimination. It computes the intermediate shape's integer classification once inside the rule. Fact reuse consumes results previously established during shape inference. Transitivity also derives the replacement's validity and shape.

## What changed within the same round

Negative means less time. Brackets show 95% bootstrap intervals for the median paired percentage change. Each percentage is calculated within a round and then aggregated. It can differ from dividing the two column medians above.

| Workload | Transitive vs fact reuse | Transitive vs handwritten |
|---|---:|---:|
| Fresh shared graph | -12.7% [-15.7, -8.8] | +9.2% [+5.0, +15.2] |
| Changing sizes and targets | -11.7% [-14.8, -6.4] | +9.5% [+2.2, +18.0] |
| Inference + rewrite + result shape | -26.4% [-28.4, -25.3] | -15.2% [-18.3, -13.1] |
| Inference + rewrite | +1.0% [-1.7, +4.0] | +22.5% [+15.8, +29.1] |
| Inference only | +3.0% [-0.0, +5.1] | +20.3% [+15.1, +26.0] |
| Warm local rewrite | +11.9% [+6.3, +19.7] | +28.7% [+22.7, +36.9] |
| Warm shared graph | -2.2% [-5.7, +1.8] | +2.0% [-0.7, +4.5] |
| Tensor.compile | +1.0% [-2.7, +3.2] | -2.5% [-7.6, +2.7] |

**Whether the caller needs the result shape matters.** When inference and a rewrite were followed by a read of the result shape, the new rule took 15.2% less time than handwritten tinygrad. When the replacement was returned without reading its shape, the extra work provided no clear advantage over fact reuse. An already warm local rewrite was 11.9% slower than fact reuse. The full Tensor compilation intervals include zero. This experiment establishes no end-to-end speedup.

## Where the fresh-graph savings come from

The shared sink consumes both the intermediate and the final reshape. The profile records which reshape shapes were computed by inference during cleanup.

| Implementation | Inner | Outer | Replacement |
|---|:---:|:---:|:---:|
| Handwritten | Yes | No | Yes |
| Independent, CSE, fact reuse | Yes | Yes | Yes |
| Transitive | Yes | Yes | Derived |

With both original shapes already inferred, the transitive traversal had no remaining reshape inference. The other traversals inferred the replacement. The transitive rule and handwritten code each invoke inference twice on a fresh shared graph, on different nodes. Their timing difference includes the cost of the generated inference hook, evidence handling and rule implementation. These measurements do not isolate those costs.

## The derivation

For `RESHAPE(RESHAPE(x, a), b)`, the inner guard proves `product(x.shape) == product(a)`. The outer guard proves `product(a) == product(b)` and `all_nonnegative(b)`. The compiler combines the two equalities and copies the target bound. The operation's existing shape equation says that the result shape equals the target.

The generator instantiates the typed requirements for every guarded operation and for the replacement. It uses expression equality and a search over equality edges. This works for renamed variables, reversed equalities and longer chains. The comments in the emitted code identify which matched node and specification line supplied each premise.

```python
def rewrite_compose(root: UOp, inner1: UOp, v_x: UOp, v_b: UOp) -> UOp | None:
    if inner1.__dict__.get("_reshape_valid") is not _PROVED and not defined(inner1):
        return None
    if root.__dict__.get("_reshape_valid") is not _PROVED and not defined(root):
        return None
    # requires 2 | all_nonnegative(b) | root@2
    # requires 3 | product(x.shape) == product(b) | product(x.shape) ==[inner1@3] product(a) ==[root@3] product(b)
    if not (root.src[0] is inner1 and inner1.src[0] is v_x and root.src[1] is v_b):
        return None
    result = root.replace(src=(v_x, v_b))
    if "_shape" not in (cache := result.__dict__):
        # Same target. All declared constraints follow from the proven chain.
        cache["_shape"] = root.shape
        cache["_reshape_valid"] = _PROVED
    return result
```

The new rule uses the verified output shape from the outer node. It checks that the source, target and intervening nodes belong to the matched chain. For a fresh replacement it writes its shape to tinygrad's private shape cache and records the current generated module's proof token. Existing cached shapes are left alone. The code depends on the tested revision's cache contract and immutable use of interned UOps. A change to that contract requires review.

## Verification boundary

- Each original guard must succeed. An unresolved symbolic premise blocks the rewrite. An invalid premise raises. Evidence from a different module triggers validation.
- An extra requirement that cannot be derived, such as the tested relation between input and output ranks, forces ordinary validation of the replacement. The generator rejects missing core hypotheses and laws that change the final target or original input.
- The proof covers declared shape requirements for this operation. Dtype passthrough and logical element order are part of the adapter and the supplied law. The prototype does not automatically prove all tensor semantics, memory layout, device placement or aliasing. The evidence tokens are internal compiler state.
- The four generated strategies each passed 3,675 nested shape cases checked against an independent integer oracle, including 146 legal chains. Additional tests covered symbolic uncertainty, a zero product with unknown sign, missing and foreign evidence, guard order and cache lifetime. All five variants passed 2,343 single-shape cases each.
- All 14 focused lab tests passed. All five variants passed the 28 upstream tests in `test_export` and `test_range_movement` on CPU LLVM. The Python and CPU example returned `[[11, 12], [13, 14], [15, 16]]`. All five produced identical LLVM and native object digests for that example. The full upstream suite was outside this run.

## Measurement protocol

The [harness](../strategy_bench.py) ran 20 balanced rounds, one fresh interpreter per implementation per round, on logical CPU 3 of an Intel Xeon Platinum 8573C. It staged isolated packages without bytecode caches. Workers used `DEV=PYTHON`, `SPEC=1`, `UPAT_COMPILE=1`, disabled schedule caching and a fixed hash seed. Nine randomized batches per microbenchmark produced each process median. The table reports medians across processes. Intervals use 10,000 paired bootstrap resamples. They describe this fixture on this host.

- Fresh shared graphs use distinct six-element inputs and two previously uninferred views with fixed target operands. The input shape is already known. The changing-target case also starts with an uninferred input and new target operands, reshaping a logical vector of length `2*n` to `(n, 2)` and then `(2, n)`. It varies `n` on every call. Fixture construction and correctness checks stay outside timing.
- The inference tests use new reshapes on a known input shape. One only requests the final shape, one also rewrites, and one additionally consumes the result shape. The warm tests retain the input, replacement and sink. The fresh and warm tests use a compiled matcher.
- Each worker separately times one `Tensor.compile` call on the exported reshape chain followed by an addition. Construction, export, execution and correctness checks are outside that timer. Native LLVM validation is separate from the timing run. No GPU or tensor-throughput measurement is implied.

[Replay instructions](../README.md) · [Raw timing samples](transitive-timing.json) · [Untimed profiles](transitive-profile.json) · [Correctness traces](transitive-trace.json)
