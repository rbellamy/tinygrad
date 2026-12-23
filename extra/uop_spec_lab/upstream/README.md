# Upstream review for each UOp

The lab can produce small changes that work in stock tinygrad. Keep the evidence and patches here so each one can be reviewed independently of the specification compiler. A result of "no actionable change" is useful.

## For each operation

1. Pin upstream and record the lab base. Compare the specification with the public Tensor API, raw UOp construction, shape inference, structural checks, cleanup and lowering. State which layer promises the behavior.
2. Try valid, invalid and symbolically uncertain inputs. Include zero extents, shared consumers and an example where the shape alone cannot tell whether the values are correct. Reproduce surprising behavior on unmodified upstream without importing the lab.
3. Classify each observation as a public bug, diagnostic, test opportunity, internal contract question, performance hypothesis or lab limitation. Look for existing tests and open work. Record the smallest example, expected and observed results, and remaining uncertainty.
4. For a fix, run the regression test before and after. For a test of already correct behavior, show that it catches a plausible mistake. For performance, compare equivalent work on fresh graphs and measure downstream compilation or execution. Fewer nodes alone are insufficient evidence.
5. Link the smallest independent patch, the tested revision, results and next decision. Keep generated code and experimental dependencies out of these patches. Recheck the upstream head and duplicate reports before proposing a change.

## Findings

Checked against [tinygrad ca5fa0a](https://github.com/tinygrad/tinygrad/tree/ca5fa0af386f3022d5b969f1726d69bc8d379050) on CPython 3.11.18. The lab's [fork base](https://github.com/rbellamy/tinygrad/tree/7fddbdc19be8cb303b821841280d72b9785f3961) was nine commits behind. All three patches apply independently to either revision. None changes the compiler until applied.

| UOp | Classification | Evidence on stock tinygrad | Disposition |
| --- | --- | --- | --- |
| EXPAND | Public shape bug | `Tensor.empty(3).expand(-2, 3).shape` returns `(-2, 3)` even with `SPEC=3`. A symbolic interval from −4 to −2 also gets through. | [Reject provably negative prefixes](upstream-expand.diff) after the public API resolves `-1` and `None`. Preserve zero and allow an unknown sign under the existing symbolic policy. |
| RESHAPE | Public inference and diagnostic | `Tensor.empty(0).reshape(0, -1)` raises `ZeroDivisionError`. With a symbolic positive `n`, `reshape(n, 0, -1)` instead inferred 1 for the missing dimension. Any size satisfies the zero-product equation. A nonempty source cannot satisfy it. | [Reject a provably zero divisor](upstream-reshape.diff) with a proposed `ValueError`. Keep `Tensor.empty(0).reshape(-1, 3)` valid. The guard allows divisors whose sign and zero status remain unknown. |
| PERMUTE | Regression test | On `(2, 2, 2)` both composition orders preserve shape. Applying `(2, 0, 1)` then `(2, 1, 0)` gives `(1, 0, 2)`. Reversing the composition gives `(0, 2, 1)`. | [Check the actual axis order and inverse cancellation](upstream-permute.diff). Stock passes. Deliberately reversing the lookup in `mop_cleanup` fails the first assertion. |
| RESHAPE | Internal contract | Raw `(6,) → (4,) → (3, 2)` fails under ordinary traversal. The local matcher and `bottom_up=True` can discard the invalid intermediate first. | Keep the distinction between validity of the input graph and legality of the rewrite. Find a valid public path before adding checks to a hot matcher. |
| PERMUTE | Internal contract | The structural rule accepts an order of `(0, 1)` for a rank-three input. Shape inference rejects it. | Establish whether structural verification should force input shape inference. The public API already checks rank. |
| EXPAND | Performance hypothesis | [Composition measurements](../results/composition-results.md) found no clear full-compile benefit for merging nested prefixes. | Keep the optimization in the lab. Measure the cost of the proposed validation independently before making speed claims. |

The public examples above are distinct from [raw prefix cases](../results/expand-results.md) and from the [RESHAPE transitivity experiment](../results/reshape-transitivity.md). The generated proof system can require stronger evidence than the handwritten compiler. That alone does not establish a defect.

## Reproduce the candidate patches

Use a disposable, clean upstream checkout at the revision above. Set `LAB` to the absolute path of `extra/uop_spec_lab` in this fork. The two shape tests fail on stock before applying their respective fixes. The PERMUTE patch only adds a test.

```bash
export PYTHONPATH="$PWD" DEV=CPU:LLVM SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
export PARALLEL=0 CACHELEVEL=0 SCACHE=0 CCACHE=0 OPENBLAS_NUM_THREADS=1
git apply "$LAB/upstream/upstream-expand.diff" "$LAB/upstream/upstream-reshape.diff" "$LAB/upstream/upstream-permute.diff"
python3.11 -m pytest -q -n12 test/null/test_symbolic_tensor.py test/null/test_uop_graph.py \
  test/runtime/test_range_movement.py test/null/test_pattern_matcher.py test/runtime/test_export.py
```

For a single candidate use only its patch. To reproduce a failure, first apply only the test with `git apply --include='test/*'` and the patch path, then apply the remaining change with `git apply --include='tinygrad/*'` and the same path. Each patch separately passed 140 tests. All three together passed 142 tests and 15 subtests. Each run had one skip and seven expected failures. Ruff passed on the four changed source and test files. The combined package passed mypy. These are focused suites. No model or end-to-end performance measurement was made for these patches.

## Reproduce the internal observations

Run the following with `DEV=PYTHON SPEC=1 PYTHONPATH="$PWD" python3.11 -B -S` from the upstream checkout. Both observations use deliberately malformed graphs.

```python
from tinygrad import UOp, dtypes
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.ops import Ops, graph_rewrite, shape_to_shape_arg
from tinygrad.uop.spec import spec_tensor

def raw(op: Ops, src: UOp, *dims: int) -> UOp:
    return UOp(op, (src, shape_to_shape_arg(dims)))

x = UOp.param(31, dtypes.int, (6,))
r = raw(Ops.RESHAPE, raw(Ops.RESHAPE, x, 4), 3, 2)
for order in (False, True):
    try:
        print("bottom_up", order, graph_rewrite(r, mop_cleanup, bottom_up=order).shape)
    except ValueError as error:
        print("bottom_up", order, error)

p = raw(Ops.PERMUTE, UOp.param(32, dtypes.int, (2, 3, 4)), 0, 1)
print("structural match", spec_tensor.rewrite(p))
try:
    print(p.shape)
except ValueError as error:
    print(error)
```

## PAD and SHRINK

These two independent proposals target [tinygrad 3020240](https://github.com/tinygrad/tinygrad/tree/3020240a7ba8b173c5d1969408bb9372881ba08f). Both also apply to the lab base. Neither uses the lab at runtime.

| Layer | Reproducer and stock behavior | Proposed change |
| --- | --- | --- |
| Public axis pairs | For `x = Tensor.empty(4)`, `x.pad(((1, 2, 3),))` returns shape `(7,)` and `x.shrink(((1, 2, 3),))` returns `(1,)`. Both discard the last item. A one-item pair raises `IndexError`. | [Unpack each supplied pair](upstream-window-args.diff) in one conversion helper. Python raises `ValueError` for either wrong length. Preserve `None` and the distinct meanings of the second item. |
| Raw UOp inference | For a four-element input, offsets `(1, 99)` and size `(6,)` produce a PAD of size six. A SHRINK with the same offsets and size `(2,)` produces size two. Reversing which operand has an extra axis also loses data. The structural rule already rejects these cases, but a shape read can precede it. | [Use strict zip in UOp.marg](upstream-window-rank.diff). This is the smaller change. It closes the truncation path without adding a separate pass. |

The first regression test failed on stock with two missing rejections and two index errors. The second failed for all four combinations. Each patch separately passed 140 tests in the five focused suites above. Together they passed 141, with one skip and seven expected failures. The raw test disables construction-time checks locally to isolate inference. It makes no claim about valid Tensor programs producing malformed raw operands.

To replay, follow the earlier procedure on this revision and substitute `git apply "$LAB/upstream/upstream-window-args.diff" "$LAB/upstream/upstream-window-rank.diff"` for the three earlier patches. The [experiment](../results/window-results.md) times generated verification and cleanup. The independent patches have no measured performance claim.

## STACK and INDEX

Checked the two patches independently against [upstream d7cce01](https://github.com/tinygrad/tinygrad/tree/d7cce01a1796b5a0bea1888c22c3986f1e64c043). The test tree was materialized from the fork base and the upstream file changes, checking each changed blob and the resulting Git tree. Both patches apply to the fork base as well. Neither needs a generator, grammar or extra runtime package. [Execution traces](../results/lanes-trace.json) and [paired timings](../results/lanes-results.md) are separate.

### Selecting a weak operand can lose its width

**Reproducible arithmetic discrepancy on verifier-accepted UOps.** The shared spec permits weak operands in a promoted STACK. The eager index shortcut and constant-index cleanup returned the original operand. Selecting a weak lane could therefore undo the promotion. Both the original graph and the wrong replacement passed tensor verification.

The following uses the raw constructor to avoid normalization by the ordinary stack helper. The final cast makes the intermediate arithmetic visible.

```python
from tinygrad import Tensor, UOp, dtypes
from tinygrad.uop import Ops
from tinygrad.uop.spec import spec_tensor, type_verify

x, y = UOp.const(255), UOp.const(0, dtypes.uint8)
for s in (UOp(Ops.STACK, (x, y)), x.stack(y)):
    i = UOp(Ops.INDEX, (s, UOp.const(0)))
    expr = (i + UOp.const(1)).cast(dtypes.int)
    type_verify(expr, spec_tensor)
    print(Tensor(expr).item())
```

| Arithmetic before widening to int32 | Raw on stock | Normalized on stock | Raw with fix | Raw with generated rules |
| --- | ---: | ---: | ---: | ---: |
| uint8, 255 + 1 | 256 | 0 | 0 | 0 |
| float16, 2048 + 1 | 2049 | 2048 | 2048 | 2048 |

The CPU LLVM run evaluated Tensor expressions starting from raw UOps. Constant folding can account for the results. The ordinary stack helper normalizes operands before selection. These tests establish no failure through a public Tensor-only constructor sequence.

[Standalone branch](https://github.com/rbellamy/tinygrad/tree/fix/stack-index-dtype) · [Patch](upstream-stack-index.diff)

Both shortcuts now use a common selector. It checks the declared dtype directly where available, otherwise uses the operand dtype. A weak operand gets the STACK dtype when needed. The patch leaves strong and Invalid operands alone. The first generic implementation paid to infer each selected parameter dtype. The optimized version avoids that recursive work. The timing comparison exercised homogeneous integer parameters. Measure mixed expressions before claiming a general performance result.

### Rebuilding an image can lose its access dtype

**Reproducible graph discrepancy.** A half image with shape (2, 3, 4) has float32 indexed rows. Rebuilding it in order via STACK gives a float32 tensor with the same shape. Stock cleanup returns the float16 source. Both forms pass tensor verification. The generated guard keeps the original graph. The [independent patch](upstream-stack-rebuild.diff) checks access dtype, complete leading extent and integer order. It still folds a float32 image back to its source. This was tested at graph level. No GPU run or public API failure is claimed, and the patch itself was excluded from the timings.

### Reproduction and scope

Each added regression failed on unmodified upstream and passed with its corresponding patch. Each patched tree independently passed 445 tests and 50 subtests with nine expected failures across the following focused suites. The two patches also passed the four TestGraphRewriteConst tests when applied together. The Python test environment included NumPy, pytest, pytest-xdist and z3-solver.

```bash
# In a disposable checkout of d7cce01, point LAB to the absolute path of this lab.
export PYTHONPATH="$PWD" DEV=CPU:LLVM SPEC=1 UPAT_COMPILE=1 PARALLEL=0 OPENBLAS_NUM_THREADS=1
git apply "$LAB/upstream/upstream-stack-index.diff"
# For the other patch, start from a clean checkout and apply upstream-stack-rebuild.diff.
python3.11 -m pytest -n12 -q test/null/{test_uop_graph,test_uop_symbolic,test_dtype_weak,test_uop_vmin_vmax,test_indexing}.py \
  test/runtime/{test_range_movement,test_export}.py
```

The GitHub search for STACK, INDEX, weak promotion and stack_lane returned no matching issues or PRs in the queries tried. Recheck before submitting. Start with the weak-lane correction because both the wrong values and the fix can be demonstrated without GPU hardware.

## CAST and BITCAST

I tested the two [regressions and handwritten fixes](upstream-conversions.diff) on an isolated copy of [upstream d7cce01](https://github.com/tinygrad/tinygrad/tree/d7cce01a1796b5a0bea1888c22c3986f1e64c043) with CPython 3.11.18. The touched files match the [timing base](https://github.com/rbellamy/tinygrad/tree/7fddbdc19be8cb303b821841280d72b9785f3961). Both new tests failed before applying the code changes. The seven suites below passed with the handwritten patch. The generated integration on the timing base passed the same tests. Each run had 446 passes, 9 expected failures and 50 passing subtests. No open issue or pull request surfaced in searches for “sym_simple” with “cast”, “bitcast” with “shape”, or “cast” with “rounding”. Search coverage is incomplete.

### CAST can skip the intermediate conversion

The committed-constant rule in [symbolic.py](../../../tinygrad/uop/symbolic.py) can see both CASTs before simplifying the inner one. With `graph_rewrite(root, sym_simple, bottom_up=True)`, a raw 257 converted through uint8 to int32 produced 257. Applying the intermediate dtype first produces 1. Float16 rounding of 2049.0 and conversion of 1.5 through int32 also distinguished the two orders. The default traversal already returned the expected results. This is a reproducible order-dependent simplifier defect. I would propose the small CAST fix and its regression test first. No incorrect public Tensor result was demonstrated.

### BITCAST can discard an intermediate layout

For a three-byte uint8 parameter, converting through uint32 and back cannot preserve a valid intermediate shape. The structural verifier accepts the graph. Asking for its shape raises an unsupported-size error. The unguarded simplifier returns the original input, eliminating the evidence of the error. Scalars have the same issue. A symbolic length in 1 through 8 gives no proof of divisibility, so the proposed rule keeps the chain. Four bytes fold correctly. The patch also conservatively retains a boolean intermediate.

This is a contract question for upstream. If the pass assumes every layout was validated first, the fix may belong at an earlier validation boundary. The current test demonstrates that structural verification alone supplies no such guarantee. The [lab measurements](../results/casts-results.md) quantify the cost of adding checks in the fold. Keep this discussion separate from the CAST correction.

### Run the regressions

Run from a disposable checkout at either revision with tinygrad test dependencies including Z3 and CPU LLVM. Set `PATCH` to the absolute path of [upstream-conversions.diff](upstream-conversions.diff).

```bash
export PYTHONPATH="$PWD" DEV=CPU:LLVM PARALLEL=0 SPEC=1 UPAT_COMPILE=1
git apply --include='test/*' "$PATCH"
python3.11 -m pytest -q -n12 test/null/test_uop_symbolic.py -k 'committed_cast or bitcast_layout'
git apply --include='tinygrad/*' "$PATCH"
python3.11 -m pytest -q -n12 test/null/{test_uop_graph,test_uop_symbolic,test_dtype_weak,test_uop_vmin_vmax,test_indexing}.py test/runtime/{test_range_movement,test_export}.py
```

## LOAD and STORE

The two small [STORE changes](upstream-access.diff) and the [LOAD fallback check](upstream-load-fallback.diff) apply to [tinygrad d7cce01](https://github.com/tinygrad/tinygrad/tree/d7cce01a1796b5a0bea1888c22c3986f1e64c043) and the [benchmark base](https://github.com/rbellamy/tinygrad/tree/7fddbdc19be8cb303b821841280d72b9785f3961). Both patches use stock tinygrad alone. The three regressions were tested in a disposable upstream source tree on Python 3.11.18. No open issue or pull request surfaced in searches pairing “volatile” with “load” or “store”, “gated” with “fallback”, and “store” with “coordinate” and “index”. This search cannot rule out duplicates.

### First choice for upstream, observable volatile accesses

The symbolic simplifier turns `STORE(i, LOAD(i))` into a no-op. That is ordinarily useful. A volatile read or write is observable even when it transfers the same value. With a volatile parameter and an independent ordinary output, stock CPU LLVM emitted only the independent STORE. With the guard in place, the IR has one volatile load, one volatile store and the independent store. The ordinary self-copy still disappears. [The test driver](../access_check.py) captures the emitted instructions in the [trace](../results/access-trace.json). It uses host storage and never performs device I/O.

The two conditional versions of the fold can remove the same read. Check the underlying PARAM or REFPARAM through `buf_uop` before all three rewrites. The [LLVM renderer](../../../tinygrad/renderer/llvmir.py) already checks this flag. I would move that predicate to a common UOp helper in an upstream submission to keep the definitions consistent. Keep the existing nonvolatile emergent-fold tests and add the volatile cases including AFTER. This addresses the identified folds only. Other optimizations can also change observable accesses.

### STORE can lose a coordinate

A (4, 5) parameter indexed at (0, 1) has a scalar target. Three conditional STORE folds rebuild the address from just the first coordinate. Running `sym` on the raw graph changed the target shape from `()` to `(5,)`. The patch keeps those folds restricted to one coordinate. It makes no assumption about how multiple gates should combine. A separate custom kernel wrote exactly two intended cells on all three configurations, so the evidence establishes an isolated symbolic-pass defect. I would submit the coordinate regression separately from the volatile case.

### LOAD can return the wrong shape

A scalar LOAD with an invalid index, a four-element fallback of the same dtype and a false gate passes the tensor verifier. The invalid-index fold then returns the four-element fallback. The proposed patch checks shape equality in structural verification and before substitution. It includes positive scalar and vector tests. The open compatibility question is whether this compiler stage should explicitly broadcast some scalar fallbacks. Exact equality is conservative and can also decline symbolically equivalent shapes. Test more vector and image backends before broadening this rule. The [timings](../results/access-results.md#measurements) show why a general shape traversal is worth avoiding.

### Reproduce the tests

Use a disposable upstream checkout, set `LAB` to the absolute path of the experiment directory and install tinygrad's test dependencies, including Z3 and CPU LLVM. The first pytest command should fail all three new tests. The patches share a target file and may be applied separately.

```bash
export PYTHONPATH="$PWD" DEV=CPU:LLVM PARALLEL=0 SPEC=1 UPAT_COMPILE=1
for patch in upstream-access upstream-load-fallback; do git apply --include='test/*' "$LAB/upstream/$patch.diff"; done
python3.11 -m pytest -q -n12 test/null/{test_uop_graph,test_uop_symbolic}.py \
  -k 'volatile_store_load or conditional_store_preserves_coordinates or gated_load_fallback_shape'
for patch in upstream-access upstream-load-fallback; do git apply --include='tinygrad/*' "$LAB/upstream/$patch.diff"; done
python3.11 -m pytest -q -n12 test/null/{test_uop_graph,test_uop_symbolic,test_uops,test_validate_oob,test_simplify_valid_idx}.py \
  test/runtime/{test_after,test_effect,test_range_movement}.py
```

## AFTER and BARRIER

We reproduced both issues against [upstream d7cce01](https://github.com/tinygrad/tinygrad/tree/d7cce01a1796b5a0bea1888c22c3986f1e64c043). The [lab comparison](../results/ordering-results.md) uses its established [7fddbdc base](https://github.com/tinygrad/tinygrad/tree/7fddbdc19be8cb303b821841280d72b9785f3961). The patches apply to both revisions. Searches of open issues and pull requests for `resolve_returned_after`, `AFTER SINK` and `system barrier` found no obvious duplicate.

### AFTER loses a trailing store

[Patch and runtime regression](upstream-after.diff) · [Upstream inliner](https://github.com/tinygrad/tinygrad/blob/d7cce01a1796b5a0bea1888c22c3986f1e64c043/tinygrad/codegen/prepare.py#L177-L180)

```python
from tinygrad import Tensor, UOp

x, y = Tensor([0]).realize().uop, Tensor([0]).realize()
out = x.after(UOp.sink(x.store(7)), y.uop.store(5))
print((Tensor(out) + 0).tolist(), y.tolist())
```

The second store is reachable before inlining. Stock returns `[7] [0]` on PYTHON and CPU LLVM. With both dependencies passed as direct stores it returns `[7] [5]`. The matcher accepts extra operands, but its callback only receives the value and the first SINK. Pass the complete AFTER to the callback and retain the tail on both the ordinary store and whole-private-output paths. Keep the existing unique-store requirement. This reproduces with a hand-built UOp graph consumed by Tensor execution. We have not established how often a high-level Tensor program creates this shape.

### BARRIER treats a fence as workgroup synchronization

[Patch and kernel regression](upstream-barrier.diff) · [Upstream insertion rules](https://github.com/tinygrad/tinygrad/blob/d7cce01a1796b5a0bea1888c22c3986f1e64c043/tinygrad/codegen/__init__.py#L255-L279)

In a four-lane local array each lane writes its slot and reads its neighbour's. A repeating loop also has to finish those reads before overwriting the array. Stock skips the workgroup barrier at either position if it sees a system fence. In the doubly fenced case PTX emits two `membar.sys` instructions and no `bar.sync`. AMD LLVM emits two sequentially consistent fences and no `s.barrier` calls. Compare [CUDA memory fences](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#memory-fence-functions) with [block synchronization](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#synchronization-functions).

Use the same test for a workgroup barrier in both insertion rules. Traverse through system fences and keep them in place. Existing group barriers remain sufficient. The patch restores one group barrier after each fence in the combined case. The evidence covers emitted instructions and IR order. It does not include a hardware race observation or a proof of barrier uniformity.

### Replay both regressions

Point `LAB` at the absolute lab directory and run in a disposable clean upstream checkout. Either patch can be tested separately by selecting its file and corresponding test. Both tests should fail after installing only the test hunks.

```bash
export DEV=CPU:LLVM PARALLEL=0 SPEC=1 UPAT_COMPILE=1
for op in after barrier; do git apply --include='test/*' "$LAB/upstream/upstream-$op.diff"; done
python3.11 -m pytest -q -n12 \
  test/runtime/test_after.py::TestAfterCounterexamples::test_inline_return_keeps_other_stores \
  test/null/test_custom_kernel.py::TestCustomKernel::test_local_barrier_with_system_fence
for op in after barrier; do git apply --include='tinygrad/*' "$LAB/upstream/upstream-$op.diff"; done
python3.11 -m pytest -q -n12 test/null/test_custom_kernel.py test/runtime/{test_after,test_effect}.py
```

After both fixes the upstream run had 64 passes, 5 skips and 5 expected failures, plus 22 passing subtests. The staged generated compiler passed 593 tests with 7 skips and 14 expected failures, plus 128 passing subtests, across the same three modules and `test_uop_graph`, `test_uop_symbolic`, `test_uops`, `test_validate_oob`, `test_simplify_valid_idx` and `test_range_movement`. The two changes are review candidates. Neither changes the default compiler on this branch.
