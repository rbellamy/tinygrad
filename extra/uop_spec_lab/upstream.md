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
| EXPAND | Performance hypothesis | [Composition measurements](composition-results.md) found no clear full-compile benefit for merging nested prefixes. | Keep the optimization in the lab. Measure the cost of the proposed validation independently before making speed claims. |

The public examples above are distinct from [raw prefix cases](expand-results.md) and from the [RESHAPE transitivity experiment](reshape-transitivity.md). The generated proof system can require stronger evidence than the handwritten compiler. That alone does not establish a defect.

## Reproduce the candidate patches

Use a disposable, clean upstream checkout at the revision above. Set `LAB` to the absolute path of `extra/uop_spec_lab` in this fork. The two shape tests fail on stock before applying their respective fixes. The PERMUTE patch only adds a test.

```bash
export PYTHONPATH="$PWD" DEV=CPU:LLVM SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
export PARALLEL=0 CACHELEVEL=0 SCACHE=0 CCACHE=0 OPENBLAS_NUM_THREADS=1
git apply "$LAB/upstream-expand.diff" "$LAB/upstream-reshape.diff" "$LAB/upstream-permute.diff"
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

To replay, follow the earlier procedure on this revision and substitute `git apply "$LAB/upstream-window-args.diff" "$LAB/upstream-window-rank.diff"` for the three earlier patches. The [experiment](window-results.md) times generated verification and cleanup. The independent patches have no measured performance claim.
