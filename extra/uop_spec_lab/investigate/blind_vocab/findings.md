# Two root-first symbolic rewrite failures

**Discovery context.** These failures appeared in the exhaustive transfer check after the blind study. The bounded blind campaigns produced no dispatch errors. The examples below use the unmodified [fork revision](https://github.com/rbellamy/tinygrad/commit/09acfba31a19ba9bf22fef0741d7fa8aab1c67af). They reproduce with UPAT_COMPILE set to either 0 or 1. Public Tensor and production workload reachability remain untested.

## Nested factors in division and remainder

The miner extracted template 32 from symbolic registration 45. The census put that multiplication shape into both operands of registration 123. Combined coordinates [114, 114] gave `(x * 3 * 4) // (y * 3 * 4)` and its MOD counterpart, with x and y independently between 4 and 15. One input per opcode raised an assertion. They are two instances of the same mechanism. A smaller reproducer uses factors of two and variables between 1 and 2.

```python
from tinygrad import UOp
from tinygrad.uop.ops import graph_rewrite
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym

x, y = (UOp.variable(name, 1, 2) for name in ("x", "y"))
a, b = x * 2 * 2, y * 2 * 2
for u in (a // b, a % b, a):
    type_verify(u, spec_tensor)
    print("children first", graph_rewrite(u, sym).render())
    try:
        print("root first", graph_rewrite(u, sym, bottom_up=True).render())
    except (AssertionError, RuntimeError) as exc:
        print(type(exc).__name__, str(exc))
```

The [GCD rule](../../../../tinygrad/uop/divandmod.py#L72) simplifies the common factor to 4. The [exact division helper](../../../../tinygrad/uop/ops.py#L1038) can cancel a constant divisor from one child of a product. Neither 2 alone is divisible by 4. The helper returns None and the rule asserts. The denominator is always positive. Children-first rewriting combines the factors and yields `x // y` and `(x % y) * 4`.

## A separate multiplication cycle

Returning None when exact division was unavailable eliminated the direct assertion. It exposed a second, independently reproducible cycle on a standalone product. The [constant grouping rule](../../../../tinygrad/uop/symbolic.py#L169) turns `(x * 3) * 4` into `x * (3 * 4)`. Before the inner product is folded, [registration 106](../../../../tinygrad/uop/symbolic.py#L317) can move a literal outward again. Root-first traversal detects a repeated node and raises an infinite-loop error. Children-first traversal computes `x * 12`.

## Candidate patch

The [isolated patch](nested-coefficients.patch) checks both exact divisions before constructing a reduced expression and immediately folds the grouped constants. The second change affects the shared associative rule, which warrants broader regression and performance testing before proposing it upstream. Production sources on the investigation branch are unchanged.

I applied these edits in a separate worktree. The original regression for DIV and MOD failed twice before the change. The first partial fix exposed the cycle. With both changes, both traversal orders returned the expected native UOps for the original and reduced multiplication, division and remainder cases. The full symbolic unit module passed in each matcher mode with 269 tests, 52 subtests and one existing expected failure, `test_variable_divmod`. Repeating the exhaustive census replaced the two direct assertion failures with declines. The remaining decision counts were unchanged. This does not establish that every graph output stayed identical.

To evaluate the patch from a separate checkout with the symbolic test dependencies installed, run

```bash
patch=extra/uop_spec_lab/investigate/blind_vocab/nested-coefficients.patch
git apply --check "$patch"
git apply "$patch"
for mode in 0 1; do
  PYTHONPATH=. UPAT_COMPILE=$mode python3.11 -m pytest -q -n12 test/null/test_uop_symbolic.py
done
```
