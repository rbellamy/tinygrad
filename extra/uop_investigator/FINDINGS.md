# Findings

A concise summary of what this investigation found about **tinygrad** and about **the investigator tool itself**. All compiler fixes below landed on branch `fix/uop-investigator-and-compiler` (commit `fc2f6fb02`) without touching `upstream` or `master`.

## 1. tinygrad compiler & spec findings

| Finding | Class | Root cause | Status |
| --- | --- | --- | --- |
| `Tensor.empty(3).expand(-2, 3)` returns shape `(-2, 3)` even with `SPEC=3` (same for `Variable("neg", -4, -2)`) | Public shape bug | `Ops.EXPAND` shape handling in `tinygrad/uop/ops.py` did not reject provably negative prefixes. | **Fixed** (`fc2f6fb02`) — raises `ValueError`; regression test `TestSymbolicExpand.test_expand_negative_extent`. |
| `Tensor.empty(0).reshape(0, -1)` raises `ZeroDivisionError`; `reshape(Variable("n",1,6), 0, -1)` infers `1` | Public inference bug | `MovementMixin.reshape` divided by `prod(new_shape)` without checking for a provably zero divisor. | **Fixed** (`fc2f6fb02`) — raises `ValueError`; regression test `TestSymbolicReshape.test_reshape_infer_zero_product`. |
| `PERMUTE((2,0,1))` then `PERMUTE((2,1,0))` on `(2,2,2)` | Regression test | Equal extents conceal reversed composition in shape-only checks. Stock tinygrad is correct. | **Covered** (`fc2f6fb02`) — `TestMovementOps.test_permute_composition_order`. |
| `%0 = cmpeq [] []` passes `spec_tensor`, crashes `sym.rewrite` with `TypeError` (then `ValueError: min() arg is an empty sequence`) | Spec/matcher contract mismatch | `bare_const` matched empty `Ops.STACK` (`dtype=dtypes.void`); `fold_const_alu` called `UOp.const(())` → `UOp.stack()` (instance method), and the `min==max` rule called `x.vmin` on `void` operands. | **Fixed** (`fc2f6fb02`) — `fold_const_alu` skips empty `STACK`; `min==max` skips `void` operands; `TestMovementOps.test_empty_stack_cmpeq_does_not_crash`. |
| `(x*4)*0`, `(x+4)+2` (both `int8` and `weakint`) loop forever under `graph_rewrite(..., sym, bottom_up=True)` | Traversal bug | Constant-reassociation rules (`symbolic.py:316–318`) checked `y.op is not Ops.CONST` without checking `x.op is not Ops.CONST`, ping-ponging with two-stage folding rules 44/45 when children are unsimplified. | **Fixed** (`fc2f6fb02`) — require both `x` and `y` non-`CONST`; `TestMovementOps.test_bottom_up_two_const_no_loop`. |
| `div(add(0, or(p, p)), 2)` and `(0 + x.maximum(4)) // 20` (and `% 20`) raise `ZeroDivisionError` in `fold_divmod_general`; `div(mul(m, 1), m)` raises `AssertionError` | Unsimplified-child precondition crash | `fold_divmod_general` assumed `sym_simple` removed `CONST(0)` from `ADD` and simplified `gcd` operands. Leftover `0` gave `const_factor() == 0` → `0 % 0`; unsimplified `mul(m, 1)` failed `unwrap(x.divide_exact(gcd))`. Crashed both single-root `sym.rewrite` and `graph_rewrite(..., bottom_up=True)`. | **Fixed** (`fc2f6fb02`) — guard `const_factor() == 0` and replace `unwrap` with `is not None` check (removes unused `unwrap` import); `TestMovementOps.test_div_unsimplified_zero_term_no_crash`. |
| `v2` mutation miss: `select/unshifted-clamp` (rule 100, `symbolic.py:299`) | Generator gap | Rule matches `(a < b).where(c, a + (c - b))` with exact offset `c - b` and signed `a`. Generic correlation never constructs that 3-way arithmetic invariant; the 8 matching inputs hit the `b == c` branch where the mutant is neutral. | **Open / documented** — real limitation of heuristic `correlated()` generation. |

*(The frozen `test/testextra/uop_investigator/bench/replay.py` still keeps `controls()` asserting the pre-fix `123/ZeroDivisionError` crash so the historical `v1` manifest remains byte-for-byte unchanged. `test_coverage.py` now asserts the fixed behavior directly.)*

## 2. What we learned about the investigator itself

- **Guard visibility (`archive/INLINE.md`):** On a 543-replay sample across 234 configurations, **244** replays actually evaluated an eligibility guard. The original named-boolean-return view (`VIZ.md`) only caught **46/244 (18.9%)** — and 4 of its 50 views were data conversions (`const_arg`), not guards. Bytecode conditional-jump tracing caught **244/244 (100%)**.
- **Both correlation and guidance earn their keep (`archive/ATTRIBUTION.md`):** At the full 128-probe budget across 310 configurations, checked unit boundaries were **0** (neither), **19** (guidance only), **27** (correlation only), and **33** (both). Each mechanism found boundaries the other missed (12 correlation-only, 4 guidance-only, 2 requiring both).
- **`v1` mutation suite saturated:** All four attribution arms — including *both disabled with 0 boundaries* — scored **16/16** on `v1`. `v1` is a regression check, not a generator ranking tool. The sealed `v2` holdout (`19/20`) replaced it for discrimination.
- **Investigator CLI timings are noise:** Repeated fresh-process timing comparisons of the `fuzz` CLI (5–10 s including Python imports) swung from **−23.4% to +29.2%** on identical workloads (`coverage-inline.json`), reversing direction between 3-trial and 4-pair series. They should not be used to claim speedups.
- **Historical corpus ambiguity:** 48 of the 480 target-specific graphs in `seeds/learned.json` contain distinct `PARAM` nodes with colliding names or slots. They are retained untouched for reproducibility and excluded from semantic equality credit.
- **Chasing line counts backfired:** Pursuing an arbitrary 30% LOC target (3,032 → 2,122 handwritten lines) drove five consolidation passes that landed at 2,299 (then 2,436 after Viz) and pushed code toward dense, hard-to-read one-liners without finding new compiler bugs.

## 3. Separate branches (not merged here)

- **`origin/faster-rewrite` (`0dab17cda`):** A small standalone `tinygrad/uop/ops.py` optimization fast-pathing `new_n.src` slicing (needs real `graph_rewrite` / model-compile benchmarks before merging).
- **`origin/fix/stack-index-dtype` (`da5bd5988`):** Separate dtype fix branch.
- **`origin/experiment/blind-corpus-transfer` (`b9e2b0492`):** Archive of the earlier 423-file `extra/uop_spec_lab` exploration and the remaining Phase 1 `upstream-*.diff` drafts.

## Related docs

- [README.md](README.md) — usage and glossary
- [DESIGN.md](DESIGN.md) — architecture and evaluator semantics
- [BENCHMARKS.md](../../test/testextra/uop_investigator/BENCHMARKS.md) — frozen baseline numbers and reproduction commands
- [archive/README.md](../../test/testextra/uop_investigator/archive/README.md) — full historical pass reports
