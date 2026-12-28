# Findings

A concise summary of what this investigation found about **tinygrad** and about **the investigator tool itself**. This branch (`tools/uop-investigator-docs`) modifies **only** `extra/uop_investigator/` and `test/testextra/uop_investigator/` — zero changes to `tinygrad/` itself.

## 1. tinygrad compiler & spec observations (stock `7fddbdc19`)

| Observation | Class | Root cause | Status on stock tinygrad |
| --- | --- | --- | --- |
| `Tensor.empty(3).expand(-2, 3)` returns shape `(-2, 3)` even with `SPEC=3` (same for `Variable("neg", -4, -2)`) | Public shape bug | `Ops.EXPAND` shape handling in `tinygrad/uop/ops.py` does not reject provably negative prefixes. | **Open** (draft patch in Phase 1 `upstream-expand.diff`) |
| `Tensor.empty(0).reshape(0, -1)` raises `ZeroDivisionError`; `reshape(Variable("n",1,6), 0, -1)` infers `1` | Public inference bug | `MovementMixin.reshape` divides by `prod(new_shape)` without checking for a provably zero divisor. | **Open** (draft patch in Phase 1 `upstream-reshape.diff`) |
| `PERMUTE((2,0,1))` then `PERMUTE((2,1,0))` on `(2,2,2)` | Regression test | Equal extents conceal reversed composition in shape-only checks. Stock tinygrad is correct. | **Covered** (Phase 1 `upstream-permute.diff`) |
| `%0 = cmpeq [] []` passes `spec_tensor`, crashes `sym.rewrite` with `TypeError` (and `ValueError: min() arg is an empty sequence` in `min==max`) | Spec/matcher contract mismatch | `bare_const` matches empty `Ops.STACK` (`dtype=dtypes.void`); `fold_const_alu` calls `UOp.const(())` → `UOp.stack()` (instance method), and the `min==max` rule reads `x.vmin` on `void` operands. | **Open** (reproduced on stock tinygrad) |
| `(x*4)*0`, `(x+4)+2` (both `int8` and `weakint`) loop forever under `graph_rewrite(..., sym, bottom_up=True)` | Traversal bug | Constant-reassociation rules (`symbolic.py:316–318`) check `y.op is not Ops.CONST` without checking `x.op is not Ops.CONST`, ping-ponging with two-stage folding rules 44/45 on unsimplified children. | **Open** (reproduced on stock tinygrad) |
| `div(add(0, or(p, p)), 2)` and `(0 + x.maximum(4)) // 20` (and `% 20`) raise `ZeroDivisionError` in `fold_divmod_general`; `div(mul(m, 1), m)` raises `AssertionError` | Unsimplified-child precondition crash | `fold_divmod_general` assumes `sym_simple` removed `CONST(0)` from `ADD` and simplified `gcd` operands. Leftover `0` gives `const_factor() == 0` → `0 % 0`; unsimplified `mul(m, 1)` fails `unwrap(x.divide_exact(gcd))`. | **Open** (reproduced on stock tinygrad) |
| `v2` mutation `select/unshifted-clamp` (rule 100, `symbolic.py:299`) | Investigator generator gap | Rule matches `(a < b).where(c, a + (c - b))` with exact offset `c - b` and signed `a`. Generic correlation never constructed that shifted-arm relation; the 8 matching inputs hit the neutral `b == c` branch. | **Fixed in investigator** (`vocabulary.correlated()` now pairs comparison gate thresholds with sibling constant arms via `a + (arm - cmp)`; **20/20 on `v2`**, which is now a regression suite). |

*(All six `tinygrad/` compiler observations remain unfixed on stock `tinygrad` here by design — this branch works solely on the investigator. Local draft patches are kept off-branch.)*

## 2. What we learned about the investigator itself

- **Guard visibility (`archive/INLINE.md`):** On a 543-replay sample across 234 configurations, **244** replays actually evaluated an eligibility guard. The original named-boolean-return view (`VIZ.md`) only caught **46/244 (18.9%)** — and 4 of its 50 views were data conversions (`const_arg`), not guards. Bytecode conditional-jump tracing caught **244/244 (100%)**.
- **Both correlation and guidance earn their keep (`archive/ATTRIBUTION.md`):** At the full 128-probe budget across 310 configurations, checked unit boundaries were **0** (neither), **19** (guidance only), **27** (correlation only), and **33** (both). Each mechanism found boundaries the other missed (12 correlation-only, 4 guidance-only, 2 requiring both).
- **`v1` mutation suite saturated:** All four attribution arms — including *both disabled with 0 boundaries* — scored **16/16** on `v1`. `v1` is a regression check, not a generator ranking tool.
- **`v2` holdout now retired to regression:** After using `select/unshifted-clamp` to diagnose the missing shifted-arm relation in `correlated()`, `v2` detects **20/20** and should be treated as a regression suite.
- **Active blind `v3` holdout (`holdout_v3/v3.json`):** 14 unseen sites strictly disjoint from `v1` and `v2`, expanding to 14 opcodes (adding `AND`, `OR`, `XOR`, `SHL`, `SHR`) on fresh seeds `613`/`977`. Both `56743d472` and the refactored `4fd9498ea` scored **13/14** pooled (`613`: 13/14, `977`: 12/14), missing `compare/lt-neg-const-flip` (rule 107). Keep `v3` un-tuned as a blind holdout.
- **Investigator CLI timings are noise:** Repeated fresh-process timing comparisons of the `fuzz` CLI (5–10 s including Python imports) swung from **−23.4% to +29.2%** on identical workloads (`coverage-inline.json`), reversing direction between 3-trial and 4-pair series. They should not be used to claim speedups.
- **Historical corpus ambiguity:** 48 of the 480 target-specific graphs in `seeds/learned.json` contain distinct `PARAM` nodes with colliding names or slots. They are retained untouched for reproducibility and excluded from semantic equality credit.
- **Rule 79's 4 unresolved `v1` targets are impossible arms:** `symbolic/79` matches `UPat((ADD, MUL, MAX, CMPNE, CMPEQ, XOR, OR, AND), dtypes.weakint)`. Its `CMPEQ`/`CMPNE` combinations (× `weakint`/`int8`) cannot be constructed because comparisons always produce `dtypes.bool`, never `dtypes.weakint`.
- **Chasing line counts backfired:** Pursuing an arbitrary 30% LOC target (3,032 → 2,122 handwritten lines) drove five consolidation passes that landed at 2,299 (then 2,436 after Viz) and pushed code toward dense, hard-to-read one-liners without finding new compiler bugs.

## 3. Separate branches (not merged here)

- **`origin/faster-rewrite` (`0dab17cda`):** A small standalone `tinygrad/uop/ops.py` optimization fast-pathing `new_n.src` slicing (needs real `graph_rewrite` / model-compile benchmarks before merging).
- **`origin/fix/stack-index-dtype` (`da5bd5988`):** Separate dtype fix branch.
- **`origin/experiment/blind-corpus-transfer` (`b9e2b0492`):** Archive of the earlier 423-file `extra/uop_spec_lab` exploration and **13** Phase 1 `upstream-*.diff` drafts (3 curated in `upstream/README.md`: `expand`, `reshape`, `permute`; 10 additional drafts covering `access`, `after`, `allreduce`, `barrier`, `conversions`, `load-fallback`, `stack-index`, `stack-rebuild`, `window-args`, and `window-rank`).

## Related docs

- [README.md](README.md) — usage and glossary
- [DESIGN.md](DESIGN.md) — architecture and evaluator semantics
- [BENCHMARKS.md](../../test/testextra/uop_investigator/BENCHMARKS.md) — frozen baseline numbers and reproduction commands
- [archive/README.md](../../test/testextra/uop_investigator/archive/README.md) — full historical pass reports
