"""Blind v3 mutation sites strictly disjoint from v1 and v2. Synthetic controls never enter generation."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tinygrad import UOp, dtypes
from tinygrad.uop.symbolic import lt_folding


@dataclass(frozen=True)
class Fault:
  name: str
  index: int
  change: Callable[..., UOp | None]
  positive: UOp
  negative: UOp


def suite() -> tuple[Fault, ...]:
  x = UOp.variable("v3x", -4, 5)
  y = UOp.variable("v3y", 1, 6)
  z = UOp.variable("v3z", 2, 5)
  p_nonneg = UOp.variable("v3p", 0, 5)
  p_pos = UOp.variable("v3q", 1, 5)
  p_two = UOp.variable("v3r", 2, 5)
  p_neg = UOp.variable("v3n", -4, -1)
  b0, b1 = x < 0, y < 4
  b_lo, b_hi = x < 0, x < 3
  return (
    Fault("shift/clamp-floor", 16, lambda x: x.maximum(1), p_nonneg << 0, p_pos << 0),
    Fault("mul/clamp-floor", 17, lambda x: x.maximum(2), p_nonneg * 1, p_two * 1),
    Fault("div/one-clamp-floor", 19, lambda x: x.maximum(2), p_nonneg // 1, p_two // 1),
    Fault("div/neg-one-max", 20, lambda x: x.maximum(-x), p_pos // -1, p_neg // -1),
    Fault("xor/cancel-clamp-zero", 21, lambda x, y: x.maximum(0), (x ^ y) ^ y, (p_pos ^ y) ^ y),
    Fault("bool/and-ignore-const", 24, lambda x, c: x, b0 & UOp.const(False), b0 & UOp.const(True)),
    Fault("bitwise/xor-two-stage-or", 47, lambda f, x, c1, c2: x ^ (c1 | c2), (p_nonneg ^ 3) ^ 1, (p_nonneg ^ 2) ^ 1),
    Fault("bitwise/or-two-stage-xor", 48, lambda f, x, c1, c2: x | (c1 ^ c2), (p_nonneg | 3) | 1, (p_nonneg | 2) | 1),
    Fault("bitwise/and-two-stage-drop", 49, lambda f, x, c1, c2: x & c1, (p_nonneg & 6) & 3, (p_nonneg & 2) & 6),
    Fault("bool/max-keep-rhs", 52, lambda x, y: y, b0.maximum(b1), b_lo.maximum(b_hi)),
    Fault("bool/absorb-drop-rhs", 80, lambda x, y: x, (b0.logical_not() | b1) & b0, (b_lo.logical_not() | b_hi) & b_lo),
    Fault("bool/where-ne-zero", 92, lambda gate, x: gate, b0.where(y - 2, 0).ne(0), b0.where(y, 0).ne(0)),
    Fault("select/sum-swap-arms", 98, lambda c, t, f: c.where(f, t), b0.where(y, 0) + b0.where(0, z), b0.where(y, 0) + b0.where(0, y)),
    Fault(
      "compare/lt-neg-const-flip", 107,
      lambda x, c: (r.logical_not() if (r := lt_folding(x, c.val)) is not None and c.val < 0 else r),
      (x * 2) < -3, (x * 2) < 5,
    ),
  )


def verify_disjoint() -> None:
  from test.testextra.uop_investigator.bench.faults import suite as v1_suite
  from test.testextra.uop_investigator.heldout.faults import suite as v2_suite
  used = {f.index for f in v1_suite()} | {f.index for f in v2_suite()}
  v3 = suite()
  if len({f.name for f in v3}) != len(v3) or len({f.index for f in v3}) != len(v3):
    raise ValueError("duplicate v3 fault name or site")
  overlap = used & {f.index for f in v3}
  if overlap: raise ValueError(f"v3 overlaps v1/v2 sites: {sorted(overlap)}")
  _ = dtypes.bool
