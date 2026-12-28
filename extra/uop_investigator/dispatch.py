"""Cross-checked single-root matcher dispatch and action classification."""
from __future__ import annotations

import inspect
from typing import Any, Callable, Iterable, Literal

from tinygrad.uop.ops import Ops, PatternMatcher, UOp

from . import Row

BITWISE = {Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR}
Action = Literal["replace", "decline", "identity", "skipped", "error"]
Record = Callable[[UOp, UOp | None, UOp | None, str], Row]


def action(trace: Row, index: int) -> Action:
  statuses = {status for i, status in trace["calls"] if i == index}
  if "replace" in statuses: return "replace"
  if "identity" in statuses: return "identity"
  if statuses: return "decline"
  return "skipped"


class Trace:
  """Collect callback returns without mutating the original matcher. Cross-check against stock dispatch."""

  def __init__(self, pm: PatternMatcher, indices: Iterable[int] | None = None, ctx: Any = None):
    ids = list(range(len(pm.patterns)) if indices is None else indices)
    self.stock = pm if indices is None or ids == list(range(len(pm.patterns))) else PatternMatcher([pm.patterns[i] for i in ids])
    self.ctx = ctx
    self.calls: list[tuple[int, UOp | None]] = []
    self.last_result: UOp | None = None

    # Defaults survive native callback deconstruction, including retries on source permutations.
    def wrap(i: int, fn: Callable) -> Callable:
      has_ctx = "ctx" in inspect.signature(fn).parameters
      def counted(ctx=None, _fn=fn, _i=i, _calls=self.calls, _ctx=has_ctx, **kw):
        ret = _fn(ctx=ctx, **kw) if _ctx else _fn(**kw)
        _calls.append((_i, ret))
        return ret
      return counted

    self.traced = PatternMatcher([(p, wrap(i, fn)) for i, (p, fn) in zip(ids, self.stock.patterns)])

  def dispatch(self, root: UOp) -> Row:
    self.calls.clear()
    self.last_result = None
    try:
      ret = self.traced.rewrite(root, self.ctx)
    except Exception as traced:
      try:
        self.stock.rewrite(root, self.ctx)
      except Exception as stock:
        if type(stock) is type(traced) and str(stock) == str(traced): raise traced
        raise RuntimeError("instrumentation changed exception") from traced
      raise RuntimeError("instrumentation raised on successful stock dispatch") from traced

    if ret is not self.stock.rewrite(root, self.ctx): raise ValueError("instrumentation changed result")
    self.last_result = ret
    calls = [(i, "decline" if r is None else "identity" if r is root else "replace") for i, r in self.calls]
    return dict(calls=calls, winner=self.calls[-1][0] if ret is not None else None)


def dispatch(
  u: UOp, text: str, index: int, alone: Trace, full: Trace, record: Record | None,
) -> tuple[dict[str, Row], dict[str, str], list, Row]:
  """Run isolated and ordered dispatch for one verified root and cross-check both paths."""
  traces: dict[str, Row] = {}
  errors: dict[str, str] = {}
  for phase, trace in (("isolated", alone), ("ordered", full)):
    try:
      raw = trace.dispatch(u)
      traces[phase] = dict(action=action(raw, index), **raw)
    except Exception as exc:
      errors[phase] = f"{type(exc).__name__}: {str(exc)[:160]}"
      traces[phase] = dict(action="error", winner=None)
    if alone is full:
      traces["ordered"] = traces["isolated"]
      if errors: errors["ordered"] = errors["isolated"]
      break

  ev = record(u, alone.last_result, full.last_result, text) if record else {}
  for phase in errors:
    ev[phase + "_check"] = dict(status="dispatch-error", assignments=0)
  a, b = traces["isolated"], traces["ordered"]
  return traces, errors, [a["action"], b["action"], b["winner"]], ev
