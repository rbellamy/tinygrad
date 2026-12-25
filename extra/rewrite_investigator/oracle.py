"""Independent, bounded integer/boolean evaluation of root replacements."""
from __future__ import annotations
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops
from tinygrad.uop.uir import render_uir
from .integer import BINARY, assignments, evaluate
from .rules import Row, validated

SCALARS = set(dtypes.ints) | {dtypes.bool, dtypes.weakint}
SUPPORTED = set(BINARY) | {Ops.PARAM, Ops.CONST, Ops.CAST, Ops.WHERE}


def supported(u: UOp) -> bool:
    return u.dtype in SCALARS and all((n.op is Ops.STACK and not n.src) or
               (n.op in SUPPORTED and n.dtype in SCALARS and (n.op is not Ops.CONST or isinstance(n.arg,(int,bool)))) for n in u.toposort())


def compare(before: UOp, after: UOp | None, limit: int) -> Row:
    if after is None: return dict(status="no-replacement", assignments=0)
    if after is before: return dict(status="identity", assignments=0)
    if not limit: return dict(status="disabled", assignments=0)
    try: validated(after)
    except Exception as exc: return dict(status="invalid-output", assignments=0, reason=f"{type(exc).__name__}: {str(exc)[:200]}")
    if before.dtype != after.dtype: return dict(status="dtype-changed", assignments=0, before=str(before.dtype), after=str(after.dtype))
    if not supported(before) or not supported(after): return dict(status="unsupported", assignments=0)
    params = [n for n in before.toposort() if n.op is Ops.PARAM]
    if any(n not in params for n in after.toposort() if n.op is Ops.PARAM): return dict(status="new-parameter", assignments=0)
    count = 0
    try:
        for env in assignments(before,limit=limit):
            a,b = evaluate(before,env.copy()),evaluate(after,env.copy())
            count += 1
            if a != b:
                return dict(status="mismatch", assignments=count, values=[env[n] for n in params], expected=a, actual=b)
    except (ArithmeticError, ValueError, KeyError, TypeError) as exc:
        return dict(status="unchecked", assignments=count, reason=f"{type(exc).__name__}: {str(exc)[:160]}")
    return dict(status="equal", assignments=count)


def evidence(root: UOp, isolated: UOp | None, ordered: UOp | None, limit: int) -> Row:
    single = compare(root,isolated,limit)
    full = single if ordered is isolated else compare(root,ordered,limit)
    def render(u: UOp | None) -> str | None:
        if u is None: return None
        try: return render_uir(u,False)
        except Exception: return None
    return dict(uir=validated(root), isolated_uir=render(isolated), ordered_uir=render(ordered), isolated_check=single, ordered_check=full)
