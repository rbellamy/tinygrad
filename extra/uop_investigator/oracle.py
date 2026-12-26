"""Independent, bounded integer/boolean evaluation of root replacements."""
from __future__ import annotations
from tinygrad import UOp, dtypes
from tinygrad.dtype import Invalid
from tinygrad.uop.ops import Ops, UPat
from tinygrad.uop.uir import render_uir
from .integer import BINARY, ambiguous, assignments, evaluate, parameters
from .rules import Row, validated

SCALARS = set(dtypes.ints) | {dtypes.bool, dtypes.weakint}
SUPPORTED = set(BINARY) | {Ops.PARAM, Ops.CONST, Ops.CAST, Ops.WHERE}


def supported(u: UOp) -> bool:
    return u.dtype in SCALARS and all((n.op is Ops.STACK and not n.src) or
               (n.op in SUPPORTED and n.dtype in SCALARS and (n.op is not Ops.CONST or isinstance(n.arg,(int,bool)))) for n in u.toposort())


def potentially_supported(p: UPat, op: Ops | None=None) -> bool:
    """Conservative structural exclusion, never callback/value evidence. A repeated source may be empty."""
    ops = (op,) if op is not None else p.op
    if ops is not None and not any(k in SUPPORTED or k is Ops.STACK for k in ops): return False
    if ops == (Ops.CONST,) and p.arg is Invalid: return False
    if p.is_any: return any(potentially_supported(c,op) for c in p.src[0])
    if p._in_src is None or isinstance(p._in_src,UPat): return True
    return all(potentially_supported(c) for c in p._in_src)


def compare(before: UOp, after: UOp | None, limit: int) -> Row:
    if after is None: return dict(status="no-replacement", assignments=0)
    if after is before: return dict(status="identity", assignments=0)
    if not limit: return dict(status="disabled", assignments=0)
    try: validated(after)
    except Exception as exc: return dict(status="invalid-output", assignments=0, reason=f"{type(exc).__name__}: {str(exc)[:200]}")
    if before.dtype != after.dtype: return dict(status="dtype-changed", assignments=0, before=str(before.dtype), after=str(after.dtype))
    if not supported(before) or not supported(after): return dict(status="unsupported", assignments=0)
    params = parameters(before)
    if any(n not in params for n in parameters(after)): return dict(status="new-parameter", assignments=0)
    if ambiguous(before): return dict(status="ambiguous-binding", assignments=0)
    count = 0
    reason = None
    try:
        for env in assignments(before,limit=limit):
            try: a,b = evaluate(before,env.copy()),evaluate(after,env.copy())
            except (ArithmeticError,ValueError,KeyError,TypeError) as exc:
                reason = f"{type(exc).__name__}: {str(exc)[:160]}"
                continue
            count += 1
            if a != b: return dict(status="mismatch", assignments=count, values=[env[n] for n in params], expected=a, actual=b)
    except ValueError as exc: reason = f"ValueError: {exc}"
    return dict(status="unchecked", assignments=count, reason=reason) if reason else dict(status="equal", assignments=count)


def evidence(root: UOp, isolated: UOp | None, ordered: UOp | None, limit: int=4096, *, uir: str | None=None) -> Row:
    single = compare(root,isolated,limit)
    full = single if ordered is isolated else compare(root,ordered,limit)
    def render(u: UOp | None) -> str | None:
        if u is None: return None
        try: return render_uir(u,False)
        except Exception: return None
    return dict(uir=uir if uir is not None else validated(root), isolated_uir=render(isolated), ordered_uir=render(ordered),
                isolated_check=single, ordered_check=full,
                ambiguous_binding=ambiguous(root))


def certify(u: UOp) -> str | None:
    from .guards import hazards
    reason,overflow = hazards(u,signed=True)
    if reason or not overflow: return reason
    try:
        for env in assignments(u,limit=4096): evaluate(u,env)
    except (ArithmeticError,ValueError,KeyError,TypeError): return "possible_overflow"
    return None
