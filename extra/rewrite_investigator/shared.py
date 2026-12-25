"""Correlated inputs for signed scalar slots. No rule numbers or callback data."""
from __future__ import annotations
import itertools
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops
from .guards import Point, Space, inadmissible
from .integer import assignments, evaluate
from .sampling import checked


def shared_inputs(space: Space) -> list[Point]:
    # Derive a correlated cancellation directly from the axis dtype, not a previous finding.
    literals = [{v.arg:k for k,v in enumerate(a.values) if v.op is Ops.CONST and type(v.arg) is int} for a in space.axes]
    points: list[Point] = []
    for j,axis in enumerate(space.axes):
        dt = axis.values[0].dtype
        if dt not in dtypes.sints: continue
        if not any(literals): continue
        p = UOp.param(20000+j,dt,(),vmin_vmax=(dt.min,dt.max))
        z = p.alu(Ops.SUB,p)
        if z not in axis.values: axis.values.append(z)
        for k,values in enumerate(literals):
            if not values: continue
            choices = []
            for t,v in enumerate(literals):
                numbers = (dt.min,dt.min+1,dt.max-1,dt.max) if t==k else (-1,1)
                choices.append([v[x] for x in numbers if x in v] if v else [0])
            choices[j] = [axis.values.index(z)]
            points.extend(itertools.islice(itertools.product(*choices),16))
    return points[:16]


def certify(u: UOp) -> str | None:
    reason = checked(u)
    if reason!="possible_overflow" or inadmissible(u) is not None: return reason
    try:
        for env in assignments(u,limit=4096): evaluate(u,env)
    except (ArithmeticError,ValueError,KeyError,TypeError): return reason
    return None
