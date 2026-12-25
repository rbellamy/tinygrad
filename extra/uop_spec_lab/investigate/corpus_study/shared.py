"""Correlated inputs for signed scalar slots. No rule numbers or callback data."""
from __future__ import annotations
import itertools, math
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops
from .. import read_uir
from ..corpus import Entry, unique
from ..guards import Point, Space, inadmissible
from ..integer import assignments, evaluate
from ..sampling import checked


def shared_inputs(space: Space, entries: list[Entry]) -> list[Point]:
    # Get a wide parameter from a previous graph. Its occurrences must refer to the same UOp.
    literals = [{v.arg:k for k,v in enumerate(a.values) if v.op is Ops.CONST and type(v.arg) is int} for a in space.axes]
    seeds = []
    for text in unique(entries):
        try: seeds.append(read_uir(text))
        except (ValueError,KeyError,IndexError,TypeError,AssertionError,RuntimeError): continue
    points: list[Point] = []
    for j,axis in enumerate(space.axes):
        dt = axis.values[0].dtype
        if dt not in dtypes.sints: continue
        params = [v for u in seeds for v in u.toposort() if v.op is Ops.PARAM and v.dtype==dt]
        if not params or not any(literals): continue
        p = max(params,key=lambda x:x.vmax-x.vmin)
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
    space.size = math.prod(len(a.values) for a in space.axes)
    return points[:16]


def certify(u: UOp) -> str | None:
    reason = checked(u)
    if reason!="possible_overflow" or inadmissible(u) is not None: return reason
    if not any(v.op is Ops.SUB and v.src[0] is v.src[1] for v in u.toposort()): return reason
    try:
        for env in assignments(u,limit=4096): evaluate(u,env)
    except (ArithmeticError,ValueError,KeyError,TypeError): return reason
    return None
