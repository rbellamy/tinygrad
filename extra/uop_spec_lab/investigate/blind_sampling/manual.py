"""Source-guided stock UOp cases. No sampling, archived examples, traces or result files."""
from __future__ import annotations
import json
from collections.abc import Iterator
from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.spec import type_verify, spec_tensor
from .run import matcher

Case = tuple[int,str,UOp,UOp]


def root(i: int, dt: DType, a: int, b: int, c: int, upper: int | None=None) -> UOp:
    x = UOp.param(0,dt,(),vmin_vmax=(a,b))
    k = UOp.const(c)
    if i==11: return (x<k).logical_not()
    if i==12: return (k<x).logical_not()
    if i==13:
        assert upper is not None
        return (k<x)&(x<UOp.const(upper))
    return x.alu({4:Ops.MUL,5:Ops.TRUNCDIV,6:Ops.TRUNCDIV,7:Ops.TRUNCDIV,8:Ops.TRUNCMOD}[i],k)


def cases() -> Iterator[Case]:
    u,s = dtypes.uint8,dtypes.int8
    for i,dt in ((4,u),(5,u),(6,s),(6,u)):
        lo = -16 if dt==s else 0
        yield i,"power",root(i,dt,lo,15,4),root(i,dt,lo,15,3)
    for i in (7,8):
        yes = root(i,s,0,15,3)
        yield i,"dividend",yes,root(i,s,-1,15,3)
        yield i,"divisor",yes,root(i,s,0,15,-3)
        yield i,"width",root(i,u,0,255,6),root(i,u,0,255,7)
    for dt in (u,s):
        for i,edge,delta in ((11,dt.min,1),(12,dt.max,-1)):
            yield i,"limit",root(i,dt,dt.min,dt.max,edge+delta),root(i,dt,dt.min,dt.max,edge)
    for gap in (1,3):
        yield 13,f"gap{gap}",root(13,s,-16,15,1,3),root(13,s,-16,15,1,1+gap)


def controls() -> Iterator[tuple[int,str,UOp]]:
    for i in (7,8):
        for name,hi,d in (("zero",15,17),("direct",15,3),("preshift",15,14),("widen",255,3)):
            yield i,name,root(i,dtypes.uint8,0,hi,d)


def run() -> dict:
    pm,offset,_,ren = matcher()
    singles = [PatternMatcher([p]) for p in pm.patterns]
    def dispatch(i: int, u: UOp) -> dict:
        type_verify(u,spec_tensor)
        j = i+offset
        assert pm.patterns[j][0].match(u,{})
        target = singles[j].rewrite(u,ren)
        winner = next((k for k,m in enumerate(singles) if m.rewrite(u,ren) is not None),None)
        out = pm.rewrite(u,ren)
        assert out is (singles[winner].rewrite(u,ren) if winner is not None else None)
        return dict(isolated=target is not None,ordered="skipped" if winner is not None and winner<j else
                    "replace" if target is not None else "decline",winner=winner,
                    operations=[] if target is None else [n.op.name for n in target.toposort() if n not in u.toposort()])
    pairs = [dict(rule=i,mechanism=name,dtype=next(n.dtype.name for n in a.toposort() if n.op is Ops.PARAM),
                  positive=dispatch(i,a),negative=dispatch(i,b)) for i,name,a,b in cases()]
    return dict(offset=offset,pairs=pairs,controls=[dict(rule=i,name=name,case=dispatch(i,u)) for i,name,u in controls()])


if __name__=="__main__": print(json.dumps(run(),indent=2))
