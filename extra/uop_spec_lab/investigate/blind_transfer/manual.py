"""Stock WHERE examples written after sealing the campaigns and before inspecting their results."""
from __future__ import annotations
import json
from collections.abc import Iterator
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import PatternMatcher
from tinygrad.uop.spec import type_verify, spec_tensor
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir


def cases() -> Iterator[tuple[int,str,UOp,UOp | None]]:
    a,b = (UOp.param(i,dtypes.bool,(),vmin_vmax=(0,1)) for i in range(2))
    x,y = UOp.variable("x",-2,3),UOp.variable("y",0,2)
    yield 65,"same",a.where(x,x),None
    for flag in (True,False): yield 66,str(flag),UOp.const(flag).where(x,y),None
    yield 90,"swap",a.logical_not().where(x,y),None
    yield 93,"and",a.where(b.where(x,y),y),None
    yield 94,"and_not",a.where(b.where(x,y),x),None
    yield 95,"or",a.where(x,b.where(x,y)),None

    t,f = a.where(x,y),a.where(y,x)
    for label,u,v in (("true_only",t,y),("false_only",x,f),("both",t,f)):
        yield 91,label,a.where(u,v),b.where(u,v)
    for delta in (-1,1):
        yield 99,f"gap{delta:+}",(UOp.const(1)<x).where(x,1),(UOp.const(1)<x).where(x,1+delta)
    cond = x<UOp.const(1)
    yield 100,"direct_threshold",cond.where(1,x),cond.where(2,x)
    yield 100,"direct_value",cond.where(1,x),cond.where(1,y)
    for delta in (-1,0,1):
        yield 100,f"shift{delta:+}",cond.where(1+delta,x+delta),cond.where(1+delta,x+(delta+1))


def run() -> list[dict]:
    singles = [PatternMatcher([p]) for p in sym.patterns]
    results = []
    for i,label,yes,no in cases():
        for expected,u in ((True,yes),(False,no)):
            if u is None: continue
            type_verify(u,spec_tensor)
            assert u.dtype==dtypes.weakint and sym.patterns[i][0].match(u,{})
            single = singles[i].rewrite(u)
            winner = next((j for j,pm in enumerate(singles) if pm.rewrite(u) is not None),None)
            out = sym.rewrite(u)
            assert out is (singles[winner].rewrite(u) if winner is not None else None)
            results.append(dict(rule=i,label=label,expect=expected,isolated=single is not None,winner=winner,
                                uir=render_uir(u,False),out=render_uir(out,False) if out is not None else None))
    return results


if __name__=="__main__": print(json.dumps(run(),indent=2))
