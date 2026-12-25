"""Stock comparisons designed from the source audit while all campaign results were closed."""
from __future__ import annotations
import json
from collections.abc import Iterator
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir


def examples() -> Iterator[tuple[int,str,UOp,UOp | None]]:
    a,b = (UOp.param(i,dtypes.int8,(),vmin_vmax=(-80,80)) for i in range(2))
    # Mathematically zero, with a loose interval. Every actual intermediate fits int8.
    z = a + a * -1
    x,y = UOp.variable("x",-32,32),UOp.variable("y",0,15)
    r = UOp.variable("r",0,1)
    yield 33,"identity",a<a,None
    yield 103,"upper limit",z+-1<126,z+-1<127
    yield 103,"lower limit",z+1 < -127,z+1 < -128
    yield 104,"divisor sign",x//2<0,x//-2<0
    yield 107,"coefficient",x*2<7,x*1<7
    yield 107,"common factor",x*2+y*4<6,x*2+y*3<6
    yield 107,"residual interval",x*4+r<4,x*4+r<1
    yield 108,"reverse",a*-1<b*-1,None
    yield 109,"negated limit",z*-1 < -127,z*-1 < -128


def run() -> list[dict]:
    singles = [PatternMatcher([entry]) for entry in sym.patterns]
    rows = []
    for i,feature,yes,no in examples():
        for expected,u in ((True,yes),(False,no)):
            if u is None: continue
            type_verify(u,spec_tensor)
            assert sym.patterns[i][0].match(u,{})
            alone = singles[i].rewrite(u)
            result = sym.rewrite(u)
            first = next((j for j,pm in enumerate(singles) if pm.rewrite(u) is not None),None)
            assert result is (singles[first].rewrite(u) if first is not None else None)
            rows.append(dict(rule=i,feature=feature,expect=expected,isolated=alone is not None,winner=first,uir=render_uir(u,False)))
    return rows


if __name__=="__main__": print(json.dumps(run(),indent=2))
