"""Independent stock UOp examples written from source before reading either search report."""
from __future__ import annotations
import json, sys
from collections.abc import Iterator
from types import FrameType
from typing import Any
from tinygrad import UOp, dtypes
from tinygrad.uop.divandmod import fold_divmod_general
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir


def examples() -> Iterator[tuple[int,str,UOp,UOp | None]]:
    # For controls we expect a replacement. Pairs predict replacement then decline for the same registration.
    x,y = UOp.variable("x",0,63),UOp.variable("y",1,15)
    r = UOp.range(13,0,AxisType.LOOP)
    yield 18,"self",y//y,None
    yield 19,"one",x//1,None
    yield 20,"negate",x//-1,None
    yield 22,"same modulus",(x%7)%7,None
    yield 34,"self",y%y,None
    yield 111,"extent",r%13,None
    yield 112,"extent",r//13,None
    yield 102,"outer sign",(x//3)//2,(x//3)//-2
    small = UOp.param(3,dtypes.int8,(),vmin_vmax=(-120,120))
    yield 102,"signed product",(small//8)//15,(small//8)//16
    yield 121,"outer sign",(x//3+1)//2,(x//3+1)//-2
    yield 121,"negative inner",(x//-3+1)//2,(x//-3+1)//-2
    for op in (Ops.DIV,Ops.MOD):
        def f(a: UOp,b: int | UOp,kind: Ops=op) -> UOp: return a.alu(kind,UOp.const(b))
        yield 122,"positive residue",f(x+4,4),f(x+3,4)
        yield 122,"negative residue",f(x+-4,-4),f(x+-3,-4)
        yield 123,"nested modulus",f(x%12,4),f(x%13,4)
        yield 123,"multiple",f(x*3,3),f(x*2,3)
        yield 123,"factor",f(x*4,8),f(x*3,8)
        yield 123,"common divisor",f(x*2,y*2),f(x*2,y*3)
        yield 123,"remainder",f(x*5,4),f(x*3,4)
        yield 123,"narrow residue",f(UOp.variable("v",1,3)*3,4),f(UOp.variable("v",0,3)*3,4)
    yield 123,"constant quotient",UOp.variable("v",0,3)%4,UOp.variable("v",0,4)%4


def return_line(u: UOp, single: PatternMatcher) -> tuple[UOp | None,int | None]:
    """Observe the outer function's actual return line for the held revision. Ignore calls on intermediate nodes."""
    code = fold_divmod_general.__wrapped__.__code__
    line = None
    def record(frame: FrameType, event: str, arg: Any) -> None:
        nonlocal line
        if event=="return" and frame.f_code is code and frame.f_locals["d"] is u: line = frame.f_lineno
    old = sys.getprofile()
    fold_divmod_general.cache_clear()
    try:
        sys.setprofile(record)
        out = single.rewrite(u)
    finally: sys.setprofile(old)
    return out,line


def run() -> list[dict]:
    singles = [PatternMatcher([entry]) for entry in sym.patterns]
    rows = []
    for i,feature,yes,no in examples():
        for pred,u in ((True,yes),(False,no)):
            if u is None: continue
            type_verify(u,spec_tensor)
            assert sym.patterns[i][0].match(u,{})
            out,line = return_line(u,singles[i])
            result = sym.rewrite(u)
            winner = next((j for j,m in enumerate(singles) if m.rewrite(u) is not None),None)
            assert result is (singles[winner].rewrite(u) if winner is not None else None)
            rows.append(dict(key=f"{i}/{u.op.name}",feature=feature,predict=pred,isolated=out is not None,winner=winner,
                             line=line,uir=render_uir(u,False)))
    return rows


if __name__=="__main__": print(json.dumps(run(),indent=2))
