"""Independent source-based controls. No generator, trace wrappers, generated inputs or campaign reports."""
from __future__ import annotations
import json
from collections.abc import Iterator
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir


def controls() -> Iterator[tuple[int,str,UOp,bool,bool]]:
    # Each row predicts isolated and ordered target replacement.
    x,y,z = (UOp.variable(name,0,63) for name in ("x","y","z"))
    a,b,c = (UOp.param(i,dtypes.bool,()) for i in range(3))
    w = UOp.param(3,dtypes.int32,())
    yield 16,"shift-left",w<<0,True,True
    yield 16,"shift-right",w>>0,True,True
    yield 16,"one",w>>1,False,False
    yield 21,"shared",(x^y)^y,True,True
    yield 21,"different",(x^y)^z,False,False
    yield 24,"true",a&True,True,True
    yield 24,"nonconstant",a&b,False,False
    yield 25,"true",a|True,True,True
    yield 25,"false-priority",a|False,True,False
    yield 25,"nonconstant",a|b,False,False
    yield 35,"same",x^x,True,True
    yield 35,"different",x^y,False,False
    yield 36,"zero",w&0,True,True
    yield 36,"one",w&1,False,False
    yield 36,"bool-priority",a&False,True,False
    for mask,k,isolated,ordered in ((-8,3,True,True),(-9,3,False,False),(-1,0,True,False),(7,3,False,False)):
        yield 37,f"mask-{mask}-shift-{k}",(w&mask)>>k,isolated,ordered
    small = UOp.param(4,dtypes.int8,())
    for i,op in ((47,Ops.XOR),(48,Ops.OR),(49,Ops.AND)):
        def chain(n: UOp, m: int, k: int, op: Ops=op) -> UOp:
            return n.alu(op,UOp.const(m)).alu(op,UOp.const(k))
        yield i,"combine",chain(w,5,3),True,True
        yield i,"other-child",w.alu(op,UOp.const(5)).alu(op,w),False,False
        yield i,"zero-priority",chain(w,5,0),True,False
        yield i,"outside-signed",chain(small,128,129),False,False
    high,low = UOp.param(5,dtypes.uint64,()),UOp.param(6,dtypes.uint32,())
    packed = (high<<32)|low.cast(dtypes.uint64)
    yield 64,"unpack",packed>>32,True,True
    yield 64,"offset",packed>>31,False,False
    yield 80,"absorb",(a.logical_not()|b)&a,True,True
    yield 80,"different",(a.logical_not()|b)&c,False,False
    yield 81,"complement",a|a.logical_not(),True,True
    yield 81,"different",a|b.logical_not(),False,False
    yield 125,"redundant-bound",(x<8)&(x<12),True,True
    yield 125,"independent-bound",(x<8)&(y<12),False,False
    yield 125,"duplicate-priority",a&a,True,False
    yield 125,"dedup",(a&b)&a,True,True
    yield 125,"integer",w&w,False,False


def run() -> list[dict]:
    singles = [PatternMatcher([entry]) for entry in sym.patterns]
    rows = []
    for i,name,u,first,ordered in controls():
        row = dict(rule=i,name=name,predict=[first,ordered],uir=render_uir(u,False))
        try:
            type_verify(u,spec_tensor)
            match = bool(sym.patterns[i][0].match(u,{}))
            isolated = singles[i].rewrite(u)
            result = sym.rewrite(u)
            winner = next((j for j,pm in enumerate(singles) if pm.rewrite(u) is not None),None)
            assert (singles[winner].rewrite(u) if winner is not None else None) is result
            row.update(match=match,winner=winner,actual=[isolated is not None,winner==i])
        except Exception as exc: row["error"] = f"{type(exc).__name__} {str(exc)[:180]}"
        rows.append(row)
    return rows


if __name__=="__main__": print(json.dumps(run(),indent=2))
