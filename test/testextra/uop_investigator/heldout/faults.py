"""Single-site changes to native symbolic callbacks. Synthetic controls never enter generation."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops

@dataclass(frozen=True)
class Fault:
  name:str
  index:int
  change:Callable[...,UOp]
  positive:UOp
  negative:UOp

def suite() -> tuple[Fault,...]:
  x,y = UOp.variable("v2x",-4,5),UOp.variable("v2y",1,6)
  z = UOp.variable("v2z",-3,4,dtypes.int8)
  a,b = x<0,y<4
  def pair(i:int, j:int) -> UOp: return a.where(2,3).alu(Ops.CMPNE,a.where(i,j))
  return (
    Fault("residue/discard-inner",22,lambda base,y: base.src[0],(x%3)%3,(y%7)%7),
    Fault("cast/nonzero-is-one",31,lambda x,c: x if c.val else x.logical_not(),a.cast(dtypes.int).eq(2),a.cast(dtypes.int).eq(1)),
    Fault("combine/duplicate-immediate",44,lambda f,x,c1,c2: x+(c1+c1),(z+3)+(-2),(z+3)+3),
    Fault("combine/unsigned-factor",45,lambda f,x,c1,c2: x*(abs(c1.val)*c2.val),(x*-2)*3,(x*2)*3),
    Fault("combine/magnitude-max",46,lambda f,x,c1,c2: x.maximum(max((c1.val,c2.val),key=abs)),
          x.maximum(-5).maximum(2),x.maximum(-2).maximum(5)),
    Fault("boolean/product-equality",50,lambda x,y: x.eq(y),a*b,a*a.logical_not()),
    Fault("boolean/sum-parity",51,lambda x,y: x^y,a+b,a+a.logical_not()),
    Fault("affine/scale-intercept",83,lambda x,y,c0,c1: y*c0+x*(c0+c1),(y+x*2)+x*3,(y+x*1)+x*3),
    Fault("affine/unsigned-coefficient",84,lambda x,c: x*(abs(c.val)+1),x+x*-3,x+x*3),
    Fault("affine/double-intercept",88,lambda a,y,x: x+y*2,x+(y+x),x+(x+x)),
    Fault("affine/distribute-once",89,lambda x,y,c: y*x+c,(x+2)*3,(x+0)*3),
    Fault("closure/false-assumption",91,lambda cond,t,f: cond.where(t,f.substitute({cond:cond.const_like(True)})),
          a.where(1,a.where(2,3)),a.where(a.where(2,3),a.where(1,1))),
    Fault("select/drop-inner-test",94,lambda a,b,c,d: a.where(d,c),a.where(b.where(2,3),2),a.where((0<x).where(2,3),2)),
    Fault("select/exclusive-tests",95,lambda a,b,c,d: (a^b).where(c,d),a.where(2,b.where(2,3)),a.where(2,(0<x).where(2,3))),
    Fault("select/crossed-operands",96,lambda alu,c,t,tt,f,ff: c.where(t.alu(alu.op,ff),f.alu(alu.op,tt)),pair(2,3),pair(2,2)),
    Fault("select/unshifted-clamp",100,lambda a,b,c,y: y.maximum(b), (x<2).where(3,x+1),(x<2).where(2,x)),
    Fault("compare/negated-tie",108,lambda x,y: (x<y).logical_not(),(-x)<(-y),(-x)<(-(x+1))),
    Fault("compare/endpoint",109,lambda x,c: (x<(-c)).logical_not(),(-x)<2,(-(x*2))<3),
    Fault("quotient/unscaled-offset",121,lambda x,c,a,d: (x+a)//(c*d),((x//2)+2)//3,((x//1)+2)//3),
    Fault("quotient/truncated-offset",122,lambda n,x,c,d: (x+c.val%d.val)//d+c.alu(Ops.TRUNCDIV,d) if n.op is Ops.DIV else (x+c.val%d.val)%d,
          (x+(-5))//3,(x+(-6))//3))
