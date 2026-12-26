"""Offline single changes to the frozen symbolic matcher. Witnesses only validate the test, never supply campaign inputs."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Callable
from tinygrad import UOp
from tinygrad.uop.ops import PatternMatcher, UPat
from tinygrad.uop.symbolic import sym

@dataclass(frozen=True)
class Fault:
  name:str
  index:int
  witness:UOp
  change:Callable|int
  pattern:UPat|None = None

  def build(self) -> tuple[PatternMatcher,list[int]]:
    rules,ids = list(sym.patterns),list(range(len(sym.patterns)))
    if isinstance(self.change,int):
      i,j = self.index,self.change
      rules[i],rules[j] = rules[j],rules[i]
      ids[i],ids[j] = ids[j],ids[i]
    else: rules[self.index] = (self.pattern or rules[self.index][0],self.change)
    return PatternMatcher(rules),ids

def suite() -> list[Fault]:
  x,y = UOp.variable("hold_x",1,4),UOp.variable("hold_y",2,5)
  c,d = x<3,y<4
  a,b,k = UPat.var("a"),UPat.var("b"),UPat.var("k")
  return [
    Fault("guard/max-touch",101,x.maximum(2),lambda m,x,y: x.ccast(m.dtype) if x.vmin+1>=y.vmax else None),
    Fault("guard/threshold",99,(2<x).where(x,3),lambda a,b,c: UOp.maximum(a,b) if abs(a.val-c.val)<=1 else None),
    Fault("guard/negative-divisor",104,(x//-2)<(-1),lambda x,d,c: x<c.val*d.val if d.val!=0 else None),
    Fault("guard/constant-range",67,x<4,lambda x: x.const_like(x.vmin) if x.vmax-x.vmin<=1 else None),
    Fault("arithmetic/double",87,x+x,lambda x: x*3),
    Fault("arithmetic/offset",103,(x+2)<5,lambda x,c0,c1: x<c1+c0),
    Fault("arithmetic/quotient",102,(UOp.variable("hold_z",0,9)//2)//3,lambda x,c1,c2: x//(c1+c2) if c2.val>0 else None),
    Fault("arithmetic/factor",82,x*2+x*3,lambda x,c0,c1: x*(c0-c1)),
    Fault("binding/modulus",34,x%y,lambda a,b:a.const_like(0),a%b),
    Fault("binding/arms",65,c.where(x,y),lambda k,a,b:a,k.where(a,b)),
    Fault("binding/negated-gate",90,c.logical_not().where(x,y),lambda cond,t,f:cond.where(t,f)),
    Fault("binding/inner-gate",93,c.where(d.where(x,y),y),lambda a,b,c,d:(a|b).where(c,d)),
    Fault("order/self-lt",33,UOp.const(2)<2,41),
    Fault("order/self-div",18,UOp.const(1)//1,19),
    Fault("order/constant-add",15,UOp.const(5)+0,41),
    Fault("order/constant-where",65,UOp.const(True).where(x,x),66)]
