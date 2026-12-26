"""Direct native replay independent of investigator traces, coordinates, summaries and checks."""
from __future__ import annotations
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from tinygrad import UOp
from tinygrad.uop.ops import PatternMatcher, UPat, graph_rewrite
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir
from .faults import Fault, suite
from .reference import check

@dataclass
class Outcome:
  actions:dict[int,str]
  result:UOp
  winner:int|None = None
  error:str|None = None

class Replay:
  def __init__(self, pm:PatternMatcher=sym, ids:list[int]|None=None):
    self.pm = pm
    self.entries = {op:list(zip((i if ids is None else ids[i] for i,(p,_) in enumerate(pm.patterns) if op in (p.op or ())),
                                matches,strict=True)) for op,matches in pm.pdict.items()}

  def dispatch(self, u:UOp) -> Outcome:
    actions:dict[int,str] = {}
    src = {x.op for x in u.src}
    for i,(p,match,early) in self.entries.get(u.op,[]):
      if not early<=src or not p.match(u,{}): continue
      try: out = match(u,None)
      except Exception as exc:
        actions[i] = "error"
        return Outcome(actions,u,error=f"{i}/{type(exc).__name__}")
      actions[i] = "decline" if out is None else "identity" if out is u else "replace"
      if actions[i]=="replace": return Outcome(actions,out,i)
    return Outcome(actions,u)

  def verified(self, u:UOp) -> Outcome:
    obs = self.dispatch(u)
    try: stock = self.pm.rewrite(u)
    except Exception as exc:
      if not obs.error or obs.error.split("/")[-1]!=type(exc).__name__: raise
    else:
      if obs.error or (u if stock is None else stock) is not obs.result: raise ValueError("stock root dispatch disagrees")
    return obs

def orientations(p:UPat, u:UOp) -> Iterator[int]:
  """Distinct root source orders. Nested alternatives remain part of each native match."""
  if p.src is None or p.is_any or isinstance(p._in_src,UPat):
    yield 0
    return
  for i,order in enumerate(p.src):
    stores:list[dict[str,UOp]] = [{p.name:u} if p.name else {}]
    for c,s in zip(order,u.src): stores = [r for d in stores for r in c.match(s,d)]
    if stores: yield i

def traverse(u:UOp, bottom_up:bool) -> tuple[set[int],str]:
  fired:set[int] = set()
  current = None
  def watch(i:int, entry:list) -> Any:
    # The callback index is tied to the specific native entry, even when patterns coincide.
    def run(x:UOp, ctx:Any) -> Any:
      nonlocal current
      current = i
      out = entry[1](x,ctx)
      current = None
      if out is not None and out is not x: fired.add(i)
      return out
    return run
  pm = PatternMatcher([])
  pm.pdict = {op:[[e[0],watch(i,e),e[2]] for i,e in matches] for op,matches in STOCK.entries.items()}
  try: out = graph_rewrite(u,pm,bottom_up=bottom_up)
  except Exception as exc: return fired,f"error/{current}/{type(exc).__name__}"
  return fired,check(u,out)[0] if out is not u else "unchanged"

STOCK = Replay()

def kill(f:Fault, mutant:Replay, u:UOp, base:Outcome) -> dict|None:
  if base.error or u.op not in (sym.patterns[f.index][0].op or ()): return None
  if base.winner is not None and base.winner<f.index: return None
  if isinstance(f.change,int) and base.winner!=f.index: return None
  changed = mutant.dispatch(u)
  if changed.error or check(u,base.result)[0]!="equal": return None
  status,xs = check(u,changed.result)
  if isinstance(f.change,int):
    if changed.winner!=f.change or status!="equal": return None
  elif changed.winner!=f.index or status!="mismatch": return None
  mutant.verified(u)
  return dict(before=base.winner,after=changed.winner,values=xs,uir=render_uir(u,False),output=render_uir(changed.result,False))

def controls() -> dict[str,str]:
  errors = {}
  for f in suite():
    if kill(f,Replay(*f.build()),f.witness,STOCK.verified(f.witness)) is None: raise ValueError(f"non-discriminating witness for {f.name}")
  x = UOp.variable("hold_regression",0,63)
  for u in ((0+x.maximum(4))//20,(0+x.maximum(4))%20):
    errors[u.op.name] = STOCK.verified(u).error or "absent"
    if errors[u.op.name]!="123/ZeroDivisionError" or traverse(u,True)[1]!="error/123/ZeroDivisionError" or traverse(u,False)[1]!="equal":
      raise ValueError("historical control changed")
  return errors
