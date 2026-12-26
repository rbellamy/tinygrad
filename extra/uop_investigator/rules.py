"""Generate bounded scalar witnesses from live UPats, then score a saved plan at one root dispatch."""
from __future__ import annotations
from typing import Any, Callable, Iterable, Iterator, Literal
import inspect
from collections import Counter
from itertools import chain, product

from tinygrad.uop.ops import UOp, dtypes, GroupOp, Ops, PatternMatcher, UPat, graph_rewrite
from tinygrad.uop.spec import spec_tensor, type_verify
from . import read_uir, roundtrip, source, watch_graph
from .domains import Address, assignments, branching, construct as construct, hint as hint

BITWISE = {Ops.AND, Ops.OR, Ops.XOR, Ops.SHL, Ops.SHR}
Row = dict[str, Any]
Action = Literal["replace","decline","identity","skipped","error"]

def action(trace: Row, index: int) -> Action:
  statuses = {status for i,status in trace["calls"] if i==index}
  return "replace" if "replace" in statuses else "identity" if "identity" in statuses else "decline" if "decline" in statuses else "skipped"

def select(pm: PatternMatcher, ops: set[Ops]) -> list[int]: return [i for i,(p,_) in enumerate(pm.patterns) if p.op and set(p.op)<=ops]

def validated(root: UOp) -> str:
  type_verify(root,spec_tensor)
  if root.shape != (): raise ValueError("non-scalar")
  return roundtrip(root)

def generate(p: UPat) -> Row:
  """Only syntax and input admissibility are visible here. Keep the first label, flag conflicting derivations."""
  accepted,counts = dict[str,Row](),Counter[str]()
  def reject(exc: Exception) -> None: counts[type(exc).__name__+" "+str(exc).partition("\n")[0][:100]] += 1
  for op in sorted(p.op or (),key=lambda o:o.name):
    seeds = (dtypes.int32,dtypes.uint64,dtypes.weakint) + ((dtypes.bool,) if op in (Ops.AND,Ops.OR,Ops.XOR) else ())
    types = (t,) if (t:=hint(p)) else seeds
    baseline = assignments(p,op,product(types,(False,True)),limit=len(types)*16,vary=True)
    variants = assignments(p,op,[(types[0],False)],limit=64) if branching(p) else ()
    for trial in chain(baseline,variants):
      try:
        if isinstance(trial,Exception): raise trial
        primary,controls = trial
        for c in chain((primary,),controls):
          try: uir = validated(c.root)
          except Exception as exc:
            reject(exc)
            continue
          if uir in accepted: counts["duplicate" if accepted[uir]["expect"]==c.expect else "conflict"] += 1
          else: accepted[uir] = dict(expect=c.expect,reason=c.reason,uir=uir)
      except Exception as exc: reject(exc)
  return dict(source=source(p),counts=dict(counts),cases=list(accepted.values()))

def plan(pm: PatternMatcher, ids: Iterable[int]) -> dict[str,Row]: return {str(i):generate(pm.patterns[i][0]) for i in ids}

class Trace:
  """Collect callback returns without mutating the original matcher. Check each result against stock dispatch."""
  def __init__(self, pm: PatternMatcher, indices: Iterable[int], ctx: Any=None):
    self.ctx,ids,self.calls = ctx,list(indices),list[tuple[int,UOp | None]]()
    self.last_result: UOp | None = None
    self.stock = pm if ids==list(range(len(pm.patterns))) else PatternMatcher([pm.patterns[i] for i in ids])
    def wrap(i: int, fn: Callable) -> Callable:
      # tinygrad recompiles closure-free functions. Defaults survive deconstruct_function in both modes.
      def counted(ctx=None, _fn=fn, _i=i, _calls=self.calls, _ctx="ctx" in inspect.signature(fn).parameters, **kw):
        ret = _fn(ctx=ctx,**kw) if _ctx else _fn(**kw)
        _calls.append((_i,ret))
        return ret
      return counted
    self.traced = PatternMatcher([(pm.patterns[i][0],wrap(i,pm.patterns[i][1])) for i in ids])

  def dispatch(self, root: UOp) -> Row:
    self.calls.clear()
    self.last_result = None
    try: ret = self.traced.rewrite(root,self.ctx)
    except Exception as traced:
      try: self.stock.rewrite(root,self.ctx)
      except Exception as stock:
        if type(stock) is type(traced) and str(stock)==str(traced): raise traced
        raise RuntimeError("instrumentation changed exception") from traced
      raise RuntimeError("instrumentation raised on successful stock dispatch") from traced
    if ret is not self.stock.rewrite(root,self.ctx): raise ValueError("instrumentation changed result")
    self.last_result = ret
    calls = [(i,"decline" if r is None else "identity" if r is root else "replace") for i,r in self.calls]
    return dict(calls=calls,winner=self.calls[-1][0] if ret is not None else None)

def dispatch_pair(root: UOp, index: int, alone: Trace, full: Trace) -> tuple[dict[str,Row],dict[str,str]]:
  results,errors = dict[str,Row](),dict[str,str]()
  for phase,trace in (("isolated",alone),("ordered",full)):
    if phase=="ordered" and alone is full:
      results[phase] = results["isolated"]
      if errors: errors[phase] = errors["isolated"]
      break
    try:
      raw = trace.dispatch(root)
      results[phase] = dict(action=action(raw,index),**raw)
    except Exception as exc:
      errors[phase] = f"{type(exc).__name__}: {str(exc)[:160]}"
      results[phase] = dict(action="error",winner=None)
  return results,errors

def score(pm: PatternMatcher, inputs: dict[str,Row]) -> dict[str,list[Row]]:
  ordered,results = Trace(pm,range(len(pm.patterns))),dict[str,list[Row]]()
  for key,group in inputs.items():
    i,p = int(key),pm.patterns[int(key)][0]
    if source(p)!=group["source"]: raise ValueError(f"rule {key} moved, regenerate the plan")
    isolated,results[key] = Trace(pm,[i]),[]
    for c in group["cases"]:
      row: Row = {}
      try:
        root = read_uir(c["uir"])
        if validated(root)!=c["uir"]: raise ValueError("noncanonical input")
        row["bindings"] = len(p.match(root,{}))
        dispatch,errors = dispatch_pair(root,i,isolated,ordered)
        row.update(dispatch)
        if errors: row["error"] = next(iter(errors.values()))
      except Exception as exc: row["error"] = f"{type(exc).__name__} {str(exc)[:180]}"
      results[key].append(row)
  return results

def metrics(inputs: dict[str,Row], results: dict[str,list[Row]]) -> tuple[Row,Row]:
  confusion: dict[str,Counter[str]] = {name:Counter() for name in ("structure","isolated","ordered")}
  by_rule,totals,missing = dict[str,Row](),Counter[str](),dict[str,list[str]]()
  for key,group in inputs.items():
    i = int(key)
    stats,seen = Counter[str](),set[str]()
    for case,row in zip(group["cases"],results[key],strict=True):
      totals["cases"] += 1
      if "error" in row:
        stats["errors"] += 1
        totals["errors"] += 1
        continue
      single,full = row["isolated"],row["ordered"]
      actual = bool(row["bindings"]),single["winner"]==i,full["winner"]==i
      for (name,counts),hit in zip(confusion.items(),actual,strict=True):
        counts[("T" if hit==case["expect"] else "F")+("P" if case["expect"] else "N")] += 1
        if hit: stats[name] += 1
      calls = [a for r,a in full["calls"] if r==i]
      totals.update(bindings=row["bindings"],isolated_calls=len(single["calls"]),ordered_calls=len(calls))
      if calls: totals["ordered_called_cases"] += 1
      if actual[2] and case["expect"]: seen.add("predicted hit")
      if not case["expect"]:
        if full["winner"] is not None and not actual[2]: totals["negative_other_won"] += 1
        if case["reason"]!="root" and not actual[0]:
          stats["near_miss"] += 1
          seen.add("same-root miss")
      if actual[1] and not actual[2]: stats["preempted"] += 1
      for decision,label in (("decline","declined"),("identity","identity")):
        if any(v==decision for _,v in single["calls"]): stats[label] += 1
    by_rule[key] = dict(cases=len(group["cases"]),**stats)
    if absent:=sorted({"predicted hit","same-root miss"}-seen): missing[key] = absent
  return dict(metrics=confusion,rules=by_rule),dict(totals=totals,missing=missing,
        generation={k:g["counts"] for k,g in inputs.items() if set(g["counts"])-{"duplicate"}})

def summarize(inputs: dict[str,Row], results: dict[str,list[Row]]) -> Row: return metrics(inputs,results)[0]
def coverage(inputs: dict[str,Row], results: dict[str,list[Row]]) -> Row: return metrics(inputs,results)[1]

def literal_paths(root: UOp, path: Address=()) -> Iterator[tuple[Address,int]]:
  """Change data literals in integer ALU subtrees. Leave shift counts and denominators alone."""
  if root.op not in GroupOp.ALU: return
  for j,child in enumerate(root.src):
    if j and root.op in (Ops.SHL,Ops.SHR,Ops.DIV,Ops.MOD,Ops.TRUNCDIV,Ops.TRUNCMOD): continue
    if child.op is Ops.CONST and type(child.arg) is int: yield path+(j,),child.arg
    else: yield from literal_paths(child,path+(j,))

def explore(pm: PatternMatcher, inputs: dict[str,Row], results: dict[str,list[Row]], budget: int=64) -> Row:
  """Each literal sweep is a one-coordinate chart of a previously verified witness."""
  from .domains import Candidate
  from .guards import Space, campaign
  ordered,output = Trace(pm,range(len(pm.patterns))),dict[str,Row]()
  for key,group in inputs.items():
    i,counts = int(key),Counter[str]()
    out = output[key] = dict(counts=counts)
    for n,(c,r) in enumerate(zip(group["cases"],results[key],strict=True)):
      if counts["attempts"]>=budget or "pair" in out: break
      if "error" in r or not r["bindings"] or (original:=action(r["ordered"],i)) not in ("replace","decline"): continue
      root = read_uir(c["uir"])
      powers = [1,2,4,8,16]+([1<<(root.dtype.bitsize-1)] if 1<root.dtype.bitsize<=64 else [])
      for path,old in literal_paths(root):
        values = list(dict.fromkeys([old,old-1,old+1]+[s*b+d for b in powers for s in (-1,1) for d in (-1,0,1)]))[:budget-counts["attempts"]+1]
        space = Space(pm.patterns[i][0],root.op,witness=Candidate(root,True,"literal",((path,),)))
        space.axes[0].values = list(map(UOp.const,values))
        trial = campaign(space,i,ordered,ordered,0,len(values),False,suggest=lambda _:((j,) for j in range(len(values))),check=lambda _:None)
        counts["attempts"] += trial["tried"]-1
        counts.update(Counter(trial["ordered"]["labels"])-Counter([original]))
        for k,v in trial["rejected"].items(): counts["miss" if k=="structural_miss" else "errors"] += v
        if errors:=trial["errors"]: out.setdefault("error",errors[0]["error"])
        if "first" in trial["ordered"]:
          pos,neg = (trial["ordered"][k] for k in ("replace","decline"))
          yes,no = (values[trial["probes"][j][0][0]] for j in (pos,neg))
          out.update(seed=n,path=path,replace=yes,decline=no,pair=[trial.inputs[j][1] for j in (pos,neg)])
          break
        if counts["attempts"]>=budget: break
  return output

def traversals(pm: PatternMatcher, inputs: dict[str,Row]) -> Row:
  """Replay the corpus at fixed point. A firing on a descendant does not establish a firing on the original node."""
  wins: list[tuple[int,UOp]] = []
  watch = watch_graph(pm,lambda i,p,u,result:wins.append((i,u)) if result is not None else None)
  output: Row = {}
  for early in (False,True):
    by_rule: Row = {}
    for key,group in inputs.items():
      stats: Row = dict(original=[],anywhere=[],errors={})
      for n,c in enumerate(group["cases"]):
        wins.clear()
        try:
          root = read_uir(c["uir"])
          out = graph_rewrite(root,watch,bottom_up=early)
          if out is not graph_rewrite(root,pm,bottom_up=early): raise ValueError("instrumentation changed graph")
          if any(i==int(key) and u is root for i,u in wins): stats["original"].append(n)
          if any(i==int(key) for i,_ in wins): stats["anywhere"].append(n)
        except Exception as exc: stats["errors"][n] = f"{type(exc).__name__} {str(exc)[:160]}"
      by_rule[key] = stats
    output["root_first" if early else "children_first"] = by_rule
  return output
