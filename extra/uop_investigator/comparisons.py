"""Check comparison masks and conditional selection against exact scalar comparisons."""
from __future__ import annotations
from typing import Any, Callable, Iterator
import operator, random, math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from tinygrad import Context, Tensor, UOp, dtypes
from tinygrad.codegen import prepare
from tinygrad.uop.ops import DType, GroupOp, Ops, UPat
from tinygrad.uop.spec import spec_tensor, type_verify
from . import ROOT, domains, fuzz

Pair = tuple[int | str,int | str]
Vector = tuple[int,...]
REVERSE = {"lt":"gt", "gt":"lt", "le":"ge", "ge":"le", "eq":"eq", "ne":"ne"}
PROBE = fuzz.Probe("variant",("mask","fused","swapped"),UPat(tuple(sorted(GroupOp.Comparison | {Ops.WHERE}))),
         prepare.pm_views+prepare.earliest_rewrites,bottom_up=True)

@dataclass(frozen=True)
class Sample(fuzz.Input):
  values: tuple[Pair,...]

@dataclass(frozen=True)
class Result(fuzz.Outcome[Vector]):
  mask: Vector
  fused: Vector
  swapped: Vector

def draw(rng: random.Random, i: int) -> Iterator[Sample]:
  # Keep the original public cohort fixed. Directed primitives use the full renderer/host intersection.
  for dt in (dtypes.int32,dtypes.float32):
    left = domains.pool(dt,rng,1+2*(i%3))
    rng.shuffle(left)
    right = rng.sample(left,len(left))
    for kind,rhs in (("pair",right),("self",left)):
      for op in REVERSE: yield Sample(op,dt.name+"-"+kind,tuple(zip(left,rhs,strict=True)))

def check(sample: Sample, capture: fuzz.Capture[str] | None = None) -> Result:
  dtype,cast = (dtypes.float32,float) if sample.source.startswith("f32") else (dtypes.int32,int)
  pairs = [(cast(a),cast(b)) for a,b in sample.values]
  compare = getattr(operator,sample.op)
  expected = tuple(7 if compare(a,b) else -3 for a,b in pairs)
  def read(t: Tensor, mask: bool = False) -> Vector:
    if t.shape!=(len(pairs),) or t.dtype!=(dtypes.bool if mask else dtypes.int32): raise ValueError((t.shape,t.dtype))
    values = t.tolist()
    if not isinstance(values,list): raise ValueError("Expected a vector")
    return tuple((7 if v else -3) if mask else int(v) for v in values)
  with Context(SCACHE=0,PARALLEL=0):
    x,y = (Tensor(list(col),dtype=dtype).realize() for col in zip(*pairs))
    rhs = x if sample.source.endswith("-self") else y
    mask = PROBE.observe("mask",lambda:read(compare(x,rhs),True),capture)
    yes,no = (Tensor([i]*len(pairs),dtype=dtypes.int32).realize() for i in (7,-3))
    fused = PROBE.observe("fused",lambda:read(compare(x,rhs).where(yes,no)),capture)
    # A fresh buffer for y also separates the operands in the self comparison.
    reverse = getattr(operator,REVERSE[sample.op])
    swapped = PROBE.observe("swapped",lambda:read(reverse(y,x).where(yes,no)),capture)
  return Result(expected,mask,fused,swapped)

def shrink(sample: Sample, fails: Callable[[Sample],bool]) -> Sample:
  sample = next((s for pair in sample.values if fails(s:=replace(sample,values=(pair,)))),sample)
  def simpler(pair: Pair) -> tuple[Pair,...]: return ((0,0),(pair[0],0),(0,pair[1])) if sample.source.endswith("-pair") else ((0,0),)
  return fuzz.shrink(sample,fails,chunk=1,simpler=simpler)

def campaign(seed: int, rounds: int, save: Path | None = None) -> dict[str,Any]:
  report = fuzz.campaign(seed,rounds,save,draw=draw,check=check,probe=PROBE,minimize=shrink)
  return dict(report,specification=audit(report["cases"],REVERSE),directed=fill_gaps(report["coverage"],seed,save),
              arity=domains.check_arity(PROBE.focus.op or ()))

def review(report: dict[str,Any]) -> int:
  audit,directed,arity = report["specification"],report["directed"],report["arity"]
  print("Specification",audit.get("comparisons",audit.get("reason")))
  print("Directed probes",{k:v for k,v in directed.items() if k!="rows"})
  print(f"Raw verifier   {len(arity['accepted_invalid'])} invalid arities accepted, {len(arity['rejected_valid'])} valid rejected")
  if audit["status"]!="scored" or directed["errors"] or directed["missing"] or directed["unobserved"]: return 2
  return int(bool(audit["examples"] or directed["mismatches"] or arity["accepted_invalid"] or arity["rejected_valid"]))

# A deliberately small transcription. Require the exact recipes before attributing results to tinyspec.
# The reference comes from the adapter. Nothing here executes tinygrad or interprets arbitrary LaTeX.
RECIPES: dict[str,tuple[str,Callable[[float,float],bool]]] = {
  "gt": (r"\op{CmpLt}($B$, $A$)", lambda a,b: b<a),
  "ge": (r"\op{CmpEq}(\op{CmpLt}($A$, $B$),\, $0$)", lambda a,b: (a<b)==0),
  "le": (r"\op{CmpEq}(\op{CmpLt}($B$, $A$),\, $0$)", lambda a,b: (b<a)==0),
  "ne": (r"\op{CmpEq}(\op{CmpEq}($A$, $B$),\, $0$)", lambda a,b: (a==b)==0),
}

def classify(reference: object, specification: object, observed: object) -> str:
  if specification==reference: return "agree" if observed==reference else "implementation_only"
  if observed==specification: return "shared_discrepancy"
  return "specification_only" if observed==reference else "three_way_disagreement"

def audit(cases: list[dict[str,Any]], reverse: dict[str,str], document: Path = ROOT/"spec/tinyspec.tex") -> dict[str,Any]:
  if not document.is_file(): return dict(status="unavailable",reason="Missing tinyspec.tex")
  lines = [s.strip() for s in document.read_text().splitlines()]
  anchors = {}
  for op,(expression,_) in RECIPES.items():
    label = r"\op{Cmp"+op.title()+"}"
    rows = [(n,row.split("&")) for n,row in enumerate(lines,1) if row.split("&")[0].strip()==label]
    if len(rows)!=1 or len(rows[0][1])!=3 or rows[0][1][1].strip()!=expression:
      return dict(status="unavailable",reason=f"Review changed or missing {label} decomposition")
    anchors[op] = rows[0][0]
  primitive = (r"& & \op{CmpLt}, \op{CmpEq}",r"& $[a < b]$, $[a = b]$ \\")
  if list(zip(lines,lines[1:])).count(primitive)!=1: return dict(status="unavailable",reason="Review comparison primitive definitions")
  primitives: dict[str,Callable[[float,float],bool]] = {"lt":lambda a,b:a<b, "eq":lambda a,b:a==b}
  evaluate = {**primitives,**{k:f for k,(_,f) in RECIPES.items()}}
  counts,by_op = Counter[str](),{name:Counter[str]() for name in evaluate}
  comparisons = Counter(lanes=0,recipe_vs_reference=0,mask_vs_recipe=0,mask_vs_reference=0,selection_vs_mask=0)
  examples: dict[str,Any] = {}
  for case in cases:
    op,cast = case["op"],float if case["source"].startswith("f") else int
    for i,(left,right) in enumerate(case["values"]):
      x,y = cast(left),cast(right)
      for path in ("mask","fused","swapped"):
        answer = evaluate[reverse[op]](y,x) if path=="swapped" else evaluate[op](x,y)
        ref,recipe,actual = case["expected"][i],7 if answer else -3,case[path][i]
        outcome = classify(ref,recipe,actual)
        counts[outcome] += 1
        if path=="mask":
          by_op[op][outcome] += 1
          comparisons.update(lanes=1,recipe_vs_reference=int(recipe!=ref),mask_vs_recipe=int(actual!=recipe),
                   mask_vs_reference=int(actual!=ref),selection_vs_mask=int(case["fused"][i]!=actual))
        if outcome!="agree":
          examples.setdefault(f"{op}/{path}/{outcome}",dict(case=case["case"],lane=i,operands=[left,right],
                                    reference=ref,recipe=recipe,observed=actual))
  return dict(status="scored",recipe_lines=anchors,comparisons=comparisons,all_paths=dict(counts),mask_by_relation=by_op,examples=examples)

# Domain-specific obligations cannot be inferred from the operations under test.
BITS = {Ops.AND,Ops.OR,Ops.XOR}
REFERENCES: dict[Ops,Callable[...,domains.Scalar]] = {
  Ops.CMPLT:operator.lt, Ops.CMPEQ:operator.eq, Ops.CMPNE:operator.ne, Ops.WHERE:lambda cond,a,b:a if cond else b,
  Ops.AND:operator.and_, Ops.OR:operator.or_, Ops.XOR:operator.xor,
}

def encode(x: domains.Scalar) -> domains.Scalar | str:
  if isinstance(x,float):
    if not math.isfinite(x): return str(x)
    if x==0 and math.copysign(1,x)<0: return "-0.0"
  return x

def exercise(op: Ops, dt: DType, seed: int, save: Path | None = None) -> dict[str,Any]:
  types = domains.signature(op,dt)
  inputs = domains.columns(types,random.Random(f"{seed}/{op.name}/{dt.name}"))
  expected = [encode(REFERENCES[op](*lane)) for lane in zip(*inputs,strict=True)]
  target = fuzz.Probe("op",(op.name,),UPat(op),prepare.pm_views+prepare.earliest_rewrites,bottom_up=True)
  stages: list[dict[str,Any]] = []
  def capture(path: str, stage: str, src: UOp, dst: UOp) -> None:
    if not any(u.op is op for u in src.toposort()): return
    name = f"{path}-{dt.name}-{len(stages)}"
    fuzz.replay(target,src,dst,save,name)
    stages.append(dict(stage=stage,graph=name,retained=any(u.op is op for u in dst.toposort())))
  with Context(SCACHE=0,PARALLEL=0):
    args = [Tensor(v,dtype=t).realize() for v,t in zip(inputs,types,strict=True)]
    result = args[0].alu(op,*args[1:])
    if result.uop.op is not op or len(result.uop.src)!=len(types): raise ValueError("Wrong primitive or arity")
    type_verify(result.uop,spec_tensor)
    output = dtypes.bool if op in GroupOp.Comparison else dt
    if result.dtype!=output or result.shape!=(len(expected),): raise ValueError(f"Unexpected {result.dtype} {result.shape}")
    values = target.observe(op.name,result.tolist,capture)
  if not isinstance(values,list) or len(values)!=len(expected): raise ValueError("Unexpected readback shape")
  actual = [encode(x) for x in values]
  wrong = [i for i,(x,y) in enumerate(zip(expected,actual,strict=True)) if x!=y]
  return dict(op=op.name,dtype=dt.name,src=[t.name for t in types],output=output.name,lanes=len(actual),
        inputs=[[encode(x) for x in col] for col in inputs],expected=expected,actual=actual,wrong=wrong,stages=stages)

def fill_gaps(coverage: dict[str,Any], seed: int, save: Path | None = None) -> dict[str,Any]:
  prior = {name for name,hit in coverage["opcodes"].items() if hit["before"] or hit["after"]}
  gaps,rows,errors = coverage["opcodes"].keys()-prior,list[dict[str,Any]](),[]
  for op in sorted(map(Ops.__getitem__,gaps)):
    if op not in REFERENCES:
      errors.append(dict(op=op.name,error="No independent reference"))
      continue
    for dt in domains.host_types():
      if op in BITS and dtypes.is_float(dt): continue
      try: rows.append(exercise(op,dt,seed,save))
      except Exception as exc: errors.append(dict(op=op.name,dtype=dt.name,error=f"{type(exc).__name__} {str(exc)[:240]}"))
  observed = {r["op"] for r in rows if r["stages"]}
  passed = [r for r in rows if r["stages"] and not r["wrong"]]
  return dict(initial=sorted(prior),requested=[op.name for op in sorted(map(Ops.__getitem__,gaps))],combined=sorted(prior|observed),
        unobserved=sorted(gaps-observed),verified_lanes=sum(r["lanes"] for r in passed),
        attempts=len(rows)+len(errors),checked=len(passed),missing=sum(not r["stages"] for r in rows),
        mismatches=sum(len(r["wrong"]) for r in rows),errors=errors,rows=rows)
