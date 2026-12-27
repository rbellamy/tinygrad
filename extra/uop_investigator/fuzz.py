"""Deterministic property campaigns for the UOp investigator. Run one compiler worker per process."""
from __future__ import annotations
from typing import Any, Callable, Generic, Iterable, Iterator, Literal, TypeVar
import random, operator, math
from collections import Counter
from dataclasses import asdict, dataclass, fields, replace
from itertools import combinations
from pathlib import Path

from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.codegen import prepare
from tinygrad.codegen.multi import multi_pm
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.ops import DType, GroupOp, Ops, PatternMatcher, UPat, graph_rewrite
from . import ROOT, domains, harvest, roundtrip

K = TypeVar("K",int,str)
V = TypeVar("V")
Capture = Callable[[K,str,UOp,UOp],None]

@dataclass(frozen=True)
class Input(Generic[V]):
  op: str
  source: str
  values: tuple[V,...]

S = TypeVar("S", bound=Input)

@dataclass(frozen=True)
class Outcome(Generic[V]):
  """Subclasses add one field per execution path, all in the same units as expected."""
  expected: V

  def failures(self) -> tuple[str,...]:
    return tuple(f.name for f in fields(self) if f.name!="expected" and getattr(self,f.name)!=self.expected)

def samples(seed: int, rounds: int, draw: Callable[[random.Random,int],Iterable[S]]) -> Iterator[S]:
  if rounds < 1: raise ValueError("Expected at least one round")
  rng = random.Random(seed)
  for i in range(rounds): yield from draw(rng,i)

def shrink(sample: S, fails: Callable[[S],bool], *, chunk: int, simpler: Callable[[Any],Iterable[Any]]) -> S:
  """Delete complete groups, then try domain-preserving replacements for each surviving element."""
  if chunk < 1 or not sample.values or len(sample.values)%chunk: raise ValueError("Expected complete groups")
  def pick(options: Iterable[tuple]) -> S:
    return next((s for xs in options if fails(s:=replace(sample,values=xs))),sample)
  while len(sample.values)>chunk:
    vals = sample.values
    sample = pick(tuple(x for i,x in enumerate(vals) if i not in cut) for cut in combinations(range(len(vals)),chunk))
    if sample.values is vals: break
  for i,x in enumerate(sample.values):
    sample = pick(sample.values[:i]+(v,)+sample.values[i+1:] for v in simpler(x))
  return sample

@dataclass(frozen=True)
class Probe(Generic[K]):
  label: str
  paths: tuple[K,...]
  focus: UPat
  matcher: PatternMatcher
  bottom_up: bool = False
  accepts: Callable[[UOp,UOp],bool] = lambda src,dst: True

  def observe(self, path: K, call: Callable[[],V], capture: Capture[K] | None) -> V:
    if capture is None: return call()
    with harvest(self.focus,self.matcher) as graphs: value = call()
    for stage,src,dst in graphs:
      if self.accepts(src,dst): capture(path,stage,src,dst)
    return value

def opcode_coverage(ops: Iterable[Ops], pairs: Iterable[tuple[UOp,UOp]]) -> dict[str,Any]:
  """A match for one member of a family does not establish coverage for its siblings."""
  before,after,changed = Counter[Ops](),Counter[Ops](),0
  for src,dst in pairs:
    changed += src is not dst
    for root,counts in ((src,before),(dst,after)): counts.update({u.op for u in root.toposort()})
  return dict(changed_graphs=changed,opcodes={op.name:dict(before=before[op],after=after[op]) for op in ops})

def replay(probe: Probe[Any], src: UOp, dst: UOp, save: Path | None, name: str) -> None:
  before,after = roundtrip(src),roundtrip(dst)
  if graph_rewrite(src,probe.matcher,bottom_up=probe.bottom_up) is not dst: raise RuntimeError(f"Cannot replay graph {name}")
  if save:
    for stage,text in (("before",before),("after",after)): (save/f"{name}.{stage}.uir").write_text(text+"\n")

def campaign(seed: int, rounds: int, save: Path | None, *, draw: Callable[[random.Random,int],Iterable[S]],
      check: Callable[[S,Capture[K] | None],Outcome[Any]], probe: Probe[K],
      minimize: Callable[[S,Callable[[S],bool]],S]) -> dict[str,Any]:
  if save: save.mkdir()
  cases,witnesses,counts,missing = [],[],Counter[str](),0
  seen,graphs = set[tuple[str,str,tuple[str,...]]](),dict[tuple[K,str,UOp,UOp],int]()
  for i,sample in enumerate(samples(seed,rounds,draw)):
    hits: dict[K,list[int]] = {path:[] for path in probe.paths}
    def record(path: K, stage: str, src: UOp, dst: UOp) -> None:
      key = path,stage,src,dst
      if key not in graphs: replay(probe,src,dst,save,str(len(graphs)))
      hits[path].append(graphs.setdefault(key,len(graphs)))
    try: result = check(sample,record)
    except Exception as exc: raise RuntimeError(f"seed={seed} case={i} {sample}") from exc
    missing += sum(not indices for indices in hits.values())
    cases.append(dict(case=i,**asdict(sample),**asdict(result),graphs=hits))
    failures = result.failures()
    counts.update({f.name:int(f.name in failures) for f in fields(result) if f.name!="expected"})
    key = sample.op,sample.source,failures
    if failures and key not in seen:
      seen.add(key)
      if check(sample,None)!=result: raise RuntimeError(f"Unstable or instrumentation-dependent result at case {i}")
      reduced = minimize(sample,lambda s:check(s,None).failures()==failures)
      actual = check(reduced,None)
      if actual.failures()!=failures: raise RuntimeError(f"Unstable failure at case {i}")
      witnesses.append(dict(case=i,**asdict(reduced),**asdict(actual),failures=failures))
  if not cases: raise ValueError("Empty campaign")
  report = dict(seed=seed,rounds=rounds,device=Device.DEFAULT,cases=cases,mismatches=dict(counts),witnesses=witnesses,
         captures=[{"id":n,probe.label:k[0],"stage":k[1]} for k,n in graphs.items()],missing=missing)
  if probe.focus.op and len(probe.focus.op)>1: report["coverage"] = opcode_coverage(probe.focus.op,((src,dst) for _,_,src,dst in graphs))
  return report

@dataclass(frozen=True)
class Partition(Input[int]):
  op: Literal["sum","prod","max"]
  source: Literal["f16","f32"]

  def expected(self) -> int: return sum(self.values) if self.op=="sum" else math.prod(self.values) if self.op=="prod" else max(self.values)

def draw_partition(rng: random.Random, i: int) -> Iterator[Partition]:
  # Bound every partial product in both dtypes.
  n,limit = ((4,15),(2,180),(8,3))[i%3]
  bound = 1<<(dtypes.finfo(dtypes.half)[1]+1)
  add = tuple(rng.randint(-bound,bound) for _ in range(n))
  mul = tuple(rng.choice((-1,1))*rng.randint(1,limit) for _ in range(n))
  for dtype in ("f16","f32"):
    yield from (Partition("sum",dtype,add),Partition("prod",dtype,mul),Partition("max",dtype,add))

def generate(seed: int, rounds: int) -> Iterator[Partition]: return samples(seed,rounds,draw_partition)

@dataclass(frozen=True)
class PartitionResult(Outcome[int]):
  local: int
  sharded: int
  disabled: int

PARTITION = Probe("cast",(0,1),UPat(Ops.ALLREDUCE),multi_pm,
         accepts=lambda src,dst:any(u.op is Ops.REDUCE for u in src.toposort()) and any(u.op is Ops.ALLREDUCE for u in dst.toposort()))

def check_partition(sample: Partition, capture: Capture[int] | None = None) -> PartitionResult:
  dev = Device.DEFAULT
  def reduce(x: Tensor) -> int:
    y = x.cast(dtypes.int32).max() if sample.op == "max" else getattr(x,sample.op)(dtype=dtypes.int32)
    if y.shape != () or y.dtype != dtypes.int32: raise ValueError(f"Unexpected result {y.shape} {y.dtype}")
    return int(y.to(dev).item())

  with Context(SCACHE=0,PARALLEL=0,ALLREDUCE_CAST=1):
    x = Tensor(list(sample.values),dtype=dtypes.half if sample.source=="f16" else dtypes.float,device=dev).realize()
    local,split = reduce(x),x.shard((dev,dev+":1"),axis=0).realize()
    sharded = PARTITION.observe(1,lambda:reduce(split),capture)
    with Context(ALLREDUCE_CAST=0): return PartitionResult(sample.expected(),local,sharded,PARTITION.observe(0,lambda:reduce(split),capture))

def shrink_partition(sample: Partition, fails: Callable[[Partition],bool]) -> Partition:
  def simpler(x: int) -> Iterator[int]:
    for value in dict.fromkeys((0,1,abs(x)//2)):
      if value<abs(x): yield value if x>=0 else -value
  return shrink(sample,fails,chunk=2,simpler=simpler)

def partition(seed: int, rounds: int, save: Path | None = None) -> dict[str,Any]:
  return campaign(seed,rounds,save,draw=draw_partition,check=check_partition,probe=PARTITION,minimize=shrink_partition)

Pair = tuple[int | str,int | str]
Vector = tuple[int,...]
REVERSE = {"lt":"gt", "gt":"lt", "le":"ge", "ge":"le", "eq":"eq", "ne":"ne"}
COMPARISON = Probe("variant",("mask","fused","swapped"),UPat(tuple(sorted(GroupOp.Comparison | {Ops.WHERE}))),
         prepare.pm_views+prepare.earliest_rewrites,bottom_up=True)

Comparison = Input[Pair]

@dataclass(frozen=True)
class ComparisonResult(Outcome[Vector]):
  mask: Vector
  fused: Vector
  swapped: Vector

def draw_comparison(rng: random.Random, i: int) -> Iterator[Comparison]:
  # Keep the original public cohort fixed. Directed primitives use the full renderer/host intersection.
  for dt in (dtypes.int32,dtypes.float32):
    left = domains.pool(dt,rng,1+2*(i%3))
    rng.shuffle(left)
    for kind,rhs in (("pair",rng.sample(left,len(left))),("self",left)):
      for op in REVERSE: yield Comparison(op,dt.name+"-"+kind,tuple(zip(left,rhs,strict=True)))

def check_comparison(sample: Comparison, capture: Capture[str] | None = None) -> ComparisonResult:
  dtype,cast = (dtypes.float32,float) if sample.source.startswith("f32") else (dtypes.int32,int)
  pairs = [(cast(a),cast(b)) for a,b in sample.values]
  compare = getattr(operator,sample.op)
  expected = tuple(7 if compare(a,b) else -3 for a,b in pairs)
  def read(t: Tensor, mask: bool = False) -> Vector:
    if t.shape!=(len(pairs),) or t.dtype!=(dtypes.bool if mask else dtypes.int32): raise ValueError((t.shape,t.dtype))
    if not isinstance(values:=t.tolist(),list): raise ValueError("Expected a vector")
    return tuple((7 if v else -3) if mask else int(v) for v in values)
  with Context(SCACHE=0,PARALLEL=0):
    x,y = (Tensor(list(col),dtype=dtype).realize() for col in zip(*pairs))
    rhs = x if sample.source.endswith("-self") else y
    mask = COMPARISON.observe("mask",lambda:read(compare(x,rhs),True),capture)
    yes,no = (Tensor([i]*len(pairs),dtype=dtypes.int32).realize() for i in (7,-3))
    fused = COMPARISON.observe("fused",lambda:read(compare(x,rhs).where(yes,no)),capture)
    # A fresh buffer for y also separates the operands in the self comparison.
    swapped = COMPARISON.observe("swapped",lambda:read(getattr(operator,REVERSE[sample.op])(y,x).where(yes,no)),capture)
  return ComparisonResult(expected,mask,fused,swapped)

def shrink_comparison(sample: Comparison, fails: Callable[[Comparison],bool]) -> Comparison:
  sample = next((s for pair in sample.values if fails(s:=replace(sample,values=(pair,)))),sample)
  def simpler(pair: Pair) -> tuple[Pair,...]: return ((0,0),(pair[0],0),(0,pair[1])) if sample.source.endswith("-pair") else ((0,0),)
  return shrink(sample,fails,chunk=1,simpler=simpler)

def comparisons(seed: int, rounds: int, save: Path | None = None) -> dict[str,Any]:
  report = campaign(seed,rounds,save,draw=draw_comparison,check=check_comparison,probe=COMPARISON,minimize=shrink_comparison)
  return dict(report,specification=audit(report["cases"],REVERSE),directed=fill_gaps(report["coverage"],seed,save),
              arity=domains.check_arity(COMPARISON.focus.op or ()))

def review(report: dict[str,Any]) -> int:
  if "directed" not in report:
    if any(report.get(k) for k in ("missing","errors","unobserved")): return 2
    return int(bool(report["witnesses"] if "witnesses" in report else report["mismatches"]))
  audit,directed,arity = report["specification"],report["directed"],report["arity"]
  print("Specification",audit.get("comparisons",audit.get("reason")))
  print("Directed probes",{k:v for k,v in directed.items() if k!="rows"})
  print(f"Raw verifier   {len(arity['accepted_invalid'])} invalid arities accepted, {len(arity['rejected_valid'])} valid rejected")
  if audit["status"]!="scored" or report["missing"]: return 2
  return max(review(directed),int(bool(report["witnesses"] or audit["examples"] or arity["accepted_invalid"] or arity["rejected_valid"])))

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
  evaluate = dict(lt=operator.lt,eq=operator.eq,**{k:f for k,(_,f) in RECIPES.items()})
  counts,by_op = Counter[str](),{name:Counter[str]() for name in evaluate}
  comparisons = Counter(lanes=0,recipe_vs_reference=0,mask_vs_recipe=0,mask_vs_reference=0,selection_vs_mask=0)
  examples: dict[str,Any] = {}
  for case in cases:
    op,cast = case["op"],float if case["source"].startswith("f") else int
    for i,(left,right) in enumerate(case["values"]):
      x,y = cast(left),cast(right)
      for path in COMPARISON.paths:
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
  if isinstance(x,float) and (not math.isfinite(x) or x==0 and math.copysign(1,x)<0): return str(x)
  return x

def exercise(op: Ops, dt: DType, seed: int, save: Path | None = None) -> dict[str,Any]:
  types = domains.signature(op,dt)
  inputs = domains.columns(types,random.Random(f"{seed}/{op.name}/{dt.name}"))
  expected = [encode(REFERENCES[op](*lane)) for lane in zip(*inputs,strict=True)]
  target = replace(COMPARISON,label="op",paths=(op.name,),focus=UPat(op))
  stages: list[dict[str,Any]] = []
  def capture(path: str, stage: str, src: UOp, dst: UOp) -> None:
    if not any(u.op is op for u in src.toposort()): return
    name = f"{path}-{dt.name}-{len(stages)}"
    replay(target,src,dst,save,name)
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
  requested = sorted(map(Ops.__getitem__,gaps))
  for op in requested:
    if op not in REFERENCES:
      errors.append(dict(op=op.name,error="No independent reference"))
      continue
    for dt in domains.host_types():
      if op in BITS and dtypes.is_float(dt): continue
      try: rows.append(exercise(op,dt,seed,save))
      except Exception as exc: errors.append(dict(op=op.name,dtype=dt.name,error=f"{type(exc).__name__} {str(exc)[:240]}"))
  observed = {r["op"] for r in rows if r["stages"]}
  passed = [r for r in rows if r["stages"] and not r["wrong"]]
  return dict(initial=sorted(prior),requested=[op.name for op in requested],combined=sorted(prior|observed),
        unobserved=sorted(gaps-observed),verified_lanes=sum(r["lanes"] for r in passed),
        attempts=len(rows)+len(errors),checked=len(passed),missing=sum(not r["stages"] for r in rows),
        mismatches=sum(len(r["wrong"]) for r in rows),errors=errors,rows=rows)
