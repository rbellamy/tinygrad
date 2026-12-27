"""Investigate native UOp graphs, compiler behavior, specifications and execution."""
from __future__ import annotations
from typing import Any, Callable, Iterable, Iterator, Mapping, TYPE_CHECKING
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from itertools import cycle, product
import traceback
from contextlib import ExitStack, contextmanager
from time import perf_counter_ns
from hashlib import sha256
from unittest.mock import patch
import tinygrad.codegen as cg
from tinygrad.codegen import compile as compiler, prepare, rangeify
from tinygrad.engine.realize import run_linear
from tinygrad import Tensor
from functools import lru_cache

from tinygrad.codegen.multi import multi_pm
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import CHECK_OOB, SPEC, Context
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.ops import UOp, AxisType, ParamArg, shape_to_shape_arg, GroupOp, Ops, PatternMatcher, UPat, exec_alu, graph_rewrite, python_alu
from tinygrad.uop.spec import spec_program, spec_tensor, type_verify
from tinygrad.uop.symbolic import pm_data_invalid, sym, sym_simple
from tinygrad.uop.uir import render_uir, parse_uir

from .domains import signature

Row = dict[str,Any]

PASSES = {"movement": mop_cleanup, "simple": sym_simple, "symbolic": sym, "invalid": pm_data_invalid,
     "inline": prepare.pm_inline_calls, "barriers": cg.pm_implicit_barriers}
# The multi-device pass requires a prepared input. Keep it opt-in for arbitrary UIR.
SELECTABLE = {**PASSES, "multi":multi_pm}
Subject = Ops | UPat | UOp | str
ROOT = Path(__file__).resolve().parents[2]

@dataclass(frozen=True)
class Case:
  name: str
  root: UOp
  passes: tuple[str, ...]
  oracle: Callable[[UOp], str] | None = None

def axes_of(node: UOp) -> str:
  """Track original axis labels. Equal extents conceal an incorrectly composed permutation."""
  axes = tuple(range(len(node.shape)))
  while node.op is Ops.PERMUTE: axes,node = tuple(node.marg[i] for i in axes),node.src[0]
  return str(axes)

def examples() -> Iterator[Case]:
  movement = ("movement",)
  for size, middle in product((0,4,6),repeat=2):
    view = UOp(Ops.RESHAPE,(UOp.param(0,dtypes.int,size),shape_to_shape_arg((middle,))))
    yield Case(f"view/{size}/{middle}", UOp(Ops.RESHAPE, (view, shape_to_shape_arg((size, 1)))), movement)
  x = UOp.param(0, dtypes.int, (2, 2, 2))
  for axes in ((0,1,2),(1,2,0),(2,1,0)): yield Case("axes/"+"".join(map(str,axes)),x.permute((2,0,1)).permute(axes),movement,axes_of)
  for size in (1, 2, 3, 4, 8):
    buf = UOp.param(0, dtypes.uint8, size)
    for dt in (dtypes.uint16, dtypes.uint32): yield Case(f"bytes/{size}/{dt.name}", buf.bitcast(dt).bitcast(buf.dtype), ("simple",))
    buf = UOp.param(0, dtypes.int, size)
    yield Case(f"window/{size}", buf.pad(((1, 1),)).shrink(((1, size+1),)), ("simple",))
    yield Case(f"broadcast/{size}", buf.reshape((1, size)).expand((2, size)), movement)
  for dt,i in product((dtypes.half,dtypes.float),(0,1)):
    image = UOp(Ops.PARAM,(UOp.const(24),),ParamArg(0,dt,image=(2,3)))
    yield Case(f"rows/{dt.name}/{i}",UOp.stack(image.index(i),image.index(1-i)),movement)
  for (dt,v),normal,lane in product(((dtypes.uint8,255),(dtypes.half,2048.0)),(False,True),(0,1)):
    x,y = UOp.const(v),UOp.const(0,dt)
    item = UOp(Ops.INDEX,(x.stack(y) if normal else UOp(Ops.STACK,(x,y)),UOp.const(lane)))
    yield Case(f"lane/{dt.name}/{'normal' if normal else 'raw'}/{lane}",(item+UOp.const(type(v)(1))).cast(dtypes.int),movement)
  for via, target, values in ((dtypes.uint8, dtypes.int, (0, 255, 256, 257)), (dtypes.half, dtypes.float, (2048., 2049.)),
                (dtypes.int, dtypes.float, (1., 1.5))):
    for value in values: yield Case(f"round/{via.name}/{value}", UOp.const(value).cast(via).cast(target), ("simple",))
  for op,v in product((Ops.ADD,Ops.MUL,Ops.MAX,Ops.CMPLT,Ops.CMPNE),range(3)):
    yield Case(f"repeat/{op.name}/{v}",UOp(op,(UOp.const(v),)*2),("simple",))
  for op,v in product(sorted(GroupOp.ALU),(1,2)):
    dtype = dtypes.float if op in GroupOp.Unary | {Ops.FDIV,Ops.POW} else dtypes.uint64 if op is Ops.THREEFRY else dtypes.int
    literals = cycle((v,1))
    args = tuple(UOp.const(v==1) if dt==dtypes.bool else UOp.const(next(literals),dt) for dt in signature(op,dtype))
    yield Case(f"alu/{op.name}/{v}",UOp(op,args),("simple",))
  gate,alt = UOp.variable("g",0,1).ne(0),UOp.const(7,dtypes.int)
  for volatile, rank in product((False, True), (1, 2)):
    read = (address:=UOp.param(0,dtypes.int,(4,5)[:rank],volatile=volatile).index(*(0,1)[:rank])).load()
    for mode, data in (("copy", read), ("left", gate.where(read, alt)), ("right", gate.where(alt, read)), ("write", alt)):
      yield Case(f"access/{int(volatile)}/{rank}/{mode}", address.store(data), ("symbolic",))
  buf = UOp.param(0, dtypes.int, 4)
  for valid, scalar in product((True, False), repeat=2):
    yield Case(f"fallback/{int(valid)}/{int(scalar)}",buf.index(0 if valid else UOp.invalid()).load(alt if scalar else buf,gate),("invalid",))
  stores = [UOp.param(i, dtypes.int, ()).store(i+1) for i in range(3)]
  for packed, count in product((False, True), range(3)):
    first = UOp.sink(stores[0]) if packed else stores[0]
    yield Case(f"deps/{int(packed)}/{count}",stores[0].src[0].after(first,*stores[1:count+1]),("inline",))
  local,lane_id = UOp.placeholder((4,),dtypes.float,slot=0,addrspace=AddrSpace.LOCAL),UOp.range(4,0,AxisType.LOCAL)
  write = local.index(lane_id).store(1.)
  for label, dep in (("none", write), ("group", write.barrier()), ("system", write.barrier(arg="system"))):
    yield Case(f"local/{label}",local.after(dep).index((lane_id+1)%4).load(),("barriers",))

def pattern(subject: Subject) -> UPat:
  if isinstance(subject,str): subject = Ops[subject.upper()]
  return subject if isinstance(subject,UPat) else UPat(subject.op if isinstance(subject,UOp) else subject)

def read_uir(text: str) -> UOp:
  # Stock UIR permits Python reprs between backticks. Never evaluate supplied Python.
  if "`" in text: raise ValueError("Python object literals are disabled. Pass a native UOp from Python instead.")
  return parse_uir(text)

@lru_cache(4096)
def render(root: UOp) -> str: return render_uir(root,False)

@lru_cache(4096)
def roundtrip(root: UOp) -> str:
  text = render(root)
  if read_uir(text) is not root: raise ValueError("lossy UIR")
  return text

@lru_cache(4096)
def _validated(root: UOp, check_oob: int) -> str:
  """The native tensor spec depends on the current CHECK_OOB context."""
  type_verify(root,spec_tensor)
  if root.shape!=(): raise ValueError("non-scalar")
  return roundtrip(root)

def validated(root: UOp) -> str: return _validated(root,CHECK_OOB.value)

def canonical(text: str) -> UOp:
  if validated(u:=read_uir(text))!=text: raise ValueError("noncanonical input")
  return u

def source(p: UPat) -> str:
  path, line = p.location
  return f"tinygrad/{path.split('/tinygrad/')[-1]}:{line}" if "/tinygrad/" in path else f"{Path(path).name}:{line}"

def describe(op: Ops) -> dict[str, Any]:
  doc,term = ROOT/"spec/tinyspec.tex",r"\op{"+op.name.lower()+"}"
  return dict(groups=sorted(n for n, group in vars(GroupOp).items() if isinstance(group, (set, frozenset, tuple)) and op in group),
        tex=[i for i,line in enumerate(doc.read_text().splitlines(),1) if term in line.lower()] if doc.is_file() else [],
        rules={name: {i:source(p) for i,(p,_) in enumerate(pm.patterns) if p.op and op in p.op}
           for name, pm in {**SELECTABLE, "tensor":spec_tensor, "program":spec_program}.items() if op in pm.pdict})

def scalar(root: UOp) -> str | None:
  """Evaluate a closed scalar fragment with explicit conversion at every step, without invoking a simplifier."""
  vals: dict[UOp,Any] = {}
  v: Any
  for u in root.toposort():
    if u.op is Ops.CONST and isinstance(u.arg, (int, float)): v = u.arg
    elif u.op is Ops.CAST: v = vals[u.src[0]]
    elif u.op is Ops.STACK: v = tuple(u.dtype.const(vals[x]) for x in u.src)
    elif u.op is Ops.INDEX and len(u.src)==2 and isinstance(xs:=vals[u.src[0]],tuple):
      if type(i:=vals[u.src[1]]) is not int or not 0<=i<len(xs): return None
      v = xs[i]
    elif u.op in GroupOp.ALU and u.op in python_alu: v = exec_alu(u.op,u.dtype,[vals[x] for x in u.src])
    else: return None
    vals[u] = v if isinstance(v,tuple) else u.dtype.const(v)
  return None if isinstance(v:=vals[root],tuple) else repr(float(v) if isinstance(v,float) else v)

@dataclass
class Observation:
  op: str
  dtype: str | None
  shape: str | None
  shape_error: str | None
  tensor_error: str | None
  program_error: str | None
  scalar: str | None
  oracle: str | None
  accesses: dict[str, int]
  barriers: list[str]
  uir: str
  errors: dict[str, str]

def observe(root: UOp, oracle: Callable[[UOp],str] | None = None) -> Observation:
  nodes,errors = root.toposort(),dict[str,str]()
  def get(name: str, f: Callable[[],Any], limit: int=150) -> Any:
    try: return f()
    except Exception as exc: errors[name] = f"{type(exc).__name__} {str(exc)[:limit]}"
  def access(u: UOp) -> str | None:
    buf = u.src[0].buf_uop
    if buf.op not in (Ops.PARAM, Ops.REFPARAM, Ops.EXTERN, Ops.BUFFER, Ops.ALLOC): return None
    return ("volatile " if getattr(buf.arg,"volatile",False) else "")+f"{u.op.name} {buf.op.name}[{buf.arg.slot}]"
  accesses = Counter(k for u in nodes if u.op in (Ops.LOAD, Ops.STORE) and (k:=get("access", lambda: access(u))))
  barriers = [str(u.arg) if u.arg is not None else "workgroup" for u in nodes if u.op is Ops.BARRIER]
  for name,pm in (("tensor",spec_tensor),("program",spec_program)): get(name,lambda:type_verify(root,pm),180)
  return Observation(root.op.name,get("dtype",lambda:str(root.dtype)),get("shape",lambda:str(root._shape)),
      errors.pop("shape",None),errors.pop("tensor",None),errors.pop("program",None),get("scalar",lambda:scalar(root)),
      get("oracle",lambda:oracle(root)) if oracle else None,dict(accesses),barriers,get("uir",lambda:render(root)) or "",errors)

def differences(before: Observation, after: Observation, root: UOp, stage: str) -> list[str]:
  flags = [name for name,lost in (("invalid-shape-erased",before.shape_error and not after.shape_error),
                                  ("shape-error-introduced",after.shape_error and not before.shape_error),
                                  ("tensor-check-lost",after.tensor_error and not before.tensor_error)) if lost]
  for k in (("oracle",) if after.op=="NOOP" else ("oracle","dtype","shape","scalar")):
    if (a:=getattr(before,k)) is not None and (b:=getattr(after,k)) is not None and a!=b: flags.append(k+"-changed")
  lost = Counter(before.accesses) - Counter(after.accesses)
  if any(k.startswith("volatile ") for k in lost): flags.append("volatile-access-lost")
  if any("STORE " in k for k in lost) and before.op != "STORE": flags.append("write-count-decreased")
  if stage=="barriers":
    # Reachability only. Aliases and races require a different test.
    def local(u: UOp, op: Ops) -> bool: return u.op is op and u.src[0].addrspace==AddrSpace.LOCAL
    loads = (u for u in root.toposort() if local(u,Ops.LOAD))
    if any(local(v,Ops.STORE) for u in loads for v in u.toposort(gate=lambda x:x.op is not Ops.BARRIER or x.arg is not None)):
      flags.append("unprotected-local-path")
  return flags

@dataclass
class Trial:
  case: str
  stage: str
  bottom_up: bool
  before: Observation
  after: Observation | None
  fired: list[str]
  focused: int
  failure_at: list[str]
  changed: bool
  flags: list[str]
  error: str | None

def watch_graph(pm: PatternMatcher, event: Callable[[int,UPat,UOp,UOp | None],None]) -> PatternMatcher:
  """Observe native per-registration dispatch, including failures, without recompiling callbacks."""
  def watch(entry: list, index: int) -> Callable:
    def call(u: UOp, ctx: Any) -> Any:
      try: result = entry[1](u,ctx)
      except Exception:
        event(index,entry[0],u,None)
        raise
      if isinstance(result,UOp) and result is not u: event(index,entry[0],u,result)
      return result
    return call
  copy = PatternMatcher([])
  copy.pdict = {op:[[e[0],watch(e,i),e[2]] for e,i in zip(entries,(i for i,(p,_) in enumerate(pm.patterns) if op in (p.op or ())),strict=True)]
         for op,entries in pm.pdict.items()}
  return copy

def replay(case: Case, stage: str, pm: PatternMatcher, bottom_up: bool, before: Observation, focus: UPat) -> Trial:
  trial = Trial(case.name,stage,bottom_up,before,None,[],0,[],False,[],None)
  def event(index: int, p: UPat, u: UOp, result: UOp | None) -> None:
    if result is None: trial.failure_at.append(f"{u.op.name} rule at {source(p)}")
    else:
      trial.focused += bool(focus.match(u,{}))
      trial.fired.append(f"{u.op.name} -> {result.op.name} at {source(p)}")
  try:
    out = graph_rewrite(case.root,watch_graph(pm,event),bottom_up=bottom_up)
    after = observe(out,case.oracle) if out is not case.root else before
    trial.flags = differences(before,after,out,stage)
    trial.changed,trial.after = out is not case.root,after
  except Exception as exc:
    for frame in traceback.extract_tb(exc.__traceback__):
      if "/tinygrad/" in frame.filename and frame.name not in ("rewrite","unified_rewrite","graph_rewrite","__wrapper","lazy_compile"):
        trial.failure_at.append(f"{frame.name} at tinygrad/{frame.filename.split('/tinygrad/')[-1]}:{frame.lineno}")
    trial.error = f"{type(exc).__name__} {str(exc)[:200]}"
  return trial

@dataclass
class Report:
  operations: dict[str, dict[str, Any]]
  settings: dict[str, Any]
  matches: dict[str, list[dict[str, Any]]]
  trials: list[Trial]

  def coverage(self, pipeline: dict[str,Any] | None = None) -> dict[str,Any]:
    """Count evidence for the selection. An end-to-end workload check cannot validate a particular rewrite."""
    boundaries = len(pipeline["boundaries"]) if pipeline is not None else None
    completed = [t for t in self.trials if t.after is not None and not t.before.errors and not t.after.errors]
    focused = [t for t in completed if t.focused]
    compared = sum(t.after is not None and any(a is not None and b is not None for a,b in
           ((t.before.oracle,t.after.oracle),(t.before.scalar,t.after.scalar))) for t in focused)
    status = ("value-compared" if compared else "rewrite-observed" if focused else "trial-only" if completed else
         "incomplete" if self.trials else "observed-only" if boundaries else "unexercised")
    return dict(status=status, fixtures=len(self.matches), trials=len(self.trials), incomplete=len(self.trials)-len(completed),
          focused_trials=len(focused), value_comparisons=compared, matched_boundaries=boundaries,
          workload_checked=pipeline["numpy_checked"] if pipeline is not None else None)

def investigate(subject: Subject, *, cases: Iterable[Case] | None = None, passes: Mapping[str, PatternMatcher] | None = None,
        only: str | None = None) -> Report:
  """A native UOp supplies its own graph. A UPat selects matching subgraphs, retaining the enclosing consumers."""
  focus = pattern(subject)
  if isinstance(subject,UOp):
    if cases is not None: raise ValueError("Provide either a concrete graph or a pattern with cases")
    cases = [Case("input",subject,tuple(PASSES))]
  matches,trials,ops = dict[str,list[dict[str,Any]]](),list[Trial](),set(focus.op or ())
  if passes is not None and not passes: raise ValueError("Empty pass selection")
  for case in examples() if cases is None else cases:
    if only and case.name != only: continue
    if case.name in matches: raise ValueError(f"Duplicate case {case.name}")
    positions,edges,found = {u:i for i,u in enumerate(case.root.toposort())},dict[UOp,list[tuple[int,str,int]]](),[]
    for parent,idx in positions.items():
      for slot,src in enumerate(parent.src): edges.setdefault(src,[]).append((idx,parent.op.name,slot))
    for u,i in positions.items():
      if (isinstance(subject,UOp) and u is not subject) or not (bindings:=focus.match(u,{})): continue
      ops.add(u.op)
      uses = edges.get(u,[])
      found.append(dict(node=i, op=u.op.name, consumers=len({idx for idx,_,_ in uses}), uses=uses,
               bindings=[{k:positions[v] for k,v in b.items()} for b in bindings]))
    if not found: continue
    matches[case.name],before = found,observe(case.root,case.oracle)
    selected = passes or {s:SELECTABLE[s] for s in case.passes}
    trials.extend(replay(case,n,pm,order,before,focus) for (n,pm),order in product(selected.items(),(False,True)))
  if only and not matches: raise ValueError(f"No matching graph for {only}")
  return Report({o.name:describe(o) for o in sorted(ops)}, dict(SPEC=SPEC.value,CHECK_OOB=CHECK_OOB.value), matches, trials)

@contextmanager
def harvest(focus: UPat | None=None, matcher: PatternMatcher | None=None) -> Iterator[list[tuple[str,UOp,UOp]]]:
  """Capture a preparation matcher, or all named compilation boundaries."""
  graphs: list[tuple[str,UOp,UOp]] = []
  def record(name: str, src: UOp, dst: UOp) -> UOp:
    if focus is None and name or focus is not None and any(focus.match(u,{}) for r in (src,dst) for u in r.toposort()): graphs.append((name,src,dst))
    return dst
  rewrite,coalesce = cg.graph_rewrite,cg.memory_coalescing
  def capture(sink: UOp, pm: PatternMatcher, *args: Any, **kw: Any) -> UOp:
    result = rewrite(sink,pm,*args,**kw)
    return record(kw.get("name",""),sink,result) if matcher is None or pm is matcher else result
  with ExitStack() as stack:
    if matcher is None: stack.enter_context(patch.object(cg,"memory_coalescing",lambda u,r:record("memory_coalescing",u,coalesce(u,r))))
    for m in (cg,compiler,prepare,rangeify) if matcher is None else (prepare,): stack.enter_context(patch.object(m,"graph_rewrite",capture))
    yield graphs

def snapshot(root: UOp, focus: UPat) -> dict[str, Any]:
  nodes = root.toposort()
  counts = Counter(u.op.name+(str(u._shape) if u.op in (Ops.LOAD,Ops.STORE) else "") for u in nodes if focus.match(u,{}))
  return dict(nodes=len(nodes), matches=dict(counts))

def trace(focus: UPat, workload: str, size: int = 0, measure: int = 0, *,
     on_input: Callable[[str,UOp],None] | None = None) -> dict[str, Any]:
  samples,boundaries = list[dict[str,float]](),list[dict[str,Any]]()
  def one(timed: bool=False, observe: bool=False) -> dict[str,Any]:
    output, expected = example(workload,size)
    fn, ext = output.export()
    with ExitStack() as stack, patch.object(cg,"to_program_cache",{}), patch.object(compiler,"to_program_cache",cg.to_program_cache):
      graphs = stack.enter_context(harvest()) if observe else []
      start = perf_counter_ns()
      program = Tensor.compile(fn)
      compiled,hashes = perf_counter_ns()-start,fingerprint()
      if not hashes["BINARY"] or len(hashes["SOURCE"]) != len(hashes["BINARY"]): raise RuntimeError("Missing source or binary for workload")
    for name,src,dst in graphs:
      if on_input: on_input(name,src)
      a,b = snapshot(src,focus),snapshot(dst,focus)
      if a["matches"] or b["matches"]: boundaries.append(dict(stage=name,before=a,after=b,changed=src is not dst))
    linked = Tensor.link(program,ext)
    run_linear(linked,input_uops=ext,update_stats=False,wait=True)
    if timed:
      start = perf_counter_ns()
      for _ in range(12): run_linear(linked,input_uops=ext,update_stats=False,wait=True)
      samples.append(dict(compile_ms=compiled/1e6, run_us=(perf_counter_ns()-start)/12000))
    validate(workload,output,expected)
    return hashes

  with Context(PARALLEL=0, SCACHE=0, CCACHE=0, CACHELEVEL=0, BEAM=0):
    baseline = one()
    if one(observe=True)!=baseline: raise RuntimeError("Tracing changed emitted source or binary")
    if any(one(True)!=baseline for _ in range(measure)): raise RuntimeError("Emitted code changed during measurement")
  return dict(samples=samples, workload=workload, size=size, baseline=baseline, boundaries=boundaries, numpy_checked=True)

if TYPE_CHECKING: import numpy as np

CASES = ("map", "window", "softmax", "matmul", "symbolic", "conv")

def example(case: str, i: int) -> tuple[Tensor, np.ndarray]:
  import numpy as np
  rng,n = np.random.default_rng(7100+i),64+8*i
  def data(*shape: int) -> tuple[Tensor, np.ndarray]:
    a = rng.integers(-8, 9, size=shape).astype(np.float32) / 8
    return Tensor(a, device="CPU").realize(), a
  if case == "conv":
    (x,a),(w,b) = data(1,4,16+i,24),data(8,4,3,3)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(a, ((0,0),(0,0),(1,1),(1,1))), (3,3), axis=(2,3))
    return x.conv2d(w, padding=1).relu(), np.maximum(0, np.einsum("nchwrs,ocrs->nohw", windows, b))
  x, a = data(n, 128)
  if case in ("map","matmul"):
    y,b = data(128) if case=="map" else data(128,64)
    return ((x*y+0.5).relu(),np.maximum(0,a*b+0.5)) if case=="map" else (x@y,a@b)
  if case == "window":
    y = x.T.pad(((1,3),(2,1))).shrink(((0,131),(1,n+3)))
    return (y+0.25).sum(axis=1),(np.pad(a.T,((1,3),(2,1)))[:131,1:n+3]+0.25).sum(axis=1)
  if case == "softmax":
    b = np.exp(a - a.max(axis=-1, keepdims=True))
    return x.softmax(axis=-1), b / b.sum(axis=-1, keepdims=True)
  if case == "symbolic": return x.shrink(((0,UOp.variable("rows",1,n).bind(n-3)),None)).square().sum(axis=0),(a[:n-3]**2).sum(axis=0)
  raise ValueError(case)

def fingerprint() -> dict[str, list[str]]:
  return {op.name: [sha256(u.arg if isinstance(u.arg, bytes) else str(u.arg).encode()).hexdigest()
           for p in cg.to_program_cache.values() for u in p.src if u.op is op] for op in (Ops.SOURCE, Ops.BINARY)}

def validate(case: str, out: Tensor, expected: np.ndarray) -> None:
  import numpy as np
  actual = out.numpy()
  assert actual.shape == expected.shape and actual.dtype == expected.dtype
  if case == "softmax": np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-7)
  else: np.testing.assert_array_equal(actual,expected)
