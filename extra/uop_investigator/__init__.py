"""Investigate native UOp graphs, compiler behavior, specifications and execution."""
from __future__ import annotations
from typing import Any, Callable, Iterable, Iterator, Mapping
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from itertools import cycle, product
import re, traceback
from functools import lru_cache

from tinygrad.codegen import pm_implicit_barriers
from tinygrad.codegen.multi import multi_pm
from tinygrad.codegen.prepare import pm_inline_calls
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import CHECK_OOB, SPEC
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.ops import UOp, AxisType, ParamArg, shape_to_shape_arg, GroupOp, Ops, PatternMatcher, UPat, exec_alu, graph_rewrite, python_alu
from tinygrad.uop.spec import spec_program, spec_tensor, type_verify
from tinygrad.uop.symbolic import pm_data_invalid, sym, sym_simple
from tinygrad.uop.uir import render_uir, parse_uir

from .domains import signature

PASSES = {"movement": mop_cleanup, "simple": sym_simple, "symbolic": sym, "invalid": pm_data_invalid,
     "inline": pm_inline_calls, "barriers": pm_implicit_barriers}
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
  while node.op is Ops.PERMUTE:
    axes,node = tuple(node.marg[i] for i in axes),node.src[0]
  return str(axes)

def examples() -> Iterator[Case]:
  movement = ("movement",)
  for size, middle in product((0,4,6),repeat=2):
    x = UOp.param(0, dtypes.int, size)
    view = UOp(Ops.RESHAPE, (x, shape_to_shape_arg((middle,))))
    yield Case(f"view/{size}/{middle}", UOp(Ops.RESHAPE, (view, shape_to_shape_arg((size, 1)))), movement)
  x = UOp.param(0, dtypes.int, (2, 2, 2))
  for axes in ((0, 1, 2), (1, 2, 0), (2, 1, 0)):
    yield Case("axes/"+"".join(map(str, axes)), x.permute((2, 0, 1)).permute(axes), movement, axes_of)
  for size in (1, 2, 3, 4, 8):
    buf = UOp.param(0, dtypes.uint8, size)
    for dt in (dtypes.uint16, dtypes.uint32): yield Case(f"bytes/{size}/{dt.name}", buf.bitcast(dt).bitcast(buf.dtype), ("simple",))
    buf = UOp.param(0, dtypes.int, size)
    yield Case(f"window/{size}", buf.pad(((1, 1),)).shrink(((1, size+1),)), ("simple",))
    yield Case(f"broadcast/{size}", buf.reshape((1, size)).expand((2, size)), movement)
  for dt in (dtypes.half, dtypes.float):
    image = UOp(Ops.PARAM, (UOp.const(24),), ParamArg(0, dt, image=(2, 3)))
    for first in (0, 1):
      rows = UOp.stack(image.index(first), image.index(1-first))
      yield Case(f"rows/{dt.name}/{first}", rows, movement)
  for dt, value in ((dtypes.uint8, 255), (dtypes.half, 2048.0)):
    for normalized, lane in product((False, True), (0, 1)):
      x, y = UOp.const(value), UOp.const(0, dt)
      stack = x.stack(y) if normalized else UOp(Ops.STACK, (x, y))
      item = UOp(Ops.INDEX, (stack, UOp.const(lane)))
      expr = (item + UOp.const(type(value)(1))).cast(dtypes.int)
      yield Case(f"lane/{dt.name}/{'normal' if normalized else 'raw'}/{lane}", expr, movement)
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
    address = UOp.param(0, dtypes.int, (4, 5)[:rank], volatile=volatile).index(*(0, 1)[:rank])
    read = address.load()
    for mode, data in (("copy", read), ("left", gate.where(read, alt)), ("right", gate.where(alt, read)), ("write", alt)):
      yield Case(f"access/{int(volatile)}/{rank}/{mode}", address.store(data), ("symbolic",))
  buf = UOp.param(0, dtypes.int, 4)
  for valid, scalar in product((True, False), repeat=2):
    target = buf.index(0 if valid else UOp.invalid())
    yield Case(f"fallback/{int(valid)}/{int(scalar)}", target.load(alt if scalar else buf, gate), ("invalid",))
  stores = [UOp.param(i, dtypes.int, ()).store(i+1) for i in range(3)]
  for packed, count in product((False, True), range(3)):
    first = UOp.sink(stores[0]) if packed else stores[0]
    yield Case(f"deps/{int(packed)}/{count}",stores[0].src[0].after(first,*stores[1:count+1]),("inline",))
  local,lane_id = UOp.placeholder((4,),dtypes.float,slot=0,addrspace=AddrSpace.LOCAL),UOp.range(4,0,AxisType.LOCAL)
  write = local.index(lane_id).store(1.)
  for label, dep in (("none", write), ("group", write.barrier()), ("system", write.barrier(arg="system"))):
    read = local.after(dep).index((lane_id+1)%4).load()
    yield Case(f"local/{label}", read, ("barriers",))

def pattern(subject: Subject) -> UPat:
  if isinstance(subject,UPat): return subject
  return UPat(Ops[subject.upper()] if isinstance(subject,str) else subject.op if isinstance(subject,UOp) else subject)

def read_uir(text: str) -> UOp:
  # Stock UIR permits Python reprs between backticks. Never evaluate supplied Python.
  if "`" in text: raise ValueError("Python object literals are disabled. Pass a native UOp from Python instead.")
  return parse_uir(text)

@lru_cache(4096)
def roundtrip(root: UOp) -> str:
  text = render_uir(root,False)
  if read_uir(text) is not root: raise ValueError("lossy UIR")
  return text

def source(p: UPat) -> str:
  path, line = p.location
  return f"tinygrad/{path.split('/tinygrad/')[-1]}:{line}" if "/tinygrad/" in path else f"{Path(path).name}:{line}"

def describe(op: Ops) -> dict[str, Any]:
  doc = ROOT / "spec/tinyspec.tex"
  term = re.compile(r"\\op\{"+re.escape(op.name)+r"\}", re.I)
  lines = [i for i, line in enumerate(doc.read_text().splitlines(), 1) if term.search(line)] if doc.is_file() else []
  return dict(groups=sorted(n for n, group in vars(GroupOp).items() if isinstance(group, (set, frozenset, tuple)) and op in group),
        tex=lines,
        rules={name: {i:source(p) for i,(p,_) in enumerate(pm.patterns) if p.op and op in p.op}
           for name, pm in {**SELECTABLE, "tensor":spec_tensor, "program":spec_program}.items() if op in pm.pdict})

def scalar(root: UOp) -> str | None:
  """Evaluate a closed scalar fragment with explicit conversion at every step, without invoking a simplifier."""
  vals: dict[UOp, Any] = {}
  for u in root.toposort():
    if u.op is Ops.CONST and isinstance(u.arg, (int, float)): v = u.arg
    elif u.op is Ops.CAST: v = vals[u.src[0]]
    elif u.op is Ops.STACK:
      vals[u] = tuple(u.dtype.const(vals[x]) for x in u.src)
      continue
    elif u.op is Ops.INDEX and len(u.src) == 2 and u.src[0].op is Ops.STACK:
      i = vals[u.src[1]]
      if type(i) is not int or not 0 <= i < len(u.src[0].src): return None
      v = vals[u.src[0]][i]
    elif u.op in GroupOp.ALU and u.op in python_alu: v = exec_alu(u.op,u.dtype,[vals[x] for x in u.src])
    else: return None
    vals[u] = u.dtype.const(v)
  value = vals[root]
  return None if isinstance(value,tuple) else repr(float(value) if isinstance(value,float) else value)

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
  def get(name: str, f: Callable[[], Any]) -> Any:
    try: return f()
    except Exception as exc:
      errors[name] = f"{type(exc).__name__} {str(exc)[:150]}"
      return None
  def verify(pm: PatternMatcher) -> str | None:
    try: type_verify(root,pm)
    except Exception as exc: return f"{type(exc).__name__} {str(exc)[:180]}"
    return None
  def access(u: UOp) -> str | None:
    buf = u.src[0].buf_uop
    if buf.op not in (Ops.PARAM, Ops.REFPARAM, Ops.EXTERN, Ops.BUFFER, Ops.ALLOC): return None
    prefix = "volatile " if getattr(buf.arg, "volatile", False) else ""
    return f"{prefix}{u.op.name} {buf.op.name}[{buf.arg.slot}]"
  accesses = Counter(k for u in nodes if u.op in (Ops.LOAD, Ops.STORE) and (k:=get("access", lambda: access(u))))
  barriers = [str(u.arg) if u.arg is not None else "workgroup" for u in nodes if u.op is Ops.BARRIER]
  return Observation(root.op.name, get("dtype", lambda: str(root.dtype)), get("shape", lambda: str(root._shape)),
           errors.pop("shape", None), verify(spec_tensor),verify(spec_program),
           get("scalar", lambda: scalar(root)), get("oracle", lambda: oracle(root)) if oracle else None,
           dict(accesses), barriers,
           get("uir", lambda: render_uir(root, color=False)) or "", errors)

def differences(before: Observation, after: Observation, root: UOp, stage: str) -> list[str]:
  flags = []
  if before.shape_error and not after.shape_error: flags.append("invalid-shape-erased")
  if after.shape_error and not before.shape_error: flags.append("shape-error-introduced")
  if before.tensor_error is None and after.tensor_error: flags.append("tensor-check-lost")
  for key in (("oracle",) if after.op=="NOOP" else ("oracle","dtype","shape","scalar")):
    x,y = getattr(before,key),getattr(after,key)
    if x is not None and y is not None and x!=y: flags.append(key+"-changed")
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
  fired,focused,failure_at = list[str](),0,list[str]()
  def event(index: int, p: UPat, u: UOp, result: UOp | None) -> None:
    nonlocal focused
    if result is None: failure_at.append(f"{u.op.name} rule at {source(p)}")
    else:
      focused += bool(focus.match(u,{}))
      fired.append(f"{u.op.name} -> {result.op.name} at {source(p)}")
  try:
    out = graph_rewrite(case.root,watch_graph(pm,event),bottom_up=bottom_up)
    after = observe(out, case.oracle) if out is not case.root else before
    return Trial(case.name,stage,bottom_up,before,after,fired,focused,[],out is not case.root,differences(before,after,out,stage),None)
  except Exception as exc:
    for frame in traceback.extract_tb(exc.__traceback__):
      if "/tinygrad/" in frame.filename and frame.name not in ("rewrite","unified_rewrite","graph_rewrite","__wrapper","lazy_compile"):
        failure_at.append(f"{frame.name} at tinygrad/{frame.filename.split('/tinygrad/')[-1]}:{frame.lineno}")
    return Trial(case.name,stage,bottom_up,before,None,fired,focused,failure_at,False,[],f"{type(exc).__name__} {str(exc)[:200]}")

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
    positions = {u:i for i,u in enumerate(case.root.toposort())}
    edges: dict[UOp, list[tuple[int,str,int]]] = {}
    for idx, parent in enumerate(positions):
      for slot,src in enumerate(parent.src): edges.setdefault(src,[]).append((idx,parent.op.name,slot))
    found = []
    for i,u in enumerate(positions):
      if isinstance(subject,UOp) and u is not subject: continue
      if not (bindings:=focus.match(u, {})): continue
      ops.add(u.op)
      uses = edges.get(u, [])
      found.append(dict(node=i, op=u.op.name, consumers=len({idx for idx,_,_ in uses}), uses=uses,
               bindings=[{k:positions[v] for k,v in b.items()} for b in bindings]))
    if not found: continue
    matches[case.name],before = found,observe(case.root,case.oracle)
    for name, pm in (passes if passes is not None else {s:SELECTABLE[s] for s in case.passes}).items():
      for order in (False, True): trials.append(replay(case, name, pm, order, before, focus))
  if only and not matches: raise ValueError(f"No matching graph for {only}")
  return Report({o.name:describe(o) for o in sorted(ops)}, dict(SPEC=SPEC.value,CHECK_OOB=CHECK_OOB.value), matches, trials)
