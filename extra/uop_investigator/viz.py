"""Opt-in native Viz views for one or two ordered root dispatches.

Bytecode condition labels are tested on CPython 3.11 (pinned environment);
guards for CPython 3.12 (`f_trace_opcodes`) and 3.13 (`TO_BOOL`, local hook order)
are best-effort. Existing trace/profile hooks always take priority.
"""
from __future__ import annotations
import ast, difflib, dis, linecache, sys
from functools import cache
from itertools import zip_longest
from types import CodeType, FrameType
from typing import Any, Callable
from unittest.mock import patch
from tinygrad import UOp, dtypes
from tinygrad.helpers import Context, TracingKey, colored, getenv, printable
from tinygrad.uop import ops
from tinygrad.viz import serve
from . import Row, SELECTABLE, canonical, render, source
from .dispatch import Trace

def argument(x: Any) -> str:
  if isinstance(x,UOp): return f"{x.op.name}.{x.dtype.name}"
  return repr(x) if type(x) in (int,float,bool,type(None)) else type(x).__name__

@cache
def expressions(filename: str) -> dict[tuple,ast.expr]:
  try: tree = ast.parse("".join(linecache.getlines(filename)))
  except (SyntaxError,ValueError): return {}
  return {(n.lineno,n.end_lineno,n.col_offset,n.end_col_offset):n for n in ast.walk(tree) if isinstance(n,ast.expr)}

Branch = tuple[int,bool,str]

@cache
def branches(code: CodeType) -> dict[int,Branch]:
  # Use the value producer's source span. The jump itself can span a whole if/else.
  out,chains = {},{}
  prev = prefix = None
  for op in dis.get_instructions(code):
    if op.opname=="EXTENDED_ARG":
      if prefix is None: prefix = op.offset
      continue
    if prev and "JUMP" in op.opname and "_IF_" in op.opname:
      expr = expressions(code.co_filename).get(prev.positions or ())
      if isinstance(expr,ast.Compare) and len(expr.ops)>1:
        # Each link of a chained comparison shares a span but has its own branch.
        if expr not in chains: chains[expr] = iter(ast.Compare(l,[o],[r]) for l,o,r in zip([expr.left,*expr.comparators],expr.ops,expr.comparators))
        expr = next(chains[expr],None)
      test = ast.unparse(expr) if expr else f"offset {op.offset}"
      if op.opname.endswith("_NONE"): test += " is None"
      out[prefix if prefix is not None else op.offset] = (op.argval,"_IF_TRUE" in op.opname or "_IF_NONE" in op.opname,test)
    if op.opname!="TO_BOOL": prev = op
    prefix = None
  return out

def observe(callback: Callable, target: CodeType, events: list[str], tests: list[str]) -> Callable:
  def outcome(value: bool) -> str: return colored(str(value),"green" if value else "red")
  def start(frame: FrameType, event: str, result: Any):
    code = frame.f_code
    if code.co_filename!=target.co_filename or (code is not target and code.co_name.startswith("<")): return None
    direct = code is target
    pending: Branch|None = None
    def record(frame: FrameType, event: str, result: Any):
      nonlocal pending
      if event=="opcode" and pending:
        dest,taken,expr = pending
        tests.append(("" if direct else code.co_name+" · ")+expr+" → "+outcome((frame.f_lasti==dest)==taken))
      pending = branches(code).get(frame.f_lasti) if event=="opcode" else None
      if event=="return" and type(result) is bool and not code.co_name.startswith("<"):
        args = ", ".join(argument(frame.f_locals.get(k)) for k in code.co_varnames[:code.co_argcount])
        events.append(f"{code.co_name}({args}) → "+outcome(result))
      return record
    # CPython 3.13 needs the local hook installed before opting into opcode events.
    frame.f_trace,frame.f_trace_lines = record,False
    frame.f_trace_opcodes = direct or (not branches(target) and frame.f_back is not None and frame.f_back.f_code is target)
    return record
  def observed(ctx, _call=callback, _start=start, **kw):
    if sys.getprofile() is not None or sys.gettrace() is not None: return _call(ctx=ctx,**kw)
    try:
      sys._getframe().f_trace_opcodes = True  # CPython 3.12 checks this at settrace time
      sys.settrace(_start)
      return _call(ctx=ctx,**kw)
    finally: sys.settrace(None)
  return observed

def investigation(rows: list[Row]) -> serve.VizData:
  if len(rows) not in (1,2): raise ValueError("expected one or two probes")
  t = rows[0]["target"]
  i,pm = t["index"],SELECTABLE[t["stage"]]
  p,fn = pm.patterns[i]
  loc = fn.__code__.co_filename,fn.__code__.co_firstlineno
  key = TracingKey(f"{t['stage']} · rule {i}")
  steps,columns = list[ops.TrackedGraphRewrite](),list[list[str]]()
  conditions: list[list[str]] = []
  for r in rows:
    if (r["target"],r["seed"])!=(t,rows[0]["seed"]): raise ValueError("different campaign targets or seeds")
    ev,ordered = r["evidence"],r["dispatch"]["ordered"]
    root,events = canonical(ev["uir"]),list[str]()
    conditions.append([])
    step = ops.TrackedGraphRewrite(loc,root.trace_num,[],f"Probe {r['probe']} · {ordered['action']}",0,False,False,False)
    steps.append(step)
    # Capture the traced half of Trace.dispatch only. Stock dispatch still checks the returned object.
    class Capture(ops.TrackedPatternMatcher):
      def rewrite(self, uop: UOp, ctx=None):
        with Context(TRACK_MATCH_STATS=2),patch.multiple(ops,active_rewrites=[step],match_stats={}):
          return super().rewrite(uop,ctx)
    trace = Trace(pm)
    patterns = trace.traced.patterns
    patterns[i] = p,observe(patterns[i][1],fn.__code__,events,conditions[-1])
    trace.traced = Capture(patterns)
    try: result = trace.dispatch(root)
    except Exception as exc:
      if r["errors"].get("ordered")!=f"{type(exc).__name__}: {str(exc)[:160]}": raise
    else:
      if any(result[k]!=ordered.get(k) for k in result): raise ValueError("Viz changed dispatch")
      if ev["ordered_uir"] is not None and (trace.last_result is None or render(trace.last_result)!=ev["ordered_uir"]):
        raise ValueError("Viz changed output")
    check = ev["ordered_check"]
    order = " → ".join(f"{n} {a}" for n,a in ordered.get("calls",[]))
    columns.append([ev["uir"].splitlines()[-1],r["errors"].get("isolated",r["actual"][0]),
                    r["errors"].get("ordered",r["actual"][1]),order or "—",
                    str(ordered["winner"] if ordered["winner"] is not None else "none"),
                    f"{check['status']} · {check['assignments']} assignments","changed" if r["decision_changed"] else "same",
                    *(events if events or conditions[-1] else ["not called" if ordered["action"]=="skipped" else "unknown"])])
  data = serve.VizData(ops.RewriteTrace([key],[steps],ops.uop_fields.copy()))
  serve.load_rewrites(data)
  views = data.ctxs[0]["steps"]
  labels = ["Evidence",*[f"Probe {r['probe']}" for r in rows]]
  fields = ["Input root","Isolated","Ordered","Call order","Winner","Ordered check","vs. saved"]
  fields += [f"Bool return {n+1}" for n in range(max(map(len,columns))-len(fields))]
  meta = [dict(label="Rule",value=source(p)),dict(label="Seed",value=str(rows[0]["seed"])),dict(label="Callback",value=printable(loc))]
  if root.dtype in dtypes.sints: meta.insert(2,dict(label=root.dtype.name,value=f"[{root.dtype.min}, {root.dtype.max}]"))
  table: Row = dict(cols=labels,rows=list(zip_longest(fields,*columns,fillvalue="—")),metadata=[meta])
  table["rows"].extend((f"Condition {n}",*cells) for n,cells in enumerate(zip_longest(*conditions,fillvalue="—"),1))
  views.append(serve.create_step("Compare decisions" if len(rows)>1 else "Decision",("/decision",0,len(views)),table))
  if len(rows)>1:
    a,b = (r["evidence"]["uir"].splitlines() for r in rows)
    diff = difflib.unified_diff(a,b,labels[1],labels[2],lineterm="")
    text = "\n".join(colored(line,{"+":"green","-":"red"}.get(line[0])) for line in diff)
    views.append(serve.create_step("Input diff",("/inputs",0,len(views)),dict(src=text or "Identical inputs")))
  return data

def show(rows: list[Row]) -> None:
  with patch.multiple(serve,data=investigation(rows),profile_ret=b"",create=True), \
       serve.TCPServerWithReuse(("127.0.0.1",getenv("PORT",8000)),serve.Handler) as server:
    try: server.serve_forever()
    except KeyboardInterrupt: pass
