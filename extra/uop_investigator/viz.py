"""Opt-in native Viz views for one or two ordered root dispatches."""
from __future__ import annotations
import difflib, sys
from itertools import zip_longest
from types import FrameType
from typing import Any, Callable
from unittest.mock import patch
from tinygrad import UOp, dtypes
from tinygrad.helpers import Context, TracingKey, colored, getenv, printable
from tinygrad.uop import ops
from tinygrad.viz import serve
from . import Row, SELECTABLE, canonical, render, source
from .rules import Trace

def argument(x: Any) -> str:
  if isinstance(x,UOp): return f"{x.op.name}.{x.dtype.name}"
  return repr(x) if type(x) in (int,float,bool,type(None)) else type(x).__name__

def observe(callback: Callable, filename: str, events: list[str]) -> Callable:
  # Profile only the selected registration. Retain repetitions and short circuit order, never re-evaluate a predicate.
  def record(frame: FrameType, event: str, result: Any) -> None:
    code = frame.f_code
    if event=="return" and type(result) is bool and code.co_filename==filename and not code.co_name.startswith("<"):
      args = ", ".join(argument(frame.f_locals.get(k)) for k in code.co_varnames[:code.co_argcount])
      events.append(f"{code.co_name}({args}) → "+colored(str(result),"green" if result else "red"))
  def observed(ctx, _call=callback, _record=record, **kw):
    if sys.getprofile() is not None: return _call(ctx=ctx,**kw)
    try:
      sys.setprofile(_record)
      return _call(ctx=ctx,**kw)
    finally: sys.setprofile(None)
  return observed

def investigation(rows: list[Row]) -> serve.VizData:
  if len(rows) not in (1,2): raise ValueError("expected one or two probes")
  t = rows[0]["target"]
  i,pm = t["index"],SELECTABLE[t["stage"]]
  p,fn = pm.patterns[i]
  loc = fn.__code__.co_filename,fn.__code__.co_firstlineno
  key = TracingKey(f"{t['stage']} · rule {i}")
  steps,columns = list[ops.TrackedGraphRewrite](),list[list[str]]()
  for r in rows:
    if (r["target"],r["seed"])!=(t,rows[0]["seed"]): raise ValueError("different campaign targets or seeds")
    ev,ordered = r["evidence"],r["dispatch"]["ordered"]
    root,events = canonical(ev["uir"]),list[str]()
    step = ops.TrackedGraphRewrite(loc,root.trace_num,[],f"Probe {r['probe']} · {ordered['action']}",0,False,False,False)
    steps.append(step)
    # Capture the traced half of Trace.dispatch only. Stock dispatch still checks the returned object.
    class Capture(ops.TrackedPatternMatcher):
      def rewrite(self, uop: UOp, ctx=None):
        with Context(TRACK_MATCH_STATS=2),patch.multiple(ops,active_rewrites=[step],match_stats={}):
          return super().rewrite(uop,ctx)
    trace = Trace(pm)
    patterns = trace.traced.patterns
    patterns[i] = p,observe(patterns[i][1],loc[0],events)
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
                    *(events or ["not called" if ordered["action"]=="skipped" else "unknown"])])
  data = serve.VizData(ops.RewriteTrace([key],[steps],ops.uop_fields.copy()))
  serve.load_rewrites(data)
  views = data.ctxs[0]["steps"]
  labels = ["Evidence",*[f"Probe {r['probe']}" for r in rows]]
  fields = ["Input root","Isolated","Ordered","Call order","Winner","Ordered check","vs. saved"]
  fields += [f"Bool return {n+1}" for n in range(max(map(len,columns))-len(fields))]
  meta = [dict(label="Rule",value=source(p)),dict(label="Seed",value=str(rows[0]["seed"])),dict(label="Callback",value=printable(loc))]
  if root.dtype in dtypes.sints: meta.insert(2,dict(label=root.dtype.name,value=f"[{root.dtype.min}, {root.dtype.max}]"))
  table = dict(cols=labels,rows=list(zip_longest(fields,*columns,fillvalue="—")),metadata=[meta])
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
