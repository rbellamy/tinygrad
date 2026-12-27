"""Offline audit of the original 543 ordered replays on CPython 3.11. No dependency on Viz or its event labels."""
import dis, hashlib, json, sys
from collections import Counter
from functools import cache
from pathlib import Path
from tinygrad.uop.ops import PatternMatcher
from tinygrad.uop.symbolic import sym
from extra.uop_investigator import canonical, render
from extra.uop_investigator.campaign import replay
from .bench.score import FAMILIES

def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def sample(path):
  pin = json.loads(Path(__file__).with_name("coverage-viz.json").read_text())["v1"]
  for family in FAMILIES:
    data = json.loads((path/(family+".json")).read_text())
    del data["revision"]
    assert digest(data)==pin["same_report_sha256"][family]
    for key,group in data["groups"].items():
      seen = set()
      for seed,run in group["runs"].items():
        for n,p in enumerate(run["probes"]):
          if p[2] in seen: continue
          seen.add(p[2])
          row = replay(data,key,int(seed),n,256)
          assert not row["decision_changed"]
          yield (family,key,seed,n),row

@cache
def conditional(code,offset):
  while code.co_code[offset]==dis.EXTENDED_ARG: offset += 2
  return "_IF_" in dis.opname[code.co_code[offset]]

def audit(row):
  patterns = list(sym.patterns)
  i = row["target"]["index"]
  p,fn = patterns[i]
  calls,tests,booleans = Counter(),Counter(),[]
  def count(frame,event,value):
    code = frame.f_code
    if code.co_filename!=fn.__code__.co_filename: return
    name = "target" if code is fn.__code__ else code.co_name
    if event=="call":
      calls[name] += 1
      frame.f_trace_lines,frame.f_trace_opcodes = False,True
    if event=="opcode" and conditional(code,frame.f_lasti): tests[name] += 1
    if event=="return" and type(value) is bool and not code.co_name.startswith("<"): booleans.append(value)
    return count
  def watch(_fn=fn,_count=count,**kw):
    try:
      sys.settrace(_count)
      return _fn(**kw)
    finally: sys.settrace(None)
  patterns[i] = p,watch
  pm = PatternMatcher(patterns)
  root = canonical(row["evidence"]["uir"])
  try: ret = pm.rewrite(root)
  except Exception as exc: assert row["errors"]["ordered"]==f"{type(exc).__name__}: {str(exc)[:160]}"
  else:
    assert "ordered" not in row["errors"] and (ret is not None)==(row["actual"][2] is not None)
    if row["evidence"]["ordered_uir"]: assert render(ret)==row["evidence"]["ordered_uir"]
  # Reviewed against this compiler tree. Rules 31 and 66 only choose outputs. const_arg converts constants.
  if not calls["target"]: kind = "skipped" if row["actual"][1]=="skipped" else "earlier_error"
  elif tests["target"]: kind = "selection" if i in (31,66) else "inline"
  elif tests["lt_folding"] or tests["fold_divmod_general"]: kind = "delegated"
  else: kind = "cached" if i==123 else "unconditional"
  return kind,calls["target"],tests,booleans

if __name__=="__main__":
  assert sys.version_info[:2]==(3,11) and sys.gettrace() is None and sys.getprofile() is None
  rows = [(key,*audit(row)) for key,row in sample(Path(sys.argv[1]))]
  counts = Counter(k for _,k,*_ in rows)
  assert len(rows)==543
  print(json.dumps(dict(sha256=digest(rows),counts=counts,boolean=Counter(k for _,k,_,_,b in rows if b)),sort_keys=True,indent=2))
