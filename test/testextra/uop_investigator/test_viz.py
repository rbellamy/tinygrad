"""Native, in-memory Viz renders. No browser, compiler changes or external fixtures."""
import json, sys
from unittest.mock import patch
import pytest
from tinygrad.helpers import ansistrip
from tinygrad.uop.ops import TRACK_MATCH_STATS
from tinygrad.uop import ops
from tinygrad.uop.symbolic import sym
from tinygrad.viz import serve
from extra.uop_investigator import SELECTABLE, campaign, render
from extra.uop_investigator.__main__ import main
from extra.uop_investigator.viz import investigation

@pytest.fixture(scope="module")
def report():
  targets = campaign.targets(sym,"symbolic",set(),[136],["int8"])
  data,_ = campaign.run(sym,targets,seeds=[137],budget=32,prior={},vocabulary=None,relations=False,limit=256)
  return json.loads(json.dumps(data)),targets[0].key

def test_contrast(report):
  rows = [campaign.replay(*report,137,n) for n in (1,25)]
  state = sys.getprofile(),ops.active_rewrites,ops.match_stats,TRACK_MATCH_STATS.value
  data = investigation(rows)
  assert (sys.getprofile(),ops.active_rewrites,ops.match_stats,TRACK_MATCH_STATS.value)==state
  views = [serve.get_render(data,s["query"]) for s in data.ctxs[0]["steps"]]
  (before,after),(decline,) = (list(v["value"]) for v in views[:2])
  assert render(before["_sink"])==rows[0]["evidence"]["uir"] and render(after["_sink"])==rows[0]["evidence"]["ordered_uir"]
  assert after["diff"] and after["upat"][0]==sym.patterns[136][0].location
  assert render(decline["_sink"])==rows[1]["evidence"]["uir"] and decline["diff"] is None
  table = {k:tuple(map(ansistrip,cells)) for k,*cells in views[2]["rows"]}
  assert table["Call order"]==("124 decline → 136 replace","124 decline → 136 decline")
  assert table["Bool return 2"]==("fits(ADD.i8, -120) → True","fits(ADD.i8, -150) → False")
  assert table["Bool return 4"][1]=="—" and table["Winner"]==("136","none")
  assert "-%4 = mul %3 -4\n+%4 = mul %3 -5" in ansistrip(views[3]["src"])
  json.dumps([*(serve.filter_keys(s) for s in [before,after,decline]),*views[2:]])

def test_one(report):
  row = campaign.replay(*report,137,1)
  assert [s["name"] for s in investigation([row]).ctxs[0]["steps"]]==["Probe 1 · replace","Decision"]
  row["dispatch"]["ordered"]["winner"] = 0
  with pytest.raises(ValueError,match="changed dispatch"): investigation([row])

def fail(**kw): raise ValueError("expected failure")

@pytest.mark.parametrize("case",["skipped","decline","error"])
def test_other_outcomes(report,case):
  data,key = report
  p = sym.patterns[136][0]
  patterns = [(p,lambda **kw:None),(p,fail if case=="error" else lambda **kw:None)]
  if case=="skipped": patterns[0] = (p,lambda x,**kw:x)
  group = data["groups"][key]
  with patch.dict(SELECTABLE,symbolic=ops.PatternMatcher(patterns)):
    row = campaign.replay({"groups":{key:dict(group,target=dict(group["target"],index=1))}},key,137,1)
    assert row["actual"][1]==case
    previous = sys.getprofile()
    result = investigation([row])
    assert sys.getprofile() is previous
  steps = result.ctxs[0]["steps"]
  assert steps[0]["match_count"]==int(case!="decline")
  assert steps[1]["_data"]["rows"][-1][1]==("not called" if case=="skipped" else "unknown")

def test_existing_profiler(report):
  previous = sys.getprofile()
  def profile(*_): pass
  try:
    sys.setprofile(profile)
    data = investigation([campaign.replay(*report,137,1)])
    assert sys.getprofile() is profile and data.ctxs[0]["steps"][1]["_data"]["rows"][-1][1]=="unknown"
  finally: sys.setprofile(previous)

def test_cli(report,tmp_path,monkeypatch,capsys):
  data,key = report
  path = tmp_path/"report.json"
  path.write_text(json.dumps(data))
  args = ["replay",str(path),"--target",key,"--seed","137","--probe","1","--compare-probe","25"]
  monkeypatch.setattr(sys,"argv",["tool",*args])
  with pytest.raises(ValueError,match="--viz"): main()
  with patch("extra.uop_investigator.viz.show") as show:
    sys.argv.append("--viz")
    assert main()==0 and [r["probe"] for r in show.call_args.args[0]]==[1,25]
    assert [r["probe"] for r in json.loads(capsys.readouterr().out)]==[1,25]

def observed(fn,*args):
  from extra.uop_investigator.viz import observe
  calls,conditions = [],[]
  result = observe(lambda ctx:fn(*args),fn.__code__,calls,conditions)(None)
  return result,list(map(ansistrip,conditions))

def test_inline_control_flow():
  def decide(a,b,c): return 1 if a and 0<b<c else None
  assert observed(decide,False,1,2)==(None,["a → False"])
  assert observed(decide,True,-1,2)==(None,["a → True","0 < b → False"])
  assert observed(decide,True,1,2)==(1,["a → True","0 < b → True","b < c → True"])
  def either(a,b): return 1 if a or b else None
  assert observed(either,True,False)==(1,["a → True"])
  def delegate(a): return 1 if a is None else None
  assert observed(lambda a:delegate(a),None)==(1,["delegate · a is None → True"])

def test_no_second_truth_test():
  class Value:
    count = 0
    def __bool__(self):
      self.count += 1
      if self.count>1: raise ValueError("second evaluation")
      return True
  x = Value()
  assert observed(lambda a:1 if not a else 2,x)==(2,["a → True"]) and x.count==1
  with pytest.raises(ValueError,match="second evaluation"): observed(lambda a:1 if a else 2,x)
  assert sys.gettrace() is None

def test_existing_trace():
  def trace(*_): return trace
  previous = sys.gettrace()
  try:
    sys.settrace(trace)
    assert observed(lambda a:1 if a else None,True)==(1,[]) and sys.gettrace() is trace
  finally: sys.settrace(previous)

def test_ordered_inline_conditions(report):
  data,key = report
  p = sym.patterns[136][0]
  patterns = [(p,lambda x,c,**kw:x if c.vmin>=-4 else None)]
  group = data["groups"][key]
  with patch.dict(SELECTABLE,symbolic=ops.PatternMatcher(patterns)):
    modified = {"groups":{key:dict(group,target=dict(group["target"],index=0))}}
    native = investigation([campaign.replay(modified,key,137,n) for n in (1,25)])
  step = native.ctxs[0]["steps"][2]
  conditions = [tuple(map(ansistrip,row)) for row in serve.get_render(native,step["query"])["rows"] if row[0].startswith("Condition")]
  assert conditions==[("Condition 1","c.vmin >= -4 → True","c.vmin >= -4 → False")]
