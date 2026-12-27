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
