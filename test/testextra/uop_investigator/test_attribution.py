"""Regression checks for the two locked evaluations. Only synthetic witnesses go through the v2 scorer here."""
import hashlib, json
from pathlib import Path
from unittest.mock import patch
import pytest
from tinygrad import UOp
from tinygrad.uop.ops import Ops
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir
from extra.uop_investigator import campaign, rules
from extra.uop_investigator.oracle import compare
from test.testextra.uop_investigator.attribution import capture, design, effects, score
from test.testextra.uop_investigator.bench import faults, reference
from test.testextra.uop_investigator.heldout import __main__ as v2
from test.testextra.uop_investigator.heldout.verify import assess, compare as exhaustive

def test_design():
  assert design.design()==json.loads(design.PLAN.read_text())
  assert len(set(design.CELLS))==64 and design.TRAIN not in design.SEEDS
  assert len({(k,d) for f in design.FAMILIES for k in design.inventory(f) for d in design.PREFS})==310
  data:dict[str,float] = {c:3*int(c[0])+5*int(c[2])*int(c[4]) for c in design.CELLS}
  assert effects.contrasts(data,(0,))==[3]*32
  assert effects.contrasts(data,(2,4))==[5]*16
  assert effects.contrasts(data,(2,5))==[0]*16

def test_untouched_control_and_patch_cleanup():
  local,policy = rules.local,rules.POLICIES.copy()
  selected = campaign.targets(sym,"symbolic",{Ops.MAX},[101],["weakint"])
  def stock(prior:dict) -> tuple:
    return campaign.run(sym,selected,seeds=[137],budget=32,prior=prior,limit=256,
                        vocabulary=campaign.Vocabulary(campaign.catalog(sym,{Ops.MAX}),"combined"))
  with patch.object(campaign,"targets",return_value=selected):
    cold,prior = stock({})
    assert capture.run("MAX","111110",prior,(137,))==(cold,prior)
    capture.run("MAX","000000",prior,(137,))
    assert rules.local is local and rules.POLICIES==policy
    assert capture.run("MAX","111111",prior,(137,))==stock(prior)

def test_same_seed_required(tmp_path:Path):
  x = UOp.variable("adj",1,4)
  a,b = (render_uir(x.maximum(k),False) for k in (1,2))
  groups = {f"{k}/{d}":"unsupported" for f in design.FAMILIES for k in design.inventory(f) for d in design.PREFS}
  cell,key = "000000","101/MAX/weakint"
  def run(texts:list[str]) -> set:
    data = dict(groups,**{key:{"137":[len(texts),0,0,0,texts],"251":[1,0,0,0,[b]]}})
    dst = tmp_path/(cell+".json")
    dst.write_text(json.dumps(data))
    with patch.object(score,"CELLS",(cell,)):
      part = score.replay((tmp_path,[key],dict(cells={cell:dict(sha256=design.digest(dst))})))
    return part[cell,"137"][0]["checked_unit"]
  assert run([a])==set() and run([a,b])=={key}
  with pytest.raises(ValueError,match="bad probe count"): run([a,a])

def test_holdout_controls():
  assert v2.protocol()==json.loads(v2.LOCK.read_text())
  assert {f.index for f in faults.suite()}.isdisjoint(f.index for f in v2.suite())
  assert len({f.index for f in v2.suite()})==len(v2.suite())==20
  assert len({f.positive.op for f in v2.suite()})==9
  assert set(v2.SETTINGS["seeds"]).isdisjoint((*design.SEEDS,design.TRAIN,29,71))
  for attr,expected,n in (("positive","mismatch",20),("negative","equal",0)):
    data = {}
    for f in v2.suite():
      u = getattr(f,attr)
      data[f"{f.index}/{u.op.name}/test"] = {"401":[render_uir(u,False)]}
      _,_,out = assess(f,u)
      assert out is not None and reference.check(u,out)[0]==compare(u,out,256)["status"]==expected
    assert len(v2.score(data)["witnesses"])==n

def test_no_inconclusive_kills():
  x = UOp.variable("x",-2,2)
  assert exhaustive(x,x,x//x)[0]=="undefined"
  assert exhaustive(x,x+1,x+2)[0]=="stock_mismatch"
  assert exhaustive(x,x,UOp.variable("y",0,1))[0]=="new_binding"
  big = UOp.variable("big",0,256)
  assert exhaustive(big,big,big+1)[0]=="over_limit"
  assert exhaustive(x,x,UOp.const(True))[0]=="invalid"
  assert exhaustive(x,x,x+1)==("killed",(-2,))

def test_lock_files():
  assert hashlib.sha256(v2.LOCK.read_bytes()).hexdigest()=="7901fd12d9d5b2d7b2692cf62023a1403696543068f365b457a8032c8cf04e0a"
  assert design.digest(design.PLAN)=="b6af6abb6f21b30cbe0fa78688bd86cf60953a58159acf1062254d9d67a6c7ee"

def test_result_identities():
  root = Path(__file__).parent
  factorial,full = (json.loads((root/f"coverage-{name}.json").read_text()) for name in ("attribution","crosscheck"))
  assert factorial["manifest"]["study"]==full["manifest"]["study"]==design.digest(design.PLAN)
  assert full["manifest"]["script"]==design.digest(design.HERE/"crosscheck.py")
  assert set(factorial["manifest"]["cells"])==set(design.CELLS)
  for metric in design.METRICS:
    def ids(seed:str, index:int) -> set[str]:
      mask = int(factorial[seed]["masks"][metric][index],16)
      assert mask.bit_count()==factorial[seed]["values"][metric][index]
      return {name for i,name in enumerate(factorial[seed]["ids"][metric]) if mask&(1<<i)}
    for i in range(64): assert ids("pooled",i)==set.union(*(ids(str(seed),i) for seed in design.SEEDS))
    for arm in full.keys()-{"manifest"}:
      assert set(full[arm]["pooled"]["ids"][metric])==set.union(*(set(full[arm][str(s)]["ids"][metric]) for s in full["manifest"]["seeds"]))

def test_added_observations():
  from test.testextra.uop_investigator.bench.replay import STOCK
  root = Path(__file__).parent
  data,full,new = (json.loads((root/f"coverage-{name}.json").read_text()) for name in ("attribution","crosscheck","additions"))
  assert data["manifest"]["cells"][new["arm"]]["sha256"]==new["hash"]
  for k in ("equal","checked_unit"):
    key, = set(data["pooled"]["ids"][k])-set(full["111110"]["pooled"]["ids"][k])
    rows = new["evidence"][key]
    assert [r["action"] for r in rows]==(["replace"] if k=="equal" else ["replace","decline"])
    roots = [reference.read(r["input"]) for r in rows]
    for u,r in zip(roots,rows):
      base = STOCK.verified(u)
      assert not base.error and base.actions[int(key.split("/")[0])]==r["action"]
      if r["action"]=="replace":
        assert reference.check(u,base.result)[0]=="equal" and render_uir(base.result,False)==r["output"]
        assert compare(u,base.result,256)==dict(status="equal",assignments=r["assignments"])
    if k=="checked_unit":
      (a,x),(b,y) = map(reference.geometry,roots)
      assert a==b and reference.adjacent(x,y)
