import hashlib, json
import pytest
from tinygrad import UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from tinygrad.uop.uir import render_uir
from test.testextra.uop_investigator.bench.__main__ import LOCK, protocol
from test.testextra.uop_investigator.bench.faults import suite
from test.testextra.uop_investigator.bench.reference import adjacent, check, geometry, read
from test.testextra.uop_investigator.bench.replay import STOCK, Replay, controls, kill
from test.testextra.uop_investigator.bench.score import FAMILIES, PREFS, SEEDS, SETTINGS, groups, inventory, score

def test_frozen_manifest():
  assert protocol()==json.loads(LOCK.read_text())
  targets = {k:v for f in FAMILIES for k,v in inventory(f).items()}
  assert (len({t.split("/")[0] for t in targets}),len(targets),sum(targets.values()))==(80,155,203)

def test_mutant_sensitivity_specificity():
  assert len({f.name for f in suite()})==16
  assert controls()=={"DIV":"123/ZeroDivisionError","MOD":"123/ZeroDivisionError"}
  for f in suite():
    u = read(render_uir(f.witness,False))
    assert kill(f,STOCK,u,STOCK.verified(u)) is None

def test_wrong_winner_and_exception():
  p = UPat(Ops.MAX,src=(UPat.var("x"),UPat.var("y")))
  u = UOp.variable("a",0,9).maximum(2)
  def fail(x,y): raise ValueError("fault")
  for callback,action in ((lambda x,y:None,"decline"),(lambda x,y:x.maximum(y),"identity")):
    pm = PatternMatcher([(p,callback),(p,lambda x,y:x),(p,fail)])
    obs = Replay(pm).verified(u)
    assert obs.actions=={0:action,1:"replace"} and obs.winner==1
  err = Replay(PatternMatcher([(p,lambda x,y:None),(p,fail)])).verified(u)
  assert err.error=="1/ValueError" and err.actions=={0:"decline",1:"error"}

def test_independent_values_and_aliases():
  x,y = UOp.variable("x",-3,3),UOp.variable("y",-3,3)
  assert check(x//2,(x-x%2)//2)[0]=="equal"
  assert check(x//2,x//3)[0]=="mismatch"
  assert check(x//x,x.const_like(1))[0]=="undefined"
  assert check(x+UOp.variable("x",0,2),x)[0]=="ambiguous"
  assert check(UOp.variable("large",0,256),x)[0]=="invalid"
  assert check(UOp.variable("large",0,256),UOp.const(0))[0]=="over_limit"
  assert geometry(x+x)!=geometry(x+y)
  assert geometry(x+x)==geometry(y+y)
  assert adjacent(geometry(x+2)[1],geometry(y+3)[1])
  assert not adjacent(geometry(x+2)[1],geometry(y+4)[1])
  with pytest.raises(ValueError): read("`1`")

def test_no_credit_from_summaries_or_generator_coordinates():
  data = dict(settings=SETTINGS,stage="symbolic",upat_compile=True,corpus=dict(path=None),input_corpus_sha256=hashlib.sha256(b"{}").hexdigest(),
              groups={},summary=dict(ordered_contrast=9999))
  for pair in inventory("MAX"):
    for dtype in PREFS:
      i,op = pair.split("/")
      data["groups"][pair+dtype] = dict(target=dict(index=int(i),op=op,dtype=dtype,stage="symbolic"),runs={},unsupported="missing")
  target = data["groups"]["101/MAXweakint"]
  del target["unsupported"]
  x = UOp.variable("independent",1,4)
  for seed in SEEDS:
    roots = [x.maximum(1),x.maximum(2)]
    ev = [dict(probe=i,uir=render_uir(u,False),ordered_uir=None,ordered_check=dict(status="unchecked")) for i,u in enumerate(roots)]
    target["runs"][str(seed)] = dict(sources=["search"]*2,probes=[[[1,3],"skipped","skipped",None],[[4,7],"skipped","skipped",None]],evidence=ev)
  part = score(data,"MAX")
  assert part["sets"]["checked_unit"]==["101/MAX/weakint"] and "legacy_slot" not in part["sets"]
  assert part["counts"]["dispatch_disagreement"]==4
  assert part["counts"]["unique_uir"]==2
  data["groups"].pop("101/MAXweakint")
  with pytest.raises(ValueError,match="manifest drift"): groups(data,"MAX")
