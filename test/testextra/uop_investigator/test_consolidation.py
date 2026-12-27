"""Controls for solved coordinates, canonical replay, and the range of scalar evidence."""
import pytest
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.uop_investigator.campaign import run, targets
from extra.uop_investigator.vocabulary import Entry
from extra.uop_investigator.rules import Space
from extra.uop_investigator.oracle import compare
from extra.uop_investigator.rules import validated

def test_alias_and_independent_interned_constant():
  # All three constants start out identical. Only the first and third share a binding.
  a,b = UPat.cvar("a"),UPat.cvar("b")
  space = Space(UPat(Ops.ADD,src=(UPat(Ops.MUL,src=(a,b)),a)),Ops.ADD)
  assert [axis.paths for axis in space.axes]==[[(0,0),(1,)],[(0,1)]]
  u = space.build((0,1))
  assert u.src[0].src[0] is u.src[1] and u.src[0].src[1] is not u.src[1]
  assert space.coordinates(u)==(0,1)

@pytest.mark.parametrize("edge,delta",[(dtypes.weakint.min,-1),(dtypes.weakint.max,1)])
def test_out_of_range_intermediate_is_not_equality(edge,delta):
  x = UOp.variable("x",0,1)
  out = UOp.const(edge)+UOp.const(delta)
  assert compare((out-delta)+x,UOp.const(edge)+x,2)["status"]=="unchecked"

def test_rejected_text_cannot_reenter_through_the_replay_queue():
  pm = PatternMatcher([(UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k"))),lambda x,k:None)])
  chosen = targets(pm,"test",{Ops.MAX},[],["weakint"])
  u = UOp.variable("x",0,15).maximum(7)
  text,key = validated(u),chosen[0].key
  data,_ = run(pm,chosen,seeds=[7],budget=16,prior={key:[Entry("other",(text,text+"\n"))]},vocabulary=None,relations=False)
  row = data["groups"][key]
  assert row["restored"]=={"restored":1,"ValueError":1}
  assert "replay" not in row["runs"]["7"]["sources"]

def test_empty_shape_is_not_an_integer():
  empty = UOp(Ops.STACK)
  checked = compare(UOp(Ops.CMPLT,(empty,empty)),UOp.const(False),2)
  assert checked["status"]=="unchecked" and checked["assignments"]==0

def test_peer_choices_follow_completion_order():
  from extra.uop_investigator.domains import Candidate, assignments
  a,b,c = map(UPat.var,"abc")
  p = UPat(Ops.ADD,src=(UPat(Ops.MUL,src=(a,b)),c))
  trials = assignments(p,Ops.ADD,[(dtypes.int32,False)],vary=True,limit=32)
  sources = (x.root.src for x in trials if isinstance(x,Candidate))
  product,_ = next(sources)
  peers = [rhs for lhs,rhs in sources if lhs is product and rhs in (*product.src,product)]
  assert peers[:3]==[*product.src,product]
