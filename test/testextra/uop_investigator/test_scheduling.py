"""Synthetic checks for shared scheduling, independent of either mutation suite."""
from unittest.mock import patch
from tinygrad import UOp
from tinygrad.helpers import CHECK_OOB, Context
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra import uop_investigator as tool
from extra.uop_investigator.rules import POLICIES, Space, Trace, search

P = UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k")))

def test_shared_budget_and_feedback() -> None:
  s = Space(P,Ops.MAX)
  pm = PatternMatcher([(P,lambda x,k:x)])
  trace = Trace(pm)
  a,b,c,d,e = [s.decode(j) for j in range(5)]
  first,second = map(tool.validated,map(s.build,(a,b)))
  # An incomplete or over-budget pair cannot spend one replay slot. A repeated point cannot spend a second slot.
  def suggest(rows):
    assert [r.point for r in rows]==[a,c]
    yield c
    yield d
    assert [r.point for r in rows]==[a,c,d]
    yield e
    raise AssertionError("advanced a producer after spending the budget")
  result = search(s,0,trace,trace,11,4,archive=[(second,first+"\n"),(second,first),first],mutations=[a,b,c,b],
                  check=lambda u:"excluded" if u is s.build(b) else None,suggest=suggest,policy=POLICIES["fixed"])
  assert result["sources"]==["replay","mutation","search","search"]
  assert result["tried"]==5 and result["unavailable"]=={"unavailable":1} and result["rejected"]=={"excluded":1}
  assert [u for u,_ in result.inputs]==list(map(s.build,(a,c,d,e)))

def test_duplicate_graph_across_charts() -> None:
  s = Space(P,Ops.MAX)
  s.charts.append(s.fork().charts[0])
  trace = Trace(PatternMatcher([(P,lambda x,k:None)]))
  a,b = (0,0,0),(1,1,0)
  result = search(s,0,trace,trace,11,2,mutations=[a,(1,0,0),b])
  assert result["tried"]==3 and result["rejected"]=={"duplicate":1}
  assert result["chart_probes"]=={0:1,1:1} and [r[0] for r in result["probes"]]==[a,b]

def test_validation_tracks_native_context() -> None:
  u = UOp.variable("context_probe",-7,7)+3
  checked = []
  def verify(root, spec):
    assert root is u and spec is tool.spec_tensor
    checked.append(CHECK_OOB.value)
  with patch.object(tool,"type_verify",verify):
    for mode in (0,0,1,0):
      with Context(CHECK_OOB=mode): assert tool.canonical(tool.validated(u)) is u
  assert checked==[0,1]
