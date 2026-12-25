"""Synthetic controls for root-level prediction and tracing. No dependency on the holdout study."""
from tinygrad import UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.uop_spec_lab.investigate import read_uir
from extra.uop_spec_lab.investigate.rules import Trace, coverage, explore, generate, plan, score, select, summarize, traversals, validated


def test_predict_without_dispatch(monkeypatch) -> None:
    def forbidden(*args,**kwargs): raise AssertionError("target consulted during generation")
    p = UPat(Ops.ADD,src=[UPat.var("x"),UPat.const(1)])
    original = UPat.match
    def guard(self,*args,**kwargs):
        if self is p: return forbidden()
        return original(self,*args,**kwargs)
    monkeypatch.setattr(UPat,"match",guard)
    pm = PatternMatcher([(p,forbidden)])
    group = plan(pm,[0])["0"]
    assert group["cases"] and not (set(group["counts"])-{"duplicate"})
    assert {"permutation","construct","literal","nonconstant","cast","root"}=={c["reason"].split("@")[0] for c in group["cases"]}
    for c in group["cases"]: assert bool(original(p,read_uir(c["uir"]),{}))==c["expect"]


def test_individual_occurrence_and_unsupported_pattern() -> None:
    x = UPat.var("x")
    p = UPat(Ops.MUL,src=(x,x))
    group = generate(p)
    assert group["cases"]
    for c in group["cases"]:
        u = read_uir(c["uir"])
        if u.op is Ops.MUL: assert (u.src[0] is u.src[1])==c["expect"]
    unsupported = generate(UPat(Ops.SINK,src=x))
    assert not unsupported["cases"] and unsupported["counts"]


def test_priority_guard_identity_and_wrong_predictions() -> None:
    p = UPat(Ops.ADD,src=(UPat.var("x"),UPat.cvar("c")),name="node")
    pm = PatternMatcher([(p,lambda node,x,c: x if c.arg==0 else None),(p,lambda node,x,c: node),
                         (p,lambda node,x,c: c),(p,lambda node,x,c: x)])
    assert select(pm,{Ops.ADD})==[0,1,2,3]
    inputs = plan(pm,[0,1,2,3])
    data = score(pm,inputs)
    totals = summarize(inputs,data)
    assert all("errors" not in r for r in totals["rules"].values())
    assert totals["rules"]["0"]["declined"]>0 and totals["rules"]["1"]["identity"]>0
    assert totals["rules"]["2"]["preempted"]>0 and totals["rules"]["2"]["ordered"]>0
    assert "ordered" not in totals["rules"]["3"]
    assert totals["metrics"]["ordered"]["FP"]>0
    assert totals["metrics"]["structure"].get("FP",0)==totals["metrics"]["structure"].get("FN",0)==0
    inputs["0"]["cases"][0]["expect"] = False
    assert summarize(inputs,data)["metrics"]["structure"]["FN"]==1


def test_count_permutation_retries_and_context() -> None:
    p = UPat(Ops.ADD,src=[UPat.var("x"),UPat.var("y")])
    pm = PatternMatcher([(p,lambda ctx,x,y: y if x.arg==0 and ctx is None else None)])
    u = UOp(Ops.ADD,(UOp.const(1),UOp.const(0)))
    assert Trace(pm,[0]).dispatch(u)==dict(calls=[(0,"decline"),(0,"replace")],winner=0)


def test_feedback_separate_from_prediction() -> None:
    pm = PatternMatcher([(UPat(Ops.ADD,src=(UPat.var("x"),UPat.cvar("c"))),lambda x,c: x if c.arg<0 else None)])
    inputs = plan(pm,[0])
    data = score(pm,inputs)
    baseline = coverage(inputs,data)
    assert baseline["missing"]=={"0":["predicted hit"]}
    assert baseline["totals"]["ordered_calls"]>0
    assert explore(pm,inputs,data,0)["0"]=={"counts":{}}
    pair = explore(pm,inputs,data)["0"]["pair"]
    assert [pm.rewrite(read_uir(text)) is not None for text in pair]==[True,False]
    assert coverage(inputs,data)==baseline


def test_original_root_and_later_firings_are_distinct() -> None:
    x,y = UPat.var("x"),UPat.var("y")
    pm = PatternMatcher([(UPat(Ops.ADD,src=(x*1,y)),lambda x,y: x+y),(x*1,lambda x: x)])
    a,b = UOp.variable("a",0,7),UOp.variable("b",0,7)
    root = (a*1)+b
    inputs = {"0":{"cases":[{"uir":validated(root)},{"uir":validated(root^b)}]}}
    trace = traversals(pm,inputs)
    assert trace["root_first"]["0"]==dict(original=[0],anywhere=[0,1],errors={})
    assert trace["children_first"]["0"]==dict(original=[],anywhere=[],errors={})
