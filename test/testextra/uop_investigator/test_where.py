"""Preserve the ten held-out WHERE contrasts from the earlier investigation on its pinned base."""
from tinygrad import UOp
from tinygrad.uop.ops import Ops
from tinygrad.uop.symbolic import sym
from extra.uop_investigator import read_uir
from extra.uop_investigator.campaign import read_bundled, run, targets
from extra.uop_investigator.oracle import varies


def feature(i: int, yes: UOp, no: UOp) -> str | None:
    cond,t,f = yes.src
    gate,x,y = no.src
    if i==91:
        if gate in x.toposort() or gate in y.toposort(): return None
        return {(True,True):"both",(True,False):"true_only",(False,True):"false_only"}.get((cond in t.toposort(),cond in f.toposort()))
    if i==99:
        delta = y.arg-gate.src[0].arg
        if cond.src[0].arg==f.arg and abs(delta)==1: return f"gap{delta:+}"
    if i==100:
        a,b = cond.src
        delta = t.arg-b.arg
        if f is a and delta==0:
            if y is a and gate.src[0] is a and x.arg!=gate.src[1].arg: return "direct_threshold"
            if gate is cond and x is t and y is not a: return "direct_value"
        if f is a+delta and gate is cond and t is x and y.op is Ops.ADD and y.src[0] is a and y.src[1].op is Ops.CONST and y.src[1].arg!=delta:
            return f"shift{int(delta>0)-int(delta<0):+}"
    return None


def test_where_manual_distinctions_on_replay():
    # 32 graphs per rule, all charged to the 128-probe budget. Checking only the replay prefix
    # separates the efficacy of the stored inputs from new generation. No score informs the generator.
    prior = read_bundled()
    selected = targets(sym,"symbolic",{Ops.WHERE},[91,99,100],["weakint"])
    seeds = [19,47,83,113,137,173]
    result,_ = run(sym,selected,seeds=seeds,budget=128,prior=prior,vocabulary=None,relations=False,limit=0)
    expected = {91:{"true_only","false_only","both"},99:{"gap-1","gap+1"},
                100:{"direct_threshold","direct_value","shift-1","shift+0","shift+1"}}
    for t in selected:
        for seed,r in result["groups"][t.key]["runs"].items():
            seen: set[str] = set()
            unambiguous: set[str] = set()
            roots = {e["probe"]:read_uir(e["uir"]) for e in r["evidence"] if e["probe"]<19}
            for j,a in roots.items():
                if r["probes"][j][2]!="replace" or not varies(a.src[0]): continue
                for k,b in roots.items():
                    if r["probes"][k][2]!="decline" or not varies(b.src[0]): continue
                    if sum(m!=n for m,n in zip(r["probes"][j][0],r["probes"][k][0],strict=True))!=1: continue
                    if label:=feature(t.index,a,b):
                        seen.add(label)
                        if varies(a.src[0],a) and varies(b.src[0],b): unambiguous.add(label)
            assert seen==expected[t.index], (t.index,seed,seen)
            assert unambiguous==expected[t.index]-({"both"} if t.index==91 else set()), (t.index,seed,unambiguous)


def test_cold_generation_recovers_unambiguous_both_arms():
    selected = targets(sym,"symbolic",{Ops.WHERE},[91],["weakint"])
    result,_ = run(sym,selected,seeds=[29,71],budget=128,prior={},vocabulary=None,limit=4096)
    for r in result["groups"][selected[0].key]["runs"].values():
        roots = [read_uir(e["uir"]) for e in r["evidence"][:6]]
        assert not any(e["ambiguous_binding"] for e in r["evidence"])
        assert any(feature(91,a,b)=="both" and varies(a.src[0],a) and varies(b.src[0],b)
                   and r["probes"][j][2]=="replace" and r["probes"][k][2]=="decline"
                   and sum(m!=n for m,n in zip(r["probes"][j][0],r["probes"][k][0],strict=True))==1
                   and r["evidence"][j]["ordered_check"]["status"]=="equal"
                   for j,a in enumerate(roots) for k,b in enumerate(roots))


def test_cold_generation_recovers_shifted_clamp_arm():
    from tinygrad.uop.ops import PatternMatcher, UPat
    # Synthetic conditional clamp with a shifted branch — no production rule or v2 witness referenced.
    pat = (UPat.var("a") < UPat.cvar("b")).where(UPat.cvar("c"), UPat.var("y"))
    pm = PatternMatcher([(pat, lambda a,b,c,y: y.maximum(c) if b.val!=c.val and y is a+(c.val-b.val) else None)])
    selected = targets(pm,"custom",{Ops.WHERE},[0],["weakint"])
    result,_ = run(pm,selected,seeds=[19,47],budget=32,prior={},vocabulary=None,limit=256)
    for r in result["groups"][selected[0].key]["runs"].values():
        assert "replace" in r["ordered"]["labels"]
        assert any(e["ordered_check"]["status"]=="equal" for e in r["evidence"])
