"""Controls do not read the learned corpus or use the search implementation as ground truth."""
import itertools, random
import pytest
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.uop_investigator.campaign import run, targets
from extra.uop_investigator.rules import Space, contrasts
from extra.uop_investigator.oracle import ambiguous, assignments, evaluate, varies
from extra.uop_investigator.oracle import compare
from extra.uop_investigator.rules import action

P = UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k")))


def test_binding_ambiguity_is_not_semantic_evidence():
    a,b = UOp.variable("x",-1,1),UOp.variable("x",0,2)
    assert ambiguous(a+b) and not ambiguous(a+a)
    with pytest.raises(ValueError,match="ambiguous"): list(assignments(a+b))
    assert compare(a+b,a,32)["status"]=="ambiguous-binding"
    assert varies(a<0) and not varies(a<0,(a<0).where(b,a))
    # Native symbolic inference has one named input, not two independent inputs.
    assert (a+b).sym_infer({"x":1})==2
    a,b = (UOp.param(3,dtypes.int8,(),vmin_vmax=bound) for bound in ((-1,1),(0,2)))
    assert ambiguous(a+b)
    assert compare(a+b,a,32)["status"]=="ambiguous-binding"


def test_bound_parameter_is_not_a_free_coordinate():
    x = UOp.variable("x",-2,3).bind(1)
    assert list(assignments(x))==[{x:1}]
    assert compare(x+1,UOp.const(2),32)==dict(status="equal",assignments=1)


def test_undefined_assignment_does_not_hide_later_mismatch():
    x = UOp.param(0,dtypes.int8,(),vmin_vmax=(-128,-126))
    evidence = compare(x-1,x,32)
    assert evidence["status"]=="mismatch" and evidence["values"]==[-127]


def test_oracle_against_python_and_alpha_renaming():
    # Independent Cartesian grid, no Space, no learned UIR, no native simplifier.
    for lo,hi in ((-3,3),(0,3)):
        a,b = UOp.variable("a",lo,hi),UOp.variable("b",lo,hi)
        expr = (a<b).where(a*b+a,b-a)
        expected = {(x,y): x*y+x if x<y else y-x for x,y in itertools.product(range(lo,hi+1),repeat=2)}
        assert {(e[a],e[b]):evaluate(expr,e.copy()) for e in assignments(expr)}==expected
        x,y = UOp.variable("renamed_x",lo,hi),UOp.variable("renamed_y",lo,hi)
        renamed = expr.substitute({a:x,b:y})
        assert {(e[x],e[y]):evaluate(renamed,e.copy()) for e in assignments(renamed)}==expected
        assert compare(a*b,b*a,100)["status"]=="equal"
        assert compare(expr,expr+1,100)["status"]=="mismatch"


@pytest.mark.parametrize("threshold",[-3,0,3,7])
def test_cold_campaign_detects_unseen_mutants(threshold):
    # A deliberately wrong callback with a synthetic guard, and a correct identity
    # rewrite with the same guard. No production matcher, miner, corpus or transfer.
    def mutant(x,k,t=threshold): return x if k.arg>=t else None
    def good(x,k,t=threshold): return x.maximum(k) + 0 if k.arg>=t else None
    for callback,wrong in ((mutant,True),(good,False)):
        pm = PatternMatcher([(P,callback)])
        selected = targets(pm,"control",{Ops.MAX},[],["weakint"])
        reports,_ = run(pm,selected,seeds=[37],budget=128,prior={},vocabulary=None,relations=False)
        rows = reports["groups"][selected[0].key]["runs"]["37"]
        assert "first" in rows["ordered"]
        from extra.uop_investigator import read_uir
        failures = 0
        for ev in rows["evidence"]:
            root = read_uir(ev["uir"])
            x,k = root.src
            observed = rows["probes"][ev["probe"]][2]
            assert observed==("replace" if k.arg>=threshold else "decline")
            if observed!="replace": continue
            # Reference independent from the checked implementation.
            if x.op is not Ops.PARAM or x.vmax-x.vmin>64: continue
            mismatch = wrong and any(max(v,k.arg)!=v for v in range(x.vmin,x.vmax+1))
            assert ev["ordered_check"]["status"]==("mismatch" if mismatch else "equal")
            failures += mismatch
        assert bool(failures)==wrong


def test_contrast_index_against_brute_force():
    space = Space(P,Ops.MAX)
    rng = random.Random(91)
    points = [space.decode(rng.randrange(space.size)) for _ in range(90)]
    labels = rng.choices(["replace","decline","skipped","identity"],k=len(points))
    expected = {(j,k) for j,a in enumerate(points) for k,b in enumerate(points[:j])
                if {labels[j],labels[k]}=={"replace","decline"} and sum(x!=y for x,y in zip(a,b))==1}
    assert {(j,k) for j,k,_ in contrasts(space,points,labels)}==expected


def test_identity_is_not_a_decline():
    assert action({"calls":[(1,"identity"),(1,"decline")]},1)=="identity"
    assert action({"calls":[(1,"decline"),(1,"identity")]},1)=="identity"


def test_restored_axes_are_replay_only():
    from extra.uop_investigator import read_uir
    from extra.uop_investigator.vocabulary import Entry
    from extra.uop_investigator.rules import validated
    pm = PatternMatcher([(P,lambda x,k:x.maximum(k)+0 if k.arg>=0 else None)])
    selected = targets(pm,"control",{Ops.MAX},[],["weakint"])
    # This compatible graph has a private axis option from a misleading historical source.
    poison = UOp.variable("historical_only",0,5)
    prior = {selected[0].key:[Entry("untrusted-history",(validated(poison.maximum(1)),validated(poison.maximum(-1))))]}
    report,_ = run(pm,selected,seeds=[37],budget=128,prior=prior,vocabulary=None,relations=False)
    group = report["groups"][selected[0].key]
    r = group["runs"]["37"]
    assert r["sources"][:2]==["replay","replay"]
    assert r["ordered"]["first"]==2
    for probe,source,ev in zip(r["probes"],r["sources"],r["evidence"],strict=True):
        if source=="replay": continue
        assert all(i<n for i,n in zip(probe[0],group["fresh_sizes"],strict=True))
        assert poison not in read_uir(ev["uir"]).toposort()
    report,_ = run(pm,selected,seeds=[37],budget=128,prior=prior,vocabulary=None,relations=False,mutate_replay=True)
    r = report["groups"][selected[0].key]["runs"]["37"]
    assert any(source=="search" and poison in read_uir(ev["uir"]).toposort()
               for source,ev in zip(r["sources"],r["evidence"],strict=True))


def test_native_slot_instantiation_and_roundtrip(monkeypatch):
    from extra.uop_investigator import rules as guards, search as search_mod
    from extra.uop_investigator.oracle import evidence
    from extra.uop_investigator.rules import Trace, validated

    # The two unconstrained literal occurrences begin with the same interned
    # CONST. They must still be independent; both uses of x must remain tied.
    x = UPat.var("x")
    p = UPat(Ops.ADD,src=(UPat(Ops.MUL,src=(x,UPat.cvar("a"))),UPat(Ops.ADD,src=(x,UPat.cvar("b")))))
    space = Space(p,Ops.ADD)
    assert len(space.axes)==3 and len(space.axes[0].paths)==2
    rng = random.Random(109)
    for _ in range(100):
        point = space.decode(rng.randrange(space.size))
        bindings = {a.placeholder:a.values[i] for a,i in zip(space.axes,point,strict=True)}
        graph = space.build(point)
        assert graph is space.template.substitute(bindings)
        assert space.coordinates(graph)==point
        assert p.match(graph,{})
    calls = []
    def counted(root):
        calls.append(root)
        return validated(root)
    monkeypatch.setattr(search_mod,"validated",counted)
    pm = PatternMatcher([(p,lambda x,a,b:None)])
    tracer = Trace(pm,[0])
    result = guards.campaign(space,0,tracer,tracer,19,64,False,record=lambda u,s,o,text:evidence(u,s,o,0,uir=text))
    assert len(calls)==len(set(calls))==len(result["probes"])
    assert len(result["evidence"])==len(calls)


def test_native_spec_is_a_structure_source_not_an_oracle(monkeypatch):
    from extra.uop_investigator import domains
    from extra.uop_investigator.rules import construct, validated
    def forbidden(**kwargs): raise AssertionError("spec callback invoked during derivation")
    spec = UPat(Ops.WHERE,src=(UPat(dtype=dtypes.bool),UPat(dtype=(dtypes.int8,dtypes.int16)),UPat(dtype=dtypes.int8)))
    monkeypatch.setattr(domains,"spec_tensor",PatternMatcher([(spec,forbidden)]))
    assert domains.signature(Ops.WHERE,dtypes.int32)==(dtypes.bool,dtypes.int8,dtypes.int8)
    root = next(construct(UPat(Ops.WHERE),Ops.WHERE,dtypes.int32,False)).root
    assert tuple(u.dtype for u in root.src)==(dtypes.bool,dtypes.int8,dtypes.int8)
    assert root.dtype==dtypes.int8
    validated(root)  # independent admission still uses the actual tensor spec


def test_native_repetition_prefix_and_independent_alternatives():
    # The first valid combination is neither "all first" nor "all last".
    left = UPat.any(UPat(Ops.SINK),UPat.var("left"))
    right = UPat.any(UPat.var("right"),UPat(Ops.SINK))
    for pattern in (UPat(Ops.ADD,src=(left,right)),UPat(Ops.ADD,src=(UPat.var("left"),),allow_any_len=True),
                    UPat(Ops.ADD,src=UPat()),UPat(Ops.WHERE,src=UPat())):
        op = pattern.op[0]
        space = Space(pattern,op)
        assert pattern.match(space.base,{})
        assert len(space.base.src)==(3 if op is Ops.WHERE else 2)
        if op is Ops.WHERE: assert space.base.src[0].dtype==dtypes.bool
        for point in itertools.islice(itertools.product(*(range(len(a.values)) for a in space.axes)),8):
            root = space.build(point)
            assert pattern.match(root,{})


def test_native_binding_intersection_and_tied_subtree():
    # A later literal restriction constrains the first wildcard occurrence.
    p = UPat(Ops.ADD,src=(UPat.var("same"),UPat.cvar("same",arg=2)))
    s = Space(p,Ops.ADD)
    assert s.base.src[0] is s.base.src[1] is UOp.const(2)
    assert not s.axes
    # Named compound bindings share each internal slot, even an unnamed literal.
    sub = UPat(Ops.MUL,src=(UPat.var("x"),UPat.cvar()),name="shared")
    p = UPat(Ops.ADD,src=(sub,sub))
    s = Space(p,Ops.ADD)
    assert len(s.axes)==2
    for point in itertools.islice(itertools.product(*(range(len(a.values)) for a in s.axes)),64):
        root = s.build(point)
        assert root.src[0] is root.src[1] and p.match(root,{})
    with pytest.raises(ValueError,match="incompatible binding"):
        Space(UPat(Ops.ADD,src=(UPat.cvar("x",arg=1),UPat.cvar("x",arg=2))),Ops.ADD)


def test_native_fixed_prefix_outside_alu():
    from extra.uop_investigator.domains import construct
    from extra.uop_investigator.rules import validated
    from extra.uop_investigator.oracle import supported
    # No investigator opcode recipe for AFTER: the native target supplies the
    # prefix and the tensor spec admits the scalar graph. The scalar oracle
    # still correctly declines this effect-ordering domain.
    pattern = UPat(Ops.AFTER,src=(UPat.var("value"),UPat.var("dependency")),allow_any_len=True)
    root = next(construct(pattern,Ops.AFTER,dtypes.weakint,False)).root
    assert pattern.match(root,{}) and validated(root)
    assert not supported(root)


def test_indexed_contrasts_respect_source_order_and_duplicate_points():
    space = Space(UPat(Ops.MAX,src=[UPat.var("x"),UPat.cvar("c")]),Ops.MAX,solutions=2)
    # The first component selects a different source order. The last two select actual operand values.
    pts = [(0,0,0),(0,0,1),(1,0,0),(1,1,0),(0,0,0),(0,1,0)]
    labels = ["replace","decline","decline","replace","decline","replace"]
    edges = list(contrasts(space,pts,labels))
    assert [(j,k,rank[2]) for j,k,rank in edges]==[(1,0,1),(3,2,0),(5,4,0)]
