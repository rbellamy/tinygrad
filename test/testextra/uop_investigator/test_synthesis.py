"""Constraint controls use new native patterns, not learned witnesses or production rewrite decisions."""
import itertools
import pytest
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from tinygrad.uop.spec import spec_tensor, type_verify
from extra.uop_investigator import roundtrip
from extra.uop_investigator.domains import Unresolved, synthesize
from extra.uop_investigator.rules import Space
from extra.uop_investigator.rules import make_space, POLICIES


def admit(p: UPat, root: UOp) -> None:
    type_verify(root,spec_tensor)
    if not p.match(root,{}): raise ValueError("native mismatch")
    assert roundtrip(root)


def test_compound_equality_propagates_to_earlier_wildcard():
    left = UPat(Ops.MUL,src=(UPat.var("x"),UPat.var("y")),name="same")
    right = UPat(Ops.MUL,src=(UPat.cvar("z",arg=3),UPat.var("w")),name="same")
    p = UPat(Ops.ADD,src=(UPat.var("same"),UPat(Ops.ADD,src=(left,right))))
    space = Space(p,Ops.ADD)
    assert len(space.axes)==1 and len(space.axes[0].paths)==3
    for point in itertools.islice(itertools.product(*(range(len(a.values)) for a in space.axes)),32):
        root = space.build(point)
        assert root.src[0] is root.src[1].src[0] is root.src[1].src[1]
        assert root.src[0].src[0] is UOp.const(3)
        admit(p,root)


def test_late_equalities_prune_large_disjunction_product():
    # 2**15 nominal combinations. Later mandatory bindings determine all choices,
    # without querying the target matcher or requiring a probe of each combination.
    values = tuple((i+1)%2 for i in range(15))
    choices = tuple(UPat.any(UPat.cvar(f"k{i}",arg=0),UPat.cvar(f"k{i}",arg=1)) for i in range(len(values)))
    constraints = tuple(UPat.cvar(f"k{i}",arg=v) for i,v in enumerate(values))
    p = UPat(Ops.STACK,src=choices+constraints)
    c = synthesize(p,Ops.STACK,dtypes.weakint,lambda u:admit(p,u),limit=1)
    assert c.attempts==1 and tuple(u.arg for u in c.root.src)==values+values


def test_native_spec_alternatives_and_backtracking():
    # The spec clauses are structural sources only. The independent admission
    # deliberately rejects the first native clause's witness.
    def forbidden(**kwargs): raise AssertionError("consulted a spec callback during construction")
    p = UPat(Ops.STACK,src=UPat.cvar())
    clauses = [UPat(Ops.STACK,src=(UPat.const(1),UPat.const(2))),UPat(Ops.STACK,src=(UPat.const(9),UPat.const(8)))]
    spec = PatternMatcher([(q,forbidden) for q in clauses])
    def accept(u):
        admit(p,u)
        if tuple(x.arg for x in u.src)!=(9,8): raise ValueError("not the selected witness")
    with pytest.raises(Unresolved): synthesize(p,Ops.STACK,None,accept,spec=spec,limit=1)
    c = synthesize(p,Ops.STACK,None,accept,spec=spec,limit=16)
    assert c.attempts>1 and tuple(x.arg for x in c.root.src)==(9,8)


def test_named_cycle_and_impossible_result_dtype():
    cycle = UPat(Ops.ADD,src=(UPat.var("self"),UPat.var()),name="self")
    mismatch = UPat(Ops.CMPEQ,dtypes.weakint)
    for p in (cycle,mismatch):
        with pytest.raises(Unresolved): synthesize(p,p.op[0],None,lambda u:admit(p,u),limit=16)


def test_scalar_domain_is_a_constraint_not_the_structural_definition():
    p = UPat(Ops.ADD,src=(UPat.any(UPat(Ops.AFTER,src=(UPat.var(),UPat.var())),UPat.var()),UPat.var()))
    space = Space(p,Ops.ADD)
    assert space.base.src[0].op is Ops.AFTER
    scalar = make_space(p,Ops.ADD,dtypes.weakint,POLICIES["fixed"],None,scalar=True)
    assert scalar.base.src[0].op is Ops.PARAM
    admit(p,scalar.base)


def test_spec_scopes_do_not_equate_unrelated_operations():
    # Native specs commonly reuse the binding name x at unrelated root occurrences.
    p = UPat(Ops.ADD,src=(UPat(Ops.MUL,src=(UPat.var("a"),UPat.var("b"))),UPat.var("c")))
    root = synthesize(p,Ops.ADD,None,lambda u:admit(p,u),limit=1).root
    assert root.src[0].src[0] is not root.src[1]


@pytest.mark.parametrize("op",[Ops.PAD,Ops.SHRINK])
def test_broad_terminal_choices_find_shape_witness(op):
    # Spec declares three sources but shape validity is procedural. A scalar
    # data value and two native empty shape STACKs form a legal rank-zero view.
    p = next(p for p,_,_ in spec_tensor.pdict[op] if p.strict_length and p.required_len==3)
    def accept(root):
        admit(p,root)
        if root._shape!=() or root.src[1:]!=(UOp(Ops.STACK),UOp(Ops.STACK)): raise ValueError("not a rank-zero shape witness")
    c = synthesize(p,op,None,accept,broad=True)
    assert c.root.src[1:] == (UOp(Ops.STACK),UOp(Ops.STACK))


def test_scalar_prefilter_is_conservative():
    from tinygrad.dtype import Invalid
    from extra.uop_investigator.oracle import potentially_supported
    bad = UPat(Ops.ADD,src=(UPat.var(),UPat.const(Invalid)))
    assert not potentially_supported(bad,Ops.ADD)
    assert not potentially_supported(UPat(Ops.RANGE))
    assert potentially_supported(UPat.any(bad,UPat(Ops.ADD,src=(UPat.var(),UPat.var()))),Ops.ADD)
    # A repeated child is optional at the structural level, so do not rule
    # out a zero-source case merely because its repeated pattern is excluded.
    assert potentially_supported(UPat(Ops.STACK,src=UPat(Ops.RANGE)))
    with pytest.raises(ValueError,match="mandatory native constraint"):
        make_space(bad,Ops.ADD,dtypes.weakint,POLICIES["fixed"],None,scalar=True)


def test_multiple_structures_share_budget_and_do_not_create_false_contrasts():
    from extra.uop_investigator.campaign import domain, run, targets
    from extra.uop_investigator.rules import contrast
    # Second branch has a different number of free coordinates, so its point
    # must not be interpreted as a mutation of the first structural assignment.
    p = UPat(Ops.ADD,src=(UPat.any(
        UPat(Ops.MUL,src=(UPat.var("x"),UPat.const(2)),name="v"),
        UPat(Ops.MAX,src=(UPat.var("x"),UPat.var()),name="v")),UPat.cvar("k")))
    pm = PatternMatcher([(p,lambda x,v,k:v+k+1 if v.op is Ops.MUL else None)])
    chosen = targets(pm,"custom",{Ops.ADD},[],["weakint"])
    space = domain(p,Ops.ADD,dtypes.weakint,None)
    assert {c.base.src[0].op for c in space.charts}=={Ops.MUL,Ops.MAX}
    assert {len(c.axes) for c in space.charts}=={2,3}
    points = [space.pack(i,(0,)*len(c.axes)) for i,c in enumerate(space.charts)]
    for pt in points:
        root = space.build(pt)
        admit(p,root)
        assert space.build(space.coordinates(root)) is root
    assert contrast(space,*points[:2]) is None
    def investigate(n,prior):
        report,bank = run(pm,chosen,seeds=[29],budget=32,prior=prior,vocabulary=None,relations=False,solutions=n)
        return report["groups"][chosen[0].key]["runs"]["29"],bank
    single,_ = investigate(1,{})
    multi,bank = investigate(4,{})
    assert single["isolated"]["labels"]=={"replace":32}
    assert set(multi["isolated"]["labels"])=={"replace","decline"}
    assert "first" not in multi["isolated"]  # different structures are not a one-axis contrast
    assert sum(multi["chart_probes"].values())==len(multi["probes"])==32
    assert multi["tried"]<=32*24
    assert len({e["uir"] for e in multi["evidence"]})==32
    warm,_ = investigate(4,bank)
    assert "replay" in warm["sources"] and len(warm["probes"])<=32


def test_identical_witnesses_can_have_different_value_domains():
    p = UPat(Ops.ADD,src=(UPat.var("x"),UPat.any(UPat.const(1),UPat.cvar())))
    space = Space(p,Ops.ADD,solutions=4)
    charts = [c for c in space.charts if c.base.src[1] is UOp.const(1)]
    assert {len(c.axes) for c in charts}=={1,2}
    assert charts[0].base is charts[1].base


@pytest.mark.parametrize("anchor",[137,1009,65521])
def test_fixed_native_literal_supplies_joint_value_constraints(anchor):
    from extra.uop_investigator.campaign import run, targets
    from extra.uop_investigator import read_uir
    # The rule threshold is exposed only as a native fixed literal in a
    # different subtree. No callback inspection, mined vocabulary or corpus.
    p = UPat(Ops.ADD,src=(UPat(Ops.MUL,src=(UPat.var("x"),UPat.const(anchor)),name="a"),UPat.cvar("k")))
    pm = PatternMatcher([(p,lambda a,x,k,threshold=anchor:a+k+0 if k.arg==threshold else None)])
    selected = targets(pm,"custom",{Ops.ADD},[],["weakint"])
    report,_ = run(pm,selected,seeds=[37],budget=32,prior={},vocabulary=None)
    r = report["groups"][selected[0].key]["runs"]["37"]
    roots = [read_uir(e["uir"]) for e in r["evidence"]]
    assert any(a.src[1].arg==anchor for a in roots)
    assert "first" in r["isolated"] and "first" in r["ordered"]
    assert all(e["ordered_check"]["status"]!="mismatch" for e in r["evidence"])
    assert len(roots)<=32


def test_donor_pairs_use_same_projection_engine_without_callback_or_corpus_decisions():
    from extra.uop_investigator.vocabulary import Entry
    from extra.uop_investigator.campaign import admissible, domain
    from extra.uop_investigator.vocabulary import Fragments, propose
    from extra.uop_investigator.rules import validated
    p = UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k")))
    space = domain(p,Ops.MAX,dtypes.weakint,None)
    x = UOp.variable("donor",0,4)
    donor = Entry("untrusted-decision",(validated(x+137),validated(x+138)))
    fragments = Fragments([donor],{Ops.MAX})
    points,attempts = propose(space,29,32,admissible,False,fragments)
    assert points and len(points)%2==0 and len(points)<=8 and attempts<=32*24
    for a,b in zip(points[::2],points[1::2],strict=True):
        assert space.split(a)[0]==space.split(b)[0]
        assert sum(x!=y for x,y in zip(a,b,strict=True))==1
        assert all(p.match(space.build(pt),{}) and admissible(space.build(pt)) is None for pt in (a,b))


def test_seed_local_value_constraints_do_not_depend_on_batch_order():
    from extra.uop_investigator.campaign import run, targets
    p = UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k")))
    pm = PatternMatcher([(p,lambda x,k: x if x.vmin>=k.arg else None)])
    selected = targets(pm,"custom",{Ops.MAX},[],["int8"])
    def probe(seeds):
        report,_ = run(pm,selected,seeds=seeds,budget=32,prior={},vocabulary=None)
        return report["groups"][selected[0].key]["runs"]
    forward,backward = probe([37,53]),probe([53,37])
    assert forward==backward and forward["37"]==probe([37])["37"]
