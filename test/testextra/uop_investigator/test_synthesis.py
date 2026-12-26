"""Constraint controls use new native patterns, not learned witnesses or production rewrite decisions."""
import itertools
import pytest
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from tinygrad.uop.spec import spec_tensor, type_verify
from extra.uop_investigator import roundtrip
from extra.uop_investigator.domains import Unresolved, synthesize
from extra.uop_investigator.guards import Space
from extra.uop_investigator.sampling import make_space, POLICIES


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
