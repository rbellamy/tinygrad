"""Controls for template discovery and guard search, independent of the chosen holdout."""
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.uop_investigator.guards import Space, inadmissible, run
from extra.uop_investigator.rules import validated
from extra.uop_investigator.vocabulary import Miner, Vocabulary, bind, compare, template


def test_canonical_graphs_and_aliases() -> None:
    x,y = UOp.variable("x",0,7),UOp.variable("y",0,20)
    expr = template(x*4+x*4,2)
    assert expr is not None and expr is template(y*16+y*16,2)
    assert expr is not template(x*4+y*4,2)
    assert template(x+y+UOp.variable("z",0,15),2) is None
    assert template(UOp.const(4)+UOp.const(1),1) is None
    assert template(x*4+x*7,2) is not expr
    v = bind(expr,1,dtypes.int8,0)
    assert v.dtype==dtypes.int8 and v.src[0] is v.src[1]
    validated(v)


def test_exclusion_and_provenance() -> None:
    p = UPat.var("x")
    def forbidden(**kwargs): raise AssertionError("inspected donor callback")
    m = Miner({Ops.MUL})
    m.patterns(PatternMatcher([(p+2,forbidden),((p+1)*2,forbidden)]))
    x = UOp.variable("x",0,8)
    m.graph((x*3)+1,"traces","blocked")
    m.graph(x+7,"traces","seen")
    c = m.catalog()
    assert len(c["entries"])==1
    assert c["entries"][0]["origins"]==dict(patterns=["0"],traces=["seen"])


def test_union_and_transfer() -> None:
    m = Miner(set())
    x = UOp.variable("x",0,15)
    m.graph(x%4,"patterns","example")
    m.graph(x//3,"traces","example")
    c = m.catalog()
    for dt in (dtypes.weakint,dtypes.int8):
        a,b,both = [set(Vocabulary(c,kind)(0,dt)) for kind in ("patterns","traces","combined")]
        assert a and b and a|b==both
        assert not Vocabulary(c,"fixed")(0,dt)
        for u in both:
            assert u.dtype==dt and inadmissible(u) is None
            validated(u)
    p = UPat(Ops.ADD,src=(UPat.var("x"),UPat.const(1)))
    pm = PatternMatcher([(p,lambda x: x if x.op is Ops.MOD else None)])
    reference = run(pm,[0],[5],100)["0/ADD"]["runs"]["guided/5"]
    trial = compare(pm,[0],c,[5],100)["0/ADD"]["runs"]
    assert reference==trial["fixed/5"]
    assert {k for k,r in trial.items() if r["ordered"].get("first")}=={"combined/5","patterns/5"}
    assert len(Space(p,Ops.ADD,Vocabulary(c,"combined")).axes)==1


def test_parallel_literal_binding_does_not_cascade():
    from extra.uop_investigator.vocabulary import bind
    x = UOp.variable("p0",0,15)
    root = bind((x+2)//3,0,dtypes.weakint,1)
    assert root.src[0].src[1] is UOp.const(3)
    assert root.src[1] is UOp.const(4)
