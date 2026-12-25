"""Controls for the guard search without the held-out matcher family."""
from tinygrad import UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.uop_spec_lab.investigate.guards import Observation, Space, contrast, inadmissible, report, run

P = UPat(Ops.ADD,src=(UPat.var("x"),UPat.cvar("k")))


def test_reachability_and_budget() -> None:
    pm = PatternMatcher([(P,lambda x,k: x if k.arg<0 else None),(P,lambda x,k: k if k.arg<0 else None)])
    results = run(pm,[0,1],[11],96)
    assert results==run(pm,[0,1],[11],96)
    for key,group in results.items():
        for r in group["runs"].values():
            assert not r["errors"] and len(r["probes"])==96
            assert r["tried"]==96+sum(r["rejected"].values())
            assert "first" in r["isolated"]
            if key=="0/ADD": assert "first" in r["ordered"]
            else: assert "first" not in r["ordered"] and r["ordered"]["labels"]["skipped"]>0


def test_repeated_binding_and_denominator_domain() -> None:
    x = UPat.var("x")
    space = Space(UPat(Ops.MUL,src=(x,x)),Ops.MUL)
    assert len(space.axes)==1
    for n in range(space.size):
        a,b = space.build(space.decode(n)).src
        assert a is b
    a = UOp.variable("a",-1,7)
    assert inadmissible(UOp(Ops.MOD,(a,a)))=="possible_zero"
    assert inadmissible(UOp(Ops.DIV,(a,UOp.const(-2)))) is None


def test_one_slot_and_adjacency() -> None:
    space = Space(P,Ops.ADD)
    assert contrast(space,(0,1),(1,2)) is None
    assert contrast(space,(0,1),(0,1)) is None
    assert contrast(space,(0,1),(1,1))==(1,1,0)
    rows = [Observation((0,0),"replace","replace",0),Observation((1,3),"decline","decline",None),
            Observation((0,1),"decline","identity",None)]
    assert "first" not in report(space,rows,True)
    assert report(space,rows,False)["distance"]==1
    rows.append(Observation((0,1),"replace","error",None))
    assert "first" not in report(space,rows,True)


def test_controlled_range_and_no_fabricated_boundary() -> None:
    extent = UPat.var("end")
    pat = UPat(Ops.ADD,src=(UPat(Ops.RANGE,src=extent),extent))
    space = Space(pat,Ops.ADD)
    assert len(space.axes)==1 and space.base.src[0].src[0] is space.base.src[1]
    assert inadmissible(space.build((0,)))=="bad_extent"
    report_data = run(PatternMatcher([(P,lambda x,k: x)]),[0],[5],16)["0/ADD"]["runs"]["guided/5"]
    assert report_data["ordered"]=={"labels":{"replace":16}}
