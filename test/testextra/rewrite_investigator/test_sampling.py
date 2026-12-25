"""Synthetic controls for adaptive sampling. No imports of held-out registrations."""
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.rewrite_investigator.guards import campaign
from extra.rewrite_investigator.sampling import POLICIES, Trace, boundaries, checked, make_space, search
from extra.rewrite_investigator.rules import validated
from extra.rewrite_investigator.corpus import Curator, unique

P = UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k")))


def test_edges_and_operand_orders() -> None:
    for dt in (dtypes.int8,dtypes.uint8,dtypes.int16,dtypes.uint32):
        values = boundaries(dt)
        assert values[:2]==[dt.min,dt.min+1] and values[-2:]==[dt.max-1,dt.max]
        assert 0 in values and 1 in values
    for order in (True,False):
        operands = (UPat.var("x",dtypes.ints),UPat.cvar("k"))
        p = UPat(Ops.CMPEQ,dtypes.bool,src=operands if order else operands[::-1])
        s = make_space(p,Ops.CMPEQ,dtypes.int8,POLICIES["all"],None)
        assert validated(s.base) and s.base.dtype==dtypes.bool
        assert s.base.src[int(not order)].dtype==dtypes.int8
        assert any(v.op is Ops.CONST and v.arg==-128 for a in s.axes for v in a.values)


def test_budget_replay_and_prefix() -> None:
    pm = PatternMatcher([(P,lambda ctx,x,k: x if k.arg>=ctx else None)])
    recorder = Trace(pm,[0],ctx=1)
    fixed = make_space(P,Ops.MAX,dtypes.int8,POLICIES["fixed"],None)
    full = make_space(P,Ops.MAX,dtypes.int8,POLICIES["all"],lambda slot,dt:[] if dt in dtypes.weaks else [UOp.param(99,dt,())])
    legacy = campaign(fixed,0,recorder,recorder,19,64,True,check=checked)
    original = search(fixed,0,recorder,recorder,19,64,fixed=fixed,policy=POLICIES["fixed"])
    assert original["probes"]==legacy["probes"]
    x = search(full,0,recorder,recorder,19,64,fixed=fixed,policy=POLICIES["all"])
    assert x["probes"][:16]==legacy["probes"][:16]
    assert not x["errors"] and x["schedule"]["sibling"]>0 and x["schedule"]["discovery"]>0
    assert x==search(full,0,recorder,recorder,19,64,fixed=fixed,policy=POLICIES["all"])
    curator = Curator()
    curator.observe(fixed,original,"initial")
    bank = unique(curator.select(limit=8))
    assert len(bank)>=2
    more = search(full,0,recorder,recorder,83,64,fixed=fixed,policy=POLICIES["all"],archive=bank)
    assert more["schedule"]["replay"]==len(bank)
    assert len({tuple(row[0]) for row in more["probes"]})==64
    assert more["ordered"]["first"]==2 and more["tried"]==64+sum(more["rejected"].values())
    # A retained case is checked again even if callback decisions changed.
    changed = Trace(pm,[0],ctx=200)
    new = search(full,0,changed,changed,83,64,fixed=fixed,policy=POLICIES["all"],archive=bank)
    assert new["ordered"]["labels"]=={"decline":64}


def test_priority_and_no_fabricated_declines() -> None:
    pm = PatternMatcher([(P,lambda x,k: x),(P,lambda x,k: x if k.arg else None)])
    fixed = make_space(P,Ops.MAX,dtypes.uint8,POLICIES["fixed"],None)
    for policy in POLICIES.values():
        space = make_space(P,Ops.MAX,dtypes.uint8,policy,None)
        r = search(space,1,Trace(pm,[1]),Trace(pm,[0,1]),7,32,fixed=fixed,policy=policy)
        assert not r["errors"] and r["ordered"]["labels"]=={"skipped":32}
        assert "first" not in r["ordered"] and all(c.arg>=0 for c in space.axes[1].values)
