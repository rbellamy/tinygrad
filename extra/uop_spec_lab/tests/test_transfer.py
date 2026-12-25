"""Use structure and validity checks only. No held-out callback dispatch."""
import pytest
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops
from extra.uop_spec_lab.investigate.blind_transfer.run import check, domain, donors, targets
from extra.uop_spec_lab.investigate.corpus import Entry
from extra.uop_spec_lab.investigate.guards import contrast
from extra.uop_spec_lab.investigate.rules import validated
from extra.uop_spec_lab.investigate.transfer import Fragments, rename, transplant


def test_coverage_and_exclusion() -> None:
    assert targets()==[65,66,90,91,93,94,95,99,100]
    assert len(donors().roots)==192 and all(x.op is not Ops.WHERE for x in donors().nodes)
    for i in targets():
        s,_ = domain(i,False)
        assert s.base.dtype==dtypes.weakint and validated(s.base) and s.pattern.match(s.base,{})
        assert all(x.src[0].dtype==dtypes.bool for x in s.base.toposort() if x.op is Ops.WHERE)
        with pytest.raises(ValueError): Fragments([Entry("holdout",(validated(s.base),))],{Ops.WHERE})


def test_pair_projection_and_independent_control() -> None:
    for i in targets():
        s,edits = domain(i,True)
        paired,individual,_ = transplant(s,edits,19,32,check)
        assert len(paired)==len(set(paired))==len(set(individual))==32
        for j in range(0,32,2):
            a,b = paired[j:j+2]
            c,d = individual[j:j+2]
            rank = contrast(s,a,b)
            assert rank is not None and a==c and b[rank[2]]==d[rank[2]] and contrast(s,c,d) is None
        for pt in paired+individual:
            root = s.build(pt)
            assert check(root) is None and validated(root) and s.pattern.match(root,{})


def test_rename_keeps_sharing_within_each_slot() -> None:
    x = UOp.variable("x",1,7)
    a,b = (rename(x+x,j) for j in (0,1))
    assert a.src[0] is a.src[1] and b.src[0] is b.src[1] and a.src[0] is not b.src[0]
    assert (a.src[0].vmin,a.src[0].vmax)==(1,7)


def test_missing_relations_and_extension() -> None:
    from extra.uop_spec_lab.investigate.blind_transfer.repeat import extended
    for expand in (False,True):
        axes = domain(91,expand)[0].axes
        assert all(not any(c in u.toposort() for c in axes[0].values for u in arm.values) for arm in axes[1:])
        new,_ = extended(91,expand)
        for arm in new.axes[1:]:
            assert any(c in u.toposort() for c in new.axes[0].values for u in arm.values)
        original = domain(100,expand)[0]
        lhs = set(original.axes[0].values)
        assert len(lhs.intersection(original.axes[3].values))==(31 if expand else 24)
        assert not any(u.op is Ops.ADD and u.src[0] in lhs and u.src[1].op is Ops.CONST for u in original.axes[3].values)
        new,_ = extended(100,expand)
        assert {-1,0,1}<={u.src[1].arg for u in new.axes[3].values if u.op is Ops.ADD and u.src[0] in lhs and u.src[1].op is Ops.CONST}


def test_cover_preserves_distinct_values_with_identical_topology() -> None:
    from extra.uop_spec_lab.investigate.corpus import contrast_cover, unique
    s,_ = domain(99,False)
    k = s.axes[0].values.index(UOp.const(1))
    assert s.axes[2].values[k].arg==1
    pts = [(k,0,k+d) for d in (-1,0,1,2)]
    r = dict(probes=[(p,"replace",("replace" if j==1 else "decline"),None) for j,p in enumerate(pts)],
             sources=["mutation"]*3+["search"])
    pairs = contrast_cover(s,r,"test")
    assert len(pairs)==2 and set(unique(pairs))=={validated(s.build(pt)) for pt in pts[:3]}


def test_correlated_gate_is_actually_constant() -> None:
    from extra.uop_spec_lab.investigate.integer import varies
    v = UOp.variable("v",-1,1)
    assert not varies(v<v)
    assert varies(v<UOp.const(1))
    assert not varies(v<UOp.const(-1))
