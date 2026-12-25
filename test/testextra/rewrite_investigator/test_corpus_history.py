"""The previously classified 19 CMPLT/DIV/MOD witnesses survive generalization."""
from tinygrad.uop.ops import Ops
from tinygrad.uop.symbolic import sym
from extra.rewrite_investigator.campaign import read_bundled, run, targets
from extra.rewrite_investigator.corpus import unique

# Replay positions from the frozen restart scores; each pair was independently
# classified in the historical study. This test checks the exact input graphs
# and fresh normal-dispatch outcomes, not a newly inferred return-site label.
PAIRS = {
    (103,"CMPLT","int8"): [(0,1),(2,3)],
    (104,"CMPLT","weakint"): [(0,1)],
    (107,"CMPLT","weakint"): [(0,1),(2,3),(4,5)],
    (109,"CMPLT","int8"): [(0,1)],
    (123,"DIV","weakint"): [(0,1),(2,1),(3,4),(5,6),(7,8),(9,1)],
    (123,"MOD","weakint"): [(0,1),(2,3),(4,3),(5,6),(7,8),(9,3)],
}


def test_historical_pairs_at_original_budget():
    prior = read_bundled()
    selected = [t for t in targets(sym,"symbolic",{Ops.CMPLT,Ops.DIV,Ops.MOD},[],["weakint","int8"])
                if (t.index,t.op,t.dtype) in PAIRS]
    assert len(selected)==6
    result,_ = run(sym,selected,seeds=[19,47,83],budget=128,prior=prior,vocabulary=None,relations=False,limit=0)
    for t in selected:
        expected = unique(prior[t.key])
        for r in result["groups"][t.key]["runs"].values():
            replayed = [row["uir"] for row in r["evidence"] if row["probe"]<10]
            assert replayed==expected[:10] and r["sources"][:10]==["replay"]*10
            for yes,no in PAIRS[t.index,t.op,t.dtype]:
                a,b = r["probes"][yes],r["probes"][no]
                assert a[2:]==["replace",t.index] and b[2]=="decline"
                assert sum(j!=k for j,k in zip(a[0],b[0],strict=True))==1
