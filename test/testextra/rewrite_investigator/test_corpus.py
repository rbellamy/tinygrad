from pathlib import Path
import pytest
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.rewrite_investigator.corpus import Corpus, Curator, Entry, unique
from extra.rewrite_investigator.shared import certify
from extra.rewrite_investigator.rules import Trace
from extra.rewrite_investigator.sampling import POLICIES, checked, make_space, search


def test_snapshot_and_stale_writer(tmp_path: Path) -> None:
    name = tmp_path/"scratch"/"inputs.json"
    a,b = Corpus(name),Corpus(name)
    a.data = Corpus(Path(__file__).resolve().parents[3] / "extra/rewrite_investigator/seeds/learned.json").data
    a.save()
    with pytest.raises(RuntimeError): b.save()
    assert not name.with_suffix(".json.lock").exists()
    current = Corpus(name)
    assert a.data==current.data
    assert all(len(unique(es))==32 for es in current.data.values())
    name.write_text('{"version":0}')
    with pytest.raises(ValueError): Corpus(name)


def test_replay_and_refresh(tmp_path: Path) -> None:
    pattern = UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k")))
    pm = PatternMatcher([(pattern,lambda ctx,x,k:x if k.arg>=ctx else None)])
    space = make_space(pattern,Ops.MAX,dtypes.int8,POLICIES["all"],None)
    before,after = (Trace(pm,[0],ctx=v) for v in (1,200))
    trial = search(space,0,before,before,19,128)
    c = Curator()
    c.observe(space,trial,"initial")
    entries = c.select(limit=8)
    assert len(entries[0].graphs)==2 and len(unique(entries))<=8
    assert c.select(limit=8)==entries
    db = Corpus(tmp_path/"max.json")
    db.data["max"] = entries
    db.save()
    prior = Corpus(db.file).data["max"]
    warm = search(space,0,before,before,83,32,archive=(e.graphs for e in prior))
    assert warm["ordered"]["first"]==2
    assert len({tuple(p[0]) for p in warm["probes"]})==32
    assert warm["sources"].count("replay")==len(unique(prior))
    stale = search(space,0,after,after,83,32,archive=(e.graphs for e in prior))
    assert stale["ordered"]["labels"]=={"decline":32}
    fresh = Curator()
    fresh.observe(space,stale,"next")
    assert any(row["observed"]=="decline" and row["expected"]=="replace" for row in fresh.changes(prior))
    assert all(len(e.graphs)==1 for e in fresh.select(prior,8))
    faulty = [Entry("bad",("`unsupported`",)),Entry("old",("%0 = const 0",))]
    retry = search(space,0,before,before,47,32,archive=(e.graphs for e in faulty))
    assert sum(retry["unavailable"].values())==2 and retry["sources"]==["search"]*32


def test_certified_correlation() -> None:
    p,q = [UOp.param(i,dtypes.int8,(),vmin_vmax=(-128,127)) for i in range(2)]
    zero = p.alu(Ops.SUB,p)
    assert checked(zero)=="possible_overflow" and certify(zero) is None
    assert certify(p.alu(Ops.SUB,q))=="possible_overflow"
    assert certify((zero+127)+1)=="possible_overflow"
    assert certify(zero.alu(Ops.DIV,UOp.const(0)))=="possible_zero"
    # Correlation in one term must never excuse overflow in another.
    assert certify(zero+(p*2))=="possible_overflow"
