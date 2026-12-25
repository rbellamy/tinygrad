"""Integrated campaign controls; no compiler modifications or external solver."""
import json, random, subprocess, sys
import pytest
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from tinygrad.uop.symbolic import sym
from extra.rewrite_investigator.campaign import TYPES, catalog, domain, pattern_id, read_bundled, restore, run, statistics, targets
from extra.rewrite_investigator.corpus import Corpus, Entry
from extra.rewrite_investigator.guards import inadmissible, random_codes
from extra.rewrite_investigator.oracle import compare
from extra.rewrite_investigator.rules import validated
from extra.rewrite_investigator.vocabulary import Vocabulary

P = UPat(Ops.MAX,src=(UPat.var("x"),UPat.cvar("k")))


def test_independent_oracle_and_limits():
    x = UOp.variable("x",0,5)
    assert compare(x+1,1+x,100)==dict(status="equal",assignments=6)
    bad = compare(x+1,x,100)
    assert bad["status"]=="mismatch" and bad["expected"]==1 and bad["actual"]==0
    assert compare(x+1,1+x,5)["status"]=="unchecked"
    assert compare(x+1,1+x,0)["status"]=="disabled"
    assert compare(x+1,UOp.variable("other",0,5),100)["status"]=="new-parameter"
    assert inadmissible(x.alu(Ops.SHL,UOp.const(10000)))=="shift_out_of_range"


def test_mixed_opcode_selection_and_pattern_identity():
    p = UPat((Ops.ADD,Ops.MUL),name="x")
    pm = PatternMatcher([(p,lambda x:None)])
    chosen = targets(pm,"test",{Ops.ADD},[],["weakint"])
    assert len(chosen)==1 and chosen[0].op=="ADD"
    assert pattern_id(p)==pattern_id(UPat((Ops.MUL,Ops.ADD),name="x"))
    assert pattern_id(p)!=pattern_id(UPat(Ops.ADD,name="x"))
    assert len(set(random_codes(random.Random(1),10**30,128)))==128


def test_snapshot_batch_and_replay(tmp_path):
    pm = PatternMatcher([(P,lambda x,k:x if k.arg>=0 else None)])
    selected = targets(pm,"test",{Ops.MAX},[],["weakint"])
    first,bank = run(pm,selected,seeds=[19],budget=32,prior={},vocabulary=None,relations=False)
    key = selected[0].key
    assert statistics(first)["counts"]["ordered_contrast"]==1
    assert statistics(first)["counts"]["discrepancies"]>0  # deliberate bad replacement
    db = Corpus(tmp_path/"bank.json")
    db.data.update(bank)
    db.save()
    frozen = Corpus(db.file)
    second,_ = run(pm,selected,seeds=[47,83],budget=32,prior=frozen.data,vocabulary=None,relations=False)
    assert frozen.data==bank
    assert all(r["sources"].count("replay")>0 for r in second["groups"][key]["runs"].values())
    assert all(r["ordered"]["first"]==2 for r in second["groups"][key]["runs"].values())


def test_isolated_error_is_not_ordered_error():
    def bad(x,k): raise AssertionError("synthetic failure")
    pm = PatternMatcher([(P,lambda x,k:x),(P,bad)])
    selected = targets(pm,"test",{Ops.MAX},[1],["weakint"])
    report,_ = run(pm,selected,seeds=[19],budget=4,prior={},vocabulary=None,relations=False)
    summary = statistics(report)
    g = report["groups"][selected[0].key]["runs"]["19"]
    assert g["ordered"]["labels"]=={"skipped":4}
    assert g["isolated"]["labels"]=={"error":4}
    assert summary["counts"]["isolated_errors"]==4 and summary["counts"].get("ordered_errors",0)==0


def test_bundled_seeds_reconstruct_and_replay():
    snapshot = read_bundled()
    selected = [t for t in targets(sym,"symbolic",{Ops.CMPLT,Ops.DIV,Ops.MOD,Ops.WHERE},[],TYPES) if t.key in snapshot]
    assert len(selected)==15 and len(snapshot)==15
    vocab = Vocabulary(catalog(sym,{Ops.CMPLT,Ops.DIV,Ops.MOD,Ops.WHERE}),"combined")
    for t in selected:
        s = domain(sym.patterns[t.index][0],Ops[t.op],TYPES[t.dtype],vocab)
        assert restore(s,snapshot[t.key])=={"restored":32}
    # A stale graph does not silently turn into an unrelated input.
    s = domain(P,Ops.MAX,dtypes.weakint,None)
    assert restore(s,[Entry("bad",(validated(UOp.const(7)),))])=={"ValueError":1}


def test_end_to_end_cli(tmp_path):
    corpus,report=tmp_path/"corpus.json",tmp_path/"report.json"
    module=[sys.executable,"-m","extra.rewrite_investigator"]
    cmd=[*module,"fuzz","--rule","91","--dtype","weakint","--budget","16","--bundled","--corpus",str(corpus),"--report",str(report)]
    assert subprocess.run(cmd,capture_output=True,text=True).returncode==0
    data=json.loads(report.read_text())
    key=next(iter(data["groups"]))
    assert data["corpus"]["saved"] and data["summary"]["counts"]["ordered_contrast"]==1
    replay=subprocess.run([*module,"replay",str(report),"--target",key,"--seed","19","--probe","0"],capture_output=True,text=True)
    assert replay.returncode==0 and not json.loads(replay.stdout)["decision_changed"]
    original=corpus.read_bytes()
    assert subprocess.run(cmd,capture_output=True).returncode==2  # no report overwrite
    assert corpus.read_bytes()==original


def test_malformed_corpus(tmp_path):
    f=tmp_path/"bad.json"
    f.write_text('{"version":1,"targets":{"bad":[{"source":"bad","graphs":"not a list"}]}}')
    with pytest.raises(ValueError): Corpus(f)
