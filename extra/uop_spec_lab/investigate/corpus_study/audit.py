"""Attribute current paired decisions with the historical scorers, after sampling has finished."""
from __future__ import annotations
import argparse, json, hashlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from tinygrad.uop.ops import PatternMatcher
from tinygrad.uop.symbolic import sym
from ..blind_guards.manual import return_line
from ..blind_vocab.audit import mechanism
from ..corpus import Corpus, unique
from ..guards import Point, Space, contrast
from ..rules import Row, validated
from ..sampling import checked
from .compare import ARMS
from .seed import HERE, TARGETS, domain, name
from .shared import certify, shared_inputs


def groups(folder: Path, arm: str) -> Iterator[tuple[int,str,Space,str,Row]]:
    data = json.loads((folder/f"{arm}-runs.json").read_text())
    tier,shared = ARMS[arm]
    assert data["shared"]==shared and data["budget"]==128
    before = Corpus(folder/f"{tier}.json")
    for i,op in TARGETS:
        key = name(i,op)
        entries = before.data.get(key,[])
        space = domain(i,op)
        if shared: shared_inputs(space,entries)
        group = data["groups"][key]
        assert [len(a.values) for a in space.axes]==group["axes"]
        assert set(group["runs"])=={"19","47","83"}
        for seed,r in group["runs"].items():
            assert not r["errors"] and not r["unavailable"]
            assert len(r["probes"])==len(r["sources"])==128
            assert len({space.build(tuple(pt)) for pt,_,_,_ in r["probes"]})==128
            replayed = [validated(space.build(tuple(row[0]))) for row,src in zip(r["probes"],r["sources"],strict=True) if src=="replay"]
            assert replayed==unique(entries) and len(replayed)<=32
            yield i,key,space,seed,r


def reference() -> set[str]:
    cmplt = json.loads((HERE.parent/"blind_vocab/manual.json").read_text())
    division = json.loads((HERE.parent/"blind_guards/manual.json").read_text())
    return {f"{x['rule']}/{x['feature']}" for x in cmplt if not x["expect"]} | {
        f"{x['key'].split('/')[1]}@{x['line']}" for x in division if x["key"].startswith("123/") and x["predict"]}


def score(folder: Path, arm: str, witnesses: Row) -> Row:
    hits: Row = {}
    counts: Counter[str] = Counter()
    actions: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    certified = 0
    for i,key,space,seed,r in groups(folder,arm):
        rows = r["probes"]
        single = PatternMatcher([sym.patterns[i]])
        points: list[Point] = [tuple(p) for p,_,_,_ in rows]
        inputs = [space.build(pt) for pt in points]
        for u in inputs:
            assert space.pattern.match(u,{})
            if checked(u):
                assert ARMS[arm][1] and certify(u) is None
                certified += 1
        counts.update(r["sources"])
        actions.update(row[2] for row in rows)
        rejected.update(r["rejected"])
        declines = [k for k,b in enumerate(rows) if b[2]=="decline"]
        for j,(_,_,action,winner) in enumerate(rows):
            if action!="replace": continue
            assert winner==i
            partners = [k for k in declines if contrast(space,points[j],points[k]) is not None]
            if i==123 and partners:
                out,line = return_line(inputs[j],single)
                assert out is not None and line is not None
            for k in partners:
                if i==123: feature = f"{key.split('/')[1]}@{line}"
                elif label:=mechanism(i,inputs[j],inputs[k]): feature = f"{i}/{label}"
                else: continue
                cost = max(j,k)+1
                best = hits.setdefault(feature,{})
                if seed in best and best[seed]["first"]<=cost: continue
                best[seed] = dict(first=cost,yes=j,no=k,sources=[r["sources"][j],r["sources"][k]])
                if feature not in witnesses or cost<witnesses[feature]["first"]:
                    witnesses[feature] = dict(seed=seed,first=cost,replace=validated(inputs[j]),decline=validated(inputs[k]))
    assert counts.total()==2304 and set(hits)<=reference()
    def total(seed: str | None, div: bool, replay: bool=False) -> int:
        return sum(any((seed is None or s==seed) and (not replay or v["sources"]==["replay","replay"]) for s,v in by_seed.items())
                   for f,by_seed in hits.items() if ("@" in f)==div)
    return dict(counts=counts,actions=actions,rejected=rejected,exhaustively_admitted=certified,
                overall=[total(None,False),total(None,True)],replay=[total(None,False,True),total(None,True,True)],
                seeds={s:[total(s,False),total(s,True)] for s in ("19","47","83")},hits=hits)


def report(folder: Path) -> None:
    reports: Row = {}
    for arm in ARMS:
        witnesses: Row = {}
        result = reports[arm] = score(folder,arm,witnesses)
        print(arm,result["overall"],result["replay"],result["seeds"],result["counts"],result["exhaustively_admitted"])
        if arm=="full": (folder/"examples.json").write_text(json.dumps(witnesses,indent=2)+"\n")
    (folder/"scores.json").write_text(json.dumps(reports,indent=2)+"\n")
    digests = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.glob("*.json")) if f.name!="sha256.json"}
    (folder/"sha256.json").write_text(json.dumps(digests,indent=2)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    report(cli.parse_args().folder)
