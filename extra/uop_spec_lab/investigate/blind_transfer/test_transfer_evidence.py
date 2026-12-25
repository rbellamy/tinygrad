"""Recompute counts from the two historical matcher runs without dispatching current rules."""
import hashlib, json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE/"frozen"


def test_seals() -> None:
    manifest = json.loads((FROZEN/"manifest.json").read_text())
    for key,path in (("donors","corpus_study/frozen/learned.json"),("catalog","blind_vocab/frozen/catalog.json")):
        assert manifest[key]==hashlib.sha256((HERE.parent/path).read_bytes()).hexdigest()
    assert manifest["modes"]["1"]==manifest["modes"]["0"]
    for name,meta in manifest["modes"]["1"].items():
        assert name==meta["file"] and hashlib.sha256((FROZEN/name).read_bytes()).hexdigest()==meta["sha256"]


def test_charged_trials() -> None:
    for arm in ("cold","individual","paired","direct","combined","cold-train","paired-train"):
        data = json.loads((FROZEN/f"{arm}.json").read_text())
        seeds = {"11"} if data["training"] else {"19","47","83"}
        assert set(data["groups"])=={f"{i}/WHERE" for i in (65,66,90,91,93,94,95,99,100)}
        for key,group in data["groups"].items():
            assert set(group["runs"])==seeds
            for r in group["runs"].values():
                rows = r["probes"]
                assert len({tuple(p) for p,_,_,_ in rows})==len(rows)==128
                assert len(r["sources"])==128 and r["tried"]==len(rows)+sum(r["rejected"].values())
                assert r["sources"].count("mutation")+r["sources"].count("replay")<=32
                assert Counter(row[2] for row in rows)==r["ordered"]["labels"]
                first = None
                for j,(p,iso,act,winner) in enumerate(rows):
                    if act=="skipped":
                        assert winner<int(key.split("/")[0])
                        continue
                    if act not in ("decline","replace"): continue
                    assert iso==act
                    if first is None and any({act,b}=={"replace","decline"} and sum(x!=y for x,y in zip(p,q,strict=True))==1
                                             for q,_,b,_ in rows[:j]): first = j+1
                assert r["ordered"].get("first")==first


def test_followup_preserved_all_contrasts() -> None:
    manual = json.loads((HERE/"manual.json").read_text())
    reference = {f"{r['rule']}/{r['label']}" for r in manual if not r["expect"]}
    assert len(reference)==10
    for name in ("frozen","followup","retained","balanced"):
        folder = HERE/name
        manifest = json.loads((folder/"manifest.json").read_text())
        assert manifest["modes"]["0"]==manifest["modes"]["1"]
        for file,meta in manifest["modes"]["1"].items():
            assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==meta["sha256"]
        scores = json.loads((HERE/f"{name}-scores.json").read_text())
        for key,score in scores.items():
            arm = key.removesuffix("_new")
            data = json.loads((folder/f"{arm}.json").read_text())
            seeds = ("113","137","173") if key.endswith("_new") else ("19","47","83")
            assert set(score["features"])<=reference
            assert score["controls"]==21 and sum(score["sources"].values())==3456
            if name=="frozen": assert score["per_seed"]==[2,2,2]
            if name in ("retained","balanced"):
                assert set(score["features"])==reference
                assert score["per_seed"]==[10,10,10] and score["attribution"]=={"prefix":30}
            for g in data["groups"].values():
                for seed in seeds:
                    r = g["runs"][seed]
                    assert not r["errors"] and not r["unavailable"]
                    assert len({tuple(x[0]) for x in r["probes"]})==len(r["probes"])==128
                    assert sum(s!="search" for s in r["sources"])<=32
            for feature,hits in score["features"].items():
                for seed,v in hits.items():
                    assert seed in seeds
                    rule = feature.split("/")[0]
                    r = data["groups"][rule+"/WHERE"]["runs"][seed]
                    a,b = (r["probes"][v[k]] for k in ("yes","no"))
                    assert a[2]=="replace" and a[3]==int(rule) and b[2]=="decline"
                    assert sum(x!=y for x,y in zip(a[0],b[0],strict=True))==1
                    assert v["first"]==max(v["yes"],v["no"])+1
                    if name in ("retained","balanced"):
                        assert v["first"]<=19 and r["sources"][v["yes"]]==r["sources"][v["no"]]=="replay"


def test_scored_inputs_never_enter_training() -> None:
    for folder,methods in ((FROZEN,("cold","paired")),(HERE/"followup",("related","expanded"))):
        for method in methods:
            training = json.loads((folder/f"{method}-train.json").read_text())
            assert training["training"]
            for g in training["groups"].values():
                assert set(g["runs"])=={"11"}
                assert len(g["runs"]["11"]["probes"])==128 and not g["runs"]["11"]["errors"]
            for kind in ([folder] if folder==FROZEN else [folder,HERE/"retained"]):
                db = json.loads((kind/f"{method}-corpus.json").read_text())
                for entries in db["targets"].values():
                    assert len({u for e in entries for u in e["graphs"]})<=32
                    assert all(e["source"].split("/")[1]=="11" for e in entries)


def test_branch_feasibility_and_budget() -> None:
    runs = json.loads((HERE/"branches.json").read_text())
    for arm in ("balanced","balanced_expanded"):
        training = json.loads((HERE/f"balanced/{arm}-train.json").read_text())
        assert training["training"] and len(training["groups"])==9
        for g in training["groups"].values():
            assert list(g["runs"])==["11"] and not g["runs"]["11"]["errors"]
            assert len(g["runs"]["11"]["probes"])==128
        assert len(runs[arm])==10
        for witnesses in runs[arm].values():
            assert set(witnesses)=={"19","47","83","113","137","173"}
            assert max(witnesses.values())<=19
