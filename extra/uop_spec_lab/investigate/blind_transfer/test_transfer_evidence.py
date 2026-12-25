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
