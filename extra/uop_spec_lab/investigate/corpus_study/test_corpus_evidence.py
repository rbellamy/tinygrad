"""Validate historical inputs and scores without executing future versions of the target matcher."""
import hashlib, json
from collections import Counter
from pathlib import Path

FROZEN = Path(__file__).resolve().parent/"frozen"


def test_provenance_and_persistence() -> None:
    for name,digest in json.loads((FROZEN/"sha256.json").read_text()).items():
        assert hashlib.sha256((FROZEN/name).read_bytes()).hexdigest()==digest
    def roots(tier: str) -> dict[str,set[str]]:
        db = json.loads((FROZEN/f"{tier}.json").read_text())
        assert db["version"]==1
        return {key:{g for e in entries for g in e["graphs"]} for key,entries in db["targets"].items()}
    initial,learned,continued = map(roots,("census","learned","continued"))
    for db in (initial,learned,continued): assert len(db)==6 and {len(v) for v in db.values()}=={32}
    assert not any(" = sub " in g for key in initial for g in initial[key])
    for key in ("103/CMPLT","109/CMPLT"):
        assert any(" = sub " in g for g in learned[key]-initial[key])
        assert any(" = sub " in g for g in continued[key])
    imports = json.loads((FROZEN/"imports.json").read_text())
    for groups in imports.values():
        assert sum(g["historical"] for g in groups.values())==10752
        assert sum(g["admissible"] for g in groups.values())==10166


def test_probes_and_contrasts() -> None:
    scores = json.loads((FROZEN/"scores.json").read_text())
    assert len(scores)==7
    for arm,score in scores.items():
        groups = json.loads((FROZEN/f"{arm}-runs.json").read_text())["groups"]
        counts: Counter[str] = Counter()
        for key,group in groups.items():
            assert set(group["runs"])=={"19","47","83"}
            for r in group["runs"].values():
                counts.update(r["sources"])
                assert not r["errors"] and not r["unavailable"]
                assert r["sources"].count("replay")== (0 if arm=="cold" else 32)
                assert len({tuple(row[0]) for row in r["probes"]})==len(r["probes"])==128
                assert 128+sum(r["rejected"].values())==r["tried"]
        assert counts==score["counts"] and counts.total()==2304
        hits = score["hits"]
        assert score["overall"]==[sum("/" in k for k in hits),sum("@" in k for k in hits)]
        for feature,by_seed in hits.items():
            key = "123/"+feature.split("@")[0] if "@" in feature else feature.split("/")[0]+"/CMPLT"
            for seed,v in by_seed.items():
                r = groups[key]["runs"][seed]
                yes,no = [r["probes"][v[k]] for k in ("yes","no")]
                assert yes[2]=="replace" and yes[3]==int(key.split("/")[0]) and no[2]=="decline"
                assert sum(a!=b for a,b in zip(yes[0],no[0],strict=True))==1
                assert v["first"]==1+max(v["yes"],v["no"])
                assert v["sources"]==[r["sources"][v[k]] for k in ("yes","no")]
    assert scores["cold"]["overall"]==[2,9]
    assert scores["full"]["replay"]==[4,12]
    assert scores["restart"]["replay"]==[7,12]
    for arm,bound in (("full",45),("restart",10)):
        assert list(scores[arm]["seeds"].values())==[[7,12]]*3
        assert max(v["first"] for h in scores[arm]["hits"].values() for v in h.values())==bound
