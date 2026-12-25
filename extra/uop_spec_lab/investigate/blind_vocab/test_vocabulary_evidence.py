"""Score historical evidence without pinning future tinygrad behavior."""
import hashlib, json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE/"frozen"
ARMS = ("fixed","patterns","traces","combined")


def test_seal_and_provenance() -> None:
    m = json.loads((FROZEN/"manifest.json").read_text())
    assert m["modes"]["0"]==m["modes"]["1"]
    for meta in m["modes"]["1"].values():
        assert meta["exit"]==0 and hashlib.sha256((FROZEN/meta["file"]).read_bytes()).hexdigest()==meta["sha256"]
    raw = (FROZEN/"catalog.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==m["catalog"]
    c = json.loads(raw)
    assert c["excluded"]==["CMPLT"] and sum(c["passes"].values())==352
    assert len({e["uir"] for e in c["entries"]})==61
    assert all("cmplt" not in e["uir"] for e in c["entries"])
    assert Counter(k for e in c["entries"] for k in e["origins"])=={"patterns":46,"traces":21}


def test_rederive_pairs_and_costs() -> None:
    for study in ("holdout","transfer"):
        data = json.loads((FROZEN/f"{study}.json").read_text())["groups"]
        audit = json.loads((HERE/f"{study}-audit.json").read_text())
        assert len(data)==(6 if study=="holdout" else 2)
        for arm in ARMS:
            total: Counter[str] = Counter()
            for key,g in data.items():
                assert not g.get("unsupported") and len(g["runs"])==12
                for j,seed in enumerate((19,47,83)):
                    r = g["runs"][f"{arm}/{seed}"]
                    rows = r["probes"]
                    assert not r["errors"] and len(rows)==len({tuple(v[0]) for v in rows})<=128
                    assert len(rows)+sum(r["rejected"].values())==r["tried"]
                    first = None
                    observed: dict[tuple,set[str]] = {}
                    for n,(coords,_,status,winner) in enumerate(rows,1):
                        total[status] += 1
                        total["probes"] += 1
                        assert (status=="replace")==(winner==int(key.split("/")[0]))
                        if status not in ("replace","decline"): continue
                        for axis in range(len(coords)):
                            group = observed.setdefault((axis,*coords[:axis],*coords[axis+1:]),set())
                            group.add(status)
                            if first is None and len(group)>1: first = n
                    assert first==r["ordered"].get("first")==audit[arm]["first"][key][j]
                    total["ordered_pairs"] += first is not None
                    total["early"] += first is not None and first<=32
            for metric,value in total.items(): assert audit[arm]["counts"][metric]==value
            assert total["probes"]==(1929 if study=="holdout" else 768)


def test_manual_reference_and_census() -> None:
    manual = json.loads((HERE/"manual.json").read_text())
    assert len(manual)==16 and all(r["expect"]==r["isolated"]==(r["winner"]==r["rule"]) for r in manual)
    features = {f'{r["rule"]}/{r["feature"]}' for r in manual if not r["expect"]}
    assert len(features)==7
    holdout = json.loads((HERE/"holdout-audit.json").read_text())
    transfer = json.loads((HERE/"transfer-audit.json").read_text())
    prior = json.loads((HERE.parent/"blind_guards"/"audit.json").read_text())
    for j,arm in enumerate(ARMS):
        assert set(holdout[arm]["mechanisms"])<=features
        assert len(holdout[arm]["mechanisms"])==[2,2,3,2][j]
        assert holdout[arm]["counts"]["ordered_pairs"]==[4,5,6,5][j]
        assert len(transfer[arm]["paired_sites"])==[9,4,8,9][j]
    assert set(transfer["fixed"]["paired_sites"])==set(prior["guided"]["paired_sites"])
    census = json.loads((HERE/"census.json").read_text())
    for arms in census.values():
        for row in arms.values():
            assert sum(row["counts"].values())==row["size"]
            assert len(row["failures"])==row["counts"].get("assertion",0)
    assert len(census["107/CMPLT"]["combined"]["pairs"])==3
    assert {f"{k}@{line}" for k,v in census.items() if k.startswith("123/") for line in v["combined"]["pairs"]}==set(prior["manual_sites"])
