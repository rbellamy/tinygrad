"""Recompute budgets and pairs from the historical rows without using the live matcher or the study scorer."""
import hashlib, json, statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE/"frozen"


def test_sealed_trials() -> None:
    manifest = json.loads((FROZEN/"manifest.json").read_text())
    assert manifest["catalog"]==hashlib.sha256((HERE.parent/"blind_vocab/frozen/catalog.json").read_bytes()).hexdigest()
    mode = manifest["modes"]["1"]
    assert mode==manifest["modes"]["0"] and mode["exit"]==0
    scores = json.loads((HERE/"scores.json").read_text())
    assert len(scores)==6 and scores.keys()==mode["files"].keys()
    old = json.loads((FROZEN/"fixed.json").read_text())["groups"]
    for method,meta in mode["files"].items():
        raw = (FROZEN/meta["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==meta["sha256"]
        data = json.loads(raw)
        assert data["method"]==method and data["budget"]==128 and data["offset"]==84
        pairs: dict[str,int] = {}
        counts: Counter[str] = Counter()
        labels: Counter[str] = Counter()
        for key,group in data["groups"].items():
            rule,dt = key.split("/")
            assert dt in (["u8"] if rule=="5" else ["i8","u8"])
            target = 84+int(rule)
            for seed,r in group["runs"].items():
                rows = r["probes"]
                n = len(rows)
                assert not r["errors"] and n==len({tuple(x[0]) for x in rows})==(128 if rule=="5" else 64)
                assert r["tried"]==n+sum(r["rejected"].values())
                if method in ("all","no_edges","no_priority"):
                    assert rows[:n//4]==old[key]["runs"][seed]["probes"][:n//4]
                trial = f"{rule}/{seed}"
                counts[trial] += n
                first = None
                for j,(point,alone,action,winner) in enumerate(rows):
                    labels[action] += 1
                    assert alone in ("decline","replace")
                    if action=="skipped":
                        assert winner is not None and winner<target
                        continue
                    assert action==alone and ((action=="replace" and winner==target) or
                                              (action=="decline" and (winner is None or winner>target)))
                    if first is None and any({action,b}=={"replace","decline"} and sum(x!=y for x,y in zip(point,q,strict=True))==1
                                             for q,_,b,_ in rows[:j]):
                        first = j+1
                        cost = first if rule=="5" else 2*first-int(dt=="u8")
                        pairs[trial] = min(cost,pairs.get(trial,129))
                assert first==r["ordered"].get("first")
        assert counts=={f"{i}/{s}":128 for i in (4,5,6,7,8,11,12,13) for s in (19,47,83)}
        score = scores[method]
        assert labels==score["labels"] and labels.total()==score["verified"]==3072
        assert pairs==score["first"] and score["pairs"]==len(pairs) and score["median"]==statistics.median(pairs.values())
        assert score["pairs32"]==sum(x<=32 for x in pairs.values())


def test_reference_and_followup() -> None:
    manual = json.loads((HERE/"manual.json").read_text())
    cases = {f"{v['rule']}/{v['dtype']}/{v['mechanism']}":v for v in manual["pairs"]}
    assert len(cases)==16 and all(v["positive"]["isolated"] and not v["negative"]["isolated"] for v in cases.values())
    reachable = {k for k,v in cases.items() if (v["positive"]["ordered"],v["negative"]["ordered"])==("replace","decline")}
    assert len(reachable)==11
    scores = json.loads((HERE/"scores.json").read_text())
    for r in scores.values():
        hits = r["mechanisms"]
        assert set(hits)<=set(cases) and len(hits)==r["distinct"]
        assert sum(len(v) for k,v in hits.items() if k in reachable)==r["ordered"]
        assert sum(len(v) for k,v in hits.items() if k not in reachable)==r["shadow"]
    examples = json.loads((HERE/"examples.json").read_text())
    assert examples.keys()==scores["all"]["mechanisms"].keys() and cases.keys()-examples.keys()=={"12/i8/limit"}
    warm = json.loads((HERE/"followup.json").read_text())
    assert warm["retained"]["verified"]==3072 and warm["retained"]["schedule"]["replayed"]==177
    assert all(r["preshift"]==0 for r in warm["preshift"].values())
    values = json.loads((HERE/"values.json").read_text())
    assert sum((Counter(v) for v in values["search"].values()),Counter())==values["total"]
