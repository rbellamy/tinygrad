"""Score pinned captures independently. Historical matcher behavior is not a requirement on future tinygrad revisions."""
import hashlib, json
from collections import Counter
from pathlib import Path
from extra.uop_spec_lab.investigate.rules import summarize

HERE = Path(__file__).resolve().parent
FROZEN = HERE/"frozen"
INPUTS = json.loads((FROZEN/"plan.json").read_text())["inputs"]
DATA = json.loads((FROZEN/"mode1.json").read_text())


def test_seal_and_denominators() -> None:
    manifest = json.loads((FROZEN/"manifest.json").read_text())
    assert manifest["exit_codes"]=={"0":0,"1":0}
    for name,digest in manifest["sha256"].items(): assert hashlib.sha256((FROZEN/name).read_bytes()).hexdigest()==digest
    assert (FROZEN/"mode1.json").read_bytes()==(FROZEN/"mode0.json").read_bytes()
    assert len(INPUTS)==14 and set(INPUTS)==set(DATA["results"])
    cases = [case for g in INPUTS.values() for case in g["cases"]]
    assert len(cases)==518 and len({c["uir"] for c in cases})==497
    assert sum((Counter(g["counts"]) for g in INPUTS.values()),Counter())=={"duplicate":322}
    for group in INPUTS.values(): assert len(group["cases"])==len({case["uir"] for case in group["cases"]})
    assert summarize(INPUTS,DATA["results"])==DATA["summary"]


def test_attribution() -> None:
    counts: Counter[str] = Counter()
    for key,group in INPUTS.items():
        i = int(key)
        outcomes = set()
        for case,row in zip(group["cases"],DATA["results"][key],strict=True):
            assert "error" not in row and bool(row["bindings"])==case["expect"]
            alone,full = row["isolated"],row["ordered"]
            assert bool(alone["calls"])==case["expect"]
            assert all(j==i for j,_ in alone["calls"])
            assert (full["winner"]==i)==any(j==i and a=="replace" for j,a in full["calls"])
            counts["bindings"] += row["bindings"]
            counts["calls"] += len(alone["calls"])
            counts["ordered_calls"] += sum(j==i for j,_ in full["calls"])
            if not case["expect"]:
                assert not alone["calls"] and all(j!=i for j,_ in full["calls"])
                counts["other"] += full["winner"] is not None
                counts["root" if case["reason"]=="root" else "near"] += 1
                outcomes.add("miss")
            elif alone["winner"] is None:
                assert all(a=="decline" for _,a in alone["calls"])
                counts["decline"] += 1
            elif full["winner"]!=i:
                assert full["winner"]<i and all(j!=i for j,_ in full["calls"])
                counts["priority"] += 1
            else:
                counts["hit"] += 1
                outcomes.add("hit")
        assert outcomes==({"miss"} if i==37 else {"miss","hit"})
    assert counts==dict(bindings=299,calls=283,ordered_calls=209,other=89,root=33,near=203,decline=50,priority=60,hit=172)


def test_manual_and_followup() -> None:
    rows = json.loads((HERE/"manual.json").read_text())
    assert len(rows)==42
    assert [(r["rule"],r["name"]) for r in rows if r["predict"]!=r["actual"]]==[(47,"outside-signed")]
    assert all({r["actual"][1] for r in rows if r["rule"]==int(key)}=={False,True} for key in INPUTS)
    followup = json.loads((HERE/"pairs.json").read_text())
    assert set(followup)==set(INPUTS)
    assert sum(r["counts"].get("attempts",0) for r in followup.values())==364
    assert {k for k,r in followup.items() if "pair" in r}=={"37","47","48"}
    assert [followup["37"][v] for v in ("replace","decline")]==[-2,-3]
    # The first retained bit is a counterexample to removing the second mask.
    assert (2 & -2)>>1==2>>1 and (2 & -3)>>1!=2>>1


def test_fixed_point_replay() -> None:
    graphs = json.loads((HERE/"graphs.json").read_text())
    for order,totals in (("children_first",[125,152,13]),("root_first",[172,191,19])):
        original = anywhere = negatives = 0
        for key,g in graphs[order].items():
            wins = {n for n,r in enumerate(DATA["results"][key]) if r["ordered"]["winner"]==int(key)}
            assert not g["errors"] and set(g["original"])<=set(g["anywhere"])
            assert set(g["original"])<=wins
            if order=="root_first": assert wins==set(g["original"])
            original += len(g["original"])
            anywhere += len(g["anywhere"])
            negatives += sum(not INPUTS[key]["cases"][n]["expect"] for n in g["anywhere"])
        assert [original,anywhere,negatives]==totals
