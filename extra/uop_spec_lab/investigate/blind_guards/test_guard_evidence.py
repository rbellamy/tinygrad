"""Validate the committed evidence without requiring subsequent tinygrad revisions to keep old line numbers."""
import hashlib, json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE/"frozen"
GROUPS = json.loads((FROZEN/"runs.json").read_text())["groups"]
AUDIT = json.loads((HERE/"audit.json").read_text())


def test_seal_and_controls() -> None:
    m = json.loads((FROZEN/"manifest.json").read_text())
    assert m["modes"]["0"]==m["modes"]["1"]
    for mode in m["modes"].values():
        assert mode["exit"]==0
        assert hashlib.sha256((FROZEN/mode["file"]).read_bytes()).hexdigest()==mode["sha256"]
    manual = json.loads((HERE/"manual.json").read_text())
    assert len(manual)==49 and all(r["predict"]==r["isolated"] for r in manual)
    assert len(GROUPS)==13 and len({k.split("/")[0] for k in GROUPS})==11
    conditional = {r["key"] for r in manual if not r["predict"]}
    assert conditional==set(AUDIT["conditional"]) and len(conditional)==6
    for key in conditional:
        assert {r["winner"]==int(key.split("/")[0]) for r in manual if r["key"]==key}=={False,True}
    sites = {f'{r["key"]}@{r["line"]}' for r in manual if r["isolated"] and r["line"]}
    assert sites==set(AUDIT["manual_sites"]) and len(sites)==12


def test_budget_and_first_pairs() -> None:
    for name,n_pairs,n_adj,n_sites in (("uniform",11,0,7),("guided",18,12,9)):
        summary = AUDIT[name]
        assert set(summary["paired_sites"])<=set(summary["sites"])<=set(AUDIT["manual_sites"])
        assert len(summary["paired_sites"])==n_sites
        probes = pairs = adj = both = 0
        for key,g in GROUPS.items():
            assert "unsupported" not in g
            for seed in (19,47,83):
                r = g["runs"][f"{name}/{seed}"]
                rows = r["probes"]
                assert not r["errors"] and len(rows)==len({tuple(row[0]) for row in rows})<=128
                assert r["tried"]==len(rows)+sum(r["rejected"].values())
                probes += len(rows)
                assert r["ordered"]["labels"]==Counter(a for _,_,a,_ in rows)
                assert all((a=="replace")==(win==int(key.split("/")[0])) for _,_,a,win in rows)
                both += {"replace","decline"}<=r["ordered"]["labels"].keys()
                # Independently derive the first opposing decisions by indexing all but one coordinate.
                seen: dict[tuple,set[str]] = {}
                first = None
                for n,(coords,_,action,_) in enumerate(rows,1):
                    if action not in ("replace","decline"): continue
                    for j in range(len(coords)):
                        actions = seen.setdefault((j,*coords[:j],*coords[j+1:]),set())
                        actions.add(action)
                        if len(actions)==2 and first is None: first = n
                assert first==r["ordered"].get("first")==summary["first"][key][str(seed)]
                if first is None: continue
                assert key in AUDIT["conditional"]
                pairs += 1
                pair = r["ordered"]
                yes,no = (rows[pair[k]] for k in ("replace","decline"))
                assert (yes[2],no[2])==("replace","decline")
                assert [j for j,(a,b) in enumerate(zip(yes[0],no[0])) if a!=b]==[pair["axis"]]
                adj += pair["kind"]=="integer" and pair["distance"]==1
        assert probes==summary["probes"]==3348 and both==summary["both"]==18
        assert pairs==summary["ordered"]==n_pairs and adj==summary["adjacent"]==n_adj


def test_regular_and_negative_paths() -> None:
    witnesses = json.loads((HERE/"witnesses.json").read_text())
    assert len(witnesses)==18
    for label,w in witnesses.items():
        idx,op,method,seed = label.split("/")
        r = GROUPS[f"{idx}/{op}"]["runs"][f"{method}/{seed}"]
        assert w["first_pair"]==r["ordered"]["first"]
        for side in ("replace","decline"):
            _,_,status,winner = r["probes"][w[side]["probe"]-1]
            assert status==side and winner==w[side]["winner"]
    for method in ("uniform","guided"):
        assert set(AUDIT[method]["declines"])=={f"123/{op}@{line}" for op in ("DIV","MOD") for line in (78,87)}


def test_value_check_denominators() -> None:
    data = json.loads((HERE/"values.json").read_text())
    assert set(data)==set(AUDIT["conditional"])
    for k,counts in data.items():
        positives = {tuple(p) for r in GROUPS[k]["runs"].values() for p,_,a,_ in r["probes"] if a=="replace"}
        assert counts["graphs"]==len(positives)
    assert sum(row["graphs"] for row in data.values())==1023
    assert sum(row["assignments"] for row in data.values())==36425
