"""Post-disclosure audit. This module is never used by the search. Run on the pinned tinygrad revision."""
from __future__ import annotations
import json
from collections import Counter
from pathlib import Path
from statistics import median
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.symbolic import sym
from .manual import return_line
from ..guards import Space, contrast
from ..rules import Row, validated

HERE = Path(__file__).resolve().parent


def audit() -> Row:
    groups = json.loads((HERE/"frozen/runs.json").read_text())["groups"]
    manual = json.loads((HERE/"manual.json").read_text())
    conditional = sorted({r["key"] for r in manual if not r["isolated"]})
    reference = sorted({f'{r["key"]}@{r["line"]}' for r in manual if r["isolated"] and r["line"]})
    result: Row = dict(conditional=conditional,manual_sites=reference)
    for method in ("uniform","guided"):
        selected: Row = {}
        sites: Counter[str] = Counter()
        paired: Counter[str] = Counter()
        declines: Counter[str] = Counter()
        times = []
        probes = attempts = isolated = both = adjacent = 0
        for key,group in groups.items():
            i,op = key.split("/")
            space = Space(sym.patterns[int(i)][0],Ops[op])
            single = PatternMatcher([sym.patterns[int(i)]])
            selected[key] = {}
            for label,r in group["runs"].items():
                name,seed = label.split("/")
                if name!=method: continue
                assert not r["errors"]
                records = r["probes"]
                decisions = r["ordered"]
                probes += len(records)
                attempts += r["tried"]
                isolated += "first" in r["isolated"]
                both += {"replace","decline"}<=decisions["labels"].keys()
                selected[key][seed] = decisions.get("first")
                if "first" in decisions:
                    times.append(decisions["first"])
                    adjacent += decisions["kind"]=="integer" and decisions["distance"]==1
                if i!="123": continue
                negatives = [tuple(v) for v,_,ordered,_ in records if ordered=="decline"]
                for point,alone,ordered,winner in records:
                    if ordered not in ("replace","decline"): continue
                    u = space.build(tuple(point))
                    value,line = return_line(u,single)
                    assert line and ordered==alone and (value is not None)==(winner==int(i))
                    site = f"{key}@{line}"
                    if ordered=="decline": declines[site] += 1
                    else:
                        sites[site] += 1
                        if any(contrast(space,tuple(point),v) for v in negatives): paired[site] += 1
        result[method] = dict(probes=probes,attempts=attempts,isolated=isolated,both=both,ordered=len(times),adjacent=adjacent,
                              median_success=median(times),first=selected,sites=sites,paired_sites=paired,declines=declines)
    return result


def witnesses() -> Row:
    groups = json.loads((HERE/"frozen/runs.json").read_text())["groups"]
    cases: Row = {}
    for key,group in groups.items():
        i,op = key.split("/")
        space = Space(sym.patterns[int(i)][0],Ops[op])
        for label,r in group["runs"].items():
            if not label.startswith("guided/") or "first" not in (score:=r["ordered"]): continue
            record = cases[f"{key}/{label}"] = dict(first_pair=score["first"],distance=score["distance"],kind=score["kind"])
            for side in ("replace","decline"):
                position = score[side]
                point,_,status,winner = r["probes"][position]
                assert status==side
                record[side] = dict(probe=position+1,winner=winner,uir=validated(space.build(tuple(point))))
    return cases


if __name__=="__main__":
    print(json.dumps(audit(),indent=2))
    (HERE/"witnesses.json").write_text(json.dumps(witnesses(),indent=2)+"\n")
