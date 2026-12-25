"""A stricter semantic check over already recorded contrasts. No new matcher calls."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
from tinygrad import UOp
from ..guards import contrast
from ..integer import assignments, evaluate
from .audit import label
from .manual import cases
from .repeat import NEW, extended
from .run import HERE, SEEDS, domain


@lru_cache(None)
def varies(gate: UOp) -> bool:
    seen = set()
    for env in assignments(gate,limit=4096):
        seen.add(bool(evaluate(gate,env)))
        if len(seen)==2: return True
    return False


def scan(folder: Path, name: str) -> dict:
    data = json.loads((folder/f"{name}.json").read_text())
    scores: dict[str,dict[str,int]] = {}
    for key,group in data["groups"].items():
        i = int(key.split("/")[0])
        if i not in (91,99,100): continue
        s = domain(i,name not in ("cold","direct"))[0] if folder.name=="frozen" else extended(i,"expanded" in name)[0]
        for seed,r in group["runs"].items():
            accepted: list[tuple[int,tuple[int,...],UOp]] = []
            declined: list[tuple[int,tuple[int,...],UOp]] = []
            for j,(pt,_,action,_) in enumerate(r["probes"]):
                if action not in ("replace","decline"): continue
                u = s.build(tuple(pt))
                if varies(u.src[0]): (accepted if action=="replace" else declined).append((j,tuple(pt),u))
            for j,a,yes in accepted:
                for k,b,no in declined:
                    if contrast(s,a,b) is None or (why:=label(i,yes,no)) is None: continue
                    dest = scores.setdefault(f"{i}/{why}",{})
                    dest[seed] = min(dest.get(seed,129),max(j,k)+1)
    return scores


if __name__=="__main__":
    assert all(varies(y.src[0]) and varies(n.src[0]) for _,_,y,n in cases() if n is not None)
    report = {}
    for phase in ("frozen","followup","retained"):
        for arm in json.loads((HERE/f"{phase}-scores.json").read_text()):
            if arm.endswith("_new"): continue
            runs = report[arm] = scan(HERE/phase,arm)
            print(arm,len(runs),[sum(str(seed) in d for d in runs.values()) for seed in (SEEDS if phase=="frozen" else SEEDS+NEW)])
    (HERE/"branches.json").write_text(json.dumps(report,indent=2)+"\n")
