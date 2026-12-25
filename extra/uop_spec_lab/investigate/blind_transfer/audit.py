"""Score the saved root decisions. No callback source or manual examples enter generation."""
from __future__ import annotations
import json, statistics
from collections import Counter
from pathlib import Path
from tinygrad import UOp
from tinygrad.uop.ops import Ops
from ..guards import contrast
from ..rules import Row, validated
from ..sampling import topology
from .repeat import NEW, POLICIES, extended
from .run import ARMS, HERE, SEEDS, check, domain

CONTROLS = (65,66,90,93,94,95)


def label(i: int, yes: UOp, no: UOp) -> str | None:
    cond,t,f = yes.src
    gate,x,y = no.src
    if i==91:
        if gate in x.toposort() or gate in y.toposort(): return None
        return {(True,True):"both",(True,False):"true_only",(False,True):"false_only"}.get((cond in t.toposort(),cond in f.toposort()))
    if i==99:
        assert cond.src[0].arg==f.arg
        delta = y.arg-gate.src[0].arg
        if abs(delta)==1: return f"gap{delta:+}"
    if i==100:
        a,b = cond.src
        delta = t.arg-b.arg
        if f is a and delta==0:
            if y is a and gate.src[0] is a and x.arg!=gate.src[1].arg: return "direct_threshold"
            if gate is cond and x is t and y is not a: return "direct_value"
        if f is a+delta and gate is cond and t is x and y.op is Ops.ADD and y.src[0] is a and y.src[1].op is Ops.CONST and y.src[1].arg!=delta:
            return f"shift{int(delta>0)-int(delta<0):+}"
    return None


def score(folder: Path, arm: str, seeds: tuple[int,...]) -> tuple[Row,Row]:
    data = json.loads((folder/f"{arm}.json").read_text())
    first: dict[str,int] = {}
    unit: dict[str,int] = {}
    controls: dict[str,int] = {}
    decisions: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    attempts = 0
    structures: set[tuple] = set()
    features: Row = {}
    examples: Row = {}
    for key,g in data["groups"].items():
        i = int(key.split("/")[0])
        s = domain(i,arm not in ("cold","direct"))[0] if folder.name=="frozen" else extended(i,"expanded" in arm,folder.name=="balanced")[0]
        assert [len(a.values) for a in s.axes]==g["axes"]
        for seed in seeds:
            trial = f"{i}/{seed}"
            r = g["runs"][str(seed)]
            assert not r["errors"] and not r["unavailable"]
            attempts += r["project_attempts"]
            rows = r["probes"]
            points = [tuple(row[0]) for row in rows]
            roots = [s.build(pt) for pt in points]
            assert len(set(roots))==len(rows)==128 and all(check(u) is None and s.pattern.match(u,{}) for u in roots)
            sources.update(r["sources"])
            structures.update((i,topology(u)) for u in roots)
            decisions.update(row[2] for row in rows)
            rejected.update(r["rejected"])
            negatives = [m for m,row in enumerate(rows) if row[2]=="decline"]
            for n,(_,_,action,winner) in enumerate(rows):
                if action!="replace": continue
                assert winner==i
                if i in CONTROLS:
                    code = str(i)+(f"/{roots[n].src[0].arg}" if i==66 else "")
                    controls.setdefault(f"{code}/{seed}",n+1)
                for m in negatives:
                    if (rank:=contrast(s,points[n],points[m])) is None: continue
                    cost = max(n,m)+1
                    first[trial] = min(cost,first.get(trial,129))
                    if rank[:2]==(0,1): unit[trial] = min(cost,unit.get(trial,129))
                    if not (why:=label(i,roots[n],roots[m])): continue
                    feature = f"{i}/{why}"
                    hits = features.setdefault(feature,{})
                    if str(seed) in hits and hits[str(seed)]["first"]<=cost: continue
                    hits[str(seed)] = dict(first=cost,yes=n,no=m,sources=[r["sources"][v] for v in (n,m)])
                    if feature not in examples or cost<examples[feature]["cost"]:
                        examples[feature] = dict(cost=cost,seed=seed,yes=validated(roots[n]),no=validated(roots[m]))
            assert first.get(trial)==r["ordered"].get("first")
    kinds = Counter("search" if set(h["sources"])=={"search"} else "mixed" if "search" in h["sources"] else "prefix"
                    for feature in features.values() for h in feature.values())
    hits = [sum(str(seed) in runs for runs in features.values()) for seed in seeds]
    return dict(union=len(features),per_seed=hits,ordered_pairs=len(first),pairs32=sum(v<=32 for v in first.values()),
                median=statistics.median(first.values()) if first else None,unit=len(unit),controls=len(controls),
                structures=len(structures),sources=sources,decisions=decisions,preflight_attempts=attempts,rejected=rejected,
                attribution=kinds,first=first,one_unit=unit,control_first=controls,features=features),examples


def report(folder: Path) -> None:
    scores: Row = {}
    examples: Row = {}
    for seeds in ((SEEDS,) if folder.name=="frozen" else (SEEDS,NEW)):
        methods = {"frozen":ARMS,"followup":POLICIES,"retained":("covered","covered_expanded"),
                   "balanced":("balanced","balanced_expanded")}
        for arm in methods[folder.name]:
            key = arm if seeds==SEEDS else f"{arm}_new"
            s,eg = score(folder,arm,seeds)
            scores[key] = s
            print(key,*(s[k] for k in ("union","per_seed","ordered_pairs","pairs32","median","unit","controls","structures")),
                  dict(s["attribution"]))
            for code,case in eg.items(): examples.setdefault(code,dict(arm=key,**case))
    for suffix,rows in (("scores",scores),("examples",examples)):
        (HERE/f"{folder.name}-{suffix}.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    for name in ("frozen","followup","retained","balanced"): report(HERE/name)
