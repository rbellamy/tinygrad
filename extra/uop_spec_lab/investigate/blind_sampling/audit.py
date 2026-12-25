"""Post-disclosure scoring. No part of this module is imported by the search."""
from __future__ import annotations
import hashlib, json, statistics
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tinygrad import UOp, dtypes
from tinygrad.codegen.decomp.op import magicgu
from tinygrad.uop.ops import Ops, PatternMatcher
from ..guards import Point, Space, contrast
from ..rules import Row, validated
from ..sampling import POLICIES, checked, make_space, topology
from ..vocabulary import Vocabulary
from .run import CATALOG, HERE, matcher, widths

FROZEN = HERE/"frozen"
SEEDS = ("19","47","83")
RULES = (4,5,6,7,8,11,12,13)


@dataclass(frozen=True)
class Probe:
    cost: int
    point: Point
    u: UOp
    isolated: str
    ordered: str
    winner: int | None


@lru_cache(None)
def domain(method: str, i: int, dt: str) -> Space:
    p = matcher()[2].patterns[i][0]
    assert p.op
    dtype = next(t for t in widths(p) if t.name==dt)
    return make_space(p,p.op[0],dtype,POLICIES[method],Vocabulary(json.loads(CATALOG.read_text()),"combined"))


def groups(data: Row) -> Iterator[tuple[int,str,str,Space,Row,list[Probe]]]:
    for key,g in data["groups"].items():
        index,dt = key.split("/")
        i = int(index)
        space = domain(data["method"],i,dt)
        assert [len(axis.values) for axis in space.axes]==g["axes"]
        for seed,r in g["runs"].items():
            rows = [Probe(j+1 if i==5 else 2*j+1+(dt=="i8"),tuple(pt),space.build(tuple(pt)),a,b,w)
                    for j,(pt,a,b,w) in enumerate(r["probes"])]
            yield i,dt,seed,space,r,rows


def mechanism(i: int, dt: str, a: Probe, b: Probe) -> str | None:
    """Classify one-slot contrasts under the manually registered dtype, branch and winner criteria."""
    if i in (11,12):
        k = a.u.src[0].src[i==11]
        x = a.u.src[0].src[i==12]
        q = b.u.src[0].src[i==11]
        if a.ordered=="replace" and b.ordered=="skipped" and b.winner==67 and k is not q and \
                q.arg==(x.dtype.min if i==11 else x.dtype.max): return "limit"
        return None
    if b.ordered!="decline": return None
    x,c = a.u.src
    y,d = b.u.src
    if i in (4,5,6):
        if i!=6 and dt!="u8": return None
        if a.ordered!="replace" and not (i==6 and dt=="u8" and a.ordered=="skipped" and a.winner==89): return None
        if x is y and c.arg>1 and c.arg&(c.arg-1)==0 and d.arg>1 and d.arg&(d.arg-1): return "power"
    if a.ordered!="replace": return None
    if i==13 and dt=="i8":
        assert c.src[1].arg-x.src[0].arg==2
        gap = d.src[1].arg-y.src[0].arg
        if gap in (1,3): return f"gap{gap}"
    if i in (7,8):
        if dt=="i8" and c is d and c.arg>0 and x.vmin>=0>y.vmin: return "dividend"
        if dt=="i8" and x is y and x.vmin>=0 and c.arg>0>d.arg: return "divisor"
        if dt=="u8" and x is y and c.arg>0 and 0<d.arg<=y.vmax:
            m,_ = magicgu(int(y.vmax),d.arg)
            if m*y.vmax>dtypes.uint16.max: return "width"
    return None


def path(u: UOp, out: UOp) -> str:
    old = u.toposort()
    fresh = [n.op for n in out.toposort() if n not in old]
    if Ops.SHR not in fresh: return "zero"
    if Ops.CAST in fresh: return "widen"
    if fresh.count(Ops.SHR)>1: return "preshift"
    return "direct"


def analyze(data: Row, evidence: Row | None=None) -> Row:
    pm,offset,_,ren = matcher()
    singles = {i:PatternMatcher([pm.patterns[offset+i]]) for i in RULES}
    first: dict[str,int] = {}
    unit: dict[str,int] = {}
    isolated: dict[str,int] = {}
    features: dict[str,dict[str,int]] = {}
    controls: dict[str,set[str]] = {}
    structures: set[tuple] = set()
    outcomes: set[tuple] = set()
    labels: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    schedules: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    def hit(dest: dict[str,int], key: str, cost: int) -> None: dest[key] = min(cost,dest.get(key,cost))
    for i,dt,seed,space,r,rows in groups(data):
        key = f"{i}/{seed}"
        rejected.update(r["rejected"])
        schedules.update(r["schedule"])
        counts[key] += len(rows)
        assert not r["errors"] and len({p.u for p in rows})==len(rows)
        assert len(rows)+sum(r["rejected"].values())==r["tried"]
        for j,a in enumerate(rows):
            assert checked(a.u) is None and space.pattern.match(a.u,{})
            structures.add((i,dt,topology(a.u)))
            outcomes.add((i,dt,a.isolated,a.ordered,a.winner))
            labels[a.ordered] += 1
            if i in (7,8) and a.ordered=="replace":
                out = singles[i].rewrite(a.u,ren)
                assert out is not None
                controls.setdefault(f"{i}/{path(a.u,out)}",set()).add(seed)
            for b in rows[:j]:
                if {a.isolated,b.isolated}!={"replace","decline"}: continue
                rank = contrast(space,a.point,b.point)
                if rank is None: continue
                hit(isolated,key,a.cost)
                if {a.ordered,b.ordered}=={"replace","decline"}:
                    hit(first,key,a.cost)
                    if rank[0]<2 and rank[1]==1: hit(unit,key,a.cost)
                yes,no = (a,b) if a.isolated=="replace" else (b,a)
                if (why:=mechanism(i,dt,yes,no)) is None: continue
                feature = f"{i}/{dt}/{why}"
                hit(features.setdefault(feature,{}),seed,a.cost)
                if evidence is not None and (feature not in evidence or a.cost<evidence[feature]["cost"]):
                    evidence[feature] = dict(seed=seed,cost=a.cost,edit=rank,rows=[
                        dict(point=p.point,uir=validated(p.u),isolated=p.isolated,ordered=p.ordered,winner=p.winner) for p in (yes,no)])
    assert counts=={f"{i}/{s}":128 for i in RULES for s in SEEDS}
    assert all(int(k.split("/")[0]) not in (11,12) for k in first)
    shadow = {k:v for k,v in features.items() if k=="6/u8/power" or k.endswith("/limit")}
    ordered = {k:v for k,v in features.items() if k not in shadow}
    def total(t: dict[str,dict[str,int]], limit: int=128) -> int:
        return sum(cost<=limit for seeds in t.values() for cost in seeds.values())
    return dict(verified=labels.total(),rejected=rejected,schedule=schedules,labels=labels,structures=len(structures),outcomes=len(outcomes),
                pairs32=sum(n<=32 for n in first.values()),pairs=len(first),unit=len(unit),isolated=len(isolated),
                median=statistics.median(first.values()),ordered32=total(ordered,32),ordered=total(ordered),shadow=total(shadow),
                distinct=len(features),controls=sum(map(len,controls.values())),first=first,first_unit=unit,first_isolated=isolated,
                mechanisms=features,paths={k:sorted(v) for k,v in controls.items()})


def verify() -> None:
    meta = json.loads((FROZEN/"manifest.json").read_text())
    assert hashlib.sha256(CATALOG.read_bytes()).hexdigest()==meta["catalog"]
    assert meta["modes"]["0"]==meta["modes"]["1"]
    for mode in meta["modes"].values():
        assert mode["exit"]==0 and set(mode["files"])==set(POLICIES)
        for arm,file in mode["files"].items():
            assert file["file"]==f"{arm}.json" and hashlib.sha256((FROZEN/file["file"]).read_bytes()).hexdigest()==file["sha256"]


def run() -> tuple[Row,Row]:
    verify()
    examples: Row = {}
    return {k:analyze(json.loads((FROZEN/f"{k}.json").read_text()),examples if k=="all" else None) for k in POLICIES},examples


if __name__=="__main__":
    for name,report in zip(("scores","examples"),run()): (Path(HERE)/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n")
