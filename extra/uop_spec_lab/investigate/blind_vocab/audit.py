"""Score recorded trials. Guard attribution and source locations enter only after disclosure."""
from __future__ import annotations
import json, math
from collections import Counter
from pathlib import Path
from typing import Any
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.symbolic import sym
from ..blind_guards.manual import return_line
from ..guards import Space, contrast
from ..rules import Row, validated
from ..vocabulary import ARMS, Vocabulary

HERE = Path(__file__).resolve().parent
FROZEN = HERE/"frozen"


def shape(root: UOp) -> tuple:
    """Topology up to renaming parameters and eliding literal values and variable bounds."""
    names: dict[UOp,int] = {}
    def visit(u: UOp) -> Any:
        if u.op is Ops.PARAM: return u.op,names.setdefault(u,len(names))
        if u.op is Ops.CONST: return u.op
        return u.op,tuple(visit(c) for c in u.src)
    return visit(root)


def terms(u: UOp) -> tuple[int,int,bool]:
    coefficients = [f for _,f in (x.pop_const(Ops.MUL) for x in u.src[0].split_uop(Ops.ADD))]
    scaled = [int(f) for f in coefficients if f!=1]
    return len(scaled),math.gcd(*scaled),1 in coefficients


def mechanism(i: int, yes: UOp, no: UOp) -> str | None:
    if i==103:
        args = sym.patterns[i][0].match(no,{})[0]
        v = args["c1"].arg-args["c0"].arg
        if v>args["x"].dtype.max: return "upper limit"
        if v<args["x"].dtype.min: return "lower limit"
    if i==104 and yes.src[0].src[1].arg>0>no.src[0].src[1].arg: return "divisor sign"
    if i==109 and -no.src[1].arg>no.src[0].dtype.max: return "negated limit"
    if i==107:
        a,g,has = terms(yes)
        b,h,other = terms(no)
        if a==1 and b==0: return "coefficient"
        if min(a,b)>=2 and g>1 and h==1: return "common factor"
        if min(g,h)>1 and has and other: return "residual interval"
    return None


def audit(study: str) -> tuple[Row,Row]:
    groups = json.loads((FROZEN/f"{study}.json").read_text())["groups"]
    catalog = json.loads((FROZEN/"catalog.json").read_text())
    witnesses: Row = {}
    results: Row = {}
    for arm in ARMS:
        vocab = Vocabulary(catalog,arm)
        totals: Counter[str] = Counter()
        shapes: set[tuple] = set()
        sites: set[str] = set()
        paired: set[str] = set()
        features: set[str] = set()
        first: Row = {}
        for key,g in groups.items():
            index,op = key.split("/")
            i = int(index)
            p = sym.patterns[i][0]
            space = Space(p,Ops[op],vocab)
            single = PatternMatcher([sym.patterns[i]])
            fixed = g["axes"]["fixed"]
            first[key] = []
            for label,r in g["runs"].items():
                if not label.startswith(arm+"/"): continue
                assert not r["errors"] and g["axes"][arm]==[len(a.values) for a in space.axes]
                primary = r["ordered"]
                first[key].append(primary.get("first"))
                totals["ordered_pairs"] += "first" in primary
                totals["isolated_pairs"] += "first" in r["isolated"]
                totals["early"] += primary.get("first",999)<=32
                totals["adjacent"] += primary.get("kind")=="integer" and primary["distance"]==1
                totals.update(primary["labels"])
                totals["probes"] += len(r["probes"])
                totals["attempts"] += r["tried"]
                points = [tuple(row[0]) for row in r["probes"]]
                inputs = [space.build(v) for v in points]
                negatives = [n for n,(_,_,act,_) in enumerate(r["probes"]) if act=="decline"]
                for n,(point,_,act,_) in enumerate(r["probes"]):
                    u = inputs[n]
                    shapes.add(shape(u))
                    fresh = any(v>=limit for v,limit in zip(point,fixed,strict=True))
                    totals["new"] += fresh
                    if any(v.dtype in dtypes.sints and (v.vmin<v.dtype.min or v.vmax>v.dtype.max) for v in u.toposort()
                           if v.op not in (Ops.PARAM,Ops.STACK)): totals["possible_overflow"] += 1
                    if act!="replace": continue
                    partners = [m for m in negatives if contrast(space,tuple(point),points[m])]
                    if study=="transfer":
                        out,line = return_line(u,single)
                        assert out is not None and line
                        site = f"{key}@{line}"
                        sites.add(site)
                        if partners: paired.add(site)
                    for m in partners:
                        if study=="transfer": feature = site
                        else:
                            if (name:=mechanism(i,u,inputs[m])) is None: continue
                            feature = f"{i}/{name}"
                            features.add(feature)
                        witnesses.setdefault(f"{arm}/{feature}",dict(run=label,rule=key,replace=n,decline=m,
                                                                   yes=validated(u),no=validated(inputs[m])))
        results[arm] = dict(counts=dict(totals),shapes=len(shapes),mechanisms=sorted(features),sites=sorted(sites),
                            paired_sites=sorted(paired),first=first)
    return results,witnesses


if __name__=="__main__":
    for study in ("holdout","transfer"):
        data,pairs = audit(study)
        (HERE/f"{study}-audit.json").write_text(json.dumps(data,indent=2)+"\n")
        (HERE/f"{study}-pairs.json").write_text(json.dumps(pairs,indent=2)+"\n")
        for arm,d in data.items(): print(study,arm,d["counts"],d["shapes"],d["mechanisms"],d["paired_sites"])
