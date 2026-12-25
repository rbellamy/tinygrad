"""Post-disclosure diagnostics and charged warm-start study. Excluded from all blind scores."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from tinygrad.uop.ops import Ops, PatternMatcher
from ..guards import change
from ..rules import Trace, validated
from ..sampling import checked
from .audit import FROZEN, analyze, domain, groups, path
from .run import matcher


def run(folder: Path) -> dict:
    pm,offset,_,ren = matcher()
    fixed = (folder/"fixed.json").read_bytes()
    assert fixed==(FROZEN/"fixed.json").read_bytes()
    bank = json.loads((folder/"fixed-archive.json").read_text())
    warm = analyze(json.loads((folder/"all.json").read_text()))
    assert warm["schedule"]["replayed"]==sum(map(len,bank.values()))
    # A nontrivial preshift requires an even divisor. Enumerate that slice of the expanded domain.
    census = {}
    for i in (7,8):
        single = PatternMatcher([pm.patterns[offset+i]])
        for dt in ("u8","i8"):
            space = domain("all",i,dt)
            candidates = {k:v.arg for k,v in enumerate(space.axes[1].values) if v.arg>0 and v.arg%2==0}
            counts = dict(eligible=0,preshift=0)
            for j in range(len(space.axes[0].values)):
                for k in candidates:
                    u = space.build((j,k))
                    if checked(u) or u.src[0].vmin<0: continue
                    validated(u)
                    assert space.pattern.match(u,{})
                    counts["eligible"] += 1
                    if (out:=single.rewrite(u,ren)) is not None and path(u,out)=="preshift": counts["preshift"] += 1
            census[f"{i}/{dt}"] = dict(even=sorted(candidates.values()),**counts)
    # Replay the only observed signed maximum and try its immediate neighbor with x unchanged.
    traced = Trace(pm,range(len(pm.patterns)),ctx=ren)
    missed = []
    for i,dt,seed,space,_,rows in groups(json.loads((FROZEN/"all.json").read_text())):
        if i!=12 or dt!="i8": continue
        for p in rows:
            if p.u.src[0].src[0].arg!=127: continue
            pt = change(p.point,0,next(j for j,u in enumerate(space.axes[0].values) if u.op is Ops.CONST and u.arg==126))
            u = space.build(pt)
            assert checked(u) is None and space.pattern.match(u,{})
            missed.append(dict(seed=seed,cost=p.cost,winner=p.winner,original=validated(p.u),neighbor=validated(u),
                               same_input_probes=sum(r.point[1:]==p.point[1:] for r in rows),neighbor_winner=traced.dispatch(u)["winner"]))
    return dict(retained=warm,preshift=census,missed=missed)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="Folder containing fixed.json, fixed-archive.json and warm all.json")
    print(json.dumps(run(parser.parse_args().folder),indent=2))
