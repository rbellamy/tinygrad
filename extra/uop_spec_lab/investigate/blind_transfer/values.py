"""Check all distinct ordered wins against independent finite Python arithmetic."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from tinygrad import UOp
from tinygrad.uop.ops import PatternMatcher
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym
from ..integer import assignments, evaluate
from .manual import cases
from .repeat import extended
from .run import HERE, domain


def verify(i: int, u: UOp, target: PatternMatcher) -> int:
    out = target.rewrite(u)
    assert out is not None and sym.rewrite(u) is out and u.dtype==out.dtype
    type_verify(out,spec_tensor)
    count = 0
    for env in assignments(u,limit=4096):
        if evaluate(u,env)!=evaluate(out,env): raise AssertionError((i,u,out,env))
        count += 1
    return count


def run(folder: Path) -> dict:
    checked: dict[tuple[int,UOp],int] = {}
    totals: dict[str,Counter[str]] = {}
    for path in sorted(folder.glob("*.json")):
        if path.name=="manifest.json" or "-corpus" in path.name: continue
        data = json.loads(path.read_text())
        for name,group in data["groups"].items():
            i = int(name.split("/")[0])
            single = PatternMatcher([sym.patterns[i]])
            arm = data["arm"]
            s = domain(i,arm not in ("cold","direct"))[0] if folder.name=="frozen" else extended(i,"expanded" in arm,folder.name=="balanced")[0]
            assert [len(a.values) for a in s.axes]==group["axes"]
            for r in group["runs"].values():
                for point,_,action,winner in r["probes"]:
                    if action!="replace": continue
                    assert winner==i
                    u = s.build(tuple(point))
                    if (i,u) in checked: continue
                    count = checked[i,u] = verify(i,u,single)
                    totals.setdefault(name,Counter()).update(graphs=1,assignments=count)
    manual = sum(verify(i,yes,PatternMatcher([sym.patterns[i]])) for i,_,yes,_ in cases())
    return dict(manual=manual,rules=totals,total=sum(totals.values(),Counter()))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("frozen","followup","retained","balanced"))
    print(json.dumps(run(HERE/cli.parse_args().phase),indent=2))
