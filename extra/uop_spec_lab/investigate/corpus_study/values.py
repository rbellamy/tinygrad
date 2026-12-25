"""Check every distinct ordered win across the seven runs, including fresh signed cases."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from tinygrad import UOp
from tinygrad.uop.ops import PatternMatcher
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym
from ..integer import assignments, evaluate
from .audit import groups
from .compare import ARMS


def check(folder: Path) -> dict:
    seen: set[tuple[int,UOp]] = set()
    counts: dict[str,Counter[str]] = {}
    for arm in ARMS:
        for i,key,space,_,r in groups(folder,arm):
            single = PatternMatcher([sym.patterns[i]])
            count = counts.setdefault(key,Counter())
            for point,_,act,winner in r["probes"]:
                if act!="replace": continue
                u = space.build(tuple(point))
                if (i,u) in seen: continue
                seen.add((i,u))
                out = single.rewrite(u)
                assert winner==i and out is not None and sym.rewrite(u) is out and out.dtype==u.dtype
                type_verify(out,spec_tensor)
                count["graphs"] += 1
                for env in assignments(u):
                    if evaluate(u,env)!=evaluate(out,env): raise AssertionError((u,out,env))
                    count["assignments"] += 1
    return dict(rules=counts,total=sum(counts.values(),Counter()))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    print(json.dumps(check(cli.parse_args().folder),indent=2))
