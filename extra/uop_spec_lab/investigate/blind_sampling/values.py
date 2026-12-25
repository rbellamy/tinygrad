"""Independent finite-domain Python integer checks on ordered wins. No tinygrad ALU evaluation."""
from __future__ import annotations
import json
from collections import Counter
from tinygrad import UOp
from tinygrad.uop.ops import PatternMatcher
from tinygrad.uop.spec import type_verify, spec_tensor
from ..integer import assignments, evaluate
from .audit import FROZEN, POLICIES, RULES, groups
from .manual import cases, controls
from .run import matcher


def run() -> dict:
    pm,offset,_,ren = matcher()
    single = {i:PatternMatcher([pm.patterns[i+offset]]) for i in RULES}
    def check(i: int, u: UOp, ordered: bool, count: Counter[str]) -> None:
        out = single[i].rewrite(u,ren)
        assert out is not None and out.dtype==u.dtype
        if ordered: assert pm.rewrite(u,ren) is out
        type_verify(out,spec_tensor)
        count["graphs"] += 1
        for env in assignments(u):
            if evaluate(u,env)!=evaluate(out,env): raise AssertionError((i,u,out,env))
            count["assignments"] += 1
    manual: Counter[str] = Counter()
    for i,_,u,_ in cases(): check(i,u,False,manual)
    for i,_,u in controls(): check(i,u,True,manual)
    seen: set[tuple[int,UOp]] = set()
    counts: dict[int,Counter[str]] = {i:Counter() for i in RULES}
    for method in POLICIES:
        for i,_,_,_,_,rows in groups(json.loads((FROZEN/f"{method}.json").read_text())):
            for p in rows:
                if p.ordered!="replace" or (i,p.u) in seen: continue
                seen.add((i,p.u))
                check(i,p.u,True,counts[i])
    return dict(manual=manual,search=counts,total=sum(counts.values(),Counter()))


if __name__=="__main__": print(json.dumps(run(),indent=2))
