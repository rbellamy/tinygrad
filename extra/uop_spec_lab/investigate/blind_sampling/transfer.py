"""Retrospective calibration on the last two symbolic studies, using their existing scorers."""
from __future__ import annotations
import json
from collections import defaultdict
from tinygrad import dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.symbolic import sym
from ..blind_guards.manual import return_line
from ..blind_vocab.audit import mechanism
from ..guards import contrast
from ..rules import Trace
from ..sampling import POLICIES, make_space, sample
from ..vocabulary import Vocabulary
from .run import CATALOG


def run(method: str) -> dict:
    full = Trace(sym,range(len(sym.patterns)))
    vocab = Vocabulary(json.loads(CATALOG.read_text()),"combined")
    hits: dict[str,set[int]] = defaultdict(set)
    counts: dict[str,int] = defaultdict(int)
    for i,op in [(j,Ops.CMPLT) for j in (103,104,107,109)]+[(123,Ops.DIV),(123,Ops.MOD)]:
        dt = dtypes.int8 if i in (103,109) else dtypes.weakint
        p = sym.patterns[i][0]
        single = PatternMatcher([sym.patterns[i]])
        alone = Trace(sym,[i])
        policy = POLICIES[method]
        space = make_space(p,op,dt,policy,vocab)
        fixed = make_space(p,op,dt,POLICIES["fixed"],None)
        for seed in (19,47,83):
            r = sample(space,fixed,policy,i,alone,full,seed,128)
            assert not r["errors"]
            counts[f"{i}/{op.name}"] += len(r["probes"])
            for point,_,action,_ in r["probes"]:
                if action!="replace": continue
                yes = space.build(tuple(point))
                partners = [tuple(b) for b,_,a,_ in r["probes"] if a=="decline" and contrast(space,tuple(point),tuple(b))]
                if i==123 and partners:
                    _,line = return_line(yes,single)
                    assert line
                    hits[f"{op.name}@{line}"].add(seed)
                elif i!=123:
                    for other in partners:
                        if name:=mechanism(i,yes,space.build(other)): hits[f"{i}/{name}"].add(seed)
    return dict(counts=counts,comparisons=sum("/" in k for k in hits),division=sum("@" in k for k in hits),
                hits={k:sorted(v) for k,v in sorted(hits.items())})


if __name__=="__main__": print(json.dumps({k:run(k) for k in POLICIES},indent=2))
