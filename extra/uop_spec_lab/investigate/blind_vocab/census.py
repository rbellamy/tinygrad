"""After disclosure only. Exhaust the small two-axis spaces to distinguish missing inputs from missed samples."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.symbolic import sym
from .audit import FROZEN, HERE, mechanism
from ..blind_guards.manual import return_line
from ..guards import Space, action, inadmissible
from ..rules import Row, Trace, validated
from ..vocabulary import ARMS, Vocabulary


def census(i: int, op: Ops) -> Row:
    catalog = json.loads((FROZEN/"catalog.json").read_text())
    spaces = {arm:Space(sym.patterns[i][0],op,Vocabulary(catalog,arm)) for arm in ARMS}
    full = spaces["combined"]
    assert len(full.axes)==2
    members = {arm:[{j for j,v in enumerate(axis.values) if v in set(sub.values)} for axis,sub in zip(full.axes,s.axes,strict=True)]
               for arm,s in spaces.items()}
    trace = Trace(sym,range(len(sym.patterns)))
    single = PatternMatcher([sym.patterns[i]])
    # A decline in the same row or column gives a one-slot partner.
    negative: dict[str,dict[tuple[int,int],list[tuple[int,...]]]] = {a:defaultdict(list) for a in ARMS}
    positive: dict[str,list[tuple[tuple[int,...],int | None]]] = {a:[] for a in ARMS}
    counts: dict[str,Counter[str]] = {arm:Counter() for arm in ARMS}
    failures: dict[str,list[tuple[int,...]]] = {arm:[] for arm in ARMS}
    for n in range(full.size):
        pt = full.decode(n)
        u = full.build(pt)
        status = inadmissible(u)
        site = None
        if status is None:
            validated(u)
            assert full.pattern.match(u,{})
            try: status = action(trace.dispatch(u),i)
            except AssertionError:
                # Only count a compiler failure when the original matcher fails too.
                try: sym.rewrite(u)
                except AssertionError: status = "assertion"
                else: raise
            if status=="replace" and i==123:
                out,site = return_line(u,single)
                assert out is not None and site
        for arm,(a,b) in members.items():
            if pt[0] not in a or pt[1] not in b: continue
            counts[arm][status] += 1
            if status=="assertion": failures[arm].append(pt)
            if status=="replace": positive[arm].append((pt,site))
            if status=="decline":
                for j,k in enumerate(pt): negative[arm][j,k].append(pt)
    results = {}
    for arm in ARMS:
        pairs: dict[str,Row] = {}
        assert sum(counts[arm].values())==spaces[arm].size
        for pt,line in positive[arm]:
            yes = full.build(pt)
            for j,k in enumerate(pt):
                for other in negative[arm][j,k]:
                    no = full.build(other)
                    name = str(line) if line else mechanism(i,yes,no)
                    if name and name not in pairs: pairs[name] = dict(replace=pt,decline=other)
                    if line: break
        results[arm] = dict(size=spaces[arm].size,counts=counts[arm],pairs=pairs,failures=failures[arm])
    return results


if __name__=="__main__":
    data = {f"{i}/{op.name}":census(i,op) for i,op in ((107,Ops.CMPLT),(123,Ops.DIV),(123,Ops.MOD))}
    (HERE/"census.json").write_text(json.dumps(data,indent=2)+"\n")
    for key,arms in data.items():
        for a,r in arms.items(): print(key,a,r["size"],r["counts"],list(r["pairs"]))
