"""Check the reduced solver and live dispatch against saved v1 cold inputs, separately from generation."""
import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tinygrad.uop.ops import Ops
from tinygrad.uop.symbolic import sym
from extra.uop_investigator import read_uir
from extra.uop_investigator.campaign import TYPES, admissible, catalog, domain, pattern_id
from extra.uop_investigator.guards import dispatch
from extra.uop_investigator.rules import Trace, validated
from extra.uop_investigator.vocabulary import Vocabulary
from test.testextra.uop_investigator.bench.score import FAMILIES

def check(family:str) -> Counter[str]:
  inputs = [json.loads((Path(path)/f"{family}.json").read_text())["groups"] for path in sys.argv[1:]]
  assert inputs and all(d.keys()==inputs[0].keys() for d in inputs)
  ops = {Ops[name] for name in family.split("-")}
  vocab,full = Vocabulary(catalog(sym,ops),"combined"),Trace(sym,range(len(sym.patterns)))
  counts = Counter[str]()
  for key,g in inputs[0].items():
    t = g["target"]
    assert all(t==d[key]["target"] for d in inputs)
    expected:dict[str,list] = {}
    for groups in inputs:
      for run in groups[key]["runs"].values():
        for ev,row in zip(run["evidence"],run["probes"],strict=True):
          assert expected.setdefault(ev["uir"],row[1:])==row[1:]
          counts["observations"] += 1
    if not expected: continue
    i = t["index"]
    p = sym.patterns[i][0]
    assert pattern_id(p)==t["pattern"]
    alone,space = Trace(sym,[i]),domain(p,Ops[t["op"]],TYPES[t["dtype"]],vocab)
    for text,decision in expected.items():
      u = read_uir(text)
      assert validated(u)==text and admissible(u) is None and p.match(u,{})
      assert space.build(space.coordinates(u,extend=True)) is u
      assert dispatch(u,text,i,alone,full,None)[2]==decision
      counts["configuration_inputs"] += 1
    counts["configurations"] += 1
  return counts

if __name__=="__main__":
  with ProcessPoolExecutor(4) as pool:
    print(json.dumps(sum(pool.map(check,FAMILIES),Counter()),sort_keys=True))
