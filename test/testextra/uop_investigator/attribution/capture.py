"""Generate observations only. Never import the held-out suite or train on a measured arm."""
from __future__ import annotations
import argparse, json, math, random, sys, time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from tinygrad.uop.ops import Ops
from tinygrad.uop.symbolic import sym
from extra.uop_investigator import campaign, rules
from extra.uop_investigator.rules import Chart, Observation, Point
from extra.uop_investigator.vocabulary import Corpus, Entry, Vocabulary
from ..bench.__main__ import digest, save
from .design import BUDGET, CELLS, FAMILIES, PLAN, PREFS, SEEDS, TRAIN, Row, verify

def uniform(space:Chart, rows:list[Observation], tried:set[Point], sizes:Point, seed:int, budget:int,
            ranked:bool, stats:Counter[str]|None) -> Iterator[Point]:
  for n in rules.random_codes(random.Random(seed),math.prod(sizes),budget*24):
    if (p:=space.decode(n,sizes)) not in tried: yield p

def run(family:str, cell:str, prior:dict[str,list[Entry]], seeds:tuple[int,...]) -> tuple[Row,dict[str,list[Entry]]]:
  s,v,c,b,g,r = map(int,cell)
  ops = {Ops[o] for o in family.split("-")}
  selected = campaign.targets(sym,"symbolic",ops,[],PREFS)
  with ExitStack() as ctx:
    if not b: ctx.enter_context(patch.dict(rules.POLICIES,no_retain=replace(rules.POLICIES["no_retain"],edges=False)))
    if not g: ctx.enter_context(patch.object(rules,"local",uniform))
    return campaign.run(sym,selected,seeds=list(seeds),budget=BUDGET,prior=prior if r else {},relations=bool(c),
                        vocabulary=Vocabulary(campaign.catalog(sym,ops),"combined") if v else None,limit=256,solutions=4 if s else 1)

def measure(job:tuple[Path,str,str]) -> tuple[str,Row]:
  out,cell,expected = job
  training = out/"prior.json"
  if digest(training)!=expected: raise ValueError("training data changed")
  prior = Corpus(training).data
  start,cpu = time.perf_counter(),time.process_time()
  groups:Row = {}
  for family in FAMILIES:
    data,_ = run(family,cell,prior,SEEDS)
    for key,group in data["groups"].items():
      t = group["target"]
      short = f"{t['index']}/{t['op']}/{t['dtype']}"
      runs = {}
      for seed,r in group["runs"].items():
        if not len(r["probes"])==len(r["evidence"])==len(r["sources"])<=BUDGET: raise ValueError(key)
        runs[seed] = [r["tried"],r["projection_attempts"],r["sources"].count("replay"),r["sources"].count("mutation"),
                      [ev["uir"] for ev in r["evidence"]]]
      groups[short] = group.get("unsupported",runs)
  timing = dict(cpu=round(time.process_time()-cpu,6),wall=round(time.perf_counter()-start,6))
  dst = out/(cell+".json")
  with dst.open("x") as f: json.dump(groups,f,separators=(",",":"),sort_keys=True)
  return cell,dict(sha256=digest(dst),**timing)

def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("out",type=Path)
  p.add_argument("-j",type=int,default=6)
  a = p.parse_args()
  verify()
  a.out.mkdir()
  prior = Corpus(a.out/"prior.json")
  for family in FAMILIES: prior.data.update(run(family,"111110",{},(TRAIN,))[1])
  prior.save()
  expected = digest(prior.file)
  order = random.Random(TRAIN).sample(CELLS,len(CELLS))
  with ProcessPoolExecutor(a.j,max_tasks_per_child=1) as pool:
    results = {}
    for cell,row in pool.map(measure,[(a.out,c,expected) for c in order]):
      results[cell] = row
      print(f"captured {len(results)}/{len(order)}",flush=True)
  save(a.out/"manifest.json",dict(study=digest(PLAN),python=sys.version,prior=expected,cells=results,order=order,workers=a.j))

if __name__=="__main__": main()
