"""Separate 2x2 replication at the original v1 budget. No changes to either locked study."""
from __future__ import annotations
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from ..bench.__main__ import digest, save
from ..bench.score import BUDGET, SEEDS
from . import capture, score
from .design import FAMILIES, METRICS, PLAN, PREFS, Row, inventory, verify

ARMS = ("110100","110110","111100","111110")

def measure(job:tuple[Path,str,str]) -> tuple[str,Row]:
  with patch.multiple(capture,BUDGET=BUDGET,SEEDS=SEEDS): return capture.measure(job)

def replay(job:tuple[Path,list[str],Row]) -> score.Part:
  with patch.multiple(score,BUDGET=BUDGET,SEEDS=SEEDS,CELLS=ARMS): return score.replay(job)

def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("out",type=Path)
  p.add_argument("-j",type=int,default=4)
  a = p.parse_args()
  verify()
  a.out.mkdir()
  prior = a.out/"prior.json"
  save(prior,dict(version=1,targets={}))
  keys = sorted(f"{k}/{d}" for f in FAMILIES for k in inventory(f) for d in PREFS)
  with ProcessPoolExecutor(a.j,max_tasks_per_child=1) as pool:
    cells = dict(pool.map(measure,[(a.out,c,digest(prior)) for c in ARMS]))
  manifest = dict(study=digest(PLAN),script=digest(Path(__file__)),budget=BUDGET,seeds=SEEDS,cells=cells)
  save(a.out/"manifest.json",manifest)
  print("captured full-budget arms",flush=True)
  with ProcessPoolExecutor(a.j) as pool:
    parts = list(pool.map(replay,[(a.out,keys[i::a.j],manifest) for i in range(a.j)]))
  result:Row = dict(manifest=manifest)
  for cell in ARMS:
    result[cell] = {}
    for seed in (*map(str,SEEDS),"pooled"):
      rows = [part[cell,s] for part in parts for s in map(str,SEEDS) if seed in (s,"pooled")]
      sets = {k:set.union(*(h[k] for h,_ in rows)) for k in (*METRICS,"topologies","unique_uir")}
      result[cell][seed] = dict(probes=sum(c["probes"] for _,c in rows),counts={k:len(v) for k,v in sets.items()},
                                ids={k:sorted(sets[k]) for k in METRICS})
  with (a.out/"results.json").open("x") as f: print(json.dumps(result,sort_keys=True,separators=(",",":")),file=f)

if __name__=="__main__": main()
