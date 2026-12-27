"""Replay canonical input graphs offline. Discard all campaign labels, coordinates and oracle outputs."""
from __future__ import annotations
import argparse, hashlib, json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from tinygrad.uop.symbolic import sym
from ..bench.__main__ import digest
from ..bench.faults import suite
from ..bench.reference import adjacent, check, geometry, read
from ..bench.replay import STOCK, Replay, controls, kill
from .design import BUDGET, CELLS, FAMILIES, METRICS, PLAN, PREFS, SEEDS, Row, inventory, verify
from .effects import summarize

def fingerprint(s:str) -> bytes: return hashlib.sha256(s.encode()).digest()

Part = dict[tuple[str,str],tuple[dict[str,set],Counter[str]]]

def replay(job:tuple[Path,list[str],Row]) -> Part:
  out,keys,manifest = job
  mutants = [(f,Replay(*f.build())) for f in suite()]
  @lru_cache(8192)
  def observe(key:str, text:str) -> tuple:
    i,op,_ = key.split("/")
    index,u = int(i),read(text)
    if u.op.name!=op or not sym.patterns[index][0].match(u,{}): raise ValueError("invalid probe "+key)
    base = STOCK.verified(u)
    act = base.actions.get(index)
    status = check(u,base.result)[0] if act=="replace" else None
    failures = set()
    if base.error: failures.add(f"{op}/{base.error}")
    if status in ("mismatch","invalid"): failures.add(f"{i}/{op}/{status}")
    kills = {f.name for f,m in mutants if (f.pattern is not None or f.index in base.actions) and kill(f,m,u,base) is not None}
    shape,values = geometry(u)
    return act,status,failures,kills,fingerprint(repr(shape)),values,fingerprint(text),base.error
  result:Part = {}
  expected = {f"{k}/{d}" for f in FAMILIES for k in inventory(f) for d in PREFS}
  for cell in CELLS:
    src = out/(cell+".json")
    if digest(src)!=manifest["cells"][cell]["sha256"]: raise ValueError("changed cell")
    groups = json.loads(src.read_text())
    if groups.keys()!=expected: raise ValueError("incomplete inventory")
    for seed in map(str,SEEDS):
      hits:dict[str,set] = {k:set() for k in [*METRICS,"unique_uir","topologies","unsupported"]}
      counts:Counter[str] = Counter()
      for key in keys:
        group = groups[key]
        if isinstance(group,str):
          hits["unsupported"].add(key)
          continue
        if group.keys()!=set(map(str,SEEDS)): raise ValueError("incomplete seeds")
        attempts,projected,replayed,mutated,texts = group[seed]
        if not replayed<=BUDGET//4 or (not int(cell[-1]) and replayed) or (not int(cell[2]) and mutated): raise ValueError("bad schedule")
        if not len(set(texts))==len(texts)<=BUDGET: raise ValueError("bad probe count")
        counts.update(attempts=attempts,projected=projected,replay=replayed,mutation=mutated,probes=len(texts))
        decisions:dict[bytes,dict[str,list[tuple]]] = defaultdict(lambda:{"equal":[],"decline":[]})
        for text in texts:
          act,status,failures,kills,shape,values,graph,error = observe(key,text)
          hits["unique_uir"].add(graph)
          hits["topologies"].add(shape)
          hits["failures"].update(failures)
          hits["kills"].update(kills)
          if act: hits["called"].add(key)
          if act in ("replace","decline"): hits[act].add(key)
          if status=="equal": hits["equal"].add(key)
          if not error and (status=="equal" or act=="decline"): decisions[shape][status or act].append(values)
        if any(adjacent(a,b) for d in decisions.values() for a in d["equal"] for b in d["decline"]): hits["checked_unit"].add(key)
      result[cell,seed] = hits,counts
  return result

def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("out",type=Path)
  p.add_argument("-j",type=int,default=6)
  a = p.parse_args()
  verify()
  controls()
  manifest = json.loads((a.out/"manifest.json").read_text())
  if manifest["study"]!=digest(PLAN) or manifest["cells"].keys()!=set(CELLS) or manifest["prior"]!=digest(a.out/"prior.json"):
    raise ValueError("incomplete or stale capture")
  keys = sorted(f"{k}/{d}" for f in FAMILIES for k in inventory(f) for d in PREFS)
  hits:dict[tuple,dict] = defaultdict(lambda:defaultdict(set))
  counts:dict[tuple,Counter] = defaultdict(Counter)
  with ProcessPoolExecutor(a.j) as pool:
    for part in pool.map(replay,[(a.out,keys[i::a.j],manifest) for i in range(a.j)]):
      for (cell,seed),(sets,totals) in part.items():
        for k in ((cell,seed),(cell,"pooled")):
          for name,items in sets.items(): hits[k][name].update(items)
          counts[k].update(totals)
  result = summarize(hits,counts,manifest)
  with (a.out/"results.json").open("x") as f: print(json.dumps(result,separators=(",",":"),sort_keys=True),file=f)

if __name__=="__main__": main()
