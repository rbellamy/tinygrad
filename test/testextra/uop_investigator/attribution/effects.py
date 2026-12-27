"""Exact contrasts over the finite design. No independent-replicate assumptions about arms or probes."""
from __future__ import annotations
from itertools import combinations, product
from statistics import mean
from .design import CELLS, COUNTS, FACTORS, METRICS, SEEDS, Row

def contrasts(values:dict[str,float], bits:tuple[int,...]) -> list[float]:
  masks = ["".join(str(int(i in b)) for i in range(len(FACTORS))) for b in
           [tuple(i for i,x in zip(bits,choices) if x) for choices in product((0,1),repeat=len(bits))]]
  def toggle(cell:str, mask:str) -> str: return f"{int(cell,2)^int(mask,2):06b}"
  return [sum((-1)**(len(bits)-mask.count("1"))*values[toggle(c,mask)] for mask in masks)
          for c in CELLS if all(c[i]=="0" for i in bits)]

def summarize(hits:dict, counts:dict, manifest:Row) -> Row:
  document:Row = dict(manifest=manifest)
  for seed in ("pooled",*map(str,SEEDS)):
    ids,masks,values,effects = Row(),Row(),Row(),Row()
    for name in [*METRICS,"unsupported"]:
      ids[name] = sorted(set.union(*(hits[c,seed][name] for c in CELLS)))
      masks[name] = [format(sum(1<<i for i,key in enumerate(ids[name]) if key in hits[c,seed][name]),"x") for c in CELLS]
    for name in [*METRICS,*COUNTS,"unsupported"]:
      if name=="cpu":
        if seed!="pooled": continue
        data = {c:manifest["cells"][c]["cpu"] for c in CELLS}
      else: data = {c:len(hits[c,seed][name]) if name in hits[c,seed] else counts[c,seed][name] for c in CELLS}
      values[name] = list(data.values())
      for n in (1,2):
        for bits in combinations(range(len(FACTORS)),n):
          label = "".join(list(FACTORS)[i] for i in bits)
          ds = contrasts(data,bits)
          effects.setdefault(label,{})[name] = [round(mean(ds),6),sum(d>0 for d in ds),sum(d<0 for d in ds)]
    document[seed] = dict(ids=ids,masks=masks,values=values,effects=effects)
  return document
