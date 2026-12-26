"""Small, portable UIR corpora. Match decisions are always obtained from the current matcher."""
from __future__ import annotations
import json, os, tempfile
from typing import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from tinygrad.uop.ops import Ops
from .guards import ProbeResult, Space
from .rules import Row
from .sampling import topology

@dataclass(frozen=True)
class Entry:
  source: str
  graphs: tuple[str,...]  # A single seed or both sides of a one-slot contrast, in replacement/decline order.

def unique(entries: Iterable[Entry]) -> list[str]: return list(dict.fromkeys(g for e in entries for g in e.graphs))

class Corpus:
  """Versioned snapshot. Write once per batch so one trial cannot teach another within a batch."""
  def __init__(self, file: Path):
    self.file,self.original = file,file.read_bytes() if file.exists() else None
    self.data: dict[str,list[Entry]] = {}
    if self.original is None: return
    raw = json.loads(self.original)
    if not isinstance(raw,dict) or raw.get("version")!=1 or not isinstance(raw.get("targets"),dict):
      raise ValueError("unsupported or malformed corpus")
    for key,items in raw["targets"].items():
      if not isinstance(items,list): raise ValueError(f"invalid entries for {key}")
      entries = []
      for e in items:
        if (not isinstance(e,dict) or not isinstance(e.get("source"),str) or not isinstance(e.get("graphs"),list)
          or len(e["graphs"]) not in (1,2) or not all(isinstance(g,str) and g for g in e["graphs"])):
          raise ValueError(f"invalid entry for {key}")
        entries.append(Entry(e["source"],tuple(e["graphs"])))
      self.data[key] = entries

  def save(self) -> None:
    blob = (json.dumps(dict(version=1,targets=self.data),default=asdict,sort_keys=True,indent=2)+"\n").encode()
    self.file.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=self.file.parent,delete=False) as tmp:
      name = Path(tmp.name)
      tmp.write(blob)
      tmp.flush()
      os.fsync(tmp.fileno())
    try:
      lock = self.file.with_suffix(self.file.suffix+".lock")
      with lock.open("x"):
        try:
          if (self.file.read_bytes() if self.file.exists() else None)!=self.original: raise RuntimeError("corpus changed during this run")
          os.replace(name,self.file)
          self.original = blob
        finally: lock.unlink()
    finally: name.unlink(missing_ok=True)

class Curator:
  """Preserve known witnesses, then keep compact representatives of diverse new edits and decisions."""
  def __init__(self) -> None: self.best,self.observed = dict[tuple,tuple[tuple,Entry]](),dict[str,str]()

  def observe(self, space: Space, result: ProbeResult, source: str) -> list[Entry]:
    rows,sources = result["probes"],result.get("sources",[])
    roots,texts = zip(*result.inputs) if result.inputs else ((),())
    shapes = [topology(u) for u in roots]
    def keep(key: tuple, cost: tuple, *indices: int) -> None:
      e = Entry(source,tuple(texts[j] for j in indices))
      score = (*cost,sum(map(len,e.graphs)),e.graphs,source)
      if key not in self.best or score<self.best[key][0]: self.best[key] = score,e
    for j,(_,isolated,ordered,winner) in enumerate(rows):
      self.observed[texts[j]] = ordered
      if ordered=="error": continue
      # Keep broad parameter domains for later mutations even if an earlier rule took the graph.
      width = max((int(v.vmax)-int(v.vmin) for v in roots[j].toposort() if v.op is Ops.PARAM),default=0)
      keep(("decision",isolated,ordered,winner),(1,-width),j)
      keep(("shape",ordered,shapes[j]),(2,0),j)
    used,pairs = set[int](),list[Entry]()
    for j,k,rank in sorted(result.edges,key=lambda edge:(edge[0],edge[2],edge[1])):
      if rows[j][2]!="replace": j,k = k,j
      (chart,a),(_,b) = (space.split(rows[i][0]) for i in (j,k))
      axis = rank[2]
      values = space.charts[chart].axes[axis].values
      sign = tuple((values[p[axis]].vmin<0,values[p[axis]].vmax>0) for p in (a,b))
      keep(("edit",chart,axis,shapes[j],shapes[k],sign),(0,*rank),j,k)
      if sources and {j,k}-used and all(sources[i] in ("mutation","replay") for i in (j,k)):
        pairs.append(Entry(source,(texts[j],texts[k])))
        used.update((j,k))
    return pairs

  def select(self, prior: Iterable[Entry]=(), limit: int=32, *, importing: bool=False) -> list[Entry]:
    """A pair is indivisible. Retire previously useful pairs whose fresh observations contradict them."""
    result,used = list[Entry](),set[str]()
    live = (e for _,e in sorted(self.best.values(),key=lambda item:item[0]))
    old = (e for e in prior if len(e.graphs)==2 and (importing or self.confirmed(e)))
    for entries,cap in ((old,limit if importing else limit//2),(live,limit)):
      for e in entries:
        if len(used|set(e.graphs))<=cap and set(e.graphs)-used:
          result.append(e)
          used.update(e.graphs)
    return result

  def confirmed(self, e: Entry) -> bool: return [self.observed.get(g) for g in e.graphs]==["replace","decline"]

  def changes(self, prior: Iterable[Entry]) -> list[Row]:
    """Report changed outcomes separately from unavailable or untested graphs."""
    return [dict(source=e.source,uir=g,expected=label,observed=self.observed[g])
        for e in prior if len(e.graphs)==2 for g,label in zip(e.graphs,("replace","decline"),strict=True)
        if g in self.observed and self.observed[g]!=label]
