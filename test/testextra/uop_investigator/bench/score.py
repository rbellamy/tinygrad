"""Offline scoring. Use the report as a source of inputs and provenance, never as an answer key."""
from __future__ import annotations
import hashlib, itertools
from collections import Counter, defaultdict
from typing import Any
from tinygrad.uop.ops import UPat
from tinygrad.uop.symbolic import sym
from tinygrad.uop.uir import render_uir
from .faults import suite
from .reference import LIMIT, adjacent, check, geometry, parameters, read
from .replay import STOCK, Replay, kill, orientations, traverse

FAMILIES = ("MAX","ADD-MUL","CMPEQ-CMPNE","WHERE","CMPLT-DIV-MOD")
PREFS = ("weakint","int8")
SEEDS = (29,71)
BUDGET = 128
SETTINGS = dict(seeds=list(SEEDS),solutions=4,budget=BUDGET,oracle_limit=LIMIT,keep=32,relations=True,transfer=False,
                bundled=False,mutate_replay=False,vocabulary="live-patterns")
Row = dict[str,Any]

def inventory(family:str) -> dict[str,int]:
  return {f"{i}/{op.name}":len(p.src) if p.src is not None and not p.is_any and not isinstance(p._in_src,UPat) else 1
          for i,(p,_) in enumerate(sym.patterns) for op in p.op or () if op.name in family.split("-")}

def groups(report:Row, family:str) -> dict[str,Row]:
  if (report["settings"]!=SETTINGS or report["stage"]!="symbolic" or not report["upat_compile"] or report["corpus"]["path"] is not None
      or report["input_corpus_sha256"]!=hashlib.sha256(b"{}").hexdigest()): raise ValueError("unexpected campaign settings")
  expected = {f"{k}/{d}" for k in inventory(family) for d in PREFS}
  result = {}
  for group in report["groups"].values():
    t = group["target"]
    key = f"{t['index']}/{t['op']}/{t['dtype']}"
    if key in result or t["stage"]!="symbolic": raise ValueError(f"invalid selection {key}")
    if set(group["runs"])!=(set() if "unsupported" in group else set(map(str,SEEDS))): raise ValueError(f"incomplete runs {key}")
    result[key] = group
  if expected!=result.keys(): raise ValueError(f"manifest drift {expected ^ result.keys()}")
  return result

def score(report:Row, family:str) -> Row:
  found:dict[str,set[str]] = defaultdict(set)
  counts:Counter[str] = Counter()
  realizations:Counter[str] = Counter()
  faults = [(f,Replay(*f.build())) for f in suite() if set(family.split("-")) & {o.name for o in sym.patterns[f.index][0].op or ()}]
  detections:dict[str,dict] = {}
  failures:dict[str,dict] = {}
  graphs:set[str] = set()
  targeted:set[tuple[str,str]] = set()
  shapes:set[tuple] = set()
  normalized:set[tuple] = set()
  for key,g in sorted(groups(report,family).items()):
    pair = key.rsplit("/",1)[0]
    index = g["target"]["index"]
    p = sym.patterns[index][0]
    found["selected"].add(key)
    if "unsupported" in g:
      found["unresolved" if g["unsupported"].startswith("Unresolved:") else "excluded_or_failed"].add(key)
    for seed,r in sorted(g["runs"].items()):
      cell = f"{key}/{seed}"
      def hit(name:str) -> None:
        found[name].add(key)
        found["seed/"+name].add(cell)
      rows = r["probes"]
      if len(rows)>BUDGET or any(s=="replay" for s in r["sources"]): raise ValueError("bad probe budget or replay")
      # Generator coordinates only enter the explicitly labelled legacy comparison.
      decisions:dict[str,list[tuple[list,tuple,tuple,bool]]] = defaultdict(list)
      for j,((point,_,reported,winner),ev) in enumerate(zip(rows,r["evidence"],strict=True)):
        if j!=ev["probe"]: raise ValueError("probe alignment")
        text = ev["uir"]
        u = read(text)
        if u.op.name!=g["target"]["op"] or not p.match(u,{}): raise ValueError(f"invalid witness {key}")
        hit("matched")
        counts["probes"] += 1
        graphs.add(text)
        targeted.add((pair,text))
        shape,values = geometry(u)
        shapes.add(shape)
        normalized.add((shape,values))
        realizations[f"{u.dtype.name}/"+",".join(sorted({v.dtype.name for v in parameters(u)}))] += 1
        for ori in orientations(p,u): found["orientation"].add(f"{pair}/{ori}")
        obs = STOCK.verified(u)
        act = obs.actions.get(index,"skipped" if not obs.error else "blocked")
        hit(act)
        if index in obs.actions: hit("called")
        if obs.error is not None:
          counts["ordered_errors"] += 1
          signature = f"{u.op.name}/{obs.error}"
          found["failure"].add(signature)
          failures.setdefault(signature,dict(cell=cell,probe=j,uir=text))
        if (("error" if obs.error else act),obs.winner)!=(reported,winner): counts["dispatch_disagreement"] += 1
        if obs.winner is not None and render_uir(obs.result,False)!=ev["ordered_uir"]: counts["output_disagreement"] += 1
        equal = False
        if act=="replace":
          status = check(u,obs.result)[0]
          counts["target_"+status] += 1
          hit("target_"+status)
          equal = status=="equal"
          if equal!=(ev["ordered_check"]["status"]=="equal"): counts["equal_disagreement"] += 1
          if status in ("invalid","mismatch"): failures.setdefault(f"{pair}/{status}",dict(cell=cell,probe=j,uir=text))
        elif obs.winner is not None: counts["other_winner"] += 1
        if act in ("decline","replace") and not obs.error: decisions[act].append((point,shape,values,equal))
        if not j:
          for bottom_up in (False,True):
            fired,status = traverse(u,bottom_up)
            mode = "bottom_up" if bottom_up else "default"
            counts["graph/"+mode+"/"+status] += 1
            if index in fired:
              hit("fired_"+mode)
              if not status.startswith("error"): hit("completed_"+mode)
        for f,mutant in faults:
          label = f"{f.name}/{seed}"
          if label in detections or (f.pattern is None and f.index not in obs.actions): continue
          if (evidence:=kill(f,mutant,u,obs)) is not None: detections[label] = dict(cell=cell,probe=j,**evidence)
      for (a,sa,va,eq),(b,sb,vb,_) in itertools.product(decisions["replace"],decisions["decline"]):
        if sa==sb and adjacent(va,vb):
          hit("unit")
          if eq: hit("checked_unit")
        if ("charts" not in g or a[0]==b[0]) and sum(x!=y for x,y in zip(a,b,strict=True))==1:
          hit("legacy_slot")
          if eq: hit("checked_legacy_slot")
  counts.update(unique_uir=len(graphs),unique_target_uir=len(targeted),topologies=len(shapes),normalized=len(normalized))
  return dict(sets={k:sorted(v) for k,v in found.items()},counts=dict(counts),realized=dict(realizations),kills=detections,failures=failures)

def aggregate(parts:list[Row]) -> Row:
  sets:dict[str,set[str]] = defaultdict(set)
  totals:Counter[str] = Counter()
  kills:dict[str,dict] = {}
  failures:dict[str,dict] = {}
  realized:Counter[str] = Counter()
  for part in parts:
    for k,vs in part["sets"].items(): sets[k].update(vs)
    totals.update(part["counts"])
    realized.update(part["realized"])
    for label,witness in part["kills"].items(): kills.setdefault(label,witness)
    failures.update(part["failures"])
  def units(vs:set[str]) -> list[int]:
    return [len({v.split("/")[0] for v in vs}),len({"/".join(v.split("/")[:2]) for v in vs}),len(vs)]
  killed = {k.rsplit("/",1)[0] for k in kills}
  return dict(coverage={k:units(v) for k,v in sets.items() if not k.startswith("seed/") and k not in ("failure","orientation")},
              orientations=len(sets["orientation"]),totals=dict(totals),realized=dict(realized),killed=sorted(killed),
              survived=sorted({f.name for f in suite()}-killed),kills=kills,failures=failures,sets={k:sorted(v) for k,v in sets.items()})
