"""Discover, probe and preserve native scalar rewrite decisions across independent runs."""
from __future__ import annotations
import hashlib, json, subprocess
from collections import Counter
from typing import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
from tinygrad.uop.ops import DType, UOp, dtypes, Ops, PatternMatcher, UPat
from . import ROOT, SELECTABLE, Row, canonical, source, validated
from .oracle import certify, evidence, supported
from .domains import ERRORS
from .dispatch import Trace, dispatch
from .search import POLICIES, Space, make_space, search
from .vocabulary import Corpus, Curator, Entry, Fragments, Miner, Vocabulary, propose, unique

HERE = Path(__file__).resolve().parent
TYPES = {name:getattr(dtypes,name) for name in "weakint int8 uint8 int16 uint16 int32 uint32 int64 uint64".split()}
FAILURES = {"mismatch", "invalid-output", "dtype-changed", "new-parameter"}

def pattern_id(p: UPat) -> str:
  """Identity of the structural pattern, not its callback or source line."""
  def describe(t: UPat) -> list:
    src = t._in_src
    children = (["repeat", describe(src)] if isinstance(src,UPat) else
          [type(src).__name__, [describe(c) for c in src]] if src is not None else None)
    return [sorted(op.name for op in t.op or ()), sorted(str(dt) for dt in t.match_dtype or ()),
        repr(t.arg), t.name, t.strict_length, t.is_any, children, sorted(o.name for o in t.early_reject)]
  return hashlib.sha256(json.dumps(describe(p),separators=(",",":")).encode()).hexdigest()[:16]

@dataclass(frozen=True)
class Target:
  stage: str
  index: int
  op: str
  dtype: str
  pattern: str
  location: str

  @property
  def key(self) -> str: return f"{self.stage}/{self.index}/{self.op}/{self.dtype}/{self.pattern}"

def targets(pm: PatternMatcher, stage: str, ops: set[Ops], ids: list[int], types: Iterable[str]) -> list[Target]:
  types = tuple(types)
  return [Target(stage,i,op.name,dt,pattern_id(p),source(p)) for i,(p,_) in enumerate(pm.patterns) if not ids or i in ids
          for op in sorted(p.op or (),key=lambda o:o.name) if not ops or op in ops for dt in types]

def domain(p: UPat, op: Ops, dtype: DType, vocab: Vocabulary | None, solutions: int=4) -> Space:
  return make_space(p,op,dtype,POLICIES["no_retain"],vocab,scalar=True,solutions=solutions)

def admissible(u: UOp) -> str | None: return certify(u) if supported(u) else "unsupported-scalar-domain"

def restore(space: Space, entries: Iterable[Entry], check: Callable[[UOp],str | None]=admissible) -> Counter[str]:
  """Reconstruct the exact same graph from slot edits; never treat a changed pattern as equivalent."""
  counts = Counter[str]()
  for text in unique(entries):
    try:
      if check(root:=canonical(text)) or not space.pattern.match(root,{}): raise ValueError("invalid prior graph")
      space.coordinates(root,extend=True)
      counts["restored"] += 1
    except ERRORS as exc: counts[type(exc).__name__] += 1
  return counts

def read_bundled() -> dict[str,list[Entry]]: return Corpus(HERE/"seeds/learned.json").data

def catalog(pm: PatternMatcher, excluded: set[Ops]) -> Row: return Miner(excluded).patterns(pm).catalog()

def revision() -> str | None:
  try: return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
  except (OSError,subprocess.CalledProcessError): return None

def run(pm: PatternMatcher, selected: list[Target], *, seeds: list[int], budget: int, prior: dict[str,list[Entry]],
    vocabulary: Vocabulary | None, limit: int=4096, keep: int=32, relations: bool=True, transfer: bool=False,
    mutate_replay: bool=False, solutions: int=4) -> tuple[Row,dict[str,list[Entry]]]:
  """All runs in a batch consume the same snapshot. No updates are visible to later seeds or rules."""
  if budget<1 or not 1<=solutions<=16 or keep<2 or limit<0 or not seeds or len(set(seeds))!=len(seeds):
    raise ValueError("invalid campaign configuration")
  full,groups,updates = Trace(pm),dict[str,Row](),dict[str,list[Entry]]()
  check = lru_cache(4096)(admissible)
  for t in selected:
    if pattern_id(p:=pm.patterns[t.index][0])!=t.pattern: raise ValueError(f"registration changed: {t.key}")
    op,entries,alone = Ops[t.op],prior.get(t.key,[]),Trace(pm,[t.index])
    group = groups[t.key] = dict(target=vars(t).copy(),runs={})
    try:
      base = domain(p,op,TYPES[t.dtype],vocabulary,solutions)
      if any(not a.values for c in base.charts for a in c.axes): raise ValueError("empty construction axis")
    except Exception as exc:
      group["unsupported"] = f"{type(exc).__name__}: {str(exc)[:160]}"
      continue
    fragments = Fragments((e for key,es in prior.items() if key!=t.key for e in es),{op}) if transfer else None
    curator,pairs = Curator(),list[Entry]()
    for seed in seeds:
      space = base.fork()
      points,attempts = propose(space,seed,budget,check,relations,fragments)
      fresh_sizes,restored = space.sizes,restore(space,entries,check)
      if seed==seeds[0]:
        group.update(restored=dict(restored),fresh_sizes=fresh_sizes[0],space_size=space.size,axes=space.charts[0].describe())
        if len(space.charts)>1:
          group["charts"] = [dict(base=validated(c.base),axes=c.describe(),fresh_sizes=n) for c,n in zip(space.charts,fresh_sizes)]
      result = search(space,t.index,alone,full,seed,budget,archive=(e.graphs for e in entries),mutations=points,
              check=check,record=lambda u,s,o,text:evidence(u,s,o,limit,uir=text),sizes=None if mutate_replay else fresh_sizes)
      pairs.extend(curator.observe(space,result,f"live/{seed}"))
      group["runs"][str(seed)] = dict(result,projection_attempts=attempts,fresh_sizes=fresh_sizes)
    group["changes"] = curator.changes(entries)
    retained = (*pairs,*filter(curator.confirmed,entries))
    updates[t.key] = curator.select(retained,keep,importing=True) if curator.observed else entries
    group["retained"] = len(unique(updates[t.key]))
  return dict(groups=groups),updates

def statistics(report: Row) -> Row:
  counts = Counter(dict.fromkeys(("targets unsupported exercised ordered_replacement ordered_decline ordered_contrast probes attempts "
                                 "dispatch_errors isolated_errors ordered_errors assignments discrepancies").split(),0))
  actions,oracle = Counter[str](),Counter[str]()
  for group in report["groups"].values():
    runs = group["runs"].values()
    counts.update(targets=1,unsupported=int("unsupported" in group),exercised=int(any(r["probes"] for r in runs)))
    labels = {k for r in runs for k in r["ordered"]["labels"]}
    counts.update(ordered_replacement=int("replace" in labels),ordered_decline=int("decline" in labels),
                  ordered_contrast=int(any("first" in r["ordered"] for r in runs)))
    for r in runs:
      counts.update(probes=len(r["probes"]),attempts=r["tried"],dispatch_errors=len(r["errors"]))
      for err in r["errors"]: counts[err["phase"]+"_errors"] += 1
      actions.update(r["ordered"]["labels"])
      for ev in r["evidence"]:
        counts["ambiguous_inputs"] += bool(ev.get("ambiguous_binding"))
        for checked in (ev["isolated_check"],ev["ordered_check"]):
          oracle[checked["status"]] += 1
          counts.update(assignments=checked["assignments"],discrepancies=int(checked["status"] in FAILURES))
  return dict(counts=counts,ordered=actions,oracle=oracle)

def replay(report: Row, key: str, seed: int, probe: int, limit: int=4096) -> Row:
  group = report["groups"][key]
  target,run = group["target"],group["runs"][str(seed)]
  index,pm = target["index"],SELECTABLE[target["stage"]]
  if pattern_id(pm.patterns[index][0])!=target["pattern"]: raise ValueError(f"registration changed: {key}")
  text = next(e["uir"] for e in run["evidence"] if e["probe"]==probe)
  results,errors,actual,ev = dispatch(canonical(text),text,index,Trace(pm,[index]),Trace(pm),
                                   lambda u,s,o,uir:evidence(u,s,o,limit,uir=uir))
  expected = list(run["probes"][probe][1:])
  return dict(target=target,seed=seed,probe=probe,expected=expected,actual=actual,decision_changed=expected!=actual,
        dispatch=results,errors=errors,evidence=ev)
