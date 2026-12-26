"""Discover, probe and preserve native scalar rewrite decisions across independent runs."""
from __future__ import annotations
import hashlib, json, subprocess
from collections import Counter
from typing import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from functools import cache
from tinygrad.uop.ops import DType, UOp, dtypes, Ops, PatternMatcher, UPat
from . import ROOT, SELECTABLE, read_uir, source
from .corpus import Corpus, Curator, Entry, unique
from .guards import Space, dispatch
from .oracle import certify, evidence, supported
from .relations import Fragments, propose
from .rules import Row, Trace, validated
from .sampling import POLICIES, make_space, search
from .vocabulary import Miner, Vocabulary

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
  return [Target(stage,i,op.name,dt,pattern_id(p),source(p))
      for i,(p,_) in enumerate(pm.patterns) if not ids or i in ids
      for op in sorted(p.op or (),key=lambda o:o.name) if not ops or op in ops
      for dt in types]

def domain(p: UPat, op: Ops, dtype: DType, vocab: Vocabulary | None, solutions: int=4) -> Space:
  return make_space(p,op,dtype,POLICIES["no_retain"],vocab,scalar=True,solutions=solutions)

def admissible(u: UOp) -> str | None:
  if not supported(u): return "unsupported-scalar-domain"
  return certify(u)

def restore(space: Space, entries: Iterable[Entry]) -> Counter[str]:
  """Reconstruct the exact same graph from slot edits; never treat a changed pattern as equivalent."""
  counts: Counter[str] = Counter()
  for text in unique(entries):
    try:
      root = read_uir(text)
      if validated(root)!=text or admissible(root) is not None: raise ValueError("invalid prior graph")
      if not space.pattern.match(root,{}): raise ValueError("pattern no longer matches")
      space.coordinates(root,extend=True)
      counts["restored"] += 1
    except (ArithmeticError, ValueError, KeyError, IndexError, TypeError, AssertionError, RuntimeError) as exc:
      counts[type(exc).__name__] += 1
  return counts

def read_bundled() -> dict[str,list[Entry]]: return Corpus(HERE/"seeds/learned.json").data

def catalog(pm: PatternMatcher, excluded: set[Ops]) -> Row:
  miner = Miner(excluded)
  miner.patterns(pm)
  return miner.catalog()

def revision() -> str | None:
  try: return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
  except (OSError,subprocess.CalledProcessError): return None

def run(pm: PatternMatcher, selected: list[Target], *, seeds: list[int], budget: int, prior: dict[str,list[Entry]],
    vocabulary: Vocabulary | None, limit: int=4096, keep: int=32, relations: bool=True, transfer: bool=False,
    mutate_replay: bool=False, solutions: int=4) -> tuple[Row,dict[str,list[Entry]]]:
  """All runs in a batch consume the same snapshot. No updates are visible to later seeds or rules."""
  if budget<1 or not 1<=solutions<=16 or keep<2 or limit<0 or not seeds or len(set(seeds))!=len(seeds):
    raise ValueError("invalid campaign configuration")
  full = Trace(pm,range(len(pm.patterns)))
  groups,updates = dict[str,Row](),dict[str,list[Entry]]()
  for t in selected:
    p = pm.patterns[t.index][0]
    if pattern_id(p)!=t.pattern: raise ValueError(f"registration changed: {t.key}")
    op,entries = Ops[t.op],prior.get(t.key,[])
    group = groups[t.key] = dict(target=asdict(t),runs={})
    alone = Trace(pm,[t.index])
    try:
      base = domain(p,op,TYPES[t.dtype],vocabulary,solutions)
      if any(not a.values for c in base.charts for a in c.axes): raise ValueError("empty construction axis")
    except Exception as exc:
      group["unsupported"] = f"{type(exc).__name__}: {str(exc)[:160]}"
      continue
    fragments = Fragments((e for key,es in prior.items() if key!=t.key for e in es),{op}) if transfer else None
    curator,pairs = Curator(),list[Entry]()
    for seed in seeds:
      space,check = base.fork(),cache(admissible)
      points,attempts = propose(space,seed,budget,check,relations,fragments)
      fresh_sizes = tuple(c.sizes for c in space.charts)
      restored = restore(space,entries)
      search_sizes = tuple(c.sizes for c in space.charts) if mutate_replay else fresh_sizes
      if seed==seeds[0]:
        group.update(restored=dict(restored),fresh_sizes=fresh_sizes[0],space_size=space.size,
              axes=space.charts[0].describe())
        if len(space.charts)>1:
          group["charts"] = [dict(base=validated(c.base),axes=c.describe(),fresh_sizes=n) for c,n in zip(space.charts,fresh_sizes)]
      result = search(space,t.index,alone,full,seed,budget,archive=(e.graphs for e in entries),mutations=points,
              check=check,record=lambda u,s,o,text:evidence(u,s,o,limit,uir=text),sizes=search_sizes)
      pairs.extend(curator.observe(space,result,f"live/{seed}"))
      group["runs"][str(seed)] = dict(result,projection_attempts=attempts,fresh_sizes=fresh_sizes)
    group["changes"] = curator.changes(entries)
    pairs.extend(filter(curator.confirmed,entries))
    updates[t.key] = curator.select(pairs,limit=keep,importing=True) if curator.observed else entries
    group["retained"] = len(unique(updates[t.key]))
  return dict(groups=groups),updates

def statistics(report: Row) -> Row:
  counts = Counter(dict.fromkeys(("targets unsupported exercised ordered_replacement ordered_decline ordered_contrast probes attempts "
                                 "dispatch_errors isolated_errors ordered_errors assignments discrepancies").split(),0))
  actions,oracle = Counter[str](),Counter[str]()
  for group in report["groups"].values():
    runs = group["runs"].values()
    counts.update(targets=1,unsupported=int("unsupported" in group),exercised=int(any(r["probes"] for r in runs)))
    for label,key in (("replace","ordered_replacement"),("decline","ordered_decline")):
      counts[key] += any(label in r["ordered"]["labels"] for r in runs)
    counts["ordered_contrast"] += any("first" in r["ordered"] for r in runs)
    for r in runs:
      counts.update(probes=len(r["probes"]),attempts=r["tried"],dispatch_errors=len(r["errors"]))
      for err in r["errors"]: counts[err["phase"]+"_errors"] += 1
      actions.update(r["ordered"]["labels"])
      for ev in r["evidence"]:
        counts["ambiguous_inputs"] += bool(ev.get("ambiguous_binding"))
        for name in ("isolated_check","ordered_check"):
          checked = ev[name]
          oracle[checked["status"]] += 1
          counts.update(assignments=checked["assignments"],discrepancies=int(checked["status"] in FAILURES))
  return dict(counts=counts,ordered=actions,oracle=oracle)

def replay(report: Row, key: str, seed: int, probe: int, limit: int=4096) -> Row:
  group = report["groups"][key]
  target,run = group["target"],group["runs"][str(seed)]
  index,pm = target["index"],SELECTABLE[target["stage"]]
  if pattern_id(pm.patterns[index][0])!=target["pattern"]:
    raise ValueError("registration has changed; inspect the original UIR or regenerate the campaign")
  text = next(e["uir"] for e in run["evidence"] if e["probe"]==probe)
  if validated(root:=read_uir(text))!=text: raise ValueError("noncanonical recorded input")
  results,errors,actual,ev = dispatch(root,text,index,Trace(pm,[index]),Trace(pm,range(len(pm.patterns))),
                                   lambda u,s,o,uir:evidence(u,s,o,limit,uir=uir))
  expected = list(run["probes"][probe][1:])
  return dict(target=target,seed=seed,probe=probe,expected=expected,actual=actual,decision_changed=expected!=actual,
        dispatch=results,errors=errors,evidence=ev)
