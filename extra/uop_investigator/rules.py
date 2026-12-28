"""Generate bounded scalar witnesses from live UPats, then score a saved plan at one root dispatch.

Search-space geometry, contrast indexing, adaptive sampling, and the campaign scheduler live in
`extra.uop_investigator.search`; cross-checked single-root dispatch lives in `extra.uop_investigator.dispatch`.
Both are re-exported here for backwards compatibility.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from itertools import chain, product
from typing import Iterable, Iterator

from tinygrad.helpers import dedup
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, UPat, graph_rewrite

from . import Row as Row, canonical, read_uir, source, validated as validated, watch_graph
from .dispatch import Action as Action, BITWISE as BITWISE, Record as Record, Trace as Trace, action as action, dispatch as dispatch
from .domains import Address, Candidate, assignments, branching, construct as construct, hint
from .oracle import checked as checked, inadmissible as inadmissible
from .search import (
  Archive as Archive,
  Axis as Axis,
  Chart as Chart,
  Edge as Edge,
  Enrich as Enrich,
  Observation as Observation,
  POLICIES as POLICIES,
  Point as Point,
  Policy as Policy,
  ProbeResult as ProbeResult,
  Space as Space,
  Suggest as Suggest,
  boundaries as boundaries,
  campaign as campaign,
  change as change,
  contrast as contrast,
  contrasts as contrasts,
  edge_rank as edge_rank,
  local as local,
  local_contrast as local_contrast,
  make_space as make_space,
  proposal_limit as proposal_limit,
  proposals as proposals,
  random_codes as random_codes,
  report as report,
  run as run,
  search as search,
  studies as studies,
  topology as topology,
)


def select(pm: PatternMatcher, ops: set[Ops]) -> list[int]:
  return [i for i, (p, _) in enumerate(pm.patterns) if p.op and set(p.op) <= ops]


def generate(p: UPat) -> Row:
  """Only syntax and input admissibility are visible here. Keep the first label, flag conflicting derivations."""
  accepted: dict[str, Row] = {}
  counts: Counter[str] = Counter()
  for op in sorted(p.op or (), key=lambda o: o.name):
    from tinygrad.uop.ops import dtypes
    seeds = (dtypes.int32, dtypes.uint64, dtypes.weakint) + ((dtypes.bool,) if op in (Ops.AND, Ops.OR, Ops.XOR) else ())
    types = (t,) if (t := hint(p)) else seeds
    baseline = assignments(p, op, product(types, (False, True)), limit=len(types) * 16, vary=True, controls=True)
    variants = assignments(p, op, [(types[0], False)], limit=64, controls=True) if branching(p) else ()
    for c in chain(baseline, variants):
      try:
        if isinstance(c, Exception): raise c
        uir = validated(c.root)
        if uir in accepted:
          counts["duplicate" if accepted[uir]["expect"] == c.expect else "conflict"] += 1
        else:
          accepted[uir] = dict(expect=c.expect, reason=c.reason, uir=uir)
      except Exception as exc:
        counts[type(exc).__name__ + " " + str(exc).partition("\n")[0][:100]] += 1
  return dict(source=source(p), counts=dict(counts), cases=list(accepted.values()))


def plan(pm: PatternMatcher, ids: Iterable[int]) -> dict[str, Row]:
  return {str(i): generate(pm.patterns[i][0]) for i in ids}


def score(pm: PatternMatcher, inputs: dict[str, Row]) -> dict[str, list[Row]]:
  ordered = Trace(pm)
  results: dict[str, list[Row]] = {}
  for key, group in inputs.items():
    i, p = int(key), pm.patterns[int(key)][0]
    if source(p) != group["source"]: raise ValueError(f"rule {key} moved, regenerate the plan")
    isolated = Trace(pm, [i])
    results[key] = []
    for c in group["cases"]:
      row: Row = {}
      try:
        root = canonical(c["uir"])
        row["bindings"] = len(p.match(root, {}))
        traces, errors, _, _ = dispatch(root, c["uir"], i, isolated, ordered, None)
        row.update(traces)
        if errors: row["error"] = next(iter(errors.values()))
      except Exception as exc:
        row["error"] = f"{type(exc).__name__} {str(exc)[:180]}"
      results[key].append(row)
  return results


def metrics(inputs: dict[str, Row], results: dict[str, list[Row]]) -> tuple[Row, Row]:
  confusion: dict[str, Counter[str]] = {name: Counter() for name in ("structure", "isolated", "ordered")}
  by_rule: dict[str, Row] = {}
  totals: Counter[str] = Counter()
  missing: dict[str, list[str]] = {}
  for key, group in inputs.items():
    i = int(key)
    stats: Counter[str] = Counter()
    seen: set[str] = set()
    for case, row in zip(group["cases"], results[key], strict=True):
      totals["cases"] += 1
      if "error" in row:
        stats["errors"] += 1
        continue
      single, full, pred = row["isolated"], row["ordered"], case["expect"]
      hits = bool(row["bindings"]), single["winner"] == i, full["winner"] == i
      for (name, counts), hit in zip(confusion.items(), hits, strict=True):
        counts[("T" if hit == pred else "F") + ("P" if pred else "N")] += 1
        if hit: stats[name] += 1
      calls = sum(r == i for r, _ in full["calls"])
      totals.update(bindings=row["bindings"], isolated_calls=len(single["calls"]), ordered_calls=calls)
      if calls: totals["ordered_called_cases"] += 1
      if hits[2] and pred: seen.add("predicted hit")
      if not pred and full["winner"] is not None and not hits[2]: totals["negative_other_won"] += 1
      if not pred and case["reason"] != "root" and not hits[0]: stats["near_miss"] += 1
      if hits[1] and not hits[2]: stats["preempted"] += 1
      stats.update({"decline": "declined", "identity": "identity"}[s] for s in {v for _, v in single["calls"]} if s in ("decline", "identity"))
    if stats["near_miss"]: seen.add("same-root miss")
    if stats["errors"]: totals["errors"] += stats["errors"]
    by_rule[key] = dict(cases=len(group["cases"]), **stats)
    if absent := sorted({"predicted hit", "same-root miss"} - seen):
      missing[key] = absent
  return (
    dict(metrics=confusion, rules=by_rule),
    dict(totals=totals, missing=missing, generation={k: g["counts"] for k, g in inputs.items() if set(g["counts"]) - {"duplicate"}}),
  )


def summarize(inputs: dict[str, Row], results: dict[str, list[Row]]) -> Row: return metrics(inputs, results)[0]
def coverage(inputs: dict[str, Row], results: dict[str, list[Row]]) -> Row: return metrics(inputs, results)[1]


def literal_paths(root: UOp, path: Address = ()) -> Iterator[tuple[Address, int]]:
  """Change data literals in integer ALU subtrees. Leave shift counts and denominators alone."""
  if root.op not in GroupOp.ALU: return
  for j, child in enumerate(root.src):
    if j and root.op in (Ops.SHL, Ops.SHR, Ops.DIV, Ops.MOD, Ops.TRUNCDIV, Ops.TRUNCMOD): continue
    if child.op is Ops.CONST and type(child.arg) is int: yield path + (j,), child.arg
    else: yield from literal_paths(child, path + (j,))


def explore(pm: PatternMatcher, inputs: dict[str, Row], results: dict[str, list[Row]], budget: int = 64) -> Row:
  """Each literal sweep is a one-coordinate chart of a previously verified witness."""
  ordered = Trace(pm)
  output: dict[str, Row] = {}
  for key, group in inputs.items():
    i = int(key)
    counts: Counter[str] = Counter()
    out = output[key] = dict(counts=counts)
    for n, (c, r) in enumerate(zip(group["cases"], results[key], strict=True)):
      if counts["attempts"] >= budget or "pair" in out: break
      if "error" in r or not r["bindings"] or (original := action(r["ordered"], i)) not in ("replace", "decline"): continue
      root = read_uir(c["uir"])
      powers = [1, 2, 4, 8, 16] + ([1 << (root.dtype.bitsize - 1)] if 1 < root.dtype.bitsize <= 64 else [])
      for path, old in literal_paths(root):
        values = dedup([old, old - 1, old + 1] + [s * b + d for b in powers for s in (-1, 1) for d in (-1, 0, 1)])[:budget - counts["attempts"] + 1]
        space = Space(pm.patterns[i][0], root.op, witness=Candidate(root, True, "literal", ((path,),)))
        space.axes[0].values = list(map(UOp.const, values))
        trial = campaign(
          space, i, ordered, ordered, 0, len(values), False,
          suggest=lambda _: ((j,) for j in range(len(values))), check=lambda _: None,
        )
        counts["attempts"] += trial["tried"] - 1
        counts.update(Counter(trial["ordered"]["labels"]) - Counter([original]))
        for k, v in trial["rejected"].items():
          counts["miss" if k == "structural_miss" else "errors"] += v
        if errors := trial["errors"]: out.setdefault("error", errors[0]["error"])
        if pair := trial.witnesses():
          edits = {side: values[trial["probes"][trial["ordered"][side]][0][0]] for side in pair}
          out.update(seed=n, path=path, **edits, pair=list(pair.values()))
          break
        if counts["attempts"] >= budget: break
  return output


def traversals(pm: PatternMatcher, inputs: dict[str, Row]) -> Row:
  """Replay the corpus at fixed point. A firing on a descendant does not establish a firing on the original node."""
  wins: dict[int, set[UOp]] = defaultdict(set)
  watch = watch_graph(pm, lambda i, p, u, result: wins[i].add(u) if result is not None else None)
  output: Row = {"children_first": {}, "root_first": {}}
  for order, by_rule in output.items():
    for key, group in inputs.items():
      stats: Row = dict(original=[], anywhere=[], errors={})
      by_rule[key] = stats
      for n, c in enumerate(group["cases"]):
        wins.clear()
        try:
          root = read_uir(c["uir"])
          out = graph_rewrite(root, watch, bottom_up=order == "root_first")
          if out is not graph_rewrite(root, pm, bottom_up=order == "root_first"): raise ValueError("instrumentation changed graph")
          if root in wins[int(key)]: stats["original"].append(n)
          if wins[int(key)]: stats["anywhere"].append(n)
        except Exception as exc:
          stats["errors"][n] = f"{type(exc).__name__} {str(exc)[:160]}"
  return output
