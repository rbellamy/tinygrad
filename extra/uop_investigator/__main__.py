"""Investigate UOps, matcher registrations and compiler passes."""
from __future__ import annotations
import argparse, hashlib, json, statistics, sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any
from tinygrad import Device, UOp, dtypes
from tinygrad.helpers import getenv
from tinygrad.uop.ops import Ops, UPat
from tinygrad.uop.spec import spec_tensor, spec_program, spec_full, type_verify
from . import SELECTABLE, PASSES, Case, Report, Subject, Trial, campaign, domains, examples, guards, investigate, pattern, read_uir, roundtrip, source
from . import comparisons, partition, primitives, rules, vocabulary
from .pipeline import CASES, trace
from .corpus import Corpus
from .oracle import supported
from .rules import Row

SPECS = {"tensor":spec_tensor,"program":spec_program,"full":spec_full}
TYPES = {**campaign.TYPES,"weakfloat":dtypes.weakfloat,"float32":dtypes.float32,"bool":dtypes.bool}

def save(path: Path, data: Row, *, new: bool=False) -> None:
  path.parent.mkdir(parents=True,exist_ok=True)
  with path.open("x" if new else "w") as f: print(json.dumps(data,indent=2,allow_nan=False),file=f)

def witness(t: Trial, detail: bool) -> None:
  before,after = asdict(t.before),asdict(t.after) if t.after else {}
  changes = {k:(v,after[k]) for k,v in before.items() if k in after and k!="uir" and after[k]!=v}
  print(f"  {t.case} {t.stage} bottom_up={t.bottom_up}: {t.error or ', '.join(t.flags) or 'no monitored discrepancy'}")
  print("    "+json.dumps(dict(changes=changes,fired=list(dict.fromkeys(t.fired)),failure_at=t.failure_at,
         input_errors={k:v for k,v in before.items() if k.endswith("_error") and v}),default=str))
  if detail:
    print("Input:",t.before.uir,sep="\n")
    if t.changed and t.after: print("Output:",t.after.uir,sep="\n")

def show(report: Report, detail: bool, listing: bool, pipeline: dict[str,Any] | None) -> None:
  trials = report.trials
  print("Coverage",json.dumps(report.coverage(pipeline)))
  if detail or len(report.operations)<=3: print("Inventory",json.dumps(report.operations,indent=2 if detail else None))
  else: print(f"{len(report.operations)} opcodes; use --json for the complete inventory")
  if detail or listing:
    for case,matches in report.matches.items(): print(case,json.dumps(matches) if detail else f"{len(matches)} matched nodes")
  signals = Counter(flag for t in trials for flag in t.flags)
  errors = Counter(t.error.split(" ",1)[0] for t in trials if t.error)
  print("Signals",dict(signals),"Rewrite errors",dict(errors))
  print(f"{sum(t.changed for t in trials)} changed graphs, {sum(t.focused for t in trials)} focused rewrites, "
     f"{sum(t.before.tensor_error is not None for t in trials)} input tensor check failures")
  seen: set[str] = set()
  for t in trials if detail else sorted(trials,key=lambda t:(not t.focused,len(t.before.uir),t.case)):
    keys = set(t.flags) | ({"error:"+t.error.split(" ",1)[0]} if t.error else set())
    if detail or keys-seen: witness(t,detail)
    seen.update(keys)
  if not seen and trials and not detail: witness(next((t for t in trials if t.changed),trials[0]),False)
  if not trials: print("No matching fixture. Supply --uir or a Python Case.")
  if pipeline is not None:
    print(f"{pipeline['workload']}: NumPy check passed; matching source/binary hashes")
    for row in pipeline["boundaries"]:
      a,b = row["before"]["matches"],row["after"]["matches"]
      if detail or a!=b: print(row["stage"],a,"->",b)
    if samples:=pipeline["samples"]:
      print("Fresh exports",len(samples),"median", {k:statistics.median(s[k] for s in samples) for k in samples[0]})

def reproducer(trial: Trial) -> str:
  imports = {"multi":"tinygrad.codegen.multi import multi_pm", "movement":"tinygrad.uop.movement import mop_cleanup",
       "simple":"tinygrad.uop.symbolic import sym_simple",
       "symbolic":"tinygrad.uop.symbolic import sym", "invalid":"tinygrad.uop.symbolic import pm_data_invalid",
       "inline":"tinygrad.codegen.prepare import pm_inline_calls", "barriers":"tinygrad.codegen import pm_implicit_barriers"}
  return f'''from tinygrad.uop.ops import graph_rewrite
from tinygrad.uop.spec import spec_tensor, spec_program, type_verify
from tinygrad.uop.uir import parse_uir, render_uir
from {imports[trial.stage]} as matcher

root = parse_uir({trial.before.uir!r})
print("input", render_uir(root, False), sep="\\n")
for spec in (spec_tensor, spec_program):
  try: print("accepted" if type_verify(root,spec) is None else "verified")
  except Exception as exc: print(type(exc).__name__,exc)
for order in (False, True):
  print("bottom_up", order)
  try: print(render_uir(graph_rewrite(root,matcher,bottom_up=order),False))
  except Exception as exc: print(type(exc).__name__,exc)'''

def options(parser: argparse.ArgumentParser) -> None:
  parser.add_argument("op",nargs="?",help="Native opcode, for example AFTER")
  parser.add_argument("--scan",action="store_true",help="Replay the entire probe corpus")
  parser.add_argument("--rule",metavar="PASS:INDEX",help="Use a live UPat and its enclosing matcher, for example inline:1")
  parser.add_argument("--pass",dest="stage",choices=SELECTABLE,help="Override the default matcher for each case")
  parser.add_argument("--uir",type=Path,help="Inspect a UIR graph, optionally filtering it by opcode or rule")
  parser.add_argument("--case",help="Focus on one named probe and include before and after UIR")
  parser.add_argument("--repro",action="store_true",help="Print a standalone tinygrad reproducer for --case or --uir with one pass")
  for flag in ("list-cases","json"): parser.add_argument("--"+flag,action="store_true")
  parser.add_argument("--workload",choices=CASES,help="Also observe a stock CPU audit workload")
  parser.add_argument("--measure",type=int,default=0,metavar="N",help="Measure N uninstrumented fresh exports of --workload")
  parser.add_argument("--size",type=int,default=0,choices=range(13),help="Audit size index")

def inspect(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
  if args.measure<0 or args.measure and not args.workload: parser.error("--measure needs --workload and a nonnegative count")
  if sum(map(bool,(args.scan,args.rule,args.op)))>1 or args.uir and (args.scan or args.case): parser.error("conflicting inputs")
  root = read_uir(args.uir.read_text()) if args.uir else None
  stage = args.stage
  subject: Subject
  if args.rule:
    key,num = args.rule.split(":")
    if not num.isdecimal(): parser.error("invalid registration")
    stage,subject = stage or key,SELECTABLE[key].patterns[int(num)][0]
  elif args.scan: subject = UPat()
  elif args.op: subject = Ops[args.op.upper()]
  elif root is not None: subject = root
  else: parser.error("Supply an opcode, --scan, --rule or --uir")
  cases = [Case("input",root,tuple(PASSES))] if root is not None and (args.op or args.rule) else None
  report = investigate(subject,cases=cases,passes={stage:SELECTABLE[stage]} if stage else None,only=args.case)
  if args.rule: report.settings.update(rule=args.rule,location=source(pattern(subject)))
  if args.repro:
    if args.json or args.workload or not (args.uir or args.case) or len(report.trials) != 2:
      parser.error("--repro needs one --case or --uir graph, and one pass. Omit --json and --workload.")
    trial = report.trials[0]
    original = root if root is not None else next(c.root for c in examples() if c.name == trial.case)
    if read_uir(trial.before.uir) is not original: parser.error("UIR lost graph identity. Use the native graph in Python instead.")
    print(reproducer(trial))
    return 0
  pipeline = trace(pattern(subject),args.workload,args.size,args.measure) if args.workload else None
  if args.json: print(json.dumps({**asdict(report),"coverage":report.coverage(pipeline),"pipeline":pipeline},indent=2))
  else: show(report,bool(args.case or args.uir),args.list_cases,pipeline)
  return 0

def synthesize(a: argparse.Namespace, chosen: list[campaign.Target]) -> int:
  spec = a.spec or (a.stage if a.stage in SPECS else "tensor")
  counts = Counter(dict.fromkeys(("scalar_domain","outside_scalar_domain","unresolved"),0))
  groups: Row = {}
  for t in chosen:
    p = a.pm.patterns[t.index][0]
    def accept(root: UOp) -> None:
      type_verify(root,SPECS[spec])
      if not p.match(root,{}): raise ValueError("target pattern does not match")
      roundtrip(root)
      _ = root._shape
    try:
      c = domains.synthesize(p,Ops[t.op],TYPES[t.dtype],accept,spec=SPECS[spec],limit=a.limit,broad=True)
      scalar = c.root._shape==() and supported(c.root)
      groups[t.key] = dict(status="witness",attempts=c.attempts,uir=roundtrip(c.root),dtype=str(c.root.dtype),shape=str(c.root._shape),
                           scalar_domain=scalar)
      counts["scalar_domain" if scalar else "outside_scalar_domain"] += 1
    except domains.Unresolved as exc:
      groups[t.key] = dict(status="unresolved",attempts=exc.attempts,reason=str(exc))
      counts["unresolved"] += 1
  report = dict(version=1,revision=campaign.revision(),stage=a.stage,spec=spec,limit=a.limit,semantic_checked=False,
                summary=dict(targets=len(chosen),**counts),groups=groups)
  if a.report: save(a.report,report,new=True)
  print(json.dumps(report["summary"] if a.report else report,indent=2))
  return 2 if counts["unresolved"]==len(chosen) else 0

def fuzz(a: argparse.Namespace, chosen: list[campaign.Target]) -> int:
  if a.list:
    for t in chosen: print(t.key,t.location)
    return 0
  if a.report and a.corpus and a.report.resolve()==a.corpus.resolve(): raise ValueError("report must be separate from corpus")
  db = Corpus(a.corpus) if a.corpus else None
  snapshot = (campaign.read_bundled() if a.bundled else {}) | (db.data if db else {})
  catalog = None if a.no_vocabulary else json.loads(a.catalog.read_text()) if a.catalog else campaign.catalog(a.pm,{Ops[t.op] for t in chosen})
  opts = dict(seeds=a.seed or [19],**{k:vars(a)[k] for k in ("budget","keep","relations","transfer","mutate_replay","solutions")})
  report,updates = campaign.run(a.pm,chosen,prior=snapshot,vocabulary=vocabulary.Vocabulary(catalog,"combined") if catalog is not None else None,
                              limit=a.oracle_limit,**opts)
  def digest(data: object) -> str: return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
  summary = campaign.statistics(report)
  settings = dict(**opts,oracle_limit=a.oracle_limit,bundled=a.bundled,
                  vocabulary="none" if a.no_vocabulary else "catalog" if a.catalog else "live-patterns")
  report.update(version=1,revision=campaign.revision(),stage=a.stage,settings=settings,summary=summary,upat_compile=bool(getenv("UPAT_COMPILE",1)),
                input_corpus_sha256=digest({k:list(map(asdict,v)) for k,v in snapshot.items()}),vocabulary_sha256=digest(catalog),
                corpus=dict(path=str(a.corpus) if a.corpus else None,saved=False))
  counts = summary["counts"]
  failed = counts["dispatch_errors"] or counts["discrepancies"]
  if db and not (a.read_only or failed):
    try:
      db.data.update(snapshot | updates)
      db.save()
      report["corpus"]["saved"] = True
    except (OSError,RuntimeError) as exc: report["corpus"]["error"],failed = str(exc),True
  if a.report: save(a.report,report,new=True)
  for key,g in report["groups"].items():
    runs = g["runs"].values()
    if "unsupported" in g: print(key,"unsupported:",g["unsupported"])
    else: print(key,"probes",sum(len(r["probes"]) for r in runs),"first contrast",[r["ordered"].get("first") for r in runs],"kept",g["retained"])
  print(json.dumps(summary,sort_keys=True))
  print("Corpus",report["corpus"].get("error","saved" if report["corpus"]["saved"] else "unchanged"))
  return 1 if failed else 0 if counts["exercised"] else 2

def study(a: argparse.Namespace, ids: list[int]) -> int:
  if a.command=="rules":
    if a.plan and (a.replay or a.save or a.explore or a.graphs): raise ValueError("--plan only generates inputs")
    pm = a.pm
    if a.replay:
      payload = json.loads(a.replay.read_text())
      pm,inputs = SELECTABLE[payload["stage"]],payload["inputs"]
    else: inputs = rules.plan(pm,ids)
    if a.plan:
      save(a.plan,dict(stage=a.stage,inputs=inputs))
      return 0
    results = rules.score(pm,inputs)
    summary,covered = rules.metrics(inputs,results)
    if a.save: save(a.save,dict(results=results,summary=summary))
    if a.explore: save(a.explore,rules.explore(pm,inputs,results))
    graphs = rules.traversals(pm,inputs) if a.graphs else {}
    if a.graphs: save(a.graphs,graphs)
    print(json.dumps({**summary,**covered},indent=2))
    return int(any(s["errors"] for g in graphs.values() for s in g.values()) or any(r.get("errors") for r in summary["rules"].values()))
  vocab = a.command=="vocabulary"
  data = (vocabulary.compare(a.pm,ids,json.loads(a.catalog.read_text()),a.seeds,a.budget,a.solutions) if vocab
          else guards.run(a.pm,ids,a.seeds,a.budget,a.solutions))
  if a.save: save(a.save,dict(stage=a.stage,budget=a.budget,groups=data))
  for key,g in data.items():
    print(key,g.get("unsupported",""))
    for label,r in g["runs"].items():
      print(label,"probes",len(r["probes"]),"isolated",r["isolated"].get("first"),"ordered",r["ordered"].get("first"),r["ordered"]["labels"])
      if not vocab:
        for side,text in r.get("witnesses",{}).items(): print(side,text,sep="\n")
  return int(any((vocab and g.get("unsupported")) or any(r["errors"] for r in g["runs"].values()) for g in data.values()))

def main() -> int:
  parser = argparse.ArgumentParser(prog="python -m extra.uop_investigator",description=__doc__)
  sub = parser.add_subparsers(dest="command")
  devices = {"partition":partition,"comparisons":comparisons,"primitives":primitives}
  for name,m in devices.items():
    p = sub.add_parser(name,help=m.__doc__)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--save",type=Path)
    if name=="primitives": p.add_argument("ops",nargs="+",choices=sorted(op.name for op in primitives.REFERENCES))
    else: p.add_argument("--rounds",type=int,default=6)
  options(sub.add_parser("inspect",help="inspect graph changes and compiler workloads"))
  p = sub.add_parser("replay",help="replay one campaign probe")
  p.add_argument("report",type=Path)
  p.add_argument("--target",required=True)
  for field in ("seed","probe"): p.add_argument("--"+field,type=int,required=True)
  p.add_argument("--oracle-limit",type=int,default=4096)
  for name in ("fuzz","synthesize","rules","guards","vocabulary"):
    p = sub.add_parser(name,help={"fuzz":campaign,"synthesize":domains,"rules":rules,"guards":guards,"vocabulary":vocabulary}[name].__doc__)
    p.add_argument("--stage",choices={**SELECTABLE,**(SPECS if name=="synthesize" else {})},default="symbolic")
    sel = p if name=="vocabulary" else p.add_mutually_exclusive_group(required=name!="rules")
    sel.add_argument("--ops",nargs="+",choices=Ops.__members__,required=name=="vocabulary")
    sel.add_argument("--rule",type=int,action="append",help="registration index, repeatable")
    if name in ("guards","vocabulary","fuzz"):
      p.add_argument("--budget",type=int,default=128,help="maximum accepted probes per selection and seed")
      p.add_argument("--solutions",type=int,default=4 if name=="fuzz" else 1)
    if name in ("synthesize","fuzz"):
      p.add_argument("--dtype",nargs="+",choices=TYPES if name=="synthesize" else campaign.TYPES,default=["weakint","int8"])
      p.add_argument("--report",type=Path,help="write full evidence to a new file")
    else: p.add_argument("--save",type=Path)
    if name=="rules":
      sel.add_argument("--replay",type=Path)
      for path in ("plan","explore","graphs"): p.add_argument("--"+path,type=Path)
    if name in ("guards","vocabulary"): p.add_argument("--seeds",type=int,nargs="+",default=[19,47,83])
    if name=="synthesize":
      p.add_argument("--spec",choices=SPECS)
      p.add_argument("--limit",type=int,default=128)
    if name in ("vocabulary","fuzz"):
      catalog_group = p.add_mutually_exclusive_group(required=name=="vocabulary")
      catalog_group.add_argument("--catalog",type=Path)
      if name=="vocabulary": catalog_group.add_argument("--mine",type=Path)
      else: catalog_group.add_argument("--no-vocabulary",action="store_true")
    if name=="fuzz":
      p.add_argument("--seed",type=int,action="append",help="repeat for independent runs from the same snapshot")
      p.add_argument("--oracle-limit",type=int,default=4096)
      p.add_argument("--keep",type=int,default=32)
      p.add_argument("--corpus",type=Path,help="read and atomically refresh this explicit local file")
      p.add_argument("--relations",action=argparse.BooleanOptionalAction,default=True)
      for flag,help_text in {"bundled":"seed missing keys from the bundled corpus","read-only":"leave the corpus untouched",
                              "transfer":"reuse other targets’ subgraphs","mutate-replay":"allow fresh edits of restored values",
                              "list":"show target keys without dispatch"}.items(): p.add_argument("--"+flag,action="store_true",help=help_text)
  a = parser.parse_args()
  if not a.command:
    parser.print_help()
    return 0
  if a.command=="inspect": return inspect(parser,a)
  if a.command in devices:
    if a.command=="primitives":
      if a.save: a.save.mkdir()
      report = primitives.fill_gaps({"opcodes":{op:dict(before=0,after=0) for op in a.ops}},a.seed,a.save)
      if a.save: save(a.save/"report.json",dict(device=Device.DEFAULT,seed=a.seed,**report))
      print(json.dumps({k:v for k,v in report.items() if k!="rows"}))
      return 2 if report["errors"] or report["missing"] or report["unobserved"] else int(bool(report["mismatches"]))
    if a.rounds<1: parser.error("--rounds must be positive")
    report = devices[a.command].campaign(a.seed,a.rounds,a.save)
    if a.save: save(a.save/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in {"cases","captures","specification","directed","arity"}}))
    print(len(report["cases"]),"cases",len(report["captures"]),"unique pass replays")
    return max(2 if report["missing"] else int(bool(report["witnesses"])),comparisons.review(report) if a.command=="comparisons" else 0)
  if a.command=="replay":
    if a.probe<0 or a.oracle_limit<0: parser.error("probe and oracle-limit must be nonnegative")
    r = campaign.replay(json.loads(a.report.read_text()),a.target,a.seed,a.probe,a.oracle_limit)
    print(json.dumps(r,indent=2))
    return int(bool(r["errors"] or r["decision_changed"] or
                    any(r["evidence"][k+"_check"]["status"] in campaign.FAILURES for k in ("isolated","ordered"))))
  a.pm,ops = {**SELECTABLE,**SPECS}[a.stage],{Ops[n] for n in a.ops or []}
  if getattr(a,"mine",None):
    catalog = vocabulary.mine(a.stage,ops)
    save(a.mine,catalog)
    print(len(catalog["entries"]),"fragments from",sum(catalog["passes"].values()),"pass inputs and",a.stage,"patterns")
    return 0
  if any(i<0 or i>=len(a.pm.patterns) for i in a.rule or []) or min(getattr(a,k,1) for k in ("budget","limit","solutions"))<1:
    parser.error("invalid budget or registration")
  if a.command in ("fuzz","synthesize"):
    if a.report and a.report.exists(): parser.error("report must be a new file")
    chosen = campaign.targets(a.pm,a.stage,ops,a.rule or [],dict.fromkeys(a.dtype))
    if not chosen: parser.error("no matching root registration")
    return (fuzz if a.command=="fuzz" else synthesize)(a,chosen)
  ids = rules.select(a.pm,ops or rules.BITWISE) if ops or not a.rule else a.rule
  if a.rule and not set(a.rule)<=set(ids) or not ids and not getattr(a,"replay",None): parser.error("no matching registrations")
  return study(a,a.rule or ids)

if __name__=="__main__":
  try: raise SystemExit(main())
  except (OSError,ValueError,KeyError,IndexError,StopIteration,TypeError) as exc:
    print(f"invalid input: {exc}",file=sys.stderr)
    raise SystemExit(2)
