"""Investigate UOps, matcher registrations and compiler passes."""
from __future__ import annotations
import argparse, hashlib, json, statistics, sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tinygrad import Device, UOp, dtypes
from tinygrad.helpers import getenv
from tinygrad.uop.ops import Ops, UPat
from tinygrad.uop.spec import spec_tensor, spec_program, spec_full, type_verify
from . import SELECTABLE, PASSES, Case, Report, Trial, campaign, domains, examples, investigate, pattern, read_uir, roundtrip, source
from . import CASES, Row, trace, fuzz as device, rules, vocabulary
from .oracle import supported

SPECS = {"tensor":spec_tensor,"program":spec_program,"full":spec_full}
TYPES = {**campaign.TYPES,"weakfloat":dtypes.weakfloat,"float32":dtypes.float32,"bool":dtypes.bool}

def save(path: Path, data: Row, *, new: bool=False) -> None:
  path.parent.mkdir(parents=True,exist_ok=True)
  with path.open("x" if new else "w") as f: print(json.dumps(data,indent=2,allow_nan=False),file=f)

def publish(path: Path | None, report: Row, summary: Row, *, new: bool=False) -> None:
  if path: save(path,report,new=new)
  print(json.dumps(summary,indent=2,sort_keys=True))

def show(r: Report, detail: bool, listing: bool, pipeline: Row | None) -> None:
  trials = r.trials
  print("Coverage",json.dumps(r.coverage(pipeline)))
  print("Inventory",json.dumps(r.operations) if detail or len(r.operations)<=3 else f"{len(r.operations)} opcodes, details in --json")
  if detail or listing:
    for case,ms in r.matches.items(): print(case,json.dumps(ms) if detail else f"{len(ms)} matched nodes")
  errors = Counter(t.error.split()[0] for t in trials if t.error)
  print("Signals",dict(Counter(flag for t in trials for flag in t.flags)),"Rewrite errors",dict(errors))
  print("Changed",sum(t.changed for t in trials),"Focused",sum(t.focused for t in trials),"Invalid",sum(bool(t.before.tensor_error) for t in trials))
  if not trials: print("No matching fixture. Supply --uir or a Python Case.")
  examples: dict[str,Trial] = {}
  for t in sorted(trials,key=lambda t:(not t.focused,len(t.before.uir),t.case)):
    for label in t.flags+([t.error.split()[0]] if t.error else []): examples.setdefault(label,t)
  if trials and not examples: examples["sample"] = next((t for t in trials if t.changed),trials[0])
  for t in trials if detail else {id(t):t for t in examples.values()}.values():
    before,after = vars(t.before),vars(t.after) if t.after else {}
    print(t.case,t.stage,"bottom_up",t.bottom_up,t.error or t.flags,dict(fired=list(dict.fromkeys(t.fired)),failure_at=t.failure_at,
        changes={k:(before[k],v) for k,v in after.items() if k!="uir" and v!=before[k]},
        input_errors={k:v for k,v in before.items() if k.endswith("_error") and v}))
    if detail: print(t.before.uir,after.get("uir","") if t.changed else "",sep="\n")
  if pipeline:
    print(pipeline["workload"],"NumPy check passed, matching source and binary hashes")
    for row in pipeline["boundaries"]:
      a,b = row["before"]["matches"],row["after"]["matches"]
      if detail or a!=b: print(row["stage"],a,"->",b)
    if xs:=pipeline["samples"]: print("Fresh exports",len(xs),"median",{k:statistics.median(s[k] for s in xs) for k in xs[0]})

def reproducer(trial: Trial) -> str:
  matcher = SELECTABLE[trial.stage]
  module,name = next((m.__name__,k) for m in tuple(sys.modules.values()) if m and m.__name__.startswith("tinygrad.")
                     for k,v in vars(m).items() if v is matcher and k.isidentifier())
  return f'''from tinygrad.uop.ops import graph_rewrite
from tinygrad.uop.spec import spec_tensor, spec_program, type_verify
from tinygrad.uop.uir import parse_uir, render_uir
from {module} import {name} as matcher

root = parse_uir({trial.before.uir!r})
print("input", render_uir(root, False), sep="\\n")
for spec in (spec_tensor, spec_program):
  try: print("accepted" if type_verify(root,spec) is None else "verified")
  except Exception as exc: print(type(exc).__name__,exc)
for order in (False, True):
  print("bottom_up", order)
  try: print(render_uir(graph_rewrite(root,matcher,bottom_up=order),False))
  except Exception as exc: print(type(exc).__name__,exc)'''

def inspect(args: argparse.Namespace) -> int:
  if args.measure<0 or args.measure and not args.workload: raise ValueError("--measure needs --workload and a nonnegative count")
  if sum(map(bool,(args.scan,args.rule,args.op)))>1 or args.uir and (args.scan or args.case): raise ValueError("conflicting inputs")
  root,stage = read_uir(args.uir.read_text()) if args.uir else None,args.stage
  subject: UOp | UPat | Ops | str
  if args.rule:
    key,num = args.rule.split(":")
    if not num.isdecimal(): raise ValueError("invalid registration")
    stage,subject = stage or key,SELECTABLE[key].patterns[int(num)][0]
  elif args.scan: subject = UPat()
  elif args.op: subject = args.op
  elif root is not None: subject = root
  else: raise ValueError("Supply an opcode, --scan, --rule or --uir")
  cases = [Case("input",root,tuple(PASSES))] if root is not None and (args.op or args.rule) else None
  report = investigate(subject,cases=cases,passes={stage:SELECTABLE[stage]} if stage else None,only=args.case)
  if args.rule: report.settings.update(rule=args.rule,location=source(pattern(subject)))
  if args.repro:
    if args.json or args.workload or not (args.uir or args.case) or len(report.trials) != 2:
      raise ValueError("--repro needs one --case or --uir graph, and one pass. Omit --json and --workload.")
    trial = report.trials[0]
    original = root if root is not None else next(c.root for c in examples() if c.name == trial.case)
    if read_uir(trial.before.uir) is not original: raise ValueError("UIR lost graph identity. Use the native graph in Python instead.")
    print(reproducer(trial))
    return 0
  pipeline = trace(pattern(subject),args.workload,args.size,args.measure) if args.workload else None
  if args.json: print(json.dumps({**asdict(report),"coverage":report.coverage(pipeline),"pipeline":pipeline},indent=2))
  else: show(report,bool(args.case or args.uir),args.list_cases,pipeline)
  return 0

def synthesize(a: argparse.Namespace, chosen: list[campaign.Target]) -> int:
  spec = a.spec or (a.stage if a.stage in SPECS else "tensor")
  groups: Row = {}
  for t in chosen:
    p = a.pm.patterns[t.index][0]
    def accept(u: UOp) -> None:
      type_verify(u,SPECS[spec])
      if not p.match(u,{}): raise ValueError("target pattern does not match")
      _ = roundtrip(u),u._shape
    try:
      c = domains.synthesize(p,Ops[t.op],TYPES[t.dtype],accept,spec=SPECS[spec],limit=a.limit,broad=True)
      u = c.root
      groups[t.key] = dict(status="witness",attempts=c.attempts,uir=roundtrip(u),dtype=str(u.dtype),shape=str(u._shape),
                           scalar_domain=u._shape==() and supported(u))
    except domains.Unresolved as exc: groups[t.key] = dict(status="unresolved",attempts=exc.attempts,reason=str(exc))
  counts = Counter(scalar_domain=0,outside_scalar_domain=0,unresolved=0)
  counts.update("unresolved" if "reason" in g else "scalar_domain" if g["scalar_domain"] else "outside_scalar_domain" for g in groups.values())
  report = dict(version=1,revision=campaign.revision(),stage=a.stage,spec=spec,limit=a.limit,semantic_checked=False,
                summary=dict(targets=len(chosen),**counts),groups=groups)
  publish(a.report,report,report["summary"] if a.report else report,new=True)
  return 2 if counts["unresolved"]==len(chosen) else 0

def fuzz(a: argparse.Namespace, chosen: list[campaign.Target]) -> int:
  if a.list:
    print(*(f"{t.key} {t.location}" for t in chosen),sep="\n")
    return 0
  if a.report and a.corpus and a.report.resolve()==a.corpus.resolve(): raise ValueError("report must be separate from corpus")
  db = vocabulary.Corpus(a.corpus) if a.corpus else None
  snapshot = (campaign.read_bundled() if a.bundled else {}) | (db.data if db else {})
  catalog = None if a.no_vocabulary else json.loads(a.catalog.read_text()) if a.catalog else campaign.catalog(a.pm,{Ops[t.op] for t in chosen})
  opts = dict(seeds=a.seed or [19],**{k:vars(a)[k] for k in ("budget","keep","relations","transfer","mutate_replay","solutions")})
  report,updates = campaign.run(a.pm,chosen,prior=snapshot,vocabulary=vocabulary.Vocabulary(catalog,"combined") if catalog is not None else None,
                              limit=a.oracle_limit,**opts)
  def digest(data: object) -> str: return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
  summary = campaign.statistics(report)
  mode = "none" if a.no_vocabulary else "catalog" if a.catalog else "live-patterns"
  settings = dict(**opts,oracle_limit=a.oracle_limit,bundled=a.bundled,vocabulary=mode)
  report.update(version=1,revision=campaign.revision(),stage=a.stage,settings=settings,summary=summary,upat_compile=bool(getenv("UPAT_COMPILE",1)),
                input_corpus_sha256=digest({k:list(map(asdict,v)) for k,v in snapshot.items()}),vocabulary_sha256=digest(catalog),
                corpus=dict(path=str(a.corpus) if a.corpus else None,saved=False))
  failed = any(summary["counts"][k] for k in ("dispatch_errors","discrepancies"))
  if db and not (a.read_only or failed):
    try:
      db.data.update(snapshot | updates)
      db.save()
      report["corpus"]["saved"] = True
    except (OSError,RuntimeError) as exc: report["corpus"]["error"],failed = str(exc),True
  for key,g in report["groups"].items():
    if "unsupported" in g: print(key,"unsupported:",g["unsupported"])
    else:
      runs = g["runs"].values()
      print(key,"probes",sum(len(r["probes"]) for r in runs),"first contrast",[r["ordered"].get("first") for r in runs],"kept",g["retained"])
  publish(a.report,report,summary,new=True)
  print("Corpus",report["corpus"].get("error","saved" if report["corpus"]["saved"] else "unchanged"))
  return 1 if failed else 0 if summary["counts"]["exercised"] else 2

def study(a: argparse.Namespace, ids: list[int]) -> int:
  if a.command=="rules":
    if a.plan and (a.replay or a.save or a.explore or a.graphs): raise ValueError("--plan only generates inputs")
    payload = json.loads(a.replay.read_text()) if a.replay else dict(stage=a.stage,inputs=rules.plan(a.pm,ids))
    pm,inputs = SELECTABLE[payload["stage"]],payload["inputs"]
    if a.plan:
      save(a.plan,payload)
      return 0
    results = rules.score(pm,inputs)
    summary,covered = rules.metrics(inputs,results)
    if a.explore: save(a.explore,rules.explore(pm,inputs,results))
    graphs = rules.traversals(pm,inputs) if a.graphs else {}
    if a.graphs: save(a.graphs,graphs)
    publish(a.save,dict(results=results,summary=summary),{**summary,**covered})
    return int(any(s["errors"] for g in graphs.values() for s in g.values()) or any(r.get("errors") for r in summary["rules"].values()))
  vocab = a.command=="vocabulary"
  data = (vocabulary.compare(a.pm,ids,json.loads(a.catalog.read_text()),a.seeds,a.budget,a.solutions) if vocab
          else rules.run(a.pm,ids,a.seeds,a.budget,a.solutions))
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
  devices = {"partition":"check two-device reductions","comparisons":"check comparison masks","primitives":"check primitive ALU operations"}
  for name,help_text in dict(devices,fuzz=campaign.__doc__,synthesize=domains.__doc__,rules=rules.__doc__,
                             guards="compare uniform and guided sampling",vocabulary=vocabulary.__doc__).items():
    p = sub.add_parser(name,help=help_text)
    if name not in ("fuzz","synthesize"): p.add_argument("--save",type=Path)
    if name in devices:
      p.add_argument("--seed",type=int,default=0)
      if name=="primitives": p.add_argument("ops",nargs="+",choices=sorted(op.name for op in device.REFERENCES))
      else: p.add_argument("--rounds",type=int,default=6)
      continue
    p.add_argument("--stage",choices={**SELECTABLE,**(SPECS if name=="synthesize" else {})},default="symbolic")
    sel = p if name=="vocabulary" else p.add_mutually_exclusive_group(required=name!="rules")
    sel.add_argument("--ops",nargs="+",choices=Ops.__members__,required=name=="vocabulary")
    sel.add_argument("--rule",type=int,action="append",help="registration index, repeatable")
    if name!="rules": p.add_argument("--limit" if name=="synthesize" else "--budget",type=int,default=128)
    if name in ("guards","vocabulary","fuzz"): p.add_argument("--solutions",type=int,default=4 if name=="fuzz" else 1)
    if name in ("synthesize","fuzz"):
      p.add_argument("--dtype",nargs="+",choices=TYPES if name=="synthesize" else campaign.TYPES,default=["weakint","int8"])
      p.add_argument("--report",type=Path,help="write full evidence to a new file")
    if name in ("guards","vocabulary"): p.add_argument("--seeds",type=int,nargs="+",default=[19,47,83])
    if name in ("vocabulary","fuzz"):
      cat = p.add_mutually_exclusive_group(required=name=="vocabulary")
      cat.add_argument("--catalog",type=Path)
      if name=="vocabulary": cat.add_argument("--mine",type=Path)
      else: cat.add_argument("--no-vocabulary",action="store_true")
    if name=="rules":
      sel.add_argument("--replay",type=Path)
      for path in ("plan","explore","graphs"): p.add_argument("--"+path,type=Path)
    if name=="synthesize": p.add_argument("--spec",choices=SPECS)
    if name=="fuzz":
      for k,n in (("oracle-limit",4096),("keep",32)): p.add_argument("--"+k,type=int,default=n)
      p.add_argument("--seed",type=int,action="append",help="repeat for independent runs from the same snapshot")
      p.add_argument("--corpus",type=Path,help="read and atomically refresh this explicit local file")
      p.add_argument("--relations",action=argparse.BooleanOptionalAction,default=True)
      for flag in ("bundled","read-only","transfer","mutate-replay","list"): p.add_argument("--"+flag,action="store_true")
  p = sub.add_parser("replay",help="replay a campaign probe")
  p.add_argument("report",type=Path)
  p.add_argument("--viz",action="store_true",help="inspect root dispatch in tinygrad Viz on localhost")
  p.add_argument("--compare-probe",type=int,help="contrast another probe from this run in Viz")
  p.add_argument("--target",required=True)
  for field in ("seed","probe"): p.add_argument("--"+field,type=int,required=True)
  p.add_argument("--oracle-limit",type=int,default=4096)
  p = sub.add_parser("inspect",help="inspect graph changes and compiler workloads")
  p.add_argument("op",nargs="?",help="native opcode")
  for flag in ("scan","repro","list-cases","json"): p.add_argument("--"+flag,action="store_true")
  p.add_argument("--rule",metavar="PASS:INDEX")
  p.add_argument("--pass",dest="stage",choices=SELECTABLE)
  p.add_argument("--uir",type=Path)
  p.add_argument("--case")
  p.add_argument("--workload",choices=CASES)
  p.add_argument("--measure",type=int,default=0,help="number of fresh workload exports")
  p.add_argument("--size",type=int,default=0,choices=range(13))
  a = parser.parse_args()
  if not a.command:
    parser.print_help()
    return 0
  if a.command=="inspect": return inspect(a)
  if a.command in devices:
    if a.command=="primitives":
      if a.save: a.save.mkdir()
      coverage = {op:dict(before=0,after=0) for op in a.ops}
      report = dict(device=Device.DEFAULT,seed=a.seed,**device.fill_gaps(dict(opcodes=coverage),a.seed,a.save))
    else:
      report = (device.comparisons if a.command=="comparisons" else device.partition)(a.seed,a.rounds,a.save)
      print(len(report["cases"]),"cases",len(report["captures"]),"unique pass replays")
    status = device.review(report)
    hide = {"cases","captures","specification","directed","arity","rows"}
    publish(a.save/"report.json" if a.save else None,report,{k:v for k,v in report.items() if k not in hide})
    return status
  if a.command=="replay":
    probes = [a.probe] if a.compare_probe is None else [a.probe,a.compare_probe]
    if len(probes)>1 and (not a.viz or a.probe==a.compare_probe): raise ValueError("--compare-probe needs --viz and a distinct probe")
    if min(*probes,a.oracle_limit)<0: raise ValueError("probe and oracle-limit must be nonnegative")
    report = json.loads(a.report.read_text())
    rows = [campaign.replay(report,a.target,a.seed,n,a.oracle_limit) for n in probes]
    print(json.dumps(rows[0] if len(rows)==1 else rows,indent=2))
    if a.viz:
      from .viz import show
      show(rows)
    return int(any(r["errors"] or r["decision_changed"] or
                   any(r["evidence"][k+"_check"]["status"] in campaign.FAILURES for k in ("isolated","ordered")) for r in rows))
  a.pm,ops = {**SELECTABLE,**SPECS}[a.stage],{Ops[n] for n in a.ops or []}
  if getattr(a,"mine",None):
    catalog = vocabulary.mine(a.stage,ops)
    save(a.mine,catalog)
    print(len(catalog["entries"]),"fragments from",sum(catalog["passes"].values()),"pass inputs and",a.stage,"patterns")
    return 0
  if any(i<0 or i>=len(a.pm.patterns) for i in a.rule or []) or min(getattr(a,k,1) for k in ("budget","limit","solutions"))<1:
    raise ValueError("invalid budget or registration")
  if a.command in ("fuzz","synthesize"):
    if a.report and a.report.exists(): raise ValueError("report must be a new file")
    chosen = campaign.targets(a.pm,a.stage,ops,a.rule or [],dict.fromkeys(a.dtype))
    if not chosen: raise ValueError("no matching root registration")
    return (fuzz if a.command=="fuzz" else synthesize)(a,chosen)
  ids = rules.select(a.pm,ops or rules.BITWISE) if ops or not a.rule else a.rule
  if a.rule and not set(a.rule)<=set(ids) or not ids and not getattr(a,"replay",None): raise ValueError("no matching registrations")
  return study(a,a.rule or ids)

if __name__=="__main__":
  try: raise SystemExit(main())
  except (OSError,ValueError,KeyError,IndexError,StopIteration,TypeError) as exc:
    print(f"invalid input: {exc}",file=sys.stderr)
    raise SystemExit(2)
