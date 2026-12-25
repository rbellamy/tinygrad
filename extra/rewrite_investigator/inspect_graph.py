"""Command line for the native UOp investigation lab."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import json, statistics
from pathlib import Path
from typing import Any

from . import PASSES, SELECTABLE, Case, Ops, Report, Subject, Trial, UPat, investigate, pattern, read_uir, source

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
    if detail:
        for t in trials: witness(t,True)
    else:
        # Prefer shortest focused representatives, but retain one for each distinct signal/error.
        seen: set[str] = set()
        for t in sorted(trials,key=lambda t:(not t.focused,len(t.before.uir),t.case)):
            keys = {*t.flags,*(["error:"+t.error.split(" ",1)[0]] if t.error else [])}
            if keys-seen:
                witness(t,False)
                seen.update(keys)
        if not seen and trials: witness(next((t for t in trials if t.changed),trials[0]),False)
        if not trials: print("No matching fixture; supply --uir or a Python Case. For reductions try the partition command.")
        print("Use --case for full before/after graphs, --json for every trial, and the README for signal-specific follow-ups.")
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
    try:
        type_verify(root, spec)
        print("accepted")
    except Exception as exc:
        print(type(exc).__name__, exc)
for order in (False, True):
    print("bottom_up", order)
    try:
        out = graph_rewrite(root, matcher, bottom_up=order)
        print(render_uir(out, False))
    except Exception as exc:
        print(type(exc).__name__, exc)'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Find and replay tinygrad rewrite discrepancies.")
    parser.add_argument("op",nargs="?",help="Native opcode, for example AFTER")
    parser.add_argument("--scan",action="store_true",help="Replay the entire probe corpus")
    parser.add_argument("--rule",metavar="PASS:INDEX",help="Use a live UPat and its enclosing matcher, for example inline:1")
    parser.add_argument("--pass",dest="stage",choices=SELECTABLE,help="Override the default matcher for each case")
    parser.add_argument("--uir",type=Path,help="Inspect a UIR graph, optionally filtering it by opcode or rule")
    parser.add_argument("--case",help="Focus on one named probe and include before and after UIR")
    parser.add_argument("--repro",action="store_true",help="Print a standalone tinygrad reproducer for --case or --uir with one pass")
    parser.add_argument("--list-cases",action="store_true")
    parser.add_argument("--json",action="store_true",help="Include every trial and source reference as JSON")
    parser.add_argument("--workload",choices=("map","window","matmul","conv","symbolic","softmax"),help="Also observe a stock CPU audit workload")
    parser.add_argument("--measure",type=int,default=0,metavar="N",help="Measure N uninstrumented fresh exports of --workload")
    parser.add_argument("--size",type=int,default=0,choices=range(13),help="Audit size index")
    args = parser.parse_args()
    if args.measure < 0 or (args.measure and not args.workload): parser.error("--measure requires --workload and a nonnegative count")
    if sum(bool(v) for v in (args.scan,args.rule,args.op))>1: parser.error("Choose one of --scan, opcode or rule")
    if args.scan and args.uir: parser.error("Use either --scan or --uir")
    if not (args.rule or args.op or args.uir or args.scan): parser.error("Supply an opcode, --scan, --rule or --uir")
    if args.uir and args.case: parser.error("Use either --uir or --case")
    root = None
    if args.uir:
        try: root = read_uir(args.uir.read_text())
        except Exception as exc: parser.error(f"Could not read UIR. {exc}")
    subject: Subject
    stage = args.stage
    selection: dict[str,Any] = {}
    if args.scan: subject = UPat()
    elif args.rule:
        try:
            key,num = args.rule.split(":")
            if not num.isdecimal(): raise ValueError
            subject = SELECTABLE[key].patterns[int(num)][0]
        except (IndexError,KeyError,ValueError): parser.error("Unknown rule. Run with an opcode to see pass names and indices")
        stage = stage or key
        selection = dict(rule=args.rule, location=source(subject))
    elif args.op:
        try: subject = Ops[args.op.upper()]
        except KeyError: parser.error(f"Unknown tinygrad opcode {args.op}")
    else:
        assert root is not None
        subject = root
    cases = [Case("input",root,tuple(PASSES))] if root is not None and (args.op or args.rule) else None
    try: report = investigate(subject,cases=cases,passes={stage:SELECTABLE[stage]} if stage else None,only=args.case)
    except ValueError as exc: parser.error(str(exc))
    report.settings.update(selection)
    if args.repro:
        if args.json or args.workload or not (args.uir or args.case) or len(report.trials) != 2:
            parser.error("--repro needs one --case or --uir graph, and one pass. Omit --json and --workload.")
        trial = report.trials[0]
        try: rebuilt = read_uir(trial.before.uir)
        except Exception as exc: parser.error(f"Input cannot be replayed from plain UIR. {exc}")
        from .probes import examples
        original = root if root is not None else next(c.root for c in examples() if c.name == trial.case)
        if rebuilt is not original: parser.error("UIR lost graph identity. Use the native graph in Python instead.")
        print(reproducer(trial))
        return
    pipeline = None
    if args.workload:
        from .pipeline import trace
        pipeline = trace(pattern(subject),args.workload,args.size,args.measure)
    if args.json: print(json.dumps({**asdict(report),"coverage":report.coverage(pipeline),"pipeline":pipeline},indent=2))
    else: show(report,bool(args.case or args.uir),args.list_cases,pipeline)


if __name__ == "__main__": main()
