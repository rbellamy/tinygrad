"""Command line for the native UOp investigation lab."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import json, statistics
from pathlib import Path
from typing import Any

from . import PASSES, SELECTABLE, Case, Ops, Report, Subject, Trial, UPat, investigate, pattern, read_uir, source

NEXT = {
    "oracle-changed":"Compare the witness with an independent execution of the original and rewritten graphs.",
    "scalar-changed":"Compare the two traversal orders and execute a typed consumer on both backends.",
    "dtype-changed":"Test a downstream operation that exposes promotion or intermediate rounding.",
    "shape-changed":"Compare the address coordinates and fallback shape. Check a same-shape control.",
    "volatile-access-lost":"Inspect emitted loads and stores with volatility on and off.",
    "write-count-decreased":"Read every destination after execution. Compare direct and grouped dependencies.",
    "unprotected-local-path":"Check the participating lanes and aliasing, then inspect emitted fence and workgroup instructions.",
    "invalid-shape-erased":"Determine whether the pass requires validated input. Try to reach this graph from the Tensor API.",
    "shape-error-introduced":"Compare the input and output shape requirements and isolate a valid public input.",
    "tensor-check-lost":"Verify the intended output phase before treating a tensor check failure as a regression.",
}


def witness(t: Trial, detail: bool) -> None:
    print(f"  {t.case}   {t.stage}   bottom_up={t.bottom_up}")
    if t.error:
        print(f"    Rewrite stopped with {t.error}")
        if t.failure_at: print("    "+" -> ".join(t.failure_at))
    if t.before.shape_error: print("    Input shape   "+t.before.shape_error)
    if t.before.tensor_error: print("    Input tensor check   "+t.before.tensor_error)
    if t.after:
        for key in ("op","shape","shape_error","dtype","scalar","oracle","accesses","barriers","tensor_error","errors"):
            a,b = getattr(t.before,key), getattr(t.after,key)
            if a != b: print(f"    {key}   {a} -> {b}")
    if t.fired: print("    Applied   "+" | ".join(dict.fromkeys(t.fired)))
    if detail:
        if not t.before.tensor_error: print("    Input tensor check   accepted")
        print("    Input program check   "+(t.before.program_error or "accepted"))
        print(t.before.uir)
        if t.changed and t.after:
            print("    Rewritten graph")
            print(t.after.uir)


def show(report: Report, detail: bool, listing: bool, pipeline: dict[str,Any] | None) -> None:
    show_inventory = detail or len(report.operations) <= 3
    if not show_inventory: print(f"Scan covers {len(report.operations)} distinct opcodes. Use --json for the rule inventory.")
    for op,meta in report.operations.items():
        if not show_inventory: break
        print(f"{op}   {', '.join(meta['groups'])}")
        print("  Contract   "+(meta["contract"] or "none in lab"))
        print("  tinyspec.tex lines   "+(", ".join(map(str,meta["tex"])) or "no direct mention"))
        for stage,rules in meta["rules"].items():
            print(f"  {stage}   "+", ".join(f"{i} {loc}" if detail else str(i) for i,loc in rules.items()))
    trials = report.trials
    coverage = report.coverage(pipeline)
    print(f"\nCoverage   {coverage['status']}   {coverage['focused_trials']} focused trials, "
          f"{coverage['value_comparisons']} focused value comparisons")
    print(f"\n{len(report.matches)} matching graphs, {len(trials)} trials, {sum(t.changed for t in trials)} graph changes, "
          f"{sum(t.focused for t in trials)} rewrites on matching nodes")
    print(f"  {sum(t.error is not None for t in trials)} rewrite errors, "
          f"{sum(t.before.tensor_error is not None for t in trials)} input tensor check failures")
    if listing:
        for case,matches in report.matches.items(): print(f"  {case}   {len(matches)} matched nodes")
    if detail:
        for case,matches in report.matches.items():
            print(f"\n{case}   positions in input topological order")
            for match in matches:
                print(f"  {match['node']} {match['op']}   {match['consumers']} consumers   uses {match['uses']}   bindings {match['bindings']}")
            for t in trials:
                if t.case == case: witness(t,True)
    incomplete = [t for t in trials if t.before.errors or (t.after and t.after.errors)]
    if incomplete:
        first = incomplete[0]
        print(f"  {len(incomplete)} incomplete trials. Check {first.case} in --json for observation errors.")
    if trials:
        print("\nSignals for review on these graphs. Other nodes can cause a change.")
        relevant = [t for t in trials if t.focused and t.flags]
        show_trials = relevant if relevant and len(report.operations) == 1 and not detail else trials
        signals = Counter(flag for t in show_trials for flag in t.flags)
        if show_trials is relevant and (other:=sum(1 for t in trials if t.flags and not t.focused)):
            print(f"  {other} additional trials have context-only signals. Inspect --json for the full set.")
        for flag,n in signals.most_common():
            candidates = [t for t in show_trials if flag in t.flags]
            rep = min(candidates,key=lambda t:(not t.focused, len(t.before.uir), t.case))
            print(f"  {flag}   {n} trials across {len({t.case for t in candidates})} graphs")
            if not detail: witness(rep,False)
            print("    Next   "+NEXT[flag])
        errors = [t for t in trials if t.error]
        if not signals and not errors and not incomplete:
            print("  No monitored discrepancy. Vary a guard, operand width, alias or consumer. This does not prove equivalence.")
            if not detail: witness(next((t for t in trials if t.changed),trials[0]),False)
        if errors:
            groups = Counter(t.error.split(" ",1)[0] for t in errors if t.error)
            print(f"\nRewrite errors   {dict(groups)}")
            if not detail:
                for kind in groups:
                    witness(next(t for t in errors if t.error and t.error.split(" ",1)[0] == kind),False)
            print("    Next   Reproduce outside the lab with the original matcher. Verify which pass admits this input.")
        if not detail:
            print("\nRepeat with --case NAME to see both orders, bindings and UIR. Use --json for every trial.")
    else:
        print("  No matching fixture. Supply --uir FILE or a Python Case for focused replay.")
        if report.operations.keys() & {"REDUCE","ALLREDUCE"}:
            print("  Test partition invariance with python -m extra.uop_spec_lab.investigate.partition --seed 0")
    if pipeline is not None:
        print(f"\n{pipeline['workload']}   NumPy check passed. Source and binary hashes agree with the untraced build.")
        print("  Matching UOps at named pass boundaries")
        for row in pipeline["boundaries"]:
            a,b = row["before"]["matches"],row["after"]["matches"]
            if detail or a != b: print(f"  {row['stage']}   {a} -> {b}")
        if (samples:=pipeline["samples"]):
            ms = statistics.median(s["compile_ms"] for s in samples)
            us = statistics.median(s["run_us"] for s in samples)
            print(f"  Untraced baseline, {len(samples)} fresh exports   compile {ms:.3f} ms   synchronized run {us:.3f} µs")
        if not pipeline["boundaries"]: print("  No matches in the observed passes.")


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
