"""Replay one recorded root dispatch using the current native matcher."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from . import SELECTABLE, read_uir
from .campaign import FAILURES, pattern_id
from .oracle import evidence
from .rules import Row, Trace, dispatch_pair, validated


def replay(report: Row, key: str, seed: int, probe: int, limit: int=4096) -> Row:
    group = report["groups"][key]
    target = group["target"]
    index = target["index"]
    pm = SELECTABLE[target["stage"]]
    if pattern_id(pm.patterns[index][0])!=target["pattern"]:
        raise ValueError("registration has changed; inspect the original UIR or regenerate the campaign")
    run = group["runs"][str(seed)]
    old = next(e for e in run["evidence"] if e["probe"]==probe)
    root = read_uir(old["uir"])
    text = validated(root)
    if text!=old["uir"]: raise ValueError("noncanonical recorded input")
    alone,full = Trace(pm,[index]),Trace(pm,range(len(pm.patterns)))
    results,errors = dispatch_pair(root,index,alone,full)
    ev = evidence(root,alone.last_result,full.last_result,limit,uir=text)
    for phase in errors: ev[f"{phase}_check"] = dict(status="dispatch-error",assignments=0)
    _,isolated,ordered,winner = run["probes"][probe]
    expected = [isolated,ordered,winner]
    actual = [results["isolated"]["action"],results["ordered"]["action"],results["ordered"]["winner"]]
    return dict(target=target,seed=seed,probe=probe,expected=expected,actual=actual,decision_changed=expected!=actual,
                dispatch=results,errors=errors,evidence=ev)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--target",required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--probe",type=int,required=True)
    parser.add_argument("--oracle-limit",type=int,default=4096)
    args = parser.parse_args()
    if args.probe<0 or args.oracle_limit<0: parser.error("probe and oracle-limit must be nonnegative")
    try: report = replay(json.loads(args.report.read_text()),args.target,args.seed,args.probe,args.oracle_limit)
    except (OSError,ValueError,KeyError,IndexError,StopIteration,TypeError) as exc: parser.error(f"cannot replay selection: {exc}")
    print(json.dumps(report,indent=2))
    return int(bool(report["errors"] or report["decision_changed"] or
                    any(report["evidence"][phase+"_check"]["status"] in FAILURES for phase in ("isolated","ordered"))))
