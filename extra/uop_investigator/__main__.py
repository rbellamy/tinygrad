"""Entry point for the native UOp/UPat investigator."""
from __future__ import annotations
import argparse, sys
from importlib import import_module

COMMANDS = {
    "inspect": ("inspect_graph", "inspect native graphs, rules, coverage, and compiler workloads"),
    "fuzz": ("campaign", "run a bounded, coverage-guided scalar rewrite campaign"),
    "replay": ("replay", "replay a single saved campaign probe against the current matcher"),
    "synthesize": ("rules", "synthesize native structural witnesses against a specification"),
    "rules": ("rules", "generate structural hits and near misses, replay saved plans"),
    "guards": ("guards", "compare uniform and guided guard-boundary search"),
    "vocabulary": ("vocabulary", "mine compiler inputs and compare graph vocabularies"),
    "primitives": ("primitives", "check primitive operations against independent values"),
    "comparisons": ("comparisons", "check comparison and selection properties on a device"),
    "partition": ("partition", "check partition invariance on a device"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, prog="python -m extra.uop_investigator")
    parser.add_argument("command",choices=COMMANDS,help="command (use COMMAND --help for options)")
    parser.add_argument("args",nargs=argparse.REMAINDER)
    if len(sys.argv)==1:
        parser.print_help()
        for name,(_,desc) in COMMANDS.items(): print(f"  {name:13} {desc}")
        return 0
    args = parser.parse_args()
    module = import_module("."+COMMANDS[args.command][0],__package__)
    if args.command=="fuzz": return module.main(args.args)
    sys.argv = [f"{parser.prog} {args.command}",*args.args]
    if args.command=="replay": return module.main()
    if args.command=="synthesize": return module.synthesis_main()
    if args.command in ("comparisons","partition"):
        from . import fuzz
        fuzz.main(module.campaign,module.__doc__,getattr(module,"review",None))
    else: module.main()
    return 0


if __name__=="__main__": raise SystemExit(main())
