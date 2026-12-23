"""Measure shared generator execution and source retention for the EXPAND extension."""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
from pathlib import Path
import subprocess
import sys

from generate import HERE, generate
import verification  # noqa: F401  # import once, outside the two measured builds

BASE = "e1fa6c7f783d41565648c336f81c54161cfbbe02"
SOURCES = ("grammar.py", "generate.py", "verification.py")

def trace(operation: str) -> dict[str, set[int]]:
    paths = {str(HERE / name): name for name in SOURCES}
    lines: dict[str, set[int]] = {name: set() for name in SOURCES}
    text = (HERE / "spec" / f"{operation}.tspec").read_text()
    def events(frame, event, arg):
        if (name := paths.get(frame.f_code.co_filename)) is None:
            return None
        if event == "line":
            lines[name].add(frame.f_lineno)
        return events
    previous = sys.gettrace()
    try:
        sys.settrace(events)
        for backend in ("upat", "uop", "verified"):
            code = generate(text, strategy="transitive", backend=backend)
            stem = "reshape_transitive" + ("" if backend == "upat" else "_" + backend) if operation == "reshape" else f"expand_{backend}"
            assert code == (HERE / "generated" / f"{stem}.py").read_text()
    finally:
        sys.settrace(previous)
    return lines

def measure() -> dict:
    root = HERE.parents[1]
    # Warm both paths to avoid counting one-time imports against a single operation.
    trace("reshape")
    trace("expand")
    reshape, expand = trace("reshape"), trace("expand")
    files = {}
    for name in SOURCES:
        path = HERE / name
        before = subprocess.check_output(["git", "show", f"{BASE}:{path.relative_to(root)}"], cwd=root, text=True).splitlines()
        now = path.read_text().splitlines()
        same = sum(block.size for block in SequenceMatcher(None, before, now, autojunk=False).get_matching_blocks())
        files[name] = {"prior": len(before), "current": len(now), "retained": same,
                       "reshape": len(reshape[name]), "expand": len(expand[name]), "both": len(reshape[name] & expand[name])}
    totals = {key: sum(record[key] for record in files.values()) for key in files["generate.py"]}
    return {"base": BASE, "files": files, "total": totals}

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    result = json.dumps(measure(), indent=2)
    if args.save:
        args.save.write_text(result + "\n")
    print(result)
