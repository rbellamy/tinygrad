"""Untimed traces of which reshape nodes need inference before composition."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import FrameType
from typing import Any

from run import run
from strategy_bench import CHAIN, prepare

def trace() -> dict[str, Any]:
    from tinygrad.uop.movement import mop_cleanup as pm
    from tinygrad.uop.ops import Ops, UOp, graph_rewrite
    from tinygrad.uop.uir import parse_uir
    orig = parse_uir(CHAIN)
    pm.rewrite(orig)
    graph_rewrite(UOp.sink(orig, orig.src[0]), pm)
    summary = {}
    for i, mode in enumerate(("fresh_shared", "inferred_shared", "warm_shared", "warm_local")):
        x = orig.src[0].src[0]
        src = x.replace(src=x.src[:-1] + (x.src[-1].replace(arg=1000 + i),))
        assert src.shape == (6,)
        a = orig.src[0].replace(src=(src, orig.src[0].src[1]))
        b = orig.replace(src=(a, orig.src[1]))
        sink = UOp.sink(b, a)
        assert all("_shape" not in u.__dict__ for u in (a, b))
        if mode != "fresh_shared":
            assert b.shape == (3, 2)
        if mode.startswith("warm"):
            kept = graph_rewrite(sink, pm)
            assert kept.src[0].src[0] is src
        events: list[str] = []
        calls: Counter[str] = Counter()
        def observe(frame: FrameType, event: str, result: Any) -> None:
            if event != "call":
                return
            name = frame.f_code.co_name
            if name in ("_shape", "defined"):
                node = frame.f_locals.get("self" if name == "_shape" else "node")
                if isinstance(node, UOp) and node.op is Ops.RESHAPE:
                    label = "inner" if node is a else "outer" if node is b else "replacement"
                    events.append(f"{name}({label})")
            if name in ("_certify", "all_int", "proven", "infer_node", "infer_shape", "rewrite_compose"):
                calls[name] += 1
        sys.setprofile(observe)
        try:
            if mode == "warm_local":
                y = pm.rewrite(b)
            else:
                r = graph_rewrite(sink, pm)
                assert r.src[1] is a
                y = r.src[0]
        finally:
            sys.setprofile(None)
        assert y is not None and y.src == (src, b.src[1])
        summary[mode] = {"events": events, "counts": dict(calls)}
    return summary

def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    if not __debug__:
        cli.error("enable assertions")
    with TemporaryDirectory() as tmp:
        trees = prepare(args.repo.resolve(), Path(tmp))
        result = {k: run(p, "strategy_profile.py", "--worker") for k, p in trees.items()}
    text = json.dumps(result, indent=2)
    print(text)
    if args.save:
        args.save.write_text(text + "\n")

if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(trace()))
    else:
        main()
