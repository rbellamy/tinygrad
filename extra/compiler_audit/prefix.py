"""Probe only. Reuse a failed symbolic prefix on the exact same live node of one kernel."""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from functools import cache
from typing import Any, Iterator
from unittest.mock import patch

import tinygrad.codegen as cg
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp
from tinygrad.uop.symbolic import symbolic, symbolic_simple

# The order is the contract. A pass with the same rules in another order is ineligible.
FULL = {"initial symbolic", "postopt symbolic", "early symbolic", "extra symbolic", "final symbolic"}
SIMPLE = {"*** expand broadcast / add loads", "devectorize2", "early decompositions", "late decompositions"}
ELIGIBLE = GroupOp.ALU | {Ops.CAST, Ops.BITCAST}

@cache
def suffix(pm: PatternMatcher, prefix: PatternMatcher) -> PatternMatcher:
    # Check both the patterns and the callbacks. Keep the original lazy-compiled entries.
    assert len(pm.patterns) >= len(prefix.patterns)
    assert all(p is q and f is g for (p,f),(q,g) in zip(pm.patterns, prefix.patterns))
    rest = PatternMatcher([])
    rest.patterns = pm.patterns[len(prefix.patterns):]
    rest.pdict = {op: ps[len(prefix.pdict.get(op, ())):] for op, ps in pm.pdict.items()}
    return rest

class Probe:
    def __init__(self, pm: PatternMatcher, name: str, known: dict[UOp, int], events: Counter[str] | None, origin: dict[UOp,str]):
        self.pm, self.name, self.known, self.events, self.origin = pm, name, known, events, origin
        self.level = 2 if name in FULL else 1
        self.simple = suffix(pm, symbolic_simple)
        self.full = suffix(pm, symbolic) if self.level == 2 else self.simple

    def rewrite(self, uop: UOp, ctx: Any = None) -> UOp | None:
        if uop.op not in ELIGIBLE: return self.pm.rewrite(uop, ctx)
        level = self.known.get(uop, 0)
        matcher = self.full if level == 2 else self.simple if level else self.pm
        ret = matcher.rewrite(uop, ctx)
        if self.events is not None:
            self.events["eligible"] += 1
            if level:
                self.events["skips"] += 1
                self.events["op " + uop.op.name] += 1
                self.events[self.origin[uop]+" -> "+self.name] += 1
                if ret is not None: self.events["suffix_rewrites"] += 1
                # Re-execute only the skipped block. Never replay a stateful suffix.
                prefix = symbolic if level == self.level == 2 else symbolic_simple
                if prefix.rewrite(uop, ctx) is not None: raise AssertionError(f"unstable prefix {self.name} {uop.op}")
        if ret is None and level < self.level:
            self.known[uop] = self.level
            if self.events is not None: self.origin[uop] = self.name
        return ret

@contextmanager
def reuse(events: Counter[str] | None = None) -> Iterator[None]:
    # Single-worker experiment. No mutation of patterns, UOp fields or generated programs.
    original, lower = cg.graph_rewrite, cg.full_rewrite_to_sink
    def kernel(*args, **kwargs):
        known: dict[UOp,int] = {}
        origin: dict[UOp,str] = {}
        def traced(sink, pm, *args, **kwargs):
            if (name := kwargs.get("name")) in FULL or name in SIMPLE:
                pm = Probe(pm, name, known, events, origin)
            return original(sink, pm, *args, **kwargs)
        with patch.object(cg, "graph_rewrite", traced):
            result = lower(*args, **kwargs)
        if events is not None:
            events["kernels"] += 1
            events["max_entries"] = max(len(known), events["max_entries"])
        return result
    with patch.object(cg, "full_rewrite_to_sink", kernel):
        yield
