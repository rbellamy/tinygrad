"""Check comparison masks and conditional selection against exact scalar comparisons."""
from __future__ import annotations
import operator, random
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tinygrad import Context, Tensor, dtypes
from tinygrad.codegen import prepare
from tinygrad.uop.ops import GroupOp, Ops, UPat
from . import contracts, domains, fuzz, primitives

Pair = tuple[int | str,int | str]
Vector = tuple[int,...]
REVERSE = {"lt":"gt", "gt":"lt", "le":"ge", "ge":"le", "eq":"eq", "ne":"ne"}
PROBE = fuzz.Probe("variant",("mask","fused","swapped"),UPat(tuple(sorted(GroupOp.Comparison | {Ops.WHERE}))),
                   prepare.pm_views+prepare.earliest_rewrites,bottom_up=True)


@dataclass(frozen=True)
class Sample(fuzz.Input):
    values: tuple[Pair,...]


@dataclass(frozen=True)
class Result(fuzz.Outcome[Vector]):
    mask: Vector
    fused: Vector
    swapped: Vector


def draw(rng: random.Random, i: int) -> Iterator[Sample]:
    # Keep the original public cohort fixed. Directed primitives use the full renderer/host intersection.
    for dt in (dtypes.int32,dtypes.float32):
        left = domains.pool(dt,rng,1+2*(i%3))
        rng.shuffle(left)
        right = rng.sample(left,len(left))
        for kind,rhs in (("pair",right),("self",left)):
            for op in REVERSE: yield Sample(op,dt.name+"-"+kind,tuple(zip(left,rhs,strict=True)))


def check(sample: Sample, capture: fuzz.Capture[str] | None = None) -> Result:
    dtype = dtypes.float32 if sample.source.startswith("f32") else dtypes.int32
    pairs = [(float(a),float(b)) if dtype==dtypes.float32 else (int(a),int(b)) for a,b in sample.values]
    compare = getattr(operator,sample.op)
    expected = tuple(7 if compare(a,b) else -3 for a,b in pairs)
    def read(t: Tensor, mask: bool = False) -> Vector:
        if t.shape!=(len(pairs),) or t.dtype!=(dtypes.bool if mask else dtypes.int32): raise ValueError((t.shape,t.dtype))
        values = t.tolist()
        if not isinstance(values,list): raise ValueError("Expected a vector")
        return tuple((7 if v else -3) if mask else int(v) for v in values)
    with Context(SCACHE=0,PARALLEL=0):
        x = Tensor([a for a,b in pairs],dtype=dtype).realize()
        y = Tensor([b for a,b in pairs],dtype=dtype).realize()
        rhs = x if sample.source.endswith("-self") else y
        mask = PROBE.observe("mask",lambda:read(compare(x,rhs),True),capture)
        yes = Tensor([7]*len(pairs),dtype=dtypes.int32).realize()
        no = Tensor([-3]*len(pairs),dtype=dtypes.int32).realize()
        fused = PROBE.observe("fused",lambda:read(compare(x,rhs).where(yes,no)),capture)
        # A fresh buffer for y also separates the operands in the self comparison.
        reverse = getattr(operator,REVERSE[sample.op])
        swapped = PROBE.observe("swapped",lambda:read(reverse(y,x).where(yes,no)),capture)
    return Result(expected,mask,fused,swapped)


def shrink(sample: Sample, fails: Callable[[Sample],bool]) -> Sample:
    for pair in sample.values:
        one = replace(sample,values=(pair,))
        if fails(one):
            sample = one
            break
    def simpler(pair: Pair) -> Iterator[Pair]:
        yield (0,0)
        if sample.source.endswith("-pair"):
            yield (pair[0],0)
            yield (0,pair[1])
    return fuzz.shrink(sample,fails,chunk=1,simpler=simpler)


def campaign(seed: int, rounds: int, save: Path | None = None) -> dict[str,Any]:
    report = fuzz.campaign(seed,rounds,save,draw=draw,check=check,probe=PROBE,minimize=shrink)
    report["specification"] = contracts.audit(report["cases"],REVERSE)
    report["directed"] = primitives.fill_gaps(report["coverage"],seed,save)
    report["arity"] = domains.check_arity(PROBE.focus.op or ())
    return report


def review(report: dict[str,Any]) -> int:
    audit,directed,arity = report["specification"],report["directed"],report["arity"]
    print("Specification",audit.get("comparisons",audit.get("reason")))
    print("Directed probes",{k:v for k,v in directed.items() if k!="rows"})
    print(f"Raw verifier   {len(arity['accepted_invalid'])} invalid arities accepted, {len(arity['rejected_valid'])} valid rejected")
    if audit["status"]!="scored" or directed["errors"] or directed["missing"] or directed["unobserved"]: return 2
    return int(bool(audit["examples"] or directed["mismatches"] or arity["accepted_invalid"] or arity["rejected_valid"]))


if __name__ == "__main__": fuzz.main(campaign,__doc__,review)
