"""Seeded, exact integer partition checks on two logical devices. No historical inputs or results."""
from __future__ import annotations
import math, random
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tinygrad import Context, Device, Tensor, dtypes
from tinygrad.codegen.multi import multi_pm
from tinygrad.uop.ops import Ops, UPat
from . import fuzz


@dataclass(frozen=True)
class Sample(fuzz.Input):
    op: Literal["sum","prod","max"]
    source: Literal["f16","f32"]
    values: tuple[int,...]

    def expected(self) -> int:
        if self.op == "sum": return sum(self.values)
        if self.op == "prod": return math.prod(self.values)
        return max(self.values)


def draw(rng: random.Random, i: int) -> Iterator[Sample]:
    n = (4,2,8)[i%3]
    # Inputs are exact in both dtypes. Bound every possible partial product.
    limit = {2:180,4:15,8:3}[n]
    bound = 1<<(dtypes.finfo(dtypes.half)[1]+1)
    add = tuple(rng.randint(-bound,bound) for _ in range(n))
    mul = tuple(rng.choice((-1,1))*rng.randint(1,limit) for _ in range(n))
    for dtype in ("f16","f32"):
        yield Sample("sum",dtype,add)
        yield Sample("prod",dtype,mul)
        yield Sample("max",dtype,add)


def generate(seed: int, rounds: int) -> Iterator[Sample]: return fuzz.samples(seed,rounds,draw)


@dataclass(frozen=True)
class Result(fuzz.Outcome[int]):
    local: int
    sharded: int
    disabled: int


PROBE = fuzz.Probe("cast",(0,1),UPat(Ops.ALLREDUCE),multi_pm,
                   accepts=lambda src,dst:any(u.op is Ops.REDUCE for u in src.toposort()) and any(u.op is Ops.ALLREDUCE for u in dst.toposort()))


def check(sample: Sample, capture: fuzz.Capture[int] | None = None) -> Result:
    dev = Device.DEFAULT
    def reduce(x: Tensor) -> int:
        y = x.cast(dtypes.int32).max() if sample.op == "max" else getattr(x,sample.op)(dtype=dtypes.int32)
        if y.shape != () or y.dtype != dtypes.int32: raise ValueError(f"Unexpected result {y.shape} {y.dtype}")
        return int(y.to(dev).item())

    with Context(SCACHE=0,PARALLEL=0,ALLREDUCE_CAST=1):
        x = Tensor(list(sample.values),dtype=dtypes.half if sample.source=="f16" else dtypes.float,device=dev).realize()
        local = reduce(x)
        split = x.shard((dev,dev+":1"),axis=0).realize()
        results = []
        for cast in (1,0):
            with Context(ALLREDUCE_CAST=cast):
                results.append(PROBE.observe(cast,lambda:reduce(split),capture))
    return Result(sample.expected(),local,*results)


def shrink(sample: Sample, fails: Callable[[Sample],bool]) -> Sample:
    def simpler(x: int) -> Iterator[int]:
        for value in dict.fromkeys((0,1,abs(x)//2)):
            if value<abs(x): yield value if x>=0 else -value
    return fuzz.shrink(sample,fails,chunk=2,simpler=simpler)


def campaign(seed: int, rounds: int, save: Path | None = None) -> dict[str,Any]:
    return fuzz.campaign(seed,rounds,save,draw=draw,check=check,probe=PROBE,minimize=shrink)


if __name__ == "__main__": fuzz.main(campaign,__doc__)
