"""Seeded, exact integer partition checks on two logical devices. No historical inputs or results."""
from __future__ import annotations
import argparse, json, math, random
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.codegen.multi import multi_pm
from tinygrad.uop.ops import Ops, UPat, graph_rewrite
from tinygrad.uop.uir import render_uir
from . import read_uir
from .pipeline import harvest


@dataclass(frozen=True)
class Sample:
    op: Literal["sum","prod","max"]
    source: Literal["f16","f32"]
    values: tuple[int,...]

    def expected(self) -> int:
        if self.op == "sum": return sum(self.values)
        if self.op == "prod": return math.prod(self.values)
        return max(self.values)


def generate(seed: int, rounds: int) -> Iterator[Sample]:
    if rounds < 1: raise ValueError("Expected at least one round")
    rng = random.Random(seed)
    for i in range(rounds):
        n = (4,2,8)[i%3]
        # Inputs are exactly representable in both dtypes. Bound every possible partial product, even before cancellation.
        limit = {2:180,4:15,8:3}[n]
        add = tuple(rng.randint(-2048,2048) for _ in range(n))
        mul = tuple(rng.choice((-1,1))*rng.randint(1,limit) for _ in range(n))
        for dtype in ("f16","f32"):
            yield Sample("sum",dtype,add)
            yield Sample("prod",dtype,mul)
            yield Sample("max",dtype,add)


@dataclass(frozen=True)
class Result:
    expected: int
    local: int
    sharded: int
    disabled: int

    def failures(self) -> tuple[str,...]:
        return tuple(k for k in ("local","sharded","disabled") if getattr(self,k) != self.expected)


def check(sample: Sample, capture: Callable[[int,str,UOp,UOp],None] | None = None) -> Result:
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
                if capture is None:
                    results.append(reduce(split))
                    continue
                with harvest(UPat(Ops.ALLREDUCE),multi_pm) as graphs:
                    results.append(reduce(split))
                for stage,src,dst in graphs: capture(cast,stage,src,dst)
    return Result(sample.expected(),local,*results)


def shrink(sample: Sample, fails: Callable[[Sample],bool]) -> Sample:
    """Greedy pair deletion preserves equal shard sizes. Decrease magnitudes without changing signs."""
    while len(sample.values)>2:
        smaller = (replace(sample,values=tuple(x for k,x in enumerate(sample.values) if k not in pair))
                   for pair in combinations(range(len(sample.values)),2))
        found = next((s for s in smaller if fails(s)),None)
        if found is None: break
        sample = found
    for i,x in enumerate(sample.values):
        for value in dict.fromkeys((0,1,abs(x)//2)):
            if value>=abs(x): continue
            candidate = replace(sample,values=sample.values[:i]+(value if x>=0 else -value,)+sample.values[i+1:])
            if fails(candidate):
                sample = candidate
                break
    return sample


def campaign(seed: int, rounds: int, save: Path | None = None) -> dict[str,Any]:
    if save: save.mkdir()
    cases, witnesses = [], []
    seen: set[tuple[str,str,tuple[str,...]]] = set()
    graphs: dict[tuple[int,str,UOp,UOp],int] = {}
    missing = 0
    for i,sample in enumerate(generate(seed,rounds)):
        hits: dict[int,list[int]] = {0:[],1:[]}
        def record(cast: int, stage: str, src: UOp, dst: UOp) -> None:
            if not any(u.op is Ops.REDUCE for u in src.toposort()) or not any(u.op is Ops.ALLREDUCE for u in dst.toposort()): return
            key = cast,stage,src,dst
            if key not in graphs:
                # Replay exactly the named pass on the full graph, without running supplied UIR on a device.
                before,after = render_uir(src,False),render_uir(dst,False)
                parsed = read_uir(before)
                if parsed is not src or graph_rewrite(parsed,multi_pm) is not dst or read_uir(after) is not dst:
                    raise RuntimeError(f"Cannot replay {stage} for case {i}")
                number = graphs[key] = len(graphs)
                if save:
                    (save/f"{number}.before.uir").write_text(before+"\n")
                    (save/f"{number}.after.uir").write_text(after+"\n")
            hits[cast].append(graphs[key])
        try: result = check(sample,record)
        except Exception as exc: raise RuntimeError(f"seed={seed} case={i} {sample}") from exc
        missing += sum(not indices for indices in hits.values())
        cases.append(dict(case=i,**asdict(sample),**asdict(result),graphs=hits))
        failures = result.failures()
        key = sample.op,sample.source,failures
        if failures and key not in seen:
            seen.add(key)
            if check(sample)!=result: raise RuntimeError(f"Unstable or instrumentation-dependent result at case {i}")
            reduced = shrink(sample,lambda s:check(s).failures()==failures)
            actual = check(reduced)
            if actual.failures()!=failures: raise RuntimeError(f"Unstable failure at case {i}")
            witnesses.append(dict(case=i,**asdict(reduced),**asdict(actual),failures=failures))
    counts = {name:sum(r[name]!=r["expected"] for r in cases) for name in ("local","sharded","disabled")}
    return dict(seed=seed,rounds=rounds,device=Device.DEFAULT,cases=cases,mismatches=counts,witnesses=witnesses,
                captures=[dict(id=n,cast=k[0],stage=k[1]) for k,n in graphs.items()],missing=missing)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--rounds",type=int,default=6,help="Six paired cases per round")
    parser.add_argument("--save",type=Path,help="New directory for report.json and replayable before/after UIR")
    args = parser.parse_args()
    if args.rounds<1: parser.error("--rounds must be positive")
    report = campaign(args.seed,args.rounds,args.save)
    if args.save: (args.save/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"{report['device']} seed={args.seed} cases={len(report['cases'])} mismatches={report['mismatches']}")
    print(f"Unique pass replays={len(report['captures'])} missing sharded observations={report['missing']}")
    for witness in report["witnesses"]: print(json.dumps(witness))
    raise SystemExit(2 if report["missing"] else int(bool(report["witnesses"])))


if __name__ == "__main__": main()
