"""Deterministic property campaigns for the UOp investigator. Run one compiler worker per process."""
from __future__ import annotations
import argparse, json, random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, fields, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Generic, TypeVar

from tinygrad import Device, UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat, graph_rewrite
from tinygrad.uop.uir import render_uir
from . import read_uir
from .pipeline import harvest

K = TypeVar("K",int,str)
V = TypeVar("V")
Capture = Callable[[K,str,UOp,UOp],None]


@dataclass(frozen=True)
class Input:
    op: str
    source: str
    values: tuple[Any,...]


S = TypeVar("S", bound=Input)


@dataclass(frozen=True)
class Outcome(Generic[V]):
    """Subclasses add one field per execution path, all in the same units as expected."""
    expected: V

    def failures(self) -> tuple[str,...]:
        return tuple(f.name for f in fields(self) if f.name!="expected" and getattr(self,f.name)!=self.expected)


def samples(seed: int, rounds: int, draw: Callable[[random.Random,int],Iterable[S]]) -> Iterator[S]:
    if rounds < 1: raise ValueError("Expected at least one round")
    rng = random.Random(seed)
    for i in range(rounds): yield from draw(rng,i)


def shrink(sample: S, fails: Callable[[S],bool], *, chunk: int, simpler: Callable[[Any],Iterable[Any]]) -> S:
    """Delete complete groups, then try domain-preserving replacements for each surviving element."""
    if chunk < 1 or not sample.values or len(sample.values)%chunk: raise ValueError("Expected complete groups")
    while len(sample.values)>chunk:
        shorter = (replace(sample,values=tuple(x for i,x in enumerate(sample.values) if i not in indices))
                   for indices in combinations(range(len(sample.values)),chunk))
        found = next((s for s in shorter if fails(s)),None)
        if found is None: break
        sample = found
    for i,x in enumerate(sample.values):
        for value in simpler(x):
            candidate = replace(sample,values=sample.values[:i]+(value,)+sample.values[i+1:])
            if fails(candidate):
                sample = candidate
                break
    return sample


@dataclass(frozen=True)
class Probe(Generic[K]):
    label: str
    paths: tuple[K,...]
    focus: UPat
    matcher: PatternMatcher
    bottom_up: bool = False
    accepts: Callable[[UOp,UOp],bool] = lambda src,dst: True

    def observe(self, path: K, call: Callable[[],V], capture: Capture[K] | None) -> V:
        if capture is None: return call()
        with harvest(self.focus,self.matcher) as graphs: value = call()
        for stage,src,dst in graphs:
            if self.accepts(src,dst): capture(path,stage,src,dst)
        return value


def opcode_coverage(ops: Iterable[Ops], pairs: Iterable[tuple[UOp,UOp]]) -> dict[str,Any]:
    """A match for one member of a family does not establish coverage for its siblings."""
    counts = {op.name:dict(before=0,after=0) for op in ops}
    changed = 0
    for src,dst in pairs:
        changed += src is not dst
        for stage,root in (("before",src),("after",dst)):
            for name in {u.op.name for u in root.toposort()} & counts.keys(): counts[name][stage] += 1
    return dict(changed_graphs=changed,opcodes=counts)


def replay(probe: Probe[Any], src: UOp, dst: UOp, save: Path | None, name: str) -> None:
    before,after = render_uir(src,False),render_uir(dst,False)
    parsed = read_uir(before)
    out = graph_rewrite(parsed,probe.matcher,bottom_up=probe.bottom_up)
    if parsed is not src or out is not dst or read_uir(after) is not dst:
        raise RuntimeError(f"Cannot replay graph {name}")
    if save:
        (save/f"{name}.before.uir").write_text(before+"\n")
        (save/f"{name}.after.uir").write_text(after+"\n")


def campaign(seed: int, rounds: int, save: Path | None, *, draw: Callable[[random.Random,int],Iterable[S]],
             check: Callable[[S,Capture[K] | None],Outcome[Any]], probe: Probe[K],
             minimize: Callable[[S,Callable[[S],bool]],S]) -> dict[str,Any]:
    if save: save.mkdir()
    cases, witnesses = [], []
    counts: Counter[str] = Counter()
    seen: set[tuple[str,str,tuple[str,...]]] = set()
    graphs: dict[tuple[K,str,UOp,UOp],int] = {}
    missing = 0
    for i,sample in enumerate(samples(seed,rounds,draw)):
        hits: dict[K,list[int]] = {path:[] for path in probe.paths}
        def record(path: K, stage: str, src: UOp, dst: UOp) -> None:
            key = path,stage,src,dst
            if key not in graphs:
                replay(probe,src,dst,save,str(len(graphs)))
                graphs[key] = len(graphs)
            hits[path].append(graphs[key])
        try: result = check(sample,record)
        except Exception as exc: raise RuntimeError(f"seed={seed} case={i} {sample}") from exc
        missing += sum(not indices for indices in hits.values())
        cases.append(dict(case=i,**asdict(sample),**asdict(result),graphs=hits))
        failures = result.failures()
        for f in fields(result):
            if f.name!="expected": counts[f.name] += int(f.name in failures)
        key = sample.op,sample.source,failures
        if failures and key not in seen:
            seen.add(key)
            if check(sample,None)!=result: raise RuntimeError(f"Unstable or instrumentation-dependent result at case {i}")
            reduced = minimize(sample,lambda s:check(s,None).failures()==failures)
            actual = check(reduced,None)
            if actual.failures()!=failures: raise RuntimeError(f"Unstable failure at case {i}")
            witnesses.append(dict(case=i,**asdict(reduced),**asdict(actual),failures=failures))
    if not cases: raise ValueError("Empty campaign")
    report = dict(seed=seed,rounds=rounds,device=Device.DEFAULT,cases=cases,mismatches=dict(counts),witnesses=witnesses,
                  captures=[{"id":n,probe.label:k[0],"stage":k[1]} for k,n in graphs.items()],missing=missing)
    if probe.focus.op and len(probe.focus.op)>1:
        report["coverage"] = opcode_coverage(probe.focus.op,((src,dst) for _,_,src,dst in graphs))
    return report


def main(run: Callable[[int,int,Path | None],dict[str,Any]], description: str | None,
         review: Callable[[dict[str,Any]],int] | None = None) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--rounds",type=int,default=6)
    parser.add_argument("--save",type=Path,help="New directory for report.json and replayable before/after UIR")
    args = parser.parse_args()
    if args.rounds<1: parser.error("--rounds must be positive")
    report = run(args.seed,args.rounds,args.save)
    if args.save: (args.save/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(f"{report['device']} seed={args.seed} cases={len(report['cases'])} mismatches={report['mismatches']}")
    print(f"Unique pass replays={len(report['captures'])} missing observations={report['missing']}")
    if "coverage" in report: print(json.dumps(report["coverage"]))
    for witness in report["witnesses"]: print(json.dumps(witness))
    status = 2 if report["missing"] else int(bool(report["witnesses"]))
    raise SystemExit(max(status,review(report)) if review else status)
