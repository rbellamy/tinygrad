"""Replay, mutate, explore and atomically save a newly curated corpus after a seed batch."""
from __future__ import annotations
import argparse, json, os
from collections import Counter
from pathlib import Path
from tinygrad.uop.symbolic import sym
from ..corpus import Corpus, Curator, probe, unique
from ..rules import Row, Trace
from ..sampling import checked
from .seed import TARGETS, TIERS, domain, name, seed
from .shared import certify, shared_inputs

DEFAULT = Path(os.getenv("XDG_CACHE_HOME",Path.home()/".cache"))/"tinygrad/symbolic-corpus-v1.json"
SEEDS = (19,47,83)


def run(corpus: Corpus, shared: bool, seeds: tuple[int,...]=SEEDS, budget: int=128, *, changes: Row | None=None) -> Row:
    full = Trace(sym,range(len(sym.patterns)))
    groups: Row = {}
    updates = {}
    for i,op in TARGETS:
        key = name(i,op)
        alone = Trace(sym,[i])
        entries = corpus.data.get(key,[])
        space = domain(i,op)
        mutations = shared_inputs(space,entries) if shared else []
        curator = Curator()
        group: Row = dict(axes=[len(a.values) for a in space.axes],runs={})
        groups[key] = group
        for number in seeds:
            result = probe(space,i,alone,full,number,budget,entries,mutations,certify if shared else checked)
            group["runs"][str(number)] = result
            curator.observe(space,result,f"live/{number}")
        updates[key] = curator.select(entries)
        if changes is not None: changes[key] = curator.changes(entries)
    if not any(r["errors"] for g in groups.values() for r in g["runs"].values()):
        corpus.data.update(updates)
        corpus.save()
    return dict(shared=shared,budget=budget,groups=groups)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path,default=DEFAULT)
    parser.add_argument("--seed-from",choices=(*TIERS,"learned","empty"),default="learned",help="seed only missing targets")
    parser.add_argument("--shared",action=argparse.BooleanOptionalAction,default=True,help="try shared signed operands with exhaustive checks")
    parser.add_argument("--save",type=Path,help="write trial observations and the starting snapshot")
    parser.add_argument("--budget",type=int,default=128)
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    args = parser.parse_args()
    if args.budget<4 or len(set(args.seeds))!=len(args.seeds): parser.error("need distinct seeds and budget >=4")
    if args.save and args.corpus.resolve() in {(args.save/f).resolve() for f in ("", "before.json","trials.json","changes.json")}:
        parser.error("use separate corpus and report files")
    corpus = Corpus(args.corpus)
    if args.seed_from!="empty":
        seeded = seed(corpus,args.seed_from)
        if seeded: corpus.save()
    if args.save:
        args.save.mkdir(parents=True,exist_ok=True)
        (args.save/"before.json").write_bytes(corpus.original or b'{"version":1,"targets":{}}\n')
    changes: Row = {}
    data = run(corpus,args.shared,tuple(args.seeds),args.budget,changes=changes)
    if args.save:
        (args.save/"trials.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
        (args.save/"changes.json").write_text(json.dumps(changes,indent=2)+"\n")
    failed = 0
    for key,g in data["groups"].items():
        counts = Counter(a for r in g["runs"].values() for a in r["sources"])
        failed += sum(len(r["errors"]) for r in g["runs"].values())
        first = [r["ordered"].get("first") for r in g["runs"].values()]
        absent = sum(sum(r["unavailable"].values()) for r in g["runs"].values())
        print(key,dict(counts),"first pair",first,"retained",len(unique(corpus.data.get(key,[]))),
              "changed",len(changes[key]),"unavailable",absent)
    if failed: raise SystemExit(f"{failed} dispatch failures. Corpus unchanged.")
    print("Saved",args.corpus)


if __name__=="__main__": main()
