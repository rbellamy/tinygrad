"""After disclosure, repeat the same family with typed sharing and fresh seeds."""
from __future__ import annotations
import argparse, copy, json
from functools import lru_cache
from pathlib import Path
from tinygrad.uop.symbolic import sym
from ..corpus import Corpus, Curator, probe
from ..guards import Axis, Point, Space
from ..relations import proposals, relation_banks
from ..rules import Row, Trace
from .run import BUDGET, SEEDS, TRAIN, check, domain, targets

NEW = (113,137,173)
POLICIES = ("related","expanded","learned","learned_expanded")


@lru_cache(None)
def extended(i: int, transfer: bool) -> tuple[Space,list[list[Point]]]:
    original,_ = domain(i,transfer)
    space = copy.copy(original)
    space.axes = [Axis(a.paths,a.values.copy()) for a in original.axes]
    return space,relation_banks(space)


def collect(arm: str, folder: Path, train: bool) -> Row:
    replay = arm.startswith("learned")
    expand = "expanded" in arm
    db = Corpus(folder/("expanded-corpus.json" if expand else "related-corpus.json"))
    if train and db.original is not None: raise ValueError("use a fresh training corpus")
    if replay and not db.original: raise ValueError("train before replay")
    full = Trace(sym,range(len(sym.patterns)))
    groups: Row = {}
    for i in targets():
        single = Trace(sym,[i])
        space,banks = extended(i,expand)
        key = f"{i}/WHERE"
        group: Row = dict(axes=[len(a.values) for a in space.axes],runs={})
        groups[key] = group
        for seed in ((TRAIN,) if train else SEEDS+NEW):
            points,tried = ([],0) if replay else proposals(space,banks,seed,BUDGET//4,check)
            r = probe(space,i,single,full,seed,BUDGET,db.data[key] if replay else [],points,check)
            r["project_attempts"] = tried
            group["runs"][str(seed)] = r
            if train:
                c = Curator()
                c.observe(space,r,f"relations/{seed}/{arm}")
                db.data[key] = c.select(limit=BUDGET//4)
    if train: db.save()
    return dict(arm=arm,training=train,budget=BUDGET,groups=groups)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=["first","train","rerun"])
    cli.add_argument("folder",type=Path)
    args = cli.parse_args()
    args.folder.mkdir(exist_ok=True,parents=True)
    training = args.phase=="train"
    for method in POLICIES[2:] if args.phase=="rerun" else POLICIES[:2]:
        data = collect(method,args.folder,training)
        file = method+"-train" if training else method
        with (args.folder/f"{file}.json").open("x") as f: f.write(json.dumps(data,separators=(",",":"))+"\n")
