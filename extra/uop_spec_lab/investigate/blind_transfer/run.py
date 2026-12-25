"""Prospective corpus-transfer and direct-coverage study for scalar symbolic WHERE."""
from __future__ import annotations
import argparse, json, math
from functools import lru_cache
from pathlib import Path
from tinygrad import UOp, dtypes
from tinygrad.dtype import Invalid
from tinygrad.uop.ops import Ops
from tinygrad.uop.symbolic import sym
from ..corpus import Corpus, Curator, probe
from ..corpus_study.shared import certify
from ..guards import Space
from ..rules import Row, Trace
from ..transfer import Edit, Fragments, at, transplant
from ..vocabulary import Vocabulary, subpatterns

HERE = Path(__file__).resolve().parent
DONORS = HERE.parent/"corpus_study/frozen/learned.json"
CATALOG = HERE.parent/"blind_vocab/frozen/catalog.json"
SEEDS = (19,47,83)
TRAIN = 11
BUDGET = 128
ARMS = ("cold","individual","paired","direct","combined")
BASE = {"direct":"cold","combined":"paired"}


def targets() -> list[int]:
    return [i for i,(p,_) in enumerate(sym.patterns) if p.op==(Ops.WHERE,) and not p.match_dtype
            and all(t.arg is not Invalid for t in subpatterns(p))]


@lru_cache(None)
def donors() -> Fragments:
    db = Corpus(DONORS)
    items = Fragments((e for entries in db.data.values() for e in entries),{Ops.WHERE})
    if len(items.roots)!=192: raise ValueError("unexpected donor corpus")
    return items


@lru_cache(None)
def vocabulary() -> Vocabulary: return Vocabulary(json.loads(CATALOG.read_text()),"combined")


def gates(j: int) -> list[UOp]:
    flag = UOp.param(j,dtypes.bool,(),vmin_vmax=(0,1))
    options = [UOp.const(False),UOp.const(True),flag,flag.logical_not()]
    for lo,hi in ((-1,1),(0,3)):
        v = UOp.variable(f"cond{j}",lo,hi)
        for k in (-1,0,1,2):
            options.extend((v<UOp.const(k),UOp.const(k)<v,v.eq(k)))
    return options


@lru_cache(None)
def domain(i: int, expand: bool) -> tuple[Space,list[Edit]]:
    s = Space(sym.patterns[i][0],Ops.WHERE,vocabulary(),prefer=dtypes.weakint)
    for j,axis in enumerate(s.axes):
        node = at(s.base,axis.paths[0])
        if node.dtype==dtypes.bool and node.op is Ops.PARAM: axis.values = gates(j)
        elif node.dtype==dtypes.weakint and node.op is Ops.PARAM:
            axis.values.append(UOp.variable("shared",-1,1))
    s.size = math.prod(len(a.values) for a in s.axes)
    edits = donors().expand(s) if expand else []
    return s,edits


def check(u: UOp) -> str | None:
    if u.dtype!=dtypes.weakint: return "wrong_type"
    if math.prod(int(v.vmax)-int(v.vmin)+1 for v in u.toposort() if v.op is Ops.PARAM)>4096: return "box"
    return certify(u)


def collect(arm: str, folder: Path, train: bool=False) -> Row:
    full = Trace(sym,range(len(sym.patterns)))
    direct = arm in BASE
    db = Corpus(folder/f"{BASE.get(arm,arm)}-corpus.json") if train or direct else None
    if train and (not db or db.original is not None): raise ValueError("training requires a fresh file")
    if direct and (not db or db.original is None): raise ValueError("direct coverage missing")
    groups: Row = {}
    for i in targets():
        single = Trace(sym,[i])
        s,edits = domain(i,arm not in ("cold","direct"))
        key = f"{i}/WHERE"
        group: Row = dict(axes=[len(a.values) for a in s.axes],edits=len(edits),runs={})
        groups[key] = group
        for seed in ((TRAIN,) if train else SEEDS):
            points = []
            attempts = 0
            if arm in ("paired","individual"):
                paired,singles,attempts = transplant(s,edits,seed,BUDGET//4,check)
                points = paired if arm=="paired" else singles
            r = probe(s,i,single,full,seed,BUDGET,db.data[key] if db and direct else [],points,check)
            r["project_attempts"] = attempts
            group["runs"][str(seed)] = r
            if db and train:
                c = Curator()
                c.observe(s,r,f"where/{seed}/{arm}")
                db.data[key] = c.select(limit=BUDGET//4)
    if db and train: db.save()
    return dict(arm=arm,training=train,budget=BUDGET,groups=groups)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("first","train","rerun"))
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    train = args.phase=="train"
    for arm in {"first":ARMS[:3],"train":("cold","paired"),"rerun":ARMS[3:]}[args.phase]:
        report = collect(arm,args.folder,train)
        name = f"{arm}-train" if train else arm
        with (args.folder/f"{name}.json").open("x") as f: f.write(json.dumps(report,separators=(",",":"))+"\n")


if __name__=="__main__": main()
