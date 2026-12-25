"""The integer subset of the stock Clang late matcher with the same earlier rules as codegen."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
from tinygrad import Device, dtypes
from tinygrad.codegen import get_late_rewrite_patterns, get_simplifying_rewrite_patterns, get_transcendental_patterns, symbolic_simple
from tinygrad.dtype import DType
from tinygrad.helpers import DISABLE_FAST_IDIV, TRANSCENDENTAL
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from ..rules import Row, Trace
from ..sampling import POLICIES, make_space, productive, sample
from ..vocabulary import Vocabulary, subpatterns

HERE = Path(__file__).resolve().parent
CATALOG = HERE.parent/"blind_vocab/frozen/catalog.json"


def matcher() -> tuple[PatternMatcher,int,PatternMatcher,Any]:
    ren = Device["CPU"].renderer
    if not isinstance(ren,ClangRenderer) or DISABLE_FAST_IDIV.value: raise ValueError("run with DEV=CPU:CLANG DISABLE_FAST_IDIV=0")
    supported = tuple(ren.code_for_op)
    prefix = symbolic_simple+get_simplifying_rewrite_patterns(supported)
    late = get_late_rewrite_patterns(supported,False)
    full = prefix+late+get_transcendental_patterns(supported,TRANSCENDENTAL>=2)
    return full,len(prefix.patterns),late,ren


def widths(p: UPat) -> list[DType]:
    nodes = list(subpatterns(p))
    constraints = [t.match_dtype for t in nodes if t.match_dtype and set(t.match_dtype)<=set(dtypes.ints)]
    if not constraints or not any(t.op==(Ops.CONST,) for t in nodes): return []
    return [dt for dt in (dtypes.uint8,dtypes.int8) if all(dt in types for types in constraints)]


def collect(method: str, seeds: list[int], budget: int, archive: Row, save_cases: bool=False) -> tuple[Row,Row]:
    pm,offset,late,ren = matcher()
    full = Trace(pm,range(len(pm.patterns)),ctx=ren)
    enrich = Vocabulary(json.loads(CATALOG.read_text()),"combined")
    policy = POLICIES[method]
    groups: Row = {}
    kept: Row = {}
    for local,(p,_) in enumerate(late.patterns):
        types = widths(p)
        if not types: continue
        assert p.op and len(p.op)==1
        index = offset+local
        alone = Trace(pm,[index],ctx=ren)
        for pos,dt in enumerate(types):
            key = f"{local}/{dt.name}"
            per_type = budget//len(types)+int(pos<budget%len(types))
            space = make_space(p,p.op[0],dt,policy,enrich)
            fixed = make_space(p,p.op[0],dt,POLICIES["fixed"],None)
            assert all(a.values==b.values[:len(a.values)] for a,b in zip(fixed.axes,space.axes,strict=True))
            group: Row = dict(index=index,op=p.op[0].name,budget=per_type,axes=[len(a.values) for a in space.axes],runs={})
            groups[key] = group
            for seed in seeds:
                result = sample(space,fixed,policy,index,alone,full,seed,per_type,archive.get(f"{key}/{seed}",[]))
                group["runs"][str(seed)] = result
                if save_cases: kept[f"{key}/{seed}"] = productive(space,result,per_type//4)
    return dict(offset=offset,method=method,budget=budget,groups=groups),kept


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods",choices=list(POLICIES),nargs="+",default=list(POLICIES))
    parser.add_argument("--seeds",nargs="+",type=int,default=[19,47,83])
    parser.add_argument("--budget",type=int,default=128)
    parser.add_argument("--save",type=Path,required=True)
    parser.add_argument("--archive",type=Path,help="Optional UIR examples from an earlier run")
    parser.add_argument("--keep",action="store_true",help="Also export productive UIR examples for future replay")
    args = parser.parse_args()
    if args.budget<2: parser.error("need at least two probes")
    args.save.mkdir(exist_ok=True,parents=True)
    archive = json.loads(args.archive.read_text()) if args.archive else {}
    errors = 0
    for method in args.methods:
        data,kept = collect(method,args.seeds,args.budget,archive,args.keep)
        (args.save/f"{method}.json").write_text(json.dumps(data,separators=(",",":"))+"\n")
        if args.keep: (args.save/f"{method}-archive.json").write_text(json.dumps(kept,indent=2)+"\n")
        for key,g in data["groups"].items():
            print(method,key,[(len(r["probes"]),r["ordered"].get("first")) for r in g["runs"].values()])
            errors += sum(len(r["errors"]) for r in g["runs"].values())
    if errors: raise SystemExit(1)


if __name__=="__main__": main()
