"""Discover, probe and preserve native scalar rewrite decisions across independent runs."""
from __future__ import annotations
import argparse, hashlib, json, math, subprocess
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.helpers import getenv
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from . import ROOT, SELECTABLE, read_uir, source
from .corpus import Corpus, Curator, Entry, contrast_cover, probe, unique
from .guards import Point, Space
from .oracle import evidence, supported
from .relations import active_proposals, proposals, relation_banks
from .rules import Row, Trace, replace_at, validated
from .sampling import POLICIES, make_space
from .shared import certify, shared_inputs
from .transfer import Fragments, at, transplant
from .vocabulary import Miner, Vocabulary

HERE = Path(__file__).resolve().parent
TYPES = {"weakint":dtypes.weakint, "int8":dtypes.int8, "uint8":dtypes.uint8, "int16":dtypes.int16,
         "uint16":dtypes.uint16, "int32":dtypes.int32, "uint32":dtypes.uint32, "int64":dtypes.int64, "uint64":dtypes.uint64}
FAILURES = {"mismatch", "invalid-output", "dtype-changed", "new-parameter"}


def pattern_id(p: UPat) -> str:
    """Identity of the structural pattern, not its callback or source line."""
    def describe(t: UPat) -> list:
        src = t._in_src
        children = (["repeat", describe(src)] if isinstance(src,UPat) else
                    [type(src).__name__, [describe(c) for c in src]] if src is not None else None)
        return [sorted(op.name for op in t.op or ()), sorted(str(dt) for dt in t.match_dtype or ()),
                repr(t.arg), t.name, t.strict_length, t.is_any, children, sorted(o.name for o in t.early_reject)]
    return hashlib.sha256(json.dumps(describe(p),separators=(",",":")).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Target:
    stage: str
    index: int
    op: str
    dtype: str
    pattern: str
    location: str

    @property
    def key(self) -> str: return f"{self.stage}/{self.index}/{self.op}/{self.dtype}/{self.pattern}"


def targets(pm: PatternMatcher, stage: str, ops: set[Ops], ids: list[int], types: Iterable[str]) -> list[Target]:
    types = tuple(types)
    return [Target(stage,i,op.name,dt,pattern_id(p),source(p))
            for i,(p,_) in enumerate(pm.patterns) if not ids or i in ids
            for op in sorted(p.op or (),key=lambda o:o.name) if not ops or op in ops
            for dt in types]


def gate_options(slot: int) -> list[UOp]:
    flag = UOp.param(slot,dtypes.bool,(),vmin_vmax=(0,1))
    options = [UOp.const(False),UOp.const(True),flag,flag.logical_not()]
    for lo,hi in ((-1,1),(0,3)):
        v = UOp.variable(f"cond{slot}",lo,hi)
        for k in (-1,0,1,2): options.extend((v<UOp.const(k),UOp.const(k)<v,v.eq(k)))
    return options


def domain(p: UPat, op: Ops, dtype: DType, vocab: Vocabulary | None) -> Space:
    space = make_space(p,op,dtype,POLICIES["no_retain"],vocab)
    for j,axis in enumerate(space.axes):
        node = at(space.base,axis.paths[0])
        if node.op is Ops.PARAM and node.dtype==dtypes.bool: axis.values = gate_options(j)
        elif node.op is Ops.PARAM and node.dtype==dtypes.weakint:
            axis.values = list(dict.fromkeys([*axis.values,UOp.variable("shared",-1,1)]))
    space.size = math.prod(len(a.values) for a in space.axes)
    return space


def admissible(u: UOp) -> str | None:
    if not supported(u): return "unsupported-scalar-domain"
    return certify(u)


def restore(space: Space, entries: Iterable[Entry]) -> Counter[str]:
    """Reconstruct the exact same graph from slot edits; never treat a changed pattern as equivalent."""
    counts: Counter[str] = Counter()
    for text in unique(entries):
        try:
            root = read_uir(text)
            if validated(root)!=text or admissible(root) is not None: raise ValueError("invalid prior graph")
            if not space.pattern.match(root,{}): raise ValueError("pattern no longer matches")
            values = [at(root,a.paths[0]) for a in space.axes]
            rebuilt = space.base
            for axis,value in zip(space.axes,values,strict=True):
                original = at(space.base,axis.paths[0])
                if original.dtype!=value.dtype or (original.op is Ops.CONST and value.op is not Ops.CONST):
                    raise ValueError("slot incompatible")
                for path in axis.paths: rebuilt = replace_at(rebuilt,path,value)
            if rebuilt is not root: raise ValueError("slot reconstruction changed graph")
            for axis,value in zip(space.axes,values,strict=True):
                if value not in axis.values: axis.values.append(value)
            counts["restored"] += 1
        except (ArithmeticError, ValueError, KeyError, IndexError, TypeError, AssertionError, RuntimeError) as exc:
            counts[type(exc).__name__] += 1
    space.size = math.prod(len(a.values) for a in space.axes)
    return counts


def read_bundled() -> dict[str,list[Entry]]:
    return Corpus(HERE/"seeds/learned.json").data


def catalog(pm: PatternMatcher, excluded: set[Ops]) -> Row:
    miner = Miner(excluded)
    miner.patterns(pm)
    return miner.catalog()


def revision() -> str | None:
    try: return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError): return None


def run(pm: PatternMatcher, selected: list[Target], *, seeds: list[int], budget: int, prior: dict[str,list[Entry]],
        vocabulary: Vocabulary | None, limit: int=4096, keep: int=32, relations: bool=True, transfer: bool=False) -> tuple[Row,dict[str,list[Entry]]]:
    """All runs in a batch consume the same snapshot. No updates are visible to later seeds or rules."""
    if budget<1 or keep<2 or limit<0 or not seeds or len(set(seeds))!=len(seeds): raise ValueError("invalid campaign configuration")
    full = Trace(pm,range(len(pm.patterns)))
    groups: dict[str,Row] = {}
    updates: dict[str,list[Entry]] = {}
    for t in selected:
        p = pm.patterns[t.index][0]
        if pattern_id(p)!=t.pattern: raise ValueError(f"registration changed: {t.key}")
        op = Ops[t.op]
        entries = prior.get(t.key,[])
        group: Row = dict(target=asdict(t), runs={})
        groups[t.key] = group
        alone = Trace(pm,[t.index])
        try:
            space = domain(p,op,TYPES[t.dtype],vocabulary)
            if any(not a.values for a in space.axes): raise ValueError("empty construction axis")
            if not supported(space.base): raise ValueError("not in the scalar integer/boolean domain")
            if not space.pattern.match(space.base,{}): raise ValueError("constructed root does not match")
            validated(space.base)
        except Exception as exc:
            group["unsupported"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            continue
        # Reuse typed, compatible fragments from other families only by explicit request.
        donor_edits = []
        if transfer:
            donors = []
            for key,es in prior.items():
                if key==t.key: continue
                for e in es:
                    try:
                        roots = [read_uir(g) for g in e.graphs]
                        if all(supported(u) and all(n.op is not op for n in u.toposort()) for u in roots): donors.append(e)
                    except (ValueError,KeyError,IndexError,TypeError,AssertionError,RuntimeError): continue
            if donors: donor_edits = Fragments(donors,{op}).expand(space)
        banks = relation_banks(space,64) if relations and len(space.axes)<=6 else []
        group["restored"] = dict(restore(space,entries))
        shared = shared_inputs(space,entries) if relations else []
        group["axes"] = [dict(paths=a.paths,size=len(a.values)) for a in space.axes]
        group["space_size"] = space.size
        curator = Curator()
        pairs: list[Entry] = []
        for seed in seeds:
            quota = budget//4
            mutations: list[Point] = []
            attempts = 0
            if banks:
                propose = active_proposals if op is Ops.WHERE else proposals
                # Exhaustive branch feasibility is used only for small gates.
                mutations,attempts = propose(space,banks,seed,quota,admissible)
            mutations = list(dict.fromkeys([*shared,*mutations]))[:quota]
            if donor_edits and len(mutations)<quota:
                edits,_,n = transplant(space,donor_edits,seed,quota-len(mutations),admissible)
                mutations.extend(edits)
                attempts += n
            label = f"live/{seed}"
            result = probe(space,t.index,alone,full,seed,budget,entries,mutations,admissible,
                           partial(evidence,limit=limit))
            result["projection_attempts"] = attempts
            group["runs"][str(seed)] = result
            curator.observe(space,result,label)
            pairs.extend(contrast_cover(space,result,label))
        group["changes"] = curator.changes(entries)
        valid_prior = [e for e in entries if len(e.graphs)==2 and [curator.observed.get(g) for g in e.graphs]==["replace","decline"]]
        updates[t.key] = curator.select([*pairs,*valid_prior],limit=keep,importing=True) if curator.observed else entries
        group["retained"] = len(unique(updates[t.key]))
    return dict(groups=groups),updates


def statistics(report: Row) -> Row:
    counts: Counter[str] = Counter(dict.fromkeys(("targets","unsupported","exercised","ordered_replacement","ordered_decline",
        "ordered_contrast","probes","attempts","dispatch_errors","isolated_errors","ordered_errors","assignments","discrepancies"),0))
    actions: Counter[str] = Counter()
    oracle: Counter[str] = Counter()
    for group in report["groups"].values():
        counts["targets"] += 1
        if "unsupported" in group:
            counts["unsupported"] += 1
            continue
        runs = list(group["runs"].values())
        counts["exercised"] += any(r["probes"] for r in runs)
        counts["ordered_replacement"] += any(r["ordered"]["labels"].get("replace",0) for r in runs)
        counts["ordered_decline"] += any(r["ordered"]["labels"].get("decline",0) for r in runs)
        counts["ordered_contrast"] += any("first" in r["ordered"] for r in runs)
        for r in runs:
            counts["probes"] += len(r["probes"])
            counts["attempts"] += r["tried"]
            counts["dispatch_errors"] += len(r["errors"])
            for err in r["errors"]: counts[err["phase"]+"_errors"] += 1
            actions.update(r["ordered"]["labels"])
            for ev in r["evidence"]:
                for name in ("isolated_check","ordered_check"):
                    checked = ev[name]
                    oracle[checked["status"]] += 1
                    counts["assignments"] += checked["assignments"]
                    counts["discrepancies"] += checked["status"] in FAILURES
    return dict(counts=counts,ordered=actions,oracle=oracle)


def selection(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stage",choices=SELECTABLE,default="symbolic")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ops",nargs="+",choices=Ops.__members__,help="Target root opcodes, including mixed-op registrations")
    group.add_argument("--rule",type=int,action="append",help="Registration index (repeat to select multiple)")
    parser.add_argument("--dtype",nargs="+",choices=TYPES,default=["weakint","int8"],help="Preferred operand integer types")


def get_targets(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[PatternMatcher,list[Target]]:
    pm = SELECTABLE[args.stage]
    if args.rule and any(i<0 or i>=len(pm.patterns) for i in args.rule): parser.error("registration index out of range")
    selected = targets(pm,args.stage,{Ops[n] for n in args.ops or []},args.rule or [],dict.fromkeys(args.dtype))
    if not selected: parser.error("no matching root registration")
    return pm,selected


def main(argv: list[str] | None=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection(parser)
    parser.add_argument("--seed",type=int,action="append",help="Run seed (repeat for an independent batch)")
    parser.add_argument("--budget",type=int,default=128,help="Maximum accepted probes per target and seed; rejected attempts capped at 24x")
    parser.add_argument("--oracle-limit",type=int,default=4096,help="Assignment cap per replacement; 0 disables value checks")
    parser.add_argument("--keep",type=int,default=32,help="Maximum unique graphs retained per target")
    parser.add_argument("--corpus",type=Path,help="Read and atomically refresh this local corpus; omitted means no persistent write")
    parser.add_argument("--bundled",action="store_true",help="Seed missing targets from the compact learned corpus")
    parser.add_argument("--read-only",action="store_true",help="Do not update the corpus")
    parser.add_argument("--transfer",action="store_true",help="Project compatible fragments from other families in the initial corpus")
    parser.add_argument("--relations",action=argparse.BooleanOptionalAction,default=True,help="Generate typed sharing and affine edits")
    parser.add_argument("--catalog",type=Path,help="Use a saved graph vocabulary (default: mine other live registrations)")
    parser.add_argument("--report",type=Path,help="Write a new JSON report including accepted UIR and root-dispatch evidence")
    parser.add_argument("--list",action="store_true",help="List selected registrations without dispatch")
    args = parser.parse_args(argv)
    pm,selected = get_targets(parser,args)
    if args.list:
        for t in selected: print(t.key,t.location)
        return 0
    seeds = args.seed or [19]
    if args.budget<1 or args.keep<2 or args.oracle_limit<0 or len(set(seeds))!=len(seeds):
        parser.error("need budget >=1, keep >=2, oracle-limit >=0 and distinct seeds")
    if args.report and (args.report.exists() or (args.corpus and args.report.resolve()==args.corpus.resolve())):
        parser.error("report must be a new file separate from the corpus")
    try:
        db = Corpus(args.corpus) if args.corpus else None
        snapshot = dict(db.data) if db else {}
        if args.bundled:
            for key,entries in read_bundled().items(): snapshot.setdefault(key,entries)
        vocab_data = json.loads(args.catalog.read_text()) if args.catalog else catalog(pm,{Ops[t.op] for t in selected})
        vocab = Vocabulary(vocab_data,"combined")
        report,updates = run(pm,selected,seeds=seeds,budget=args.budget,prior=snapshot,vocabulary=vocab,
                             limit=args.oracle_limit,keep=args.keep,relations=args.relations,transfer=args.transfer)
    except (OSError,ValueError,KeyError,TypeError) as exc: parser.error(str(exc))
    summary = statistics(report)
    snapshot_hash = hashlib.sha256(json.dumps({k:[asdict(e) for e in v] for k,v in sorted(snapshot.items())},sort_keys=True).encode()).hexdigest()
    catalog_hash = hashlib.sha256(json.dumps(vocab_data,sort_keys=True).encode()).hexdigest()
    report.update(version=1, revision=revision(), input_corpus_sha256=snapshot_hash, vocabulary_sha256=catalog_hash,
                  upat_compile=bool(getenv("UPAT_COMPILE",1)), stage=args.stage,
                  settings=dict(seeds=seeds,budget=args.budget,oracle_limit=args.oracle_limit,keep=args.keep,
                                relations=args.relations,transfer=args.transfer,bundled=args.bundled),summary=summary)
    counts = summary["counts"]
    failed = counts["dispatch_errors"] or counts["discrepancies"]
    report["corpus"] = dict(path=str(args.corpus) if args.corpus else None, saved=False)
    if db and not (args.read_only or failed):
        try:
            db.data.update(snapshot)
            db.data.update(updates)
            db.save()
            report["corpus"]["saved"] = True
        except (OSError,RuntimeError) as exc:
            report["corpus"]["error"] = str(exc)
            failed = True
    if args.report:
        args.report.parent.mkdir(parents=True,exist_ok=True)
        with args.report.open("x") as f: json.dump(report,f,indent=2)
    for key,g in report["groups"].items():
        if "unsupported" in g: print(key,"unsupported:",g["unsupported"])
        else: print(key, "probes",sum(len(r["probes"]) for r in g["runs"].values()),
                    "first contrast",[r["ordered"].get("first") for r in g["runs"].values()],"kept",g["retained"])
    print(json.dumps(summary,sort_keys=True))
    print("Corpus", "saved" if report["corpus"]["saved"] else "unchanged")
    if "error" in report["corpus"]: print(report["corpus"]["error"])
    return 1 if failed else 0 if counts["exercised"] else 2
