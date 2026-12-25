"""Seed the six transfer targets from recorded automated inputs. No callbacks or manual examples."""
from __future__ import annotations
import hashlib, json
from functools import lru_cache
from pathlib import Path
from tinygrad import dtypes
from tinygrad.uop.ops import Ops
from tinygrad.uop.symbolic import sym
from ..corpus import Corpus, Curator, Entry, unique
from ..guards import Space, contrast
from ..rules import Row, validated
from ..sampling import POLICIES, checked, locate, make_space
from ..vocabulary import Vocabulary

HERE = Path(__file__).resolve().parent
GUARDS,VOCAB = HERE.parent/"blind_guards",HERE.parent/"blind_vocab"
TARGETS = [(j,Ops.CMPLT) for j in (103,104,107,109)]+[(123,Ops.DIV),(123,Ops.MOD)]
TIERS = ("raw","bounded","census")


def name(i: int, op: Ops) -> str: return f"{i}/{op.name}"


def domain(i: int, op: Ops) -> Space:
    dtype = dtypes.int8 if i in (103,109) else dtypes.weakint
    return make_space(sym.patterns[i][0],op,dtype,POLICIES["no_retain"],vocabulary("combined"))


@lru_cache(None)
def vocabulary(arm: str) -> Vocabulary:
    return Vocabulary(json.loads((VOCAB/"frozen/catalog.json").read_text()),arm)


@lru_cache(None)
def recorded(path: Path) -> Row:
    raw = path.read_bytes()
    if path.parent.name=="frozen":
        meta = json.loads((path.parent/"manifest.json").read_text())["modes"]["1"]
        assert hashlib.sha256(raw).hexdigest()==meta.get(path.stem,meta)["sha256"]
    return json.loads(raw)


def inputs(i: int, op: Ops, tier: str) -> tuple[list[Entry],Row]:
    key = name(i,op)
    space = domain(i,op)
    curator = Curator()
    counts: Row = {}
    previous: list[Entry] = []
    study = "holdout" if op is Ops.CMPLT else "transfer"
    if tier=="census":
        # Read the saved coordinates only. Do not repeat the enumeration or import the feature names.
        census = recorded(VOCAB/"census.json").get(key,{}).get("combined",{})
        for row in census.get("pairs",{}).values():
            pts = [tuple(row[a]) for a in ("replace","decline")]
            previous.append(Entry("census",tuple(validated(space.build(pt)) for pt in pts)))
    if tier!="raw":
        for row in recorded(VOCAB/f"{study}-pairs.json").values():
            if row["rule"]==key: previous.append(Entry(study,(row["yes"],row["no"])))
        for label,row in recorded(GUARDS/"witnesses.json").items():
            if label.startswith(key+"/"): previous.append(Entry("guards",(row["replace"]["uir"],row["decline"]["uir"])))
    for entry in previous:
        a,b = (locate(space,g) for g in entry.graphs)
        assert a is not None and b is not None and contrast(space,a,b) is not None
        assert checked(space.build(a)) is None and checked(space.build(b)) is None
    for path in (GUARDS/"frozen/runs.json",VOCAB/f"frozen/{study}.json"):
        group = recorded(path)["groups"].get(key)
        if not group: continue
        for label,run in group["runs"].items():
            arm = label.split("/")[0]
            prior = Space(sym.patterns[i][0],op,None if path.stem=="runs" else vocabulary(arm))
            sizes = [a["size"] for a in group["axes"]] if path.stem=="runs" else group["axes"][arm]
            assert sizes==[len(a.values) for a in prior.axes]
            counts["historical"] = counts.get("historical",0)+len(run["probes"])
            rows = [p for p in run["probes"] if checked(prior.build(tuple(p[0]))) is None]
            counts["admissible"] = counts.get("admissible",0)+len(rows)
            curator.observe(prior,dict(probes=rows),f"{path.stem}/{label}")
    entries = curator.select(previous,importing=True)
    counts.update(saved=len(unique(entries)),pairs=sum(len(e.graphs)==2 for e in entries))
    return entries,counts


def seed(corpus: Corpus, tier: str) -> Row:
    if tier not in (*TIERS,"learned"): raise ValueError(tier)
    counts = {}
    archived = Corpus(HERE/"frozen/learned.json") if tier=="learned" else None
    for i,op in TARGETS:
        key = name(i,op)
        if key in corpus.data: continue
        if archived is not None:
            corpus.data[key] = archived.data[key]
            counts[key] = dict(saved=len(unique(corpus.data[key])))
        else: corpus.data[key],counts[key] = inputs(i,op,tier)
    return counts
