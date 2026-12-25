"""Small, portable UIR corpora. Match decisions are always obtained from the current matcher."""
from __future__ import annotations
import json, os, tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from tinygrad.uop.ops import Ops, UOp
from .guards import Observation, Point, Record, Space, campaign, contrasts
from .rules import Row, Trace, validated
from .sampling import POLICIES, Schedule, checked, locate, topology


@dataclass(frozen=True)
class Entry:
    source: str
    graphs: tuple[str,...]  # A single seed or both sides of a one-slot contrast, in replacement/decline order.


def unique(entries: Iterable[Entry]) -> list[str]:
    return list(dict.fromkeys(g for e in entries for g in e.graphs))


class Corpus:
    """Versioned snapshot. Write once per batch so one trial cannot teach another within a batch."""
    def __init__(self, file: Path):
        self.file = file
        self.original = file.read_bytes() if file.exists() else None
        self.data: dict[str,list[Entry]] = {}
        if self.original is None: return
        raw = json.loads(self.original)
        if not isinstance(raw,dict) or raw.get("version")!=1 or not isinstance(raw.get("targets"),dict):
            raise ValueError("unsupported or malformed corpus")
        for key,items in raw["targets"].items():
            if not isinstance(items,list): raise ValueError(f"invalid entries for {key}")
            entries = []
            for e in items:
                if (not isinstance(e,dict) or not isinstance(e.get("source"),str) or not isinstance(e.get("graphs"),list)
                    or len(e["graphs"]) not in (1,2) or not all(isinstance(g,str) and g for g in e["graphs"])):
                    raise ValueError(f"invalid entry for {key}")
                entries.append(Entry(e["source"],tuple(e["graphs"])))
            self.data[key] = entries

    def save(self) -> None:
        content = dict(version=1,targets={k:[asdict(e) for e in v] for k,v in sorted(self.data.items())})
        blob = (json.dumps(content,indent=2)+"\n").encode()
        self.file.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.file.parent,delete=False) as tmp:
            name = Path(tmp.name)
            tmp.write(blob)
            tmp.flush()
            os.fsync(tmp.fileno())
        try:
            lock = self.file.with_suffix(self.file.suffix+".lock")
            with lock.open("x"):
                try:
                    if (self.file.read_bytes() if self.file.exists() else None)!=self.original:
                        raise RuntimeError("corpus changed during this run")
                    os.replace(name,self.file)
                    self.original = blob
                finally: lock.unlink()
        finally: name.unlink(missing_ok=True)


class Curator:
    """Preserve known witnesses, then keep compact representatives of diverse new edits and decisions."""
    def __init__(self) -> None:
        self.best: dict[tuple,tuple[tuple,Entry]] = {}
        self.observed: dict[str,str] = {}

    def observe(self, space: Space, result: Row, source: str) -> list[Entry]:
        rows = result["probes"]
        points = [tuple(r[0]) for r in rows]
        roots = [space.build(pt) for pt in points]
        shapes = [topology(u) for u in roots]
        texts = [validated(u) for u in roots]
        def keep(key: tuple, cost: tuple, *indices: int) -> None:
            e = Entry(source,tuple(texts[j] for j in indices))
            score = (*cost,sum(map(len,e.graphs)),e.graphs,source)
            if key not in self.best or score<self.best[key][0]: self.best[key] = score,e
        for j,(_,isolated,ordered,winner) in enumerate(rows):
            self.observed[texts[j]] = ordered
            if ordered=="error": continue
            # Keep broad parameter domains for later mutations even if an earlier rule took the graph.
            width = max((int(v.vmax)-int(v.vmin) for v in roots[j].toposort() if v.op is Ops.PARAM),default=0)
            keep(("decision",isolated,ordered,winner),(1,-width),j)
            keep(("shape",ordered,shapes[j]),(2,0),j)
        labels = [r[2] for r in rows]
        sources = result.get("sources",[])
        edges = []
        for j,k,rank in contrasts(space,points,labels):
            if sources and all(sources[i] in ("mutation","replay") for i in (j,k)): edges.append((j,rank,k))
            if labels[j]!="replace": j,k = k,j
            axis = rank[2]
            values = [space.axes[axis].values[points[i][axis]] for i in (j,k)]
            sign = tuple((v.vmin<0,v.vmax>0) for v in values)
            keep(("edit",axis,shapes[j],shapes[k],sign),(0,*rank),j,k)
        # Keep complete replay/mutation contrasts before topology compaction.
        used: set[int] = set()
        pairs = []
        for j,_,k in sorted(edges):
            if j in used and k in used: continue
            if labels[j]!="replace": j,k = k,j
            pairs.append(Entry(source,(texts[j],texts[k])))
            used.update((j,k))
        return pairs

    def select(self, prior: Iterable[Entry]=(), limit: int=32, *, importing: bool=False) -> list[Entry]:
        """A pair is indivisible. Retire previously useful pairs whose fresh observations contradict them."""
        result: list[Entry] = []
        used: set[str] = set()
        def add(e: Entry) -> None:
            if len(used|set(e.graphs))<=limit and not all(g in used for g in e.graphs):
                result.append(e)
                used.update(e.graphs)
        for e in prior:
            if len(e.graphs)!=2: continue
            # Reserve at least half for live competition. Both sides need current evidence on refresh.
            if importing or (len(used|set(e.graphs))<=limit//2 and [self.observed.get(g) for g in e.graphs]==["replace","decline"]):
                add(e)
        for _,e in sorted(self.best.values(),key=lambda item:item[0]): add(e)
        return result

    def changes(self, prior: Iterable[Entry]) -> list[Row]:
        """Report changed outcomes separately from unavailable or untested graphs."""
        return [dict(source=e.source,uir=g,expected=label,observed=self.observed[g])
                for e in prior if len(e.graphs)==2 for g,label in zip(e.graphs,("replace","decline"),strict=True)
                if g in self.observed and self.observed[g]!=label]


class Replay(Schedule):
    def __init__(self, space: Space, seed: int, budget: int, entries: list[Entry], mutations: Iterable[Point]=(),
                 fresh_sizes: tuple[int,...] | None=None):
        super().__init__(space,space,POLICIES["no_retain"],seed,budget)
        self.entries,self.mutations,self.fresh_sizes = entries,mutations,fresh_sizes
        self.sources: dict[Point,str] = {}
        self.rejected: Counter[str] = Counter()

    def __call__(self, rows: list[Observation]) -> Iterator[Point]:
        seen: set[Point] = set()
        for e in self.entries:
            try: coords = [locate(self.space,g) for g in e.graphs]
            except (ValueError,KeyError,IndexError,TypeError,AssertionError,RuntimeError):
                self.rejected["unreadable"] += 1
                continue
            pending = list(dict.fromkeys(p for p in coords if p is not None and p not in seen))
            if None in coords:
                self.rejected["unavailable"] += 1
                continue
            if len(rows)+len(pending)>self.budget//4: continue
            for pt in pending:
                seen.add(pt)
                self.sources[pt] = "replay"
                yield pt
        for pt in self.mutations:
            if pt in seen: continue
            seen.add(pt)
            self.sources[pt] = "mutation"
            yield pt
        yield from self.prioritize(rows,seen,self.fresh_sizes)


def probe(space: Space, index: int, alone: Trace, full: Trace, seed: int, budget: int, entries: list[Entry],
          mutations: Iterable[Point]=(), check: Callable[[UOp],str | None]=checked, record: Record | None=None,
          fresh_sizes: tuple[int,...] | None=None) -> Row:
    schedule = Replay(space,seed,budget,entries,mutations,fresh_sizes)
    result = campaign(space,index,alone,full,seed,budget,True,suggest=schedule,check=check,record=record)
    result["sources"] = [schedule.sources.get(tuple(r[0]),"search") for r in result["probes"]]
    result["unavailable"] = dict(schedule.rejected)
    return result
