"""Structural transfer. Use stored UIR as typed subgraphs, without reading any donor decision."""
from __future__ import annotations
import math, random
from collections.abc import Callable, Iterable, Iterator
from functools import lru_cache
from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops
from . import read_uir
from .corpus import Entry, unique
from .guards import Point, Space, change
from .rules import Address

Edit = tuple[int,int,int]


def at(root: UOp, path: Address) -> UOp:
    for j in path: root = root.src[j]
    return root


def aligned(a: UOp, b: UOp) -> Iterator[tuple[UOp,UOp]]:
    """Extract both whole changes and comparable edits below their shared operators."""
    if a is b: return
    yield a,b
    if a.op is b.op and a.op is not Ops.PARAM and len(a.src)==len(b.src):
        for x,y in zip(a.src,b.src): yield from aligned(x,y)


def rename(root: UOp, slot: int) -> UOp:
    """Separate donor parameters by slot while preserving sharing within the transplanted expression."""
    names: dict[UOp,UOp] = {}
    def visit(u: UOp) -> UOp:
        if u in names: return names[u]
        if u.op is Ops.PARAM:
            number = len(names)
            if u.dtype==dtypes.weakint: v = UOp.variable(f"donor{slot}p{number}",int(u.vmin),int(u.vmax))
            else: v = UOp.param(10000+slot*100+number,u.dtype,(),vmin_vmax=(u.vmin,u.vmax))
            names[u] = v
            return v
        return u.replace(src=tuple(visit(n) for n in u.src)) if u.src else u
    return visit(root)


class Fragments:
    def __init__(self, entries: Iterable[Entry], excluded: set[Ops]):
        data = list(entries)
        self.roots = {s:read_uir(s) for s in unique(data)}
        self.nodes = dict.fromkeys(n for u in self.roots.values() for n in u.toposort() if n.op is not Ops.STACK)
        if any(n.op in excluded for n in self.nodes): raise ValueError("held-out opcode in transfer inputs")
        self.pairs = list(dict.fromkeys(pair for e in data if len(e.graphs)==2
                                        for pair in aligned(*(self.roots[s] for s in e.graphs))))

    @lru_cache(None)
    def options(self, slot: int, dt: DType, literal: bool) -> tuple[list[UOp],list[tuple[UOp,UOp]]]:
        values = {n:rename(n,slot) for n in self.nodes if n.dtype==dt and (not literal or n.op is Ops.CONST)}
        edits = [(values[a],values[b]) for a,b in self.pairs if a in values and b in values and values[a] is not values[b]]
        return list(dict.fromkeys(values.values())),list(dict.fromkeys(edits))

    def expand(self, space: Space) -> list[Edit]:
        edits: list[Edit] = []
        for slot,axis in enumerate(space.axes):
            node = at(space.base,axis.paths[0])
            values,pairs = self.options(slot,node.dtype,node.op is Ops.CONST)
            axis.values = list(dict.fromkeys([*axis.values,*values]))
            pos = {u:i for i,u in enumerate(axis.values)}
            edits.extend((slot,pos[x],pos[y]) for x,y in pairs)
        space.size = math.prod(len(axis.values) for axis in space.axes)
        return edits


def transplant(space: Space, edits: list[Edit], seed: int, quota: int, check: Callable[[UOp],str | None]) -> tuple[list[Point],list[Point],int]:
    """Match the same two donors with shared vs independent contexts. Never invoke a matcher here."""
    rng = random.Random(seed)
    shuffled = edits.copy()
    rng.shuffle(shuffled)
    paired: list[Point] = []
    separate: list[Point] = []
    tried = 0
    for j,x,y in shuffled:
        if len(paired)+2>quota: break
        if rng.getrandbits(1): x,y = y,x
        for _ in range(32):
            tried += 1
            a,b = (space.decode(rng.randrange(space.size)) for _ in range(2))
            left,other,independent = change(a,j,x),change(a,j,y),change(b,j,y)
            if other==independent or left in paired or other in paired or left in separate or independent in separate: continue
            if any(check(space.build(pt)) for pt in (left,other,independent)): continue
            paired.extend((left,other))
            separate.extend((left,independent))
            break
    return paired,separate,tried
