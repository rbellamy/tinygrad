"""Typed combinations across independent slots of a native search space."""
from __future__ import annotations
import itertools, math, random
from collections.abc import Callable, Iterator
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops
from .guards import Point, Space
from .integer import varies
from .transfer import at


def cardinality(u: UOp) -> int:
    return math.prod(int(v.vmax)-int(v.vmin)+1 for v in u.toposort() if v.op is Ops.PARAM)


def relation_banks(space: Space, count: int=8) -> list[list[Point]]:
    """Enumerate small Cartesian blocks. All banks are materialized before picking a seed for replay."""
    nodes = [at(space.base,a.paths[0]) for a in space.axes]
    numbers = [j for j,u in enumerate(nodes) if u.op is Ops.CONST and u.dtype==dtypes.weakint]
    arms = [j for j,u in enumerate(nodes) if u.op is Ops.PARAM and u.dtype==dtypes.weakint]
    flags = [j for j,u in enumerate(nodes) if u.op is Ops.PARAM and u.dtype==dtypes.bool]
    vals = [a.values for a in space.axes]
    pos = [{v:k for k,v in enumerate(values)} for values in vals]
    def put(j: int, u: UOp) -> int:
        if u not in pos[j]:
            pos[j][u] = len(vals[j])
            vals[j].append(u)
        return pos[j][u]
    choices = {j:[u for u in vals[j] if u.op is not Ops.CONST and 1<cardinality(u)<=16] for j in arms}
    gates = {j:[u for u in vals[j] if u.op in (Ops.PARAM,Ops.CMPLT) and 1<cardinality(u)<=8] for j in flags}
    centers = [v.arg for v in vals[numbers[0]] if all(UOp.const(v.arg+d) in pos[j] for j in numbers for d in (-1,0,1))] if numbers else []
    if any(not xs for xs in (*choices.values(),*gates.values())) or (numbers and not centers): return []
    def bank(n: int) -> Iterator[Point]:
        rng = random.Random(n)
        base = [values[0] for values in vals]
        for j in arms: base[j] = rng.choice(choices[j])
        for j in flags: base[j] = rng.choice(gates[j])
        for j in numbers: base[j] = UOp.const(rng.choice(centers))
        def encode(changes: dict[int,UOp]) -> Point:
            return tuple(put(j,changes.get(j,u)) for j,u in enumerate(base))
        # Reuse the gate in any nonempty subset of result slots. Vary the outer gate independently.
        for j in flags:
            if len(gates[j])<2 or not arms: continue
            g = base[j]
            h = rng.choice([u for u in gates[j] if u is not g])
            nested = {k:g.where(base[k],base[arms[(p+1)%len(arms)]] if len(arms)>1 else UOp.const(0)) for p,k in enumerate(arms)}
            for size in range(1,len(arms)+1):
                for ks in itertools.combinations(arms,size):
                    for gate in (g,h): yield encode({j:gate,**{k:nested[k] for k in ks}})
        # Cross the equality neighborhood of literals with sharing and affine variations of each value.
        windows: list[dict[int,UOp]] = []
        for j,k in itertools.combinations(numbers,2):
            center = rng.choice(centers)
            windows.extend({j:UOp.const(center),k:UOp.const(center+d)} for d in (-1,0,1))
        for window in windows or [{}]:
            yield encode(window)
            for j,k in itertools.permutations(arms,2):
                x = base[j]
                for y in (x,x+-1,x+0,x+1): yield encode({**window,k:y})
    banks = [list(dict.fromkeys(bank(n))) for n in range(count)]
    space.size = math.prod(map(len,vals))
    return banks


def proposals(space: Space, banks: list[list[Point]], seed: int, quota: int,
              check: Callable[[UOp],str | None]) -> tuple[list[Point],int]:
    if quota<=0: return [],0
    selected: list[Point] = []
    order = list(range(len(banks)))
    random.Random(seed).shuffle(order)
    tried = 0
    for index in order:
        for pt in banks[index]:
            if pt in selected: continue
            tried += 1
            if check(space.build(pt)) is not None: continue
            selected.append(pt)
            if len(selected)==quota: return selected,tried
    return selected,tried


def active_proposals(space: Space, banks: list[list[Point]], seed: int, quota: int,
                     check: Callable[[UOp],str | None]) -> tuple[list[Point],int]:
    """Prefer complete blocks in which each root condition can take both values."""
    if quota<=0: return [],0
    order = list(range(len(banks)))
    random.Random(seed).shuffle(order)
    blocks: list[list[Point]] = []
    tried = 0
    for index in order:
        valid = []
        for pt in banks[index]:
            tried += 1
            u = space.build(pt)
            try:
                if check(u) is None and varies(u.src[0]): valid.append(pt)
            except (ArithmeticError,ValueError,KeyError,TypeError): continue
        blocks.append(valid)
    ranked = sorted(blocks,key=len,reverse=True)
    selected = list(dict.fromkeys(pt for block in ranked for pt in block))[:quota]
    if selected: return selected,tried
    # Constant guards cannot vary.
    fallback,n = proposals(space,banks,seed,quota,check)
    return fallback,tried+n
