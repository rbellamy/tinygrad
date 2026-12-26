"""Typed combinations across independent slots of a native search space."""
from __future__ import annotations
import itertools, random
from collections.abc import Callable, Iterator
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops
from .guards import Chart, Point, Space
from .integer import cardinality, varies
from .domains import at
from .transfer import Fragments, transplant


def relation_banks(space: Chart, count: int=8) -> list[list[Point]]:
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
    return banks


def proposals(space: Chart, banks: list[list[Point]], seed: int, quota: int,
              check: Callable[[UOp],str | None], *, active: bool=False, limit: int=3072) -> tuple[list[Point],int]:
    if quota<=0: return [],0
    order = list(range(len(banks)))
    random.Random(seed).shuffle(order)
    blocks: list[list[Point]] = []
    selected: dict[Point,None] = {}
    tried = 0
    for index in order:
        valid = []
        for pt in banks[index]:
            if tried>=limit: break
            if not active and pt in selected: continue
            tried += 1
            u = space.build(pt)
            if check(u) is not None: continue
            selected[pt] = None
            if active:
                try:
                    if varies(u.src[0],u): valid.append(pt)
                except (ArithmeticError,ValueError,KeyError,TypeError): continue
            elif len(selected)==quota: return list(selected),tried
        blocks.append(valid)
        if tried>=limit: break
    ranked = dict.fromkeys(pt for block in sorted(blocks,key=len,reverse=True) for pt in block)
    return list(ranked or selected)[:quota],tried


def shared_inputs(space: Chart) -> list[Point]:
    # Derive a correlated cancellation directly from the axis dtype, not a previous finding.
    literals = [{v.arg:k for k,v in enumerate(a.values) if v.op is Ops.CONST and type(v.arg) is int} for a in space.axes]
    points: list[Point] = []
    for j,axis in enumerate(space.axes):
        dt = axis.values[0].dtype
        if dt not in dtypes.sints: continue
        if not any(literals): continue
        p = UOp.param(20000+j,dt,(),vmin_vmax=(dt.min,dt.max))
        z = p.alu(Ops.SUB,p)
        index = space.put(j,z)
        for k,values in enumerate(literals):
            if not values: continue
            choices = []
            for t,v in enumerate(literals):
                numbers = (dt.min,dt.min+1,dt.max-1,dt.max) if t==k else (-1,1)
                choices.append([v[x] for x in numbers if x in v] if v else [0])
            choices[j] = [index]
            points.extend(itertools.islice(itertools.product(*choices),16))
    return points[:16]


class Mutations:
    """Prepare typed value relations and optional donors once, before restoring history."""
    def __init__(self, space: Space, relations: bool, donors: Fragments | None):
        self.space = space
        self.edits = [donors.expand(c) if donors else [] for c in space.charts]
        self.banks = [relation_banks(c,64) if relations and len(c.axes)<=6 else [] for c in space.charts]
        self.shared = [shared_inputs(c) if relations else [] for c in space.charts]
        self.sizes = tuple(c.sizes for c in space.charts)

    def propose(self, seed: int, budget: int, check: Callable[[UOp],str | None], *, active: bool=False) -> tuple[list[Point],int]:
        quota = budget//4
        points: list[Point] = []
        attempts = 0
        for i,c in enumerate(self.space.charts):
            # Keep most of the value-relation budget for the primary chart; give
            # alternatives a share instead of granting each its own mutation budget.
            q = min(quota-len(points),quota-max(0,quota//8) if i==0 and len(self.space.charts)>1 else quota)
            if q<=0: break
            mutations,n = proposals(c,self.banks[i],seed,q,check,active=active,limit=max(0,budget*24-attempts))
            attempts += n
            mutations = list(dict.fromkeys([*self.shared[i],*mutations]))[:q]
            if self.edits[i] and len(mutations)<q:
                edits,_,n = transplant(c,self.edits[i],seed,q-len(mutations),check,sizes=self.sizes[i],limit=max(0,budget*24-attempts))
                mutations.extend(edits)
                attempts += n
            points.extend(self.space.pack(i,pt) for pt in mutations)
        return points,attempts
