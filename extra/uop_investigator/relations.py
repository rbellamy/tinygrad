"""Finite typed value projections over structural constraint assignments."""
from __future__ import annotations
import itertools, math, random
from collections.abc import Callable, Iterable, Iterator
from tinygrad import UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import Ops
from . import read_uir
from .corpus import Entry
from .guards import Chart, INTEGERS, Point, Space, change
from .integer import ambiguous, cardinality, varies
from .domains import at, instantiate, neighborhood
from .oracle import supported


Edit = tuple[int,int,int]


def aligned(a: UOp, b: UOp) -> Iterator[tuple[UOp,UOp]]:
    """Extract both whole changes and comparable edits below their shared operators."""
    if a is b: return
    yield a,b
    if a.op is b.op and a.op is not Ops.PARAM and len(a.src)==len(b.src):
        for x,y in zip(a.src,b.src): yield from aligned(x,y)


def rename(root: UOp, slot: int) -> UOp:
    """Separate donor parameters by slot while preserving sharing within the transplanted expression."""
    return instantiate(root,{u: UOp.variable(f"donor{slot}p{i}",int(u.vmin),int(u.vmax)) if u.dtype==dtypes.weakint else
                            UOp.param(10000+slot*100+i,u.dtype,(),vmin_vmax=(u.vmin,u.vmax))
                            for i,u in enumerate(v for v in root.toposort() if v.op is Ops.PARAM)})


class Fragments:
    def __init__(self, entries: Iterable[Entry], excluded: set[Ops]):
        self.roots: dict[str,UOp] = {}
        self.pairs: list[tuple[UOp,UOp]] = []
        for e in entries:
            try: roots = [read_uir(g) for g in e.graphs]
            except (ValueError,KeyError,IndexError,TypeError,AssertionError,RuntimeError): continue
            if not all(supported(u) and all(n.op not in excluded for n in u.toposort()) for u in roots): continue
            self.roots.update((g,u) for g,u in zip(e.graphs,roots,strict=True) if not ambiguous(u))
            if len(roots)==2 and all(g in self.roots for g in e.graphs): self.pairs.extend(aligned(*roots))
        self.pairs = list(dict.fromkeys(self.pairs))
        self.nodes = dict.fromkeys(n for u in self.roots.values() for n in u.toposort() if n.op is not Ops.STACK)

    def options(self, slot: int, dt: DType, literal: bool) -> tuple[list[UOp],list[tuple[UOp,UOp]]]:
        values = {n:rename(n,slot) for n in self.nodes if n.dtype==dt and (not literal or n.op is Ops.CONST)}
        edits = [(values[a],values[b]) for a,b in self.pairs if a in values and b in values and values[a] is not values[b]]
        return list(dict.fromkeys(values.values())),list(dict.fromkeys(edits))

    def expand(self, space: Chart) -> list[Edit]:
        edits: list[Edit] = []
        for slot,axis in enumerate(space.axes):
            node = at(space.base,axis.paths[0])
            values,pairs = self.options(slot,node.dtype,node.op is Ops.CONST)
            axis.values = list(dict.fromkeys([*axis.values,*values]))
            pos = {u:i for i,u in enumerate(axis.values)}
            edits.extend((slot,pos[x],pos[y]) for x,y in pairs)
        return edits


# A projected relation has accepted points and optional independent-context controls.
Projection = tuple[tuple[Point,...],tuple[Point,...]]


def donor_blocks(chart: Chart, edits: list[Edit], seed: int, sizes: Point) -> Iterator[Iterator[Projection]]:
    rng = random.Random(seed)
    size = math.prod(sizes)
    shuffled = edits.copy()
    rng.shuffle(shuffled)
    def contexts(j: int, x: int, y: int) -> Iterator[Projection]:
        for _ in range(32):
            a,b = (chart.decode(rng.randrange(size),sizes) for _ in range(2))
            left,other,independent = change(a,j,x),change(a,j,y),change(b,j,y)
            if other!=independent: yield (left,other),(independent,)
    for j,x,y in shuffled:
        yield contexts(j,*((y,x) if rng.getrandbits(1) else (x,y)))


def conditional(chart: Chart) -> bool:
    return len(chart.base.src)==3 and chart.base.src[0].dtype==dtypes.bool


def value_banks(chart: Chart, count: int=64) -> tuple[list[Point],list[list[Point]]]:
    """Compile joint coordinate domains. A projection can constrain several axes at once."""
    nodes = [at(chart.base,a.paths[0]) for a in chart.axes]
    vals = [a.values for a in chart.axes]
    pos = [{v:i for i,v in enumerate(vs)} for vs in vals]
    literals = [{v.arg:i for i,v in enumerate(vs) if v.op is Ops.CONST and type(v.arg) is int} for vs in vals]
    def put(j: int, u: UOp) -> int:
        if u not in pos[j]:
            pos[j][u] = len(vals[j])
            vals[j].append(u)
        return pos[j][u]

    # A repeated variable has one binding. Project the cancellation onto the
    # integer boundary domain of another coordinate, without sampling values
    # independently or choosing a prior finding.
    shared: list[Point] = []
    for j,u in enumerate(nodes):
        dt = u.dtype
        if dt not in dtypes.sints or not any(literals): continue
        p = UOp.param(20000+j,dt,(),vmin_vmax=(dt.min,dt.max))
        z = put(j,p.alu(Ops.SUB,p))
        for k,vs in enumerate(literals):
            if not vs: continue
            domains = [[v[x] for x in ((dt.min,dt.min+1,dt.max-1,dt.max) if t==k else (-1,1)) if x in v]
                       if v else [0] for t,v in enumerate(literals)]
            domains[j] = [z]
            shared.extend(itertools.islice(itertools.product(*domains),16))
    if len(nodes)>6: return shared[:16],[]

    numbers = [j for j,u in enumerate(nodes) if u.op is Ops.CONST and u.dtype==dtypes.weakint]
    arms = [j for j,u in enumerate(nodes) if u.op is Ops.PARAM and u.dtype==dtypes.weakint]
    flags = [j for j,u in enumerate(nodes) if u.op is Ops.PARAM and u.dtype==dtypes.bool]
    choices = {j:[u for u in vals[j] if u.op is not Ops.CONST and 1<cardinality(u)<=16] for j in arms}
    gates = {j:[u for u in vals[j] if u.op in (Ops.PARAM,Ops.CMPLT) and 1<cardinality(u)<=8 and (not conditional(chart) or (0,) not in chart.axes[j].paths or varies(u))] for j in flags}
    centers = [v.arg for v in vals[numbers[0]] if all(UOp.const(v.arg+d) in pos[j] for j in numbers for d in (-1,0,1))] if numbers else []
    if any(not xs for xs in (*choices.values(),*gates.values())) or (numbers and not centers): return shared[:16],[]

    anchors = [v for v in chart.fixed if v not in INTEGERS and v in centers]
    def bank(n: int) -> Iterator[Point]:
        rng = random.Random(n)
        base = [values[0] for values in vals]
        for j in arms: base[j] = rng.choice(choices[j])
        for j in flags: base[j] = rng.choice(gates[j])
        for j in numbers: base[j] = UOp.const(rng.choice(centers))
        def encode(changes: dict[int,UOp]) -> Point: return tuple(put(j,changes.get(j,u)) for j,u in enumerate(base))
        for j in flags:
            if len(gates[j])<2 or not arms: continue
            g = base[j]
            h = rng.choice([u for u in gates[j] if u is not g])
            nested = {k:g.where(base[k],base[arms[(p+1)%len(arms)]] if len(arms)>1 else UOp.const(0)) for p,k in enumerate(arms)}
            for size in range(1,len(arms)+1):
                for ks in itertools.combinations(arms,size):
                    for gate in (g,h): yield encode({j:gate,**{k:nested[k] for k in ks}})
        # Native fixed literals outside the ordinary seed lattice are explicit
        # joint constraints, not guesses from matcher behavior.
        for j in numbers:
            for v in anchors:
                for value in neighborhood((v,),int(nodes[j].dtype.min),int(nodes[j].dtype.max)):
                    yield encode({j:UOp.const(value)})
        windows: list[dict[int,UOp]] = []
        for j,k in itertools.combinations(numbers,2):
            center = rng.choice(centers)
            windows.extend({j:UOp.const(center),k:UOp.const(center+d)} for d in (-1,0,1))
        for window in windows or [{}]:
            yield encode(window)
            for j,k in itertools.permutations(arms,2):
                x = base[j]
                for y in (x,x+-1,x+0,x+1): yield encode({**window,k:y})
        # Project the known bounds of native subexpressions onto compatible
        # free constants. These solve the equality and adjacent inequalities
        # between an operand's interval and a literal without invoking a rule.
        for j in numbers:
            for k in arms:
                if (x:=base[k]).dtype!=nodes[j].dtype: continue
                for v in neighborhood((int(x.vmin),int(x.vmax)),int(x.dtype.min),int(x.dtype.max)):
                    yield encode({j:UOp.const(v)})
    return shared[:16],[list(dict.fromkeys(bank(n))) for n in range(count)]


def project(chart: Chart, blocks: Iterable[Iterable[Projection]], quota: int, check: Callable[[UOp],str | None],
            limit: int, conditional: bool=False) -> tuple[list[Point],int]:
    """Solve one admissible context per relation. Both endpoints are charged to the same quota."""
    selected: dict[Point,None] = {}
    fallback: dict[Point,None] = {}
    controls: set[Point] = set()
    tried = 0
    for alternatives in blocks:
        for points,other in alternatives:
            if tried>=limit or len(selected)+len(points)>quota: return list(selected or fallback)[:quota],tried
            if any(p in fallback or p in controls for p in (*points,*other)): continue
            tried += 1
            roots = [chart.build(p) for p in (*points,*other)]
            if any(check(u) is not None for u in roots): continue
            fallback.update(dict.fromkeys(points))
            controls.update(other)
            try:
                if not conditional or varies(roots[0].src[0],roots[0]):
                    selected.update(dict.fromkeys(points))
            except (ArithmeticError,ValueError,KeyError,TypeError): pass
            break
    return list(selected or fallback)[:quota],tried


class ValueSynthesis:
    """Compile native coordinate constraints and optionally exact donor relations before replay."""
    def __init__(self, space: Space, relations: bool, donors: Fragments | None):
        self.space = space
        self.charts = [(c,donors.expand(c) if donors else [],value_banks(c) if relations else ([],[])) for c in space.charts]
        self.sizes = tuple(c.sizes for c in space.charts)

    def propose(self, seed: int, budget: int, check: Callable[[UOp],str | None]) -> tuple[list[Point],int]:
        quota,attempts = budget//4,0
        points: list[Point] = []
        for i,(c,edits,(shared,banks)) in enumerate(self.charts):
            q = min(quota-len(points),quota-quota//8 if i==0 and len(self.charts)>1 else quota)
            if q<=0: break
            shuffled = banks.copy()
            random.Random(seed).shuffle(shuffled)
            mutations,n = project(c,((((pt,),()),) for pt in itertools.chain.from_iterable(shuffled)),q,check,
                                  max(0,budget*24-attempts),conditional(c))
            attempts += n
            mutations = list(dict.fromkeys([*shared,*mutations]))[:q]
            if edits and len(mutations)<q:
                paired,n = project(c,donor_blocks(c,edits,seed,self.sizes[i]),q-len(mutations),check,max(0,budget*24-attempts))
                mutations.extend(paired)
                attempts += n
            points.extend(self.space.pack(i,pt) for pt in mutations)
        return points,attempts
