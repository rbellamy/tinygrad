"""Finite typed value projections over structural constraint assignments."""
from __future__ import annotations
import itertools, random
from collections.abc import Callable, Iterable, Iterator
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import GroupOp, Ops, identity_element
from . import read_uir
from .corpus import Entry
from .guards import Chart, Point, Space
from .integer import BINARY, ambiguous, cardinality, evaluate, varies
from .domains import EXTENT, at, growth_ops, instantiate, literal_domain, neighborhood, signature
from .oracle import SUPPORTED, supported


Values = tuple[UOp,...]
Edit = tuple[int,UOp,UOp]
Projection = tuple[tuple[Values,...],tuple[Values,...]]


def edit(base: Values, changes: dict[int,UOp]) -> Values: return tuple(changes.get(j,u) for j,u in enumerate(base))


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

    def expand(self, chart: Chart) -> list[Edit]:
        edits: list[Edit] = []
        for j,a in enumerate(chart.axes):
            u = at(chart.base,a.paths[0])
            values = {n:rename(n,j) for n in self.nodes if n.dtype==u.dtype and (u.op is not Ops.CONST or n.op is Ops.CONST)}
            a.values = list(dict.fromkeys([*a.values,*values.values()]))
            edits.extend((j,values[x],values[y]) for x,y in self.pairs if x in values and y in values and values[x] is not values[y])
        return list(dict.fromkeys(edits))


def donor_blocks(chart: Chart, edits: list[Edit], seed: int) -> Iterator[Iterator[Projection]]:
    rng = random.Random(seed)
    vals = tuple(tuple(a.values) for a in chart.axes)
    shuffled = edits.copy()
    rng.shuffle(shuffled)
    def contexts(j: int, x: UOp, y: UOp) -> Iterator[Projection]:
        for _ in range(32):
            a,b = (tuple(rng.choice(vs) for vs in vals) for _ in range(2))
            left,other,independent = edit(a,{j:x}),edit(a,{j:y}),edit(b,{j:y})
            if other!=independent: yield (left,other),(independent,)
    for j,x,y in shuffled: yield contexts(j,*((y,x) if rng.getrandbits(1) else (x,y)))


def conditional(chart: Chart) -> bool:
    return len(chart.base.src)==3 and chart.base.src[0].dtype==dtypes.bool and any(p and p[0]==0 for a in chart.axes for p in a.paths)


def correlated(chart: Chart, seed: int, budget: int) -> Iterator[Values]:
    """Lazily solve compatible binding, literal and interval relations against native productions."""
    nodes = [at(chart.base,a.paths[0]) for a in chart.axes]
    vals = [tuple(a.values) for a in chart.axes]
    literals = {j:{u.arg:u for u in vs if u.op is Ops.CONST and type(u.arg) is int} for j,vs in enumerate(vals)
                if nodes[j].op is Ops.CONST and nodes[j].dtype!=dtypes.bool}
    variables = {j:[u for u in vs if u.op is not Ops.CONST and 1<cardinality(u)<=EXTENT] for j,vs in enumerate(vals)
                 if nodes[j].op is Ops.PARAM}
    for j,vs in variables.items():
        if nodes[j].dtype==dtypes.bool:
            variables[j] = [u for u in vs if u.op in ({Ops.PARAM}|(GroupOp.Comparison-GroupOp.Commutative))
                            and varies(u)]
    if any(not vs for vs in vals): return
    default = tuple(vs[0] for vs in vals)

    # A shared operand can have an invariant result even if its endpoints are
    # at machine limits. Independently sample native binary productions; the
    # full oracle, not the samples, certifies defined evaluations.
    for j,u in enumerate(nodes):
        dt = u.dtype
        if not literals or dt not in dtypes.sints or u.op is Ops.CONST: continue
        p = UOp.param(20000+j,dt,(),vmin_vmax=(dt.min,dt.max))
        nonconstant = [v for v in vals[j] if v.op is not Ops.CONST]
        narrow = min(nonconstant,key=lambda v: max(abs(v.vmin),abs(v.vmax)))
        representative = nonconstant[min(1,len(nonconstant)-1)]
        controls = [narrow,*[UOp(op,(representative,representative)) for op in sorted(GroupOp.Idempotent)]]
        for op in sorted(GroupOp.Binary & BINARY.keys() - GroupOp.Comparison,key=lambda o:(o in GroupOp.Commutative,o)):
            repeated = UOp(op,(p,p))
            try:
                if not all(evaluate(repeated,{p:x})==0 for x in (dt.min,0,dt.max)): continue
            except (ArithmeticError,ValueError,KeyError,TypeError): continue
            for k,ls in literals.items():
                edge = neighborhood((int(dt.min),int(dt.max)),int(dt.min),int(dt.max))
                others = [i for i in literals if i!=k]
                for values in itertools.product(*(tuple(literals[i][n] for n in (-1,1) if n in literals[i]) for i in others)):
                    for n in edge:
                        if n in ls:
                            for term in (repeated,*controls):
                                yield edit(default,{j:term,k:ls[n],**dict(zip(others,values))})

    # A deterministic, bounded stream of contexts, not materialized banks.
    rng = random.Random(seed)
    for _ in range(max(1,budget//2)):
        base = tuple(rng.choice(variables[j] or vs) if j in variables else rng.choice(vs) for j,vs in enumerate(vals))
        # Bind a common input of a typed production to multiple independent
        # coordinates. Enumerate subsets and both shared/independent bindings.
        for j,gs in variables.items():
            gate = base[j]
            if len(gs)<2 or gate.dtype!=dtypes.bool or not conditional(chart) or (0,) not in chart.axes[j].paths: continue
            other = rng.choice([g for g in gs if g is not gate])
            for op in sorted(GroupOp.Ternary & SUPPORTED):
                for dt in dict.fromkeys(nodes[k].dtype for k in variables if k!=j and nodes[k].dtype!=gate.dtype):
                    arms = [k for k in variables if nodes[k].dtype==dt]
                    if signature(op,dt)!=(gate.dtype,dt,dt): continue
                    nested = {k:UOp(op,(gate,base[k],base[arms[(i+1)%len(arms)]] if len(arms)>1 else UOp.const(0,dt)))
                              for i,k in enumerate(arms)}
                    for n in range(1,len(arms)+1):
                        for ks in itertools.combinations(arms,n):
                            for g in (gate,other): yield edit(base,{j:g,**{k:nested[k] for k in ks}})

        # Fixed native literals and equality/adjacent inequalities are joint
        # constraints shared with interval endpoints of a compatible operand.
        for j,ls in literals.items():
            anchors = [v for v in chart.fixed if v not in literal_domain(nodes[j].dtype)]
            for v in neighborhood(anchors,int(nodes[j].dtype.min),int(nodes[j].dtype.max)):
                if v in ls: yield edit(base,{j:ls[v]})
        windows: list[dict[int,UOp]] = []
        for j,k in itertools.combinations(literals,2):
            shared = sorted(literals[j].keys() & literals[k].keys())
            if not shared: continue
            peers = [base[i] for i in variables if any(p[:-1]==q[:-1] and at(chart.base,p[:-1]).op in GroupOp.Comparison
                         for t in (j,k) for p in chart.axes[t].paths for q in chart.axes[i].paths)]
            active = [v for v in shared if any(x.vmin<v<=x.vmax for x in peers)]
            center = rng.choice(active or shared)
            windows.extend({j:literals[j][center],k:literals[k][w]} for w in (center,center-1,center+1) if w in literals[k])
        # Compose independent literal equations with typed value relations;
        # use different terminal forms and repeated bindings rather than a
        # fixed list of correlated graph templates.
        for window in windows or [{}]:
            b = edit(base,window)
            yield b
            for j,k in itertools.combinations(variables,2):
                dt = nodes[j].dtype
                if dt==nodes[k].dtype and dt!=dtypes.bool:
                    cs = literal_domain(dt)
                    x,y = (UOp.const(rng.choice(cs),dt) for _ in range(2))
                    for delta in ({j:x,k:y},{j:x},{k:y}): yield edit(b,delta)
            for j,k in itertools.permutations(variables,2):
                x,dt = b[j],nodes[k].dtype
                if x.dtype==dtypes.bool or dt==dtypes.bool: continue
                if x.dtype!=dt: x = x.cast(dt)
                yield edit(b,{k:x})
                for op in growth_ops():
                    for c in neighborhood((int(identity_element(op,dt)),),int(dt.min),int(dt.max)):
                        yield edit(b,{k:UOp(op,(x,UOp.const(c)))})
            # Native idempotent productions express the same value with a
            # different topology/interval approximation on one coordinate.
            for j in variables:
                x = b[j]
                if x.dtype==dtypes.bool: continue
                for op in sorted(GroupOp.Idempotent): yield edit(b,{j:UOp(op,(x,x))})
        for j,ls in literals.items():
            for k in variables:
                x = base[k]
                if x.dtype!=nodes[j].dtype: continue
                for bound in neighborhood((int(x.vmin),int(x.vmax)),int(x.dtype.min),int(x.dtype.max)):
                    yield edit(base,{j:UOp.const(bound,x.dtype)})


def project(chart: Chart, blocks: Iterable[Iterable[Projection]], quota: int, check: Callable[[UOp],str | None],
            limit: int, conditional: bool=False) -> tuple[list[Point],int]:
    """Solve one admissible context per relation. Both endpoints are charged to the same quota."""
    selected: dict[Values,None] = {}
    fallback: dict[Values,None] = {}
    controls: set[Values] = set()
    tried = 0
    def result() -> tuple[list[Point],int]: return [tuple(chart.put(j,u) for j,u in enumerate(p)) for p in list(selected or fallback)[:quota]],tried
    for alternatives in blocks:
        for points,other in alternatives:
            if tried>=limit or len(selected)+len(points)>quota: return result()
            if any(p in fallback or p in controls for p in (*points,*other)): continue
            tried += 1
            roots = [chart.instantiate(p) for p in (*points,*other)]
            if any(check(u) is not None for u in roots): continue
            fallback.update(dict.fromkeys(points))
            controls.update(other)
            try:
                if not conditional or (roots[0].src[0].vmin!=roots[0].src[0].vmax and varies(roots[0].src[0],roots[0])):
                    selected.update(dict.fromkeys(points))
            except (ArithmeticError,ValueError,KeyError,TypeError): pass
            break
    return result()


def propose(space: Space, seed: int, budget: int, check: Callable[[UOp],str | None],
            relations: bool, donors: Fragments | None) -> tuple[list[Point],int]:
    """Solve donor and fresh native projections under one seed's coordinate budget."""
    quota,attempts = budget//4,0
    points: list[Point] = []
    for i,c in enumerate(space.charts):
        edits = donors.expand(c) if donors else []
        q = min(quota-len(points),quota-quota//8 if i==0 and len(space.charts)>1 else quota)
        if q<=0: continue
        ps,n = project(c,((((u,),()),) for u in correlated(c,seed,budget)) if relations else (),
                       q,check,max(0,budget*24-attempts),conditional(c))
        attempts += n
        if edits and len(ps)<q:
            paired,n = project(c,donor_blocks(c,edits,seed),q-len(ps),check,max(0,budget*24-attempts))
            ps.extend(paired)
            attempts += n
        points.extend(space.pack(i,pt) for pt in ps)
    return points,attempts
