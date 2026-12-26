"""Native UPat/spec structural derivation and bounded scalar test domains."""
from __future__ import annotations
import math, random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any
from tinygrad import Device, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import AxisType, GroupOp, Ops, UPat
from tinygrad.uop.spec import spec_tensor, type_verify

Scalar = int | float | bool


def arity(op: Ops) -> int:
    for n,group in enumerate((GroupOp.Unary,GroupOp.Binary,GroupOp.Ternary),1):
        if op in group: return n
    sizes = {p.required_len for p,_,_ in spec_tensor.pdict.get(op,[]) if p.strict_length}
    if len(sizes)==1: return sizes.pop()
    raise ValueError(f"{op.name} has no fixed arity")


def schema(op: Ops, pattern: UPat | None=None) -> UPat:
    """A native structural suggestion, not a proof of callback acceptance."""
    try: n = arity(op)
    except ValueError:
        if pattern is None or not (pattern.strict_length or pattern.required_len): raise
        n = pattern.required_len
    return next((p for p,_,_ in spec_tensor.pdict.get(op,[]) if p.strict_length and p.required_len==n), UPat(op,src=(UPat(),)*n))


def signature(op: Ops | UPat, dtype: DType) -> tuple[DType,...]:
    spec = schema(op) if isinstance(op,Ops) else op
    return tuple(p.match_dtype[0] if p.match_dtype and dtype not in p.match_dtype else dtype for p in spec.src[0])


def children(p: UPat, spec: UPat, order: int=0) -> tuple[UPat,...]:
    """Instantiate a native repetition or prefix at the opcode's declared arity."""
    n = spec.required_len
    if p.src is None: return (UPat(),)*n
    if isinstance(p._in_src,UPat): return (p._in_src,)*n
    src = p.src[order]
    return src if p.strict_length else src+(UPat(),)*max(0,n-len(src))


def subpatterns(p: UPat, *, alternatives: bool=True) -> Iterator[UPat]:
    yield p
    if alternatives or not p.is_any:
        for child in (p._in_src,) if isinstance(p._in_src,UPat) else p._in_src or ():
            yield from subpatterns(child)


def branching(p: UPat) -> bool:
    return any(c.is_any or (c is not p and len(c.op or ())>1) or len(c.src or ())>1 for c in subpatterns(p))


def bound_leaves(p: UPat) -> dict[UPat,UPat]:
    """Intersect unconditional leaf constraints of the same native binding."""
    groups: dict[str,list[UPat]] = {}
    for node in subpatterns(p,alternatives=False):
        if node.name is not None: groups.setdefault(node.name,[]).append(node)
    result: dict[UPat,UPat] = {}
    def common(sets: list[tuple | None]) -> tuple | None:
        fixed = [s for s in sets if s is not None]
        if not fixed: return None
        if not (shared:=tuple(v for v in fixed[0] if all(v in s for s in fixed[1:]))): raise ValueError("incompatible binding constraints")
        return shared
    for name,nodes in groups.items():
        nodes = list(dict.fromkeys(nodes))
        if len(nodes)<2 or any(n.src is not None for n in nodes): continue
        args = [n.arg for n in nodes if n.arg is not None]
        if args and any(a!=args[0] for a in args[1:]): raise ValueError("incompatible binding arguments")
        merged = UPat(common([n.op for n in nodes]),common([n.match_dtype for n in nodes]),arg=args[0] if args else None,name=name)
        result.update(dict.fromkeys(nodes,merged))
    return result


def hint(p: UPat, op: Ops | None=None, prefer: DType | None=None) -> DType | None:
    """Follow native dtype constraints through value-producing operands, not gate or cast arguments."""
    if p.match_dtype: return prefer if prefer in p.match_dtype else p.match_dtype[0]
    if p.is_any: return next((dt for c in p.src[0] if (dt:=hint(c,prefer=prefer)) is not None),None)
    kind = op or (p.op[0] if p.op else None)
    if kind is None: return None
    try: spec = schema(kind,p)
    except ValueError: return None
    if spec.match_dtype and len(spec.match_dtype)==1: return spec.match_dtype[0]
    if kind in GroupOp.Elementwise-GroupOp.ALU: return None  # CAST/BITCAST independently state the result dtype
    if p.src is not None:
        return next((dt for child,c in zip(children(p,spec),spec.src[0]) if not c.match_dtype
                     and (dt:=hint(child,prefer=prefer)) is not None),None)
    return None


# Values for unconstrained constants, including small boundaries and priority collisions. Also try constant wildcard leaves.
PROFILES = ((0,1), (1,1), (2,1), (3,1), (3,0), (7,3), (15,2), (1,0))
Address = tuple[int, ...]


def param(i: int, dtype: DType) -> UOp:
    return UOp.variable(f"v{i}",0,15) if dtype == dtypes.weakint else UOp.param(i,dtype,())


def at(root: UOp, path: Address) -> UOp:
    for j in path: root = root.src[j]
    return root


def replace_at(node: UOp, path: Address, new: UOp) -> UOp:
    if not path: return new
    return node.replace(src=tuple(replace_at(c,path[1:],new) if j==path[0] else c for j,c in enumerate(node.src)))


@dataclass(frozen=True)
class Candidate:
    root: UOp
    expect: bool
    reason: str
    patterns: dict[Address,UPat] = field(default_factory=dict)
    aliases: dict[Address,Address] = field(default_factory=dict)


def construct(pattern: UPat, op: Ops, dtype: DType, profile: int, reverse: bool, *, prefer: DType | None=None, variant: int=0) -> Iterator[Candidate]:
    """Derive a scalar graph from native UPat constraints without invoking the target matcher."""
    constraints = bound_leaves(pattern)
    names: dict[str,tuple[UOp,Address]] = {}
    patterns: dict[Address,UPat] = {}
    aliases: dict[Address,Address] = {}
    edits: list[tuple[Address,str,UOp | DType]] = []
    values = iter(PROFILES[profile])
    slots = iter(range(100))
    def choose(n: int, flip: bool=False) -> int:
        nonlocal variant
        variant,i = divmod(variant,n)
        return -1-i if flip else i
    def build(p: UPat, dt: DType, path: Address) -> UOp:
        p = constraints.get(p,p)
        if p.match_dtype: dt = prefer if prefer in p.match_dtype else p.match_dtype[0]
        if p.name and p.name in names:
            node,aliases[path] = names[p.name]
            edits.append((path,"unbind",dt))
            return node
        if p.is_any:
            variants = [c for c in p.src[0] if path or c.op is None or op in c.op]
            if not variants: raise ValueError("no alternative for requested opcode")
            branch = variants[choose(len(variants),reverse)]
            node = build(branch,dt,path)
            if p.name: names[p.name] = node,path
            return node
        patterns[path] = p
        kind = op if not path else p.op[choose(len(p.op))] if p.op else None
        if kind is None:
            if p.arg is not None or p.src is not None: raise ValueError("constrained wildcard")
            node = UOp.const(1,dt) if profile==len(PROFILES)-1 else param(next(slots),dt)
        elif kind is Ops.CONST:
            value = p.arg if p.arg is not None else next(values,1)
            node = UOp.const(dt.const(value))
            edits.append((path,"nonconstant",dt))
            if dt != node.dtype: edits.append((path,"cast",UOp.const(value,dt)))
            if isinstance(p.arg,(int,bool)): edits.append((path,"literal",UOp.const(dt.const(int(p.arg)^1))))
        else:
            spec = schema(kind,p)
            parts = children(p,spec,choose(len(p.src),reverse) if p.src is not None else 0)
            child_dt = dt
            # A separately declared result type (e.g. bool) does not constrain its inputs.
            if spec.match_dtype and p.src is not None:
                child_dt = next((t for c in parts if (t:=hint(c)) is not None),dtype)
                if prefer is not None and any(prefer in (c.match_dtype or ()) for c in parts): child_dt = prefer
            types = signature(spec,child_dt)
            if p.src is None:
                src = tuple(param(i,t) for i,t in enumerate(types))
                if profile==1: src = tuple(next(v for v in src if v.dtype==t) for t in types)
                if profile in (2,3): src = (*src[:-1],UOp.const(profile-2,types[-1]))
                if profile==4 and len(src)==2: src = (UOp(kind,src),src[0])
            else:
                src = tuple(build(c,t,path+(j,)) for j,(c,t) in enumerate(zip(parts,types,strict=True)))
            if kind is Ops.RANGE and p.arg is None: node = UOp.range(src[0],next(slots),AxisType.LOOP,dtype=src[0].dtype)
            else:
                arg = p.arg if p.arg is not None else dt if kind in GroupOp.Elementwise-GroupOp.ALU else None
                node = UOp(kind,src,arg=arg)
            if path: edits.append((path,"subtree",node.dtype))
        if p.name: names[p.name] = node,path
        return node

    root = build(pattern,dtype,())
    yield Candidate(root,True,"permutation" if reverse else "construct",patterns,aliases)
    if profile != 0: return
    for path,reason,replacement in edits:
        try: changed = replace_at(root,path,param(100,replacement) if isinstance(replacement,DType) else replacement)
        except (ValueError,RuntimeError,TypeError,AssertionError): continue
        yield Candidate(changed,False,reason+"@"+".".join(map(str,path)))
    if pattern.src is None and pattern.match_dtype and dtypes.int32 not in pattern.match_dtype:
        yield Candidate(UOp(op,tuple(param(i,dtypes.int32) for i in range(len(root.src)))),False,"dtype")
    if not reverse:
        other = next((o for o in (Ops.ADD,Ops.MUL,Ops.OR) if o not in (pattern.op or ()) and len(root.src)==2),None)
        if other: yield Candidate(UOp(other,root.src),False,"root")


def check_arity(ops: Iterable[Ops]) -> dict[str,Any]:
    """Vary source count only. These intentionally malformed controls never enter an execution queue."""
    accepted, rejected, rows = [], [], []
    for op in ops:
        types = signature(op,dtypes.bool)
        for n in range(1,5):
            src = tuple(UOp.param(i,types[i%len(types)],3) for i in range(n))
            error = None
            try: type_verify(UOp(op,src),spec_tensor)
            except Exception as exc: error = type(exc).__name__
            row = dict(op=op.name,arity=n,expected=len(types),error=error)
            rows.append(row)
            if n!=len(types) and not error: accepted.append(row)
            if n==len(types) and error: rejected.append(row)
    return dict(accepted_invalid=accepted,rejected_valid=rejected,rows=rows)


def host_types() -> tuple[DType,...]:
    supported = Device[Device.DEFAULT].renderer.supported_dtypes()
    return tuple(sorted(dt for dt in dtypes.all if dt.fmt and dt in supported))


def pool(dtype: DType, rng: random.Random, draws: int) -> list[int | str]:
    """Preserve nonfinite values and negative zero as JSON tokens. Interior draws are exactly representable."""
    if dtype==dtypes.bool: return [0,1]
    if dtypes.is_int(dtype):
        edges = sorted({dtype.min,dtype.max,0,1,max(dtype.min,-1)})
        lo,hi = max(-1000,dtype.min),min(1000,dtype.max)
    elif dtypes.is_float(dtype) and dtype.fmt:
        limit = min(1000,1<<(dtypes.finfo(dtype)[1]+1))
        edges,lo,hi = ["nan","-inf","inf","-0.0",0],-limit,limit
    else: raise ValueError(f"Unsupported host dtype {dtype}")
    return edges+[rng.randint(lo,hi) for _ in range(draws)]


def values(dtype: DType, rng: random.Random) -> list[Scalar]:
    xs = pool(dtype,rng,2)
    if dtype==dtypes.bool: return [bool(x) for x in xs]
    if dtypes.is_int(dtype): return [int(x) for x in xs]
    exp,mantissa = dtypes.finfo(dtype)
    # Largest finite normal number and first precision boundary of a binary IEEE format.
    finite = math.ldexp(2.0-2.0**-mantissa,(1<<(exp-1))-1)
    return [float(x) for x in xs]+[finite,-finite,float(1<<(mantissa+1)),1.,-1.]


def columns(types: tuple[DType,...], rng: random.Random) -> list[list[Scalar]]:
    """Aligned and rotated inputs include equal pairs and both operand orders at the edges."""
    pools = {dt:values(dt,rng) for dt in dict.fromkeys(types)}
    width = max(map(len,pools.values()))
    return [[pools[dt][(i+shift*slot)%len(pools[dt])] for shift in (0,1,-1) for i in range(width)] for slot,dt in enumerate(types)]
