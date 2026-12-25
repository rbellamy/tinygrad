"""Independent finite-domain Python integer checks on ordered wins. No tinygrad ALU evaluation."""
from __future__ import annotations
import itertools, json, operator
from collections import Counter
from collections.abc import Callable
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.spec import type_verify, spec_tensor
from .audit import FROZEN, POLICIES, RULES, groups
from .manual import cases, controls
from .run import matcher


def quot(a: int, b: int) -> int: return (-1 if (a<0)!=(b<0) else 1)*(abs(a)//abs(b))


BINARY: dict[Ops,Callable[[int,int],int]] = {
    Ops.ADD:operator.add,Ops.MUL:operator.mul,Ops.MAX:max,Ops.DIV:operator.floordiv,Ops.MOD:operator.mod,
    Ops.TRUNCDIV:quot,Ops.TRUNCMOD:lambda a,b:a-quot(a,b)*b,Ops.SHL:operator.lshift,Ops.SHR:operator.rshift,
    Ops.AND:operator.and_,Ops.OR:operator.or_,Ops.XOR:operator.xor,Ops.CMPEQ:operator.eq,Ops.CMPLT:operator.lt}


def evaluate(u: UOp, env: dict[UOp,int]) -> int:
    if u in env: return env[u]
    if u.op is Ops.CONST: return u.arg
    if u.op is Ops.CAST: v = evaluate(u.src[0],env)
    elif u.op is Ops.WHERE: v = evaluate(u.src[1 if evaluate(u.src[0],env) else 2],env)
    else:
        a,b = u.src
        v = BINARY[u.op](evaluate(a,env),evaluate(b,env))
    if u.dtype in dtypes.uints: v &= int(u.dtype.max)
    if u.dtype in dtypes.sints and not u.dtype.min<=v<=u.dtype.max: raise OverflowError(u)
    env[u] = v
    return v


def run() -> dict:
    pm,offset,_,ren = matcher()
    single = {i:PatternMatcher([pm.patterns[i+offset]]) for i in RULES}
    def check(i: int, u: UOp, ordered: bool, count: Counter[str]) -> None:
        out = single[i].rewrite(u,ren)
        assert out is not None and out.dtype==u.dtype
        if ordered: assert pm.rewrite(u,ren) is out
        type_verify(out,spec_tensor)
        params = [v for v in u.toposort() if v.op is Ops.PARAM]
        bounds = [range(int(v.vmin),int(v.vmax)+1) for v in params]
        assert all(bounds)
        count["graphs"] += 1
        for vs in itertools.product(*bounds):
            env = dict(zip(params,vs,strict=True))
            if evaluate(u,env)!=evaluate(out,env): raise AssertionError((i,u,out,vs))
            count["assignments"] += 1
    manual: Counter[str] = Counter()
    for i,_,u,_ in cases(): check(i,u,False,manual)
    for i,_,u in controls(): check(i,u,True,manual)
    seen: set[tuple[int,UOp]] = set()
    counts: dict[int,Counter[str]] = {i:Counter() for i in RULES}
    for method in POLICIES:
        for i,_,_,_,_,rows in groups(json.loads((FROZEN/f"{method}.json").read_text())):
            for p in rows:
                if p.ordered!="replace" or (i,p.u) in seen: continue
                seen.add((i,p.u))
                check(i,p.u,True,counts[i])
    return dict(manual=manual,search=counts,total=sum(counts.values(),Counter()))


if __name__=="__main__": print(json.dumps(run(),indent=2))
