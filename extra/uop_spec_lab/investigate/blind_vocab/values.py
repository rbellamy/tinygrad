"""Check all in-range conditional wins from the masked search and all manual wins with Python integer arithmetic."""
from __future__ import annotations
import itertools, json, operator
from collections import Counter
from collections.abc import Callable
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym
from .audit import FROZEN
from .manual import examples
from ..guards import Space
from ..vocabulary import ARMS, Vocabulary

BINARY: dict[Ops,Callable[[int,int],int]] = {
          Ops.ADD:operator.add,Ops.MUL:operator.mul,Ops.DIV:operator.floordiv,Ops.MOD:operator.mod,Ops.MAX:max,
          Ops.CMPLT:operator.lt,Ops.AND:operator.and_,Ops.OR:operator.or_,Ops.XOR:operator.xor}


def value(u: UOp, env: dict[UOp,int]) -> int:
    if u.op is Ops.PARAM: v = env[u]
    elif u.op is Ops.CONST: v = u.arg
    elif u.op is Ops.CAST: v = value(u.src[0],env)
    else:
        a,b = u.src
        v = BINARY[u.op](value(a,env),value(b,env))
    if u.dtype in dtypes.sints and not u.dtype.min<=v<=u.dtype.max: raise OverflowError
    return v


def check(u: UOp, i: int, counts: Counter[str]) -> None:
    out = PatternMatcher([sym.patterns[i]]).rewrite(u)
    assert out is not None and sym.rewrite(u) is out
    type_verify(out,spec_tensor)
    variables = [v for v in u.toposort() if v.op is Ops.PARAM]
    domains = [range(int(v.vmin),int(v.vmax)+1) for v in variables]
    assert all(domains)
    counts["graphs"] += 1
    overflow = 0
    for assignment in itertools.product(*domains):
        env = dict(zip(variables,assignment,strict=True))
        try: expected = value(u,env)
        except OverflowError:
            overflow += 1
            continue
        if value(out,env)!=expected: raise AssertionError((i,u,assignment))
        counts["defined"] += 1
    if overflow:
        counts["overflow_graphs"] += 1
        counts["undefined"] += overflow


def run() -> dict:
    data = json.loads((FROZEN/"holdout.json").read_text())["groups"]
    catalog = json.loads((FROZEN/"catalog.json").read_text())
    manual: Counter[str] = Counter()
    for i,_,u,_ in examples(): check(u,i,manual)
    guarded = {i for i,_,_,no in examples() if no is not None}
    seen: set[tuple[int,UOp]] = set()
    totals: Counter[str] = Counter()
    for arm in ARMS:
        vocab = Vocabulary(catalog,arm)
        for i in sorted(guarded):
            space = Space(sym.patterns[i][0],Ops.CMPLT,vocab)
            for name,r in data[f"{i}/CMPLT"]["runs"].items():
                if name.split("/")[0]!=arm: continue
                for point,_,ordered,_ in r["probes"]:
                    if ordered!="replace": continue
                    u = space.build(tuple(point))
                    if (i,u) not in seen:
                        check(u,i,totals)
                        seen.add((i,u))
    return dict(manual=manual,guarded_search=totals)


if __name__=="__main__": print(json.dumps(run(),indent=2))
