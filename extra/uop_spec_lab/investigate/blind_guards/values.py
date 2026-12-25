"""After disclosure, check each distinct ordered success on a guarded registration over its entire finite input box."""
from __future__ import annotations
import itertools, json, operator
from pathlib import Path
from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, PatternMatcher
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.symbolic import sym
from ..guards import Space

HERE = Path(__file__).resolve().parent
BINARY = {Ops.ADD:operator.add,Ops.MUL:operator.mul,Ops.DIV:operator.floordiv,Ops.MOD:operator.mod}


def value(u: UOp, env: dict[UOp,int]) -> int:
    # Deliberately bypass tinygrad's simplifier, range propagation and ALU evaluator.
    assert u.dtype==dtypes.weakint
    if u.op is Ops.PARAM: return env[u]
    if u.op is Ops.CONST:
        assert type(u.arg) is int
        return u.arg
    a,b = u.src
    return BINARY[u.op](value(a,env),value(b,env))


def check() -> dict[str,dict[str,int]]:
    groups = json.loads((HERE/"frozen/runs.json").read_text())["groups"]
    results = {}
    for key in json.loads((HERE/"audit.json").read_text())["conditional"]:
        i,op = key.split("/")
        space = Space(sym.patterns[int(i)][0],Ops[op])
        target = PatternMatcher([sym.patterns[int(i)]])
        points = {tuple(p) for run in groups[key]["runs"].values() for p,_,action,_ in run["probes"] if action=="replace"}
        count = 0
        for point in sorted(points):
            u = space.build(point)
            out = target.rewrite(u)
            assert out is not None and sym.rewrite(u) is out
            type_verify(out,spec_tensor)
            variables = [v for v in u.toposort() if v.op is Ops.PARAM]
            domains = [range(int(v.vmin),int(v.vmax)+1) for v in variables]
            assert all(domains)
            for assignment in itertools.product(*domains):
                env = dict(zip(variables,assignment,strict=True))
                if value(u,env)!=value(out,env): raise AssertionError((key,point,assignment))
                count += 1
        results[key] = dict(graphs=len(points),assignments=count)
    return results


if __name__=="__main__": print(json.dumps(check(),indent=2))
