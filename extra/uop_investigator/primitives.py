"""Try a native ALU graph for each unobserved operation, with a separate scalar reference."""
from __future__ import annotations
import argparse, json, math, operator, random
from pathlib import Path
from typing import Any, Callable

from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.codegen import prepare
from tinygrad.dtype import DType
from tinygrad.uop.ops import GroupOp, Ops, UPat
from tinygrad.uop.spec import spec_tensor, type_verify
from . import domains, fuzz

# Domain-specific obligations cannot be inferred from the operations under test.
BITS = {Ops.AND,Ops.OR,Ops.XOR}
REFERENCES: dict[Ops,Callable[...,domains.Scalar]] = {
    Ops.CMPLT:operator.lt, Ops.CMPEQ:operator.eq, Ops.CMPNE:operator.ne, Ops.WHERE:lambda cond,a,b:a if cond else b,
    Ops.AND:operator.and_, Ops.OR:operator.or_, Ops.XOR:operator.xor,
}


def encode(x: domains.Scalar) -> domains.Scalar | str:
    if isinstance(x,float):
        if not math.isfinite(x): return str(x)
        if x==0 and math.copysign(1,x)<0: return "-0.0"
    return x


def exercise(op: Ops, dt: DType, seed: int, save: Path | None = None) -> dict[str,Any]:
    types = domains.signature(op,dt)
    inputs = domains.columns(types,random.Random(f"{seed}/{op.name}/{dt.name}"))
    expected = [encode(REFERENCES[op](*lane)) for lane in zip(*inputs,strict=True)]
    target = fuzz.Probe("op",(op.name,),UPat(op),prepare.pm_views+prepare.earliest_rewrites,bottom_up=True)
    stages: list[dict[str,Any]] = []
    def capture(path: str, stage: str, src: UOp, dst: UOp) -> None:
        if not any(u.op is op for u in src.toposort()): return
        name = f"{path}-{dt.name}-{len(stages)}"
        fuzz.replay(target,src,dst,save,name)
        stages.append(dict(stage=stage,graph=name,retained=any(u.op is op for u in dst.toposort())))
    with Context(SCACHE=0,PARALLEL=0):
        args = [Tensor(v,dtype=t).realize() for v,t in zip(inputs,types,strict=True)]
        result = args[0].alu(op,*args[1:])
        if result.uop.op is not op or len(result.uop.src)!=len(types): raise ValueError("Wrong primitive or arity")
        type_verify(result.uop,spec_tensor)
        output = dtypes.bool if op in GroupOp.Comparison else dt
        if result.dtype!=output or result.shape!=(len(expected),): raise ValueError(f"Unexpected {result.dtype} {result.shape}")
        values = target.observe(op.name,result.tolist,capture)
    if not isinstance(values,list) or len(values)!=len(expected): raise ValueError("Unexpected readback shape")
    actual = [encode(x) for x in values]
    wrong = [i for i,(x,y) in enumerate(zip(expected,actual,strict=True)) if x!=y]
    return dict(op=op.name,dtype=dt.name,src=[t.name for t in types],output=output.name,lanes=len(actual),
                inputs=[[encode(x) for x in col] for col in inputs],expected=expected,actual=actual,wrong=wrong,stages=stages)


def fill_gaps(coverage: dict[str,Any], seed: int, save: Path | None = None) -> dict[str,Any]:
    prior = {name for name,hit in coverage["opcodes"].items() if hit["before"] or hit["after"]}
    gaps = [Ops[name] for name in coverage["opcodes"] if name not in prior]
    rows: list[dict[str,Any]] = []
    errors = []
    for op in sorted(gaps):
        if op not in REFERENCES:
            errors.append(dict(op=op.name,error="No independent reference"))
            continue
        for dt in domains.host_types():
            if op in BITS and dtypes.is_float(dt): continue
            try: rows.append(exercise(op,dt,seed,save))
            except Exception as exc: errors.append(dict(op=op.name,dtype=dt.name,error=f"{type(exc).__name__} {str(exc)[:240]}"))
    observed = {r["op"] for r in rows if r["stages"]}
    passed = [r for r in rows if r["stages"] and not r["wrong"]]
    return dict(initial=sorted(prior),requested=[op.name for op in sorted(gaps)],combined=sorted(prior|observed),
                unobserved=sorted({op.name for op in gaps}-observed),verified_lanes=sum(r["lanes"] for r in passed),
                attempts=len(rows)+len(errors),checked=len(passed),missing=sum(not r["stages"] for r in rows),
                mismatches=sum(len(r["wrong"]) for r in rows),errors=errors,rows=rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ops",nargs="+",choices=sorted(op.name for op in REFERENCES))
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--save",type=Path)
    args = p.parse_args()
    if args.save: args.save.mkdir()
    report = fill_gaps({"opcodes":{op:dict(before=0,after=0) for op in args.ops}},args.seed,args.save)
    if args.save:
        (args.save/"report.json").write_text(json.dumps(dict(device=Device.DEFAULT,seed=args.seed,**report),allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}))
    raise SystemExit(2 if report["errors"] or report["missing"] or report["unobserved"] else int(bool(report["mismatches"])))


if __name__=="__main__": main()
