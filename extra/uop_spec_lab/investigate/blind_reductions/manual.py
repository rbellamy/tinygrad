"""Independent probes for reduction semantics. No investigator imports or access to the sealed reports."""
from __future__ import annotations
import json, math, platform
from typing import Any, Callable
import numpy as np
from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.codegen.allreduce import handle_allreduce
from tinygrad.codegen.multi import multi_pm
from tinygrad.helpers import ALLREDUCE_CAST
from tinygrad.uop.ops import Ops, graph_rewrite
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.uir import render_uir, parse_uir

OPS = ("sum", "prod", "max")
DT = {"f16":dtypes.half, "f32":dtypes.float, "i32":dtypes.int}
DEVICE = Device.DEFAULT
PAIR = (DEVICE, DEVICE+":1")


def attempt(f: Callable[[], Any]) -> Any:
    try: return f()
    except Exception as exc: return {"error":type(exc).__name__, "detail":str(exc)[:160]}


def values(t: Tensor) -> dict[str, Any]:
    def clean(x: int | float) -> int | float | str:
        return x if math.isfinite(x) else str(x)
    # Explicitly gather on the tested backend. Tensor._buffer otherwise asks CPU to gather a tuple.
    a = t.to(DEVICE).numpy() if isinstance(t.device, tuple) else t.numpy()
    return dict(shape=list(t.shape), dtype=t.dtype.name, values=[clean(x) for x in a.flatten().tolist()])


def expected(a: np.ndarray, op: str, axis: Any, keep: bool = False) -> dict[str, Any]:
    # Explicit initial models this fork's identity_element for empty integer maxima.
    kw = {"initial":int(np.iinfo(np.int32).min)} if op=="max" else {"dtype":np.int32}
    result = np.asarray(getattr(np,op)(a,axis=axis,keepdims=keep,**kw))
    return dict(shape=list(result.shape), dtype="i32", values=result.flatten().tolist())


def ordinary() -> list[dict[str, Any]]:
    rows = []
    a = (np.arange(24,dtype=np.int32)%5-2).reshape((2,3,4))
    cases = [("nonadjacent",a,(2,0),True), ("negative",a,-1,False), ("all",a,None,False), ("empty_axes",a,(),False),
             ("unit",a[:1],0,False), ("empty_input",a[:0],0,False), ("empty_output",a[:0],2,False)]
    for op in OPS:
        for name,data,axis,keep in cases:
            x = Tensor(data.copy(),device=DEVICE)
            want = expected(data,op,axis,keep)
            got = attempt(lambda: values(getattr(x,op)(axis=axis, keepdim=keep)))
            rows.append(dict(name=name,op=op,expected=want,actual=got,equal=want==got))
        x = Tensor(a,device=DEVICE).realize()
        want = expected(a,op,(0,2))
        got = attempt(lambda: values(getattr(getattr(x,op)(axis=2),op)(axis=0)))
        rows.append(dict(name="nested",op=op,expected=want,actual=got,equal=want==got))
        for axis in (0,1):
            want = expected(a,op,axis)
            got = attempt(lambda: values(getattr(x.shard(PAIR,axis=0),op)(axis=axis)))
            rows.append(dict(name="across_shards" if axis==0 else "within_shards",op=op,expected=want,actual=got,equal=want==got))
    return rows


def numerical() -> list[dict[str, Any]]:
    rows = []
    for op,data in (("sum",[2048,1]),("sum",[2048,1,-2048,1]),("sum",[2048,-2048,1,1]),
                    ("sum",[1,2,3,4]),("prod",[41,51]),("prod",[41,51,1,1]),("prod",[2,3,1,2])):
        exact = sum(data) if op=="sum" else math.prod(data)
        for source,target in (("f16","i32"),("f16","f32"),("f32","i32")):
            local = Tensor(data,dtype=DT[source],device=DEVICE).realize()
            split = local.shard(PAIR,axis=0).realize()
            def one(x: Tensor, cast: int) -> Any:
                with Context(ALLREDUCE_CAST=cast):
                    return attempt(lambda: values(getattr(x,op)(dtype=DT[target])))
            rows.append(dict(op=op,input=data,source=source,requested=target,exact=exact,
                             local=one(local,1),cast_on=one(split,1),cast_off=one(split,0)))
    return rows


def limits() -> list[dict[str,Any]]:
    rows = []
    for dtype,data in ((dtypes.half,[65504,65504,-65504,-65504]),(dtypes.bfloat16,[256,1])):
        a = Tensor(data,dtype=dtype,device=DEVICE).realize()
        split = a.shard(PAIR,axis=0).realize()
        def result(x: Tensor, cast: int) -> Any:
            with Context(ALLREDUCE_CAST=cast):
                return attempt(lambda: values(x.sum(dtype=dtypes.float)))
        rows.append(dict(input=data,source=dtype.name,exact=sum(data),local=result(a,1),cast_on=result(split,1),cast_off=result(split,0)))
    return rows


def materialization() -> dict[str, Any]:
    x = Tensor([2048,1],dtype=dtypes.half,device=DEVICE).realize().shard(PAIR,axis=0).realize()
    return {"lazy":attempt(lambda:values(x.cast(dtypes.int).sum())),
            "materialized":attempt(lambda:values(x.cast(dtypes.int).realize().sum())),
            "explicit":attempt(lambda:values(x.sum(dtype=dtypes.int)))}


def raw() -> list[dict[str, Any]]:
    out = []
    def add(name: str, root: UOp) -> None:
        text = render_uir(root,False)
        assert parse_uir(text) is root
        out.append(dict(name=name,uir=text,verify=attempt(lambda:type_verify(root,spec_tensor)),shape=attempt(lambda:root.shape)))
    x = UOp.param(0,dtypes.int,4)
    for axes in (-1,0,1,2): add(f"axes/{axes}", UOp(Ops.REDUCE,(x,),arg=(Ops.ADD,axes)))
    add("invalid-op", UOp(Ops.REDUCE,(x,),arg=(Ops.SUB,1)))
    for src in (DEVICE,PAIR):
        buf = UOp.param(0,dtypes.int,4,device=src)
        red = UOp(Ops.ALLREDUCE,(buf,),arg=(Ops.ADD,PAIR))
        add("source/single" if isinstance(src,str) else "source/tuple", red)
        out[-1].update(helper=attempt(lambda:buf.allreduce(*red.arg) is red),lowered=attempt(lambda:handle_allreduce(buf,red) is not None))
    x = Tensor([2048,1],dtype=dtypes.half,device=DEVICE).realize().shard(PAIR,axis=0).realize()
    root = x.sum(dtype=dtypes.int).uop
    buf, = [u for u in root.toposort() if u.op is Ops.BUFFER]
    graph = root.substitute({buf:buf.param_like(0)})
    add("pre-multi",graph)
    for cast in (0,1):
        with Context(ALLREDUCE_CAST=cast):
            add(f"post-multi/{cast}",graph_rewrite(graph,multi_pm))
    return out


def duplicates() -> list[dict[str, Any]]:
    return [dict(op=op,size=n,axes=axis,actual=attempt(lambda: getattr(Tensor.ones(n,2,device=DEVICE),op)(axis).shape))
            for op in OPS for n in (1,3) for axis in ((0,0),(-2,0))]


if __name__ == "__main__":
    assert ALLREDUCE_CAST.value == 1
    print(json.dumps(dict(device=DEVICE, python=platform.python_version(), numpy=np.__version__, default_cast=ALLREDUCE_CAST.value,
                          ordinary=ordinary(), numeric=numerical(), limits=limits(), materialization=materialization(),
                          raw=raw(), duplicates=duplicates()),
                     allow_nan=False,indent=2))
