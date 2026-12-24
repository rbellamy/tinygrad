"""Independent public API, bit preservation and raw verifier checks. No lab imports."""
import json, operator, platform
from typing import Any, Callable
import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.uop.ops import Ops, exec_alu
from tinygrad.uop.spec import spec_tensor, type_verify

OPS = (("lt",np.less),("gt",np.greater),("eq",np.equal),("ne",np.not_equal),("le",np.less_equal),("ge",np.greater_equal))


def matrix() -> list[dict[str,Any]]:
    rows = []
    for dtype in (np.float32,np.float16,np.int32):
        data = np.array([-np.inf,-2.,-0.,0.,2.,np.inf,np.nan] if dtype!=np.int32 else [-2**31,-1,0,1,2**31-1],dtype=dtype)
        x = Tensor(data.copy(),device=Device.DEFAULT).realize()
        y = Tensor(data.copy(),device=Device.DEFAULT).realize()
        variants: list[tuple[str,Tensor,Tensor|int,np.ndarray,np.ndarray|int]] = [
            ("cross",x[:,None],y[None,:],data[:,None],data[None,:]),
            ("same",x,x,data,data),("equal_copy",x,y,data,data),("scalar",x,0,data,0)]
        for name,a,b,left,right in variants:
            for op,reference in OPS:
                expected = reference(left,right)
                cond = getattr(operator,op)
                got = cond(a,b).numpy()
                selected = cond(a,b).where(11,-5).numpy()
                assert got.dtype==np.bool_ and got.shape==selected.shape==expected.shape
                unordered = np.isnan(left) | np.isnan(right)
                wrong = got!=expected
                rows.append(dict(dtype=dtype.__name__,mode=name,op=op,lanes=got.size,unordered=int(unordered.sum()),
                                 wrong=int(wrong.sum()),wrong_ordered=int((wrong & ~unordered).sum()),
                                 wrong_selected=int((selected!=np.where(expected,11,-5)).sum())))
    return rows


def cmpne() -> dict[str,Any]:
    a = np.array([np.nan,1.,np.nan,-0.,np.inf,3.,3.],dtype=np.float32)
    b = np.array([1.,np.nan,np.nan,0.,np.inf,3.,2.],dtype=np.float32)
    x,y = [Tensor(t.copy(),device=Device.DEFAULT).realize() for t in (a,b)]
    normal,raw = x!=y,x.alu(Ops.CMPNE,y)
    return dict(expected=np.not_equal(a,b).tolist(),public_ops=[u.op.name for u in normal.uop.toposort()],
                raw_op=raw.uop.op.name,ordinary=normal.tolist(),raw=raw.tolist())


def selections() -> dict[str,Any]:
    mask = np.array([True,False,True,False])
    cond = Tensor(mask.copy(),device=Device.DEFAULT).realize()
    x = np.array([-0.,1.,np.inf,np.nan],dtype=np.float32)
    y = np.array([0.,-0.,np.nan,-np.inf],dtype=np.float32)
    a,b = [Tensor(v.copy(),device=Device.DEFAULT).realize() for v in (x,y)]
    rows = {"zero_branches":(cond.where(0.,-0.),np.where(mask,0.,-0.).astype(np.float32)),
            "special_values":(cond.where(a,b),np.where(mask,x,y)),
            "inverted":(cond.logical_not().where(b,a),np.where(mask,x,y)),
            "broadcast":(cond[:,None].where(a,b),np.where(mask[:,None],x,y)),
            "same_branch":(cond.where(a,a),x)}
    out = {}
    for label,(t,expected) in rows.items():
        v = t.numpy()
        assert expected.dtype==v.dtype and expected.shape==v.shape
        ok = (v.view(np.uint32)==expected.view(np.uint32)) | (np.isnan(v) & np.isnan(expected))
        out[label] = dict(lanes=v.size,wrong=int((~ok).sum()))
    return out


def status(fn: Callable[[],Any]) -> str:
    try: fn()
    except Exception as e: return type(e).__name__
    return "ok"


def arity() -> list[dict[str,Any]]:
    x = UOp.param(0,dtypes.bool,3)
    out = []
    for op in (Ops.CMPLT,Ops.CMPEQ,Ops.CMPNE,Ops.WHERE):
        for count in range(1,5):
            verified = status(lambda:type_verify(UOp(op,(x,)*count),spec_tensor))
            evaluated = status(lambda:exec_alu(op,dtypes.bool,[True]*count))
            out.append(dict(op=op.name,arity=count,verify=verified,evaluate=evaluated))
    return out


if __name__=="__main__":
    print(json.dumps(dict(device=Device.DEFAULT,python=platform.python_version(),numpy=np.__version__,
                          comparisons=matrix(),selection=selections(),arity=arity(),cmpne=cmpne()),indent=2))
