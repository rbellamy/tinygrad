"""Post-unmasking tests of the unmodified investigator. Keep this separate from the blind score."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np
from tinygrad import Context, UOp, dtypes
from tinygrad.codegen.multi import multi_pm
from tinygrad.uop.ops import Ops, UPat
from extra.uop_spec_lab.investigate import Case, Trial, investigate, read_uir

HERE = Path(__file__).resolve().parent


def two_ranks(root: UOp) -> str:
    """A deliberately narrow NumPy reference for the one-element-per-rank sum fixture."""
    # Elements of this array are the two rank-local values. The device axis cannot be confused
    # with local tensor axes because this fixture has exactly one scalar on each rank.
    def ref(u: UOp) -> np.ndarray:
        if u.op is Ops.PARAM:
            assert u.arg.slot == 0 and u.dtype == dtypes.half and u.shape == (1,) and len(u.device) == 2
            return np.asarray([2048, 1], dtype=np.float16)
        x = ref(u.src[0])
        if u.op is Ops.CAST: return x.astype({dtypes.half:np.float16, dtypes.int:np.int32}[u.dtype])
        if u.op is Ops.UNSHARD:
            assert u.arg == (0,) and u.shape == (2,)
            return x
        if u.op is Ops.RESHAPE:
            assert u.shape == () and u.src[0].shape == (1,)
            return x
        if u.op in (Ops.REDUCE,Ops.ALLREDUCE):
            assert u.arg[0] is Ops.ADD and x.shape == (2,)
            return np.asarray(np.sum(x,dtype=x.dtype))
        raise ValueError(f"Unsupported operator {u.op.name}")
    result = ref(root)
    assert result.shape == () and result.dtype == np.int32
    return str(result.item())


def describe(t: Trial) -> dict[str,Any]:
    assert t.after and not t.error and not t.before.errors and not t.after.errors
    return dict(bottom_up=t.bottom_up, fired=t.fired, flags=t.flags, root_dtype=[t.before.dtype,t.after.dtype],
                shape=[t.before.shape,t.after.shape], reference=[t.before.oracle,t.after.oracle], result=t.after.uir)


def main() -> None:
    inputs = json.loads((HERE/"manual-CPU.json").read_text())["raw"]
    supplied = {}
    for fixture in inputs:
        r = investigate(read_uir(fixture["uir"]))
        b = r.trials[0].before
        supplied[fixture["name"]] = dict(trials=len(r.trials),tensor_error=b.tensor_error,shape_error=b.shape_error,
                                         flags=[f for t in r.trials for f in t.flags], errors=[t.error for t in r.trials if t.error])
    source = next(row["uir"] for row in inputs if row["name"] == "pre-multi")
    rows = []
    for cast in (0,1):
        for reference in (False,True):
            probe = Case("two-ranks",read_uir(source),("multi",),two_ranks if reference else None)
            with Context(ALLREDUCE_CAST=cast):
                report = investigate(UPat(Ops.REDUCE), cases=[probe], passes={"multi":multi_pm})
            trials = [describe(t) for t in report.trials]
            rows.append(dict(cast=cast, with_reference=reference, trials=trials))
    print(json.dumps(dict(supplied=supplied,input=source,explicit_matcher=rows),indent=2))


if __name__ == "__main__": main()
