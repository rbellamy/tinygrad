"""Exercise verification policy changes in memory and across processes, without running unchecked programs."""
from __future__ import annotations
from collections import Counter
import json, os, subprocess, sys, tempfile
from types import FrameType
from tinygrad import Tensor, UOp
from tinygrad.helpers import Context, srccache_get
import tinygrad.codegen as cg
import tinygrad.uop.spec as spec
from cases import example


def checked(fn: UOp) -> dict[str, int]:
    count: Counter[str] = Counter()
    def observe(frame: FrameType, event: str, arg: object):
        if event == "return" and frame.f_code is srccache_get.__code__ and frame.f_locals["table"] == "linear_cache" and arg is not None:
            count["linear_disk_hits"] += 1
        if event != "call": return
        if frame.f_code is spec.type_verify.__code__:
            pm = frame.f_locals["check_spec"]
            count["tensor" if pm is spec.spec_tensor else "program" if pm is spec.spec_program else "kernel_graph"] += 1
        if frame.f_code is spec.validate_index.__code__: count["index"] += 1
    sys.setprofile(observe)
    try:
        Tensor.compile(fn)
    finally:
        sys.setprofile(None)
    return dict(count)


def experiment(partition: bool) -> dict[str, dict[str, int]]:
    out, _ = example("map", 0)
    fn, _ = out.export()
    rows = {}
    for label, start, end in (("spec", (0,0), (1,0)), ("bounds", (1,0), (1,1))):
        for mode, cache in (("fresh", 1), ("schedule_hit", 1), ("program_only", 0), ("schedule_only", 1)):
            cg.schedule_cache.clear()
            cg.to_program_cache.clear()
            if mode != "fresh":
                with Context(SCACHE=cache, SPEC=start[0], CHECK_OOB=start[1]):
                    Tensor.compile(fn)
            if mode == "schedule_only":
                cg.to_program_cache.clear()
                for key in list(cg.schedule_cache):
                    if isinstance(key, tuple): del cg.schedule_cache[key]
            with Context(SCACHE=cache, SPEC=end[0], CHECK_OOB=end[1]):
                row = rows[label+"_"+mode] = checked(fn)
            if mode == "fresh": assert row["program"] and row["index"] and row["tensor"]
            if partition: assert row == rows[label+"_fresh"]
    return rows


def disk(partition: bool) -> dict[str, dict[str, int]]:
    rows = {}
    for label, weak, strong in (("spec","00","10"), ("bounds","10","11")):
        with tempfile.TemporaryDirectory() as tmp:
            for phase,setting in (("cold",weak),("upgrade",strong),("repeat",strong)):
                result = subprocess.check_output([sys.executable,__file__,"--worker",setting],
                    env={**os.environ,"CACHELEVEL":"2","CACHEDB":os.path.join(tmp,"cache.db")}, text=True)
                row = rows[label+"_"+phase] = json.loads(result)
                if phase == "cold": assert not row.get("linear_disk_hits")
                if phase == "upgrade" and partition: assert row.get("program") and row.get("index") and not row.get("linear_disk_hits")
                if phase == "repeat": assert row == {"linear_disk_hits":1}
    return rows


if __name__ == "__main__":
    if "--worker" in sys.argv:
        fn, _ = example("map",0)[0].export()
        cg.schedule_cache.clear()
        cg.to_program_cache.clear()
        with Context(SCACHE=2, SPEC=int(sys.argv[2][0]), CHECK_OOB=int(sys.argv[2][1])):
            print(json.dumps(checked(fn)))
    else:
        print(json.dumps((disk if "--disk" in sys.argv else experiment)("--expect-partition" in sys.argv), indent=2))
