"""One controlled alignment opportunity. Import a separately patched file, leaving the checkout untouched."""
from __future__ import annotations
from hashlib import sha256
import importlib.util, json, sys
from time import perf_counter_ns as now
from unittest.mock import patch
from typing import Callable
import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.uop.ops import KernelInfo, Ops
from tinygrad.renderer import Renderer
import tinygrad.codegen as cg
from cases import execute, validate


def choose(out: UOp, x: UOp) -> UOp:
    n = out.shape[0] // 4
    r = UOp.range(n, 0)
    start = (r < n//2).where(4*r, (2*n-1-r)*4)
    stores = [out.index(r*4+i).store(x.index(start+i)) for i in range(4)]
    return UOp.group(*stores).end(r).sink(arg=KernelInfo("choose",opts_to_apply=()))


def lanes(fold: Callable, offset: int, volatile: bool = False, mask: bool = False) -> list[int]:
    buf = UOp.param(0, dtypes.float, 512, volatile=volatile)
    r = UOp.range(32, 0)
    start = (r < 16).where(4*r, (63-r)*4+offset)
    indices = [start]+[start+i for i in range(1,4)]
    reads = [buf.index(i.valid(r < 27) if mask else i).load() for i in indices]
    renderer: Renderer = Device["CPU"].renderer
    nodes = fold(UOp.sink(*reads),renderer).toposort()
    return [u.src[0].src[2].val if u.src[0].op is Ops.SHRINK else 1 for u in nodes if u.op is Ops.LOAD]


def compile_one(x: Tensor, expected: np.ndarray, fold: Callable):
    y = Tensor.custom_kernel(Tensor.empty(expected.size, device="CPU"), x, fxn=choose)[0]
    fn, ext = y.export()
    cg.to_program_cache.clear()
    with patch.object(cg,"memory_coalescing",fold):
        linear = Tensor.compile(fn)
    p, = cg.to_program_cache.values()
    src, binary = p.src[-2].arg, p.src[-1].arg
    loads = [line.strip() for line in src.splitlines() if " = load float," in line or " = load <4 x float>," in line]
    info = dict(loads=loads, bytes=len(binary), binary_sha256=sha256(binary).hexdigest())
    linked = Tensor.link(linear,ext)
    def launch() -> None: execute(linked,ext)
    launch()
    validate("exact",y,expected)
    return info,launch


def trial(n: int, candidate: Callable) -> dict:
    data = np.arange(8*n,dtype=np.float32)
    r = np.arange(n)
    expected = data.reshape(-1,4)[np.where(r < n//2,r,2*n-1-r)].reshape(-1)
    x = Tensor(data,device="CPU").realize()
    info, runners = {}, {}
    for name,fold in (("stock",cg.memory_coalescing),("proof",candidate)):
        info[name], runners[name] = compile_one(x,expected,fold)
    assert len(info["stock"]["loads"]) == 4 and len(info["proof"]["loads"]) == 1
    assert "<4 x float>" in info["proof"]["loads"][0]
    observations = []
    count = max(4, min(100, 4194304//n))
    for block in range(32):
        times = {}
        for name in (("stock","proof") if block%2 == 0 else ("proof","stock")):
            run = runners[name]
            run()
            start = now()
            for _ in range(count): run()
            times[name] = (now()-start)/count/1000
        observations.append([times["stock"],times["proof"]])
    a, b = np.array(observations).T
    change = (b/a-1)*100
    ix = np.random.default_rng(1123).integers(len(a),size=(10000,len(a)))
    lo,hi = np.percentile(np.median(change[ix],axis=1),[2.5,97.5])
    return dict(info=info, repeats=count, pairs_us=observations, stock_us=np.median(a), proof_us=np.median(b),
                change_pct=np.median(change), low=lo, high=hi)


def offline(fold: Callable) -> dict[str,list[str]]:
    from tinygrad.helpers import Target
    from tinygrad.renderer.ptx import PTXRenderer
    from tinygrad.renderer.llvmir import AMDLLVMRenderer
    tensor = Tensor.custom_kernel(Tensor.empty(16384), Tensor.empty(32768), fxn=choose)[0]
    ast = tensor.schedule_linear().src[-1].src[0]
    loads = {}
    for ren in (PTXRenderer(Target("CUDA", arch="sm_80")), AMDLLVMRenderer(Target("AMD", arch="gfx1100"))):
        with patch.object(cg, "memory_coalescing", fold):
            sink = cg.full_rewrite_to_sink(ast, ren)
        src = ren.render(cg.linearize_cleanups(cg.linearize(sink)))
        loads[ren.target.device] = [s.strip() for s in src.splitlines() if "ld.global." in s or " = load " in s]
    return loads


def coverage(fold: Callable) -> dict[str, list[bool]]:
    from cases import CASES, example
    changed: dict[str, list[bool]] = {}
    stock = cg.memory_coalescing
    for name in CASES:
        out, _ = example(name,0)
        fn, _ = out.export()
        cg.to_program_cache.clear()
        cg.schedule_cache.clear()
        changed[name] = []
        def compare(sink: UOp, ren: Renderer) -> UOp:
            before = stock(sink,ren)
            after = fold(sink,ren)
            changed[name].append(before.key != after.key)
            return before
        with patch.object(cg,"memory_coalescing",compare):
            Tensor.compile(fn)
        assert len(changed[name]) == len(cg.to_program_cache) > 0
    return changed


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("alternative", sys.argv[1])
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    candidate = mod.memory_coalescing
    if "--offline" in sys.argv:
        a, b = offline(cg.memory_coalescing), offline(candidate)
        assert all(len(a[k]) == 4 and len(b[k]) == 1 for k in ("CUDA","AMD"))
        assert "ld.global.v4.f32" in b["CUDA"][0] and "<4 x float>" in b["AMD"][0]
        print(json.dumps(dict(stock=a, proof=b, changed_per_kernel=coverage(candidate)),indent=2))
        sys.exit(0)
    controls = dict(aligned=lanes(candidate,0), half=lanes(candidate,2), unaligned=lanes(candidate,1),
                    volatile=lanes(candidate,0,volatile=True), masked=lanes(candidate,0,mask=True))
    assert controls == {"aligned":[4], "half":[2,2], "unaligned":[1]*4, "volatile":[1]*4, "masked":[1]*4}, controls
    print(json.dumps(dict(controls=controls, runs={n:trial(n,candidate) for n in (4096,65536,1048576)}), indent=2))
