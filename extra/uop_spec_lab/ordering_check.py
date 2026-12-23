"""Exercise inlining on two runtimes and synchronization through two offline GPU renderers."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

from lanes_check import generation_lines
from ordering_lab import prepare, stage
from run import run


def reuse() -> dict[str, Any]:
    lines = generation_lines()
    a, b = lines.pop("after"), lines.pop("barrier")
    groups = {"after": a, "barrier": b, "both": a & b, "pair": a | b, "prior_eleven": (a | b) & set().union(*lines.values())}
    return {key: dict(sorted(Counter(f for f, _ in group).items())) for key, group in groups.items()}


def exercise() -> dict[str, Any]:
    import tinygrad
    from tinygrad import Tensor, UOp, dtypes
    from tinygrad.codegen import full_rewrite_to_sink, linearize, linearize_cleanups, pm_implicit_barriers
    from tinygrad.codegen.prepare import pm_inline_calls
    from tinygrad.dtype import AddrSpace
    from tinygrad.helpers import Target
    from tinygrad.renderer.llvmir import AMDLLVMRenderer
    from tinygrad.renderer.ptx import PTXRenderer
    from tinygrad.uop.ops import AxisType, KernelInfo, Ops, graph_rewrite
    from tinygrad.uop.spec import spec_tensor, type_verify

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    stock = Path.cwd().name == "handwritten"
    slots = [UOp.param(i, dtypes.int, 4) for i in range(3)]
    x, y, z = slots
    first, second, third = x.store(7), y.store(5), z.store(3)
    root = x.after(UOp.sink(first), second, third)
    type_verify(root, spec_tensor)
    after = graph_rewrite(root, pm_inline_calls)
    assert after.src == ((x, first) if stock else (x, first, second, third))
    # Two matching stores are ambiguous. The pass has no proof for either.
    ambiguous = x.after(UOp.sink(first, x.store(8)), second)
    assert graph_rewrite(ambiguous, pm_inline_calls) is ambiguous
    writes = {}
    for grouped in (False, True):
        a, b = Tensor([0]).realize().uop, Tensor([0]).realize()
        st = a.store(7)
        value = a.after(UOp.sink(st) if grouped else st, b.uop.store(5))
        observed = [(Tensor(value) + 0).tolist(), b.tolist()]
        assert observed == [[7], [0 if grouped and stock else 5]], observed
        writes["sink" if grouped else "direct"] = observed

    def kernel_case(raw: str, end: str) -> UOp:
        def kernel(c: UOp, a: UOp) -> UOp:
            lane = UOp.range(4, 0, AxisType.LOCAL)
            t = UOp.range(3, 1)
            tmp = UOp.placeholder((4,), dtypes.float, slot=0, addrspace=AddrSpace.LOCAL)
            write = tmp[lane].store(a[t, lane] if end else a[lane])
            if raw != "plain":
                write = write.barrier(arg="system" if raw == "system" else None)
            v = tmp.after(write)[(lane + 1) % 4]
            store = c[lane].store(c.after(t)[lane] + v if end else v)
            if end:
                if end != "plain":
                    store = store.barrier(arg="system" if end == "system" else None)
                store = store.end(t)
            return store.end(lane).sink(arg=KernelInfo(opts_to_apply=()))
        tensor = Tensor.custom_kernel(Tensor.empty(4), Tensor.empty((3, 4) if end else (4,)), fxn=kernel)[0]
        return tensor.schedule_linear().src[-1].src[0]

    rendered: dict[str, dict[str, list[str]]] = {}
    for renderer, group, fence in ((PTXRenderer(Target("CUDA", arch="sm_80")), "bar.sync\t0;", "membar.sys;"),
                                   (AMDLLVMRenderer(Target("AMD", arch="gfx1100")), "tail call void @llvm.amdgcn.s.barrier()", "fence seq_cst")):
        rows = rendered[type(renderer).__name__] = {}
        for raw in ("plain", "group", "system"):
            for end in ("", "plain", "group", "system"):
                sink = full_rewrite_to_sink(kernel_case(raw, end), renderer)
                lines = linearize_cleanups(linearize(sink))
                expected: list[str | None] = []
                for mode in (raw, end):
                    if mode == "system":
                        expected.append("system")
                    if mode and not (stock and mode == "system"):
                        expected.append(None)
                scopes = [x.arg for x in lines if x.op is Ops.BARRIER]
                assert scopes == expected, (raw, end, scopes, expected)
                ins = [s.strip() for s in renderer.render(lines).splitlines() if s.strip() in (group, fence)]
                assert ins == [group if arg is None else fence for arg in expected], ins
                rows[f"{raw}/{end or 'straight'}"] = ins

    # A separate synchronized dependency cannot hide an unprotected one.
    buf = UOp.placeholder((4,), dtypes.int, slot=4, addrspace=AddrSpace.LOCAL)
    a0, a1 = buf.index(0).store(1), buf.index(1).store(2)
    for deps in ((a0.barrier(), a1), (a1, a0.barrier()), (a0.barrier(), a0)):
        before = buf.after(*deps)
        out = graph_rewrite(before, pm_implicit_barriers)
        assert out is buf.after(UOp(Ops.BARRIER, deps))
        assert graph_rewrite(out, pm_implicit_barriers) is out
    return {"writes": writes, "retained_stores": len(after.src)-1, "rendered": rendered}


if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 with assertions")
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(exercise()))
    else:
        from windows_lab import prepare_all
        from lanes_lab import stage as lanes
        from casts_lab import stage as casts
        from access_lab import stage as access
        cli = argparse.ArgumentParser()
        cli.add_argument("repo", type=Path)
        cli.add_argument("--save", type=Path, required=True)
        args = cli.parse_args()
        results: dict[str, Any] = {"generation": reuse()}
        with TemporaryDirectory() as tmp:
            trees = prepare(args.repo.resolve(), Path(tmp))
            joint = trees["joint"] = prepare_all(args.repo.resolve(), Path(tmp))
            for install in (lanes, casts, access, stage):
                install(joint)
            for dev in ("PYTHON", "CPU:LLVM"):
                rows = results[dev] = {k: run(tree, "ordering_check.py", "--worker", dev=dev) for k, tree in trees.items()}
                assert rows["fixed"] == rows["generated"] == rows["joint"]
                rows["access"] = run(joint, "access_check.py", "--worker", dev=dev)
                print(dev, "passed", flush=True)
        args.save.write_text(json.dumps(results, indent=2) + "\n")
