"""Exercise access roles through symbolic cleanup, program metadata, rendering and execution."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

from access_lab import prepare, stage
from lanes_check import generation_lines
from run import run


def reuse() -> dict[str, Any]:
    lines = generation_lines()
    a, b = lines.pop("load"), lines.pop("store")
    groups = {"load": a, "store": b, "both": a & b, "pair": a | b, "prior_nine": (a | b) & set().union(*lines.values())}
    return {key: dict(sorted(Counter(f for f, _ in group).items())) for key, group in groups.items()}


def exercise() -> dict[str, Any]:
    import tinygrad
    from tinygrad import Device, Tensor, UOp, dtypes
    from tinygrad.codegen import full_rewrite_to_sink, linearize, linearize_cleanups, pm_add_loads
    from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo, graph_rewrite
    from tinygrad.uop.spec import spec_tensor, type_verify
    from tinygrad.uop.symbolic import pm_data_invalid, sym

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    fixed = Path.cwd().name != "handwritten"
    gate = UOp.variable("g", 0, 1).ne(0)
    alt = UOp.const(7, dtypes.int)
    a, b = (UOp.param(i, dtypes.int, 4) for i in range(2))
    i, j = a.index(0), b.index(0)
    raw = UOp(Ops.STORE, (i, i, gate))
    type_verify(raw, spec_tensor)
    lowered = pm_add_loads.rewrite(raw)
    assert lowered is not None and lowered.src == (i, i.load(), gate)
    info = ProgramInfo.from_sink(UOp.sink(lowered, i.store(j.load()), i.store(j.load())))
    assert info.ins == (0, 1) and info.outs == (0,)
    assert pm_add_loads.rewrite(lowered) is None or pm_add_loads.rewrite(lowered) is lowered
    bad_load = a.index(UOp.invalid()).load(b, gate)
    assert (spec_tensor.rewrite(bad_load) is True) != fixed
    assert pm_data_invalid.rewrite(bad_load) is (None if fixed else b)

    # Same address, different state, or just a common storage base.
    changed = a.after(i.store(alt)).index(0)
    for other in (j, a.index(1), changed):
        root = i.store(other.load())
        assert graph_rewrite(root, sym).op is Ops.STORE
    assert graph_rewrite(i.store(i.load()), sym).op is Ops.NOOP
    assert graph_rewrite(i.store(i.load(alt, gate)), sym).op is Ops.STORE
    assert graph_rewrite(i.store(i.load(), gate), sym).op is Ops.STORE

    # All three conditional forms must preserve the scalar destination.
    idx = UOp.param(3, dtypes.int, (4, 5)).index(0, 1)
    shapes = []
    for value in (gate.where(idx.load(), alt), gate.where(alt, idx.load()), gate.where(alt, UOp.invalid())):
        st = idx.store(value)
        type_verify(st, spec_tensor)
        out = graph_rewrite(st, sym)
        assert out.shape == (() if fixed else (5,))
        shapes.append(out.shape)
    volatile = UOp.param(2, dtypes.int, 4, volatile=True).index(0)
    live = []
    for value in (volatile.load(), gate.where(volatile.load(), alt), gate.where(alt, volatile.load())):
        out = graph_rewrite(volatile.store(value), sym)
        live.append(volatile.load() in out.toposort())
    assert live == [fixed] * 3
    report = {"ins": info.ins, "outs": info.outs, "fallback_rejected": fixed, "volatile_load_retained": live,
              "conditional_store_shapes": shapes}

    # Render ordinary host storage with the volatile flag. No device I/O is involved.
    renderer = Device[Device.DEFAULT].renderer
    if type(renderer).__name__ == "CPULLVMRenderer":
        for name, addr in (("volatile", volatile), ("ordinary", i)):
            sink = UOp.sink(addr.store(addr.load()), j.store(7), arg=KernelInfo(opts_to_apply=()))
            lines = linearize_cleanups(linearize(full_rewrite_to_sink(sink, renderer)))
            ir = renderer.render(lines)
            ops = [u.op.name for u in lines if u.op in (Ops.LOAD, Ops.STORE)]
            expected = fixed and name == "volatile"
            assert ops == (["LOAD", "STORE", "STORE"] if expected else ["STORE"])
            assert ("load volatile " in ir) == ("store volatile " in ir) == expected
            report[name + "_llvm"] = {"accesses": ops, "volatile": [s.strip() for s in ir.splitlines() if "volatile " in s]}

    def conditional(dst: UOp) -> UOp:
        r = UOp.range(4, 0)
        dst_ij = dst.index(r, 1)
        return dst_ij.store((r < 2).where(alt, dst_ij.load())).end(r).sink(arg=KernelInfo(opts_to_apply=()))

    def gated(dst: UOp, src: UOp) -> UOp:
        r = UOp.range(6, 0)
        x = src.index(r.valid(r < 3)).load()
        return dst.index(r.valid(r < 5)).store(x).end(r).sink(arg=KernelInfo(opts_to_apply=()))

    dst = Tensor.zeros(4, 5, dtype=dtypes.int).contiguous().realize()
    rows = Tensor.custom_kernel(dst, fxn=conditional)[0].tolist()
    assert rows == [[7 if c == 1 and r < 2 else 0 for c in range(5)] for r in range(4)]
    result = Tensor.custom_kernel(Tensor([-1]*6).realize(), Tensor([10, 11, 12, 13, 14, 15]).realize(), fxn=gated)[0].tolist()
    assert result == [10, 11, 12, 0, 0, -1], result
    return {**report, "conditional": rows, "gated": result}


if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 with assertions")
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(exercise()))
    else:
        from windows_lab import prepare_all
        from lanes_lab import stage as lanes
        from casts_lab import stage as casts
        cli = argparse.ArgumentParser()
        cli.add_argument("repo", type=Path)
        cli.add_argument("--save", type=Path, required=True)
        args = cli.parse_args()
        results = {"generation": reuse()}
        with TemporaryDirectory() as tmp:
            trees = prepare(args.repo.resolve(), Path(tmp))
            joint = trees["joint"] = prepare_all(args.repo.resolve(), Path(tmp))
            for install in (lanes, casts, stage):
                install(joint)
            for dev in ("PYTHON", "CPU:LLVM"):
                results[dev] = {k: run(tree, "access_check.py", "--worker", dev=dev) for k, tree in trees.items()}
                results[dev]["conversions"] = run(joint, "casts_check.py", "--worker", dev=dev)
                mode = "--native" if dev == "CPU:LLVM" else "--python"
                results[dev]["first_seven"] = run(joint, "lanes_check.py", mode, dev=dev)
                print(dev, "passed", flush=True)
        args.save.write_text(json.dumps(results, indent=2) + "\n")
