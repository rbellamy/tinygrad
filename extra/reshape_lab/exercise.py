"""Run one experiment in a fresh interpreter. Launched by run.py."""
from __future__ import annotations

import hashlib
import itertools
import shutil
import subprocess
import tempfile
import json
import math
from pathlib import Path
import struct
import sys
from types import FrameType
from typing import Any

from tinygrad import Tensor, Device
from tinygrad.uop import Ops
from tinygrad.uop.ops import UOp, graph_rewrite, shape_to_shape_arg
from tinygrad.uop.uir import parse_uir, render_uir
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.spec import spec_tensor, type_verify
from tinygrad.uop.upat import _get_code

SOURCE = "%x = [1 2 3 4 5 6]"
CHAIN = SOURCE + "\n%a = reshape %x [2 3]\n%b = reshape %a [3 2]"
MODE = sys.argv[1]
if MODE != "baseline":
    from tinygrad.uop import reshape_generated as gen

def raw(x: UOp, *s: Any) -> UOp:
    return UOp(Ops.RESHAPE, (x, shape_to_shape_arg(s)))

def result_of(f) -> str:
    try:
        f()
    except ValueError:
        return "ValueError"
    return "accepted"

def trace_tensor() -> dict[str, Any]:
    """No manual graph rewriting inside this experiment."""
    assert Device.DEFAULT in ("PYTHON", "CPU")
    x = Tensor([1, 2, 3, 4, 5, 6]).realize()
    calls: dict[str, int] = {}
    events: list[dict[str, Any]] = []
    stage = "build"

    def observe(frame: FrameType, event: str, result: Any) -> None:
        if event != "return" or not frame.f_code.co_filename.endswith("/reshape_generated.py"):
            return
        fn = frame.f_code.co_name
        if fn.startswith("<"):
            return
        key = stage + "." + fn
        calls[key] = calls.get(key, 0) + 1
        if not fn.startswith("rewrite_") or result is None:
            return
        trace = []
        caller = frame.f_back
        while caller:
            where = caller.f_code.co_name
            if where == "graph_rewrite":
                where += "(" + str(caller.f_locals.get("name")) + ")"
            if where not in ("__wrapper", "_wrapper", "<module>"):
                trace.append(where)
            caller = caller.f_back
        events.append({"rule":fn, "stage":stage, "stack":trace[::-1],
                       "before":render_uir(frame.f_locals["root"], color=False),
                       "after":render_uir(result, color=False)})

    sys.setprofile(observe)
    try:
        view = x.reshape(2, 3).reshape(3, 2)
        out = (view + 10).contiguous()
        stage = "export"
        fn, bindings = out.export()
        stage = "compile"
        linear = Tensor.compile(fn)
        stage = "run"
        Tensor.run(linear, bindings)
    finally:
        sys.setprofile(None)

    actual = out.tolist()
    assert actual == [[11, 12], [13, 14], [15, 16]]
    pairs = view.tolist()
    assert pairs == [[1, 2], [3, 4], [5, 6]] and x.dtype == view.dtype
    programs = [u for u in linear.toposort(enter_calls=True) if u.op is Ops.PROGRAM]
    assert programs and linear.op is Ops.LINEAR
    instructions = next(a for a in programs[0].src if a.op is Ops.LINEAR)
    text = render_uir(instructions, color=False)
    assert any(u.op is Ops.ADD for u in instructions.src)
    if MODE != "baseline":
        assert (calls.get("build.infer_shape", 0) or calls.get("build.infer_node", 0)) and calls.get("compile.structure", 0)
        assert gen.preserves(struct.pack("<6i", *x.tolist()), struct.pack("<6i", *itertools.chain.from_iterable(pairs)))
        assert not gen.preserves(bytes([1,2,3,4]), bytes([1,3,2,4]))
    if MODE == "generated":
        assert any(e["rule"] == "rewrite_compose" and e["stage"] == "compile" and
                   "compiled_match" in e["stack"] for e in events), events
    if MODE == "disabled":
        assert not any(e["rule"] == "rewrite_compose" for e in events)
    native: dict[str, Any] = {}
    if Device.DEFAULT == "CPU":
        binary = next(a.arg for a in programs[0].src if a.op is Ops.BINARY)
        native = {"llvm":next(a.arg for a in programs[0].src if a.op is Ops.SOURCE),
                  "object_bytes":len(binary), "object_sha256":hashlib.sha256(binary).hexdigest()}
        if shutil.which("objdump"):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "kernel.o").write_bytes(binary)
                dis = subprocess.run(["objdump", "-d", "-Mintel", "kernel.o"], cwd=tmp,
                                     capture_output=True, text=True)
                if not dis.returncode:
                    native["assembly"] = dis.stdout.strip()
    return {"native":native, "device":Device.DEFAULT, "input":x.tolist(), "export":render_uir(fn, color=False),
            "output":actual, "reshape_values":pairs, "calls":calls, "events":events,
            "programs":len(programs), "instructions":text}

def test_graphs() -> dict[str, Any]:
    b = parse_uir(CHAIN)
    a, x = b.src[0], b.src[0].src[0]
    assert b is parse_uir(render_uir(b, color=False))
    assert b is x.reshape(2, 3).reshape(3, 2)
    type_verify(b, spec_tensor)
    assert (x.shape, a.shape, b.shape) == ((6,), (2,3), (3,2)) and x.dtype == a.dtype == b.dtype
    assert graph_rewrite(raw(x, 6), mop_cleanup) is x
    merged, shared = graph_rewrite(UOp.sink(b, a), mop_cleanup).src
    assert shared is a
    assert merged.src[0] is (a if MODE == "disabled" else x)
    assert merged.shape == (3,2)
    bad = parse_uir(CHAIN.replace("[2 3]", "[2 4]"))
    type_verify(bad, spec_tensor)
    bad_local = result_of(lambda: mop_cleanup.rewrite(bad))
    bad_full = result_of(lambda: graph_rewrite(bad, mop_cleanup))
    assert bad_full == "ValueError"
    assert bad_local == ("accepted" if MODE == "baseline" else "ValueError")
    for src in ((x,), (x,UOp.const(1.5)), (x,UOp.const(2),UOp.const(3))):
        assert spec_tensor.rewrite(UOp(Ops.RESHAPE, src)) is not True
    assert spec_tensor.rewrite(raw(x, 2, 4)) is True
    assert result_of(lambda: raw(x, -2, -3).shape) == "ValueError"
    assert raw(UOp.const(1)).shape == ()
    assert raw(x, 1, 6, 1).shape == (1,6,1)
    # A zero-length tensor is an expand of a scalar with a zero-sized axis.
    empty = UOp(Ops.EXPAND, (UOp.const(1), shape_to_shape_arg((0,))))
    assert empty.shape == (0,) and raw(empty, 2, 0, 3).shape == (2, 0, 3)
    assert result_of(lambda: raw(empty).shape) == "ValueError"
    p = parse_uir(CHAIN + "\n%p = permute %b [1 0]")
    assert p.marg == (1,0) and p.arg is None and p.src[1].op is Ops.STACK and p.shape == (2,3)

    n = UOp.variable("n", 1, 8)
    uncertain = raw(x, n)
    assert uncertain.shape == (n,)
    impossible = result_of(lambda: raw(x, n+10).shape)
    assert impossible == "ValueError"
    nested = raw(uncertain, 3, 2)
    simplified = graph_rewrite(nested, mop_cleanup)
    kept_unknown = simplified.src[0] is uncertain
    assert kept_unknown == (MODE != "baseline")
    if MODE != "baseline":
        assert gen.proven((n,2), (2,n))
        assert not gen.proven((6,), (n,))
        assert not gen.proven((6,), (n+10,))
        m = UOp.variable("m", -1, 8)
        assert raw(x, m).shape == (m,) and not gen.proven((6,), (m,))

    # Independent oracle. Includes zero extents, rank zero, and singleton dimensions.
    count = legal = 0
    for base in (x, empty, UOp.const(1)):
        for rank in range(5):
            for s in itertools.product(range(5), repeat=rank):
                u = raw(base, *s)
                expected = math.prod(base.shape) == math.prod(s)
                try:
                    shape = u.shape
                except ValueError:
                    assert not expected, (base.shape, s)
                else:
                    assert expected and shape == s and u.dtype == base.dtype, (base.shape, s)
                    legal += 1
                count += 1
    report = {"shared_branch_preserved":shared is a, "chain_after":render_uir(merged, color=False),
              "bad_inner_root_only":bad_local, "bad_inner_traversal":bad_full,
              "unknown_preserved":kept_unknown, "shapes_checked":count, "legal":legal}
    if MODE == "generated":
        compiled = _get_code(gen.pattern_compose, False)
        assert compiled is not None
        report["matcher"] = compiled[0].split("\n", 1)[1]
        report["bindings"] = {k:str(v) for k,v in compiled[1].items()}
    return report

def main() -> None:
    if not __debug__:
        raise RuntimeError("Run tests with assertions enabled")
    import tinygrad
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    if MODE == "restricted":
        x = parse_uir(SOURCE)
        assert raw(x, 6).shape == (6,)
        assert result_of(lambda: raw(x, 2, 3).shape) == "ValueError"
        print(json.dumps({"[6]":"accepted", "[2,3]":"rejected"}))
    else:
        # Trace first so earlier graph exercises cannot warm the scheduler or the matcher.
        print(json.dumps({"tensor":trace_tensor(), "graphs":test_graphs()}))

if __name__ == "__main__":
    main()
