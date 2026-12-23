"""Exercise staged EXPAND inference, checked composition, indexing and real tensor compilation."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any

from expand_lab import prepare_expand
from run import run, source_digest

def tensor_case(stock: bool) -> dict[str, Any]:
    from tinygrad import Tensor
    from tinygrad.uop.ops import Ops
    from tinygrad.uop.uir import render_uir
    x = Tensor([1, 2, 3]).realize()
    y = (x.expand(2, 3).expand(4, 2, 3) + 10).contiguous()
    fn, bindings = y.export()
    hits = 0
    def observe(frame, event, result):
        nonlocal hits
        if event == "return" and frame.f_code.co_name == "rewrite_compose" and result is not None:
            hits += 1
    sys.setprofile(observe)
    try:
        linear = Tensor.compile(fn)
    finally:
        sys.setprofile(None)
    Tensor.run(linear, bindings)
    assert y.tolist() == [[[11, 12, 13]] * 2] * 4
    assert hits == (0 if stock else 1), hits
    # Public expand can move axes. A leading singleton remains a real axis.
    assert x.expand(1, -1).tolist() == [[1, 2, 3]]
    assert x.reshape(3, 1).expand(None, 2).tolist() == [[1, 1], [2, 2], [3, 3]]
    assert x.expand(0, -1).shape == (0, 3)
    try:
        x.expand(4)
    except ValueError:
        pass
    else:
        raise AssertionError("incompatible public broadcast")
    programs = [u for u in linear.toposort(enter_calls=True) if u.op is Ops.PROGRAM]
    assert programs
    return {"data": y.tolist(), "compositions": hits, "export": render_uir(fn, color=False),
            "instructions": [render_uir(u, color=False) for p in programs for u in p.src if u.op is Ops.LINEAR],
            "objects": [hashlib.sha256(u.arg).hexdigest() for p in programs for u in p.src if u.op is Ops.BINARY],
            "sources": [hashlib.sha256(u.arg.encode()).hexdigest() for p in programs for u in p.src if u.op is Ops.SOURCE]}

def graph_cases(key: str) -> dict[str, Any]:
    from tinygrad import dtypes
    from tinygrad.codegen.indexing import apply_movement_op
    from tinygrad.uop.movement import mop_cleanup as pm
    from tinygrad.uop.ops import Ops, UOp, graph_rewrite, shape_to_shape_arg
    from tinygrad.uop.spec import spec_tensor
    from tinygrad.uop.upat import _get_code
    stock = key == "handwritten"
    generated = key in ("verified", "upat", "uop")
    if not stock:
        from tinygrad.uop import expand_generated as mod

    def view(x: UOp, prefix: tuple) -> UOp:
        return UOp(Ops.EXPAND, (x, shape_to_shape_arg(prefix)))

    results: Counter[str] = Counter()
    axes = [s for rank in range(3) for s in itertools.product(range(4), repeat=rank)]
    axes.extend([(-1,), (-2, -2), (2, -1)])
    bases = [UOp.const(9), UOp.param(800, dtypes.int, (3,)), UOp.param(801, dtypes.int, (2, 3)), UOp.param(802, dtypes.int, (0,))]
    for x in bases:
        source = x.shape
        for a, b in itertools.product(axes, repeat=2):
            prefix = b + a
            expected = prefix + source
            inner = view(x, a)
            outer = view(inner, b)
            valid = all(d >= 0 for d in prefix)
            try:
                y = pm.rewrite(outer)
                shape = outer.shape
            except ValueError:
                assert not stock and not valid, (a, b)
                assert "_expand_valid" not in outer.__dict__
                results["rejected"] += 1
                continue
            assert shape == expected
            if not valid:
                assert stock
                results["stock_negative_accepted"] += 1
                continue
            if stock:
                assert y is None
                y = outer
            else:
                assert y is view(x, prefix) and y.__dict__["_expand_valid"] is mod._PROVED
            assert y.shape == expected and y.dtype == x.dtype
            # Compare source index projection and shard-axis movement with two applications.
            indices = tuple(UOp.const(i+20) for i in range(len(expected)))
            mid = apply_movement_op(Ops.EXPAND, a + source, b, indices)
            direct = apply_movement_op(Ops.EXPAND, source, prefix, indices)
            assert direct == apply_movement_op(Ops.EXPAND, source, a, mid) == indices[len(prefix):]
            for axis in range(len(source)):
                shifted = outer._axis_after(inner._axis_after(axis, 2), 2)
                assert shifted == axis + len(prefix)
                if not stock:
                    assert y._axis_after(axis, 2) == shifted
            if generated:
                data = bytes(range(math.prod(source)))
                assert mod.preserves(data, (data * math.prod(a)) * math.prod(b), prefix)
                assert not mod.preserves(data, b"wrong", prefix)
            results["legal"] += 1
    x = bases[1]
    assert spec_tensor.rewrite(view(x, ())) is True
    for args in ((x,), (x, UOp.const(1.0)), (x, UOp.const(2), UOp.const(3))):
        malformed = UOp(Ops.EXPAND, args)
        assert spec_tensor.rewrite(malformed) is not True
        assert pm.rewrite(malformed) is None
    assert pm.rewrite(view(x, (1,))) is None
    assert pm.rewrite(view(x, ())) is (None if stock else x)
    a = view(x, (2, 3))
    b = view(a, (5,))
    y, kept = graph_rewrite(UOp.sink(b, a), pm).src
    assert kept is a and y is (b if stock else view(x, (5, 2, 3)))
    assert graph_rewrite(y, pm) is y
    n, m = UOp.variable("n_test", 1, 8), UOp.variable("m_test", -1, 8)
    dynamic = view(view(x, (n,)), (2,))
    assert pm.rewrite(dynamic) is (None if stock else view(x, (2, n)))
    unknown = view(x, (0, m))
    assert pm.rewrite(view(unknown, (2,))) is None
    assert pm.rewrite(view(a, (m,))) is None
    if not stock:
        assert unknown.__dict__["_expand_valid"] is mod._UNKNOWN
        # A guard must short-circuit before a later invalid prefix.
        late = view(unknown, (-1,))
        assert pm.rewrite(late) is None and "_shape" not in late.__dict__
        unknown.__dict__["_expand_valid"] = object()
        assert pm.rewrite(view(unknown, (3,))) is None
        del a.__dict__["_expand_valid"]
        assert pm.rewrite(b) is y and a.__dict__["_expand_valid"] is mod._PROVED
        assert pm.rewrite(view(view(a, (2,)), (n,))) is view(a, (n, 2))
        bad = view(x, (-1,))
        try:
            _ = bad.shape
        except ValueError:
            assert "_expand_valid" not in bad.__dict__
        else:
            raise AssertionError("negative prefix certified")
    matchers = []
    if generated:
        for p, f in (mod.TENSOR_RULE, *mod.MOVEMENT_RULES):
            assert hasattr(p, "lower_predicate") == (key != "upat")
            matchers.append(_get_code(p, False)[0].split("\n", 1)[1])
    return {"cases": sum(results.values()), **results, "matcher_sources": matchers, "shared_consumer": True,
            "dynamic_shape": True, "negative_policy": "accepted" if stock else "rejected"}

def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path)
    cli.add_argument("--save", type=Path, required=True)
    args = cli.parse_args()
    repo = args.repo.resolve()
    trace: dict[str, Any] = {"source_sha256": source_digest(repo)}
    with TemporaryDirectory() as tmp:
        trees = prepare_expand(repo, Path(tmp))
        for dev in ("PYTHON", "CPU:LLVM"):
            runs = {k: run(tree, "expand_check.py", "--worker", k, dev=dev) for k, tree in trees.items()}
            for k, record in runs.items():
                for field in ("data", "export", "instructions", "sources", "objects"):
                    assert record["tensor"][field] == runs["handwritten"]["tensor"][field], (dev, k, field)
                if dev == "CPU:LLVM":
                    assert record["tensor"]["objects"] and record["tensor"]["sources"]
            trace[dev] = runs
            print(dev, "passed", flush=True)
    assert trace["source_sha256"] == source_digest(repo)
    args.save.write_text(json.dumps(trace, indent=2) + "\n")

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    if sys.argv[1:2] == ["--worker"]:
        import tinygrad
        assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
        k = sys.argv[2]
        print(json.dumps({"tensor": tensor_case(k == "handwritten"), "graphs": graph_cases(k)}))
    else:
        main()
