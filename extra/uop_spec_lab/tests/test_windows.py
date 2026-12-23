"""Specification mutations, independent shape/value oracles and integrated window rewrites."""
from __future__ import annotations

from importlib import import_module
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from generate import HERE, WINDOWS, generate
from run import run
from generated import pad_verified
from generated import shrink_verified
from windows_lab import prepare

class TestWindows(unittest.TestCase):
    def test_spec_drives_both_operations(self) -> None:
        for op in WINDOWS:
            src = (HERE / "spec" / f"{op.lower()}.tspec").read_text()
            def compile_spec(text: str) -> str:
                return generate(text, strategy="transitive", backend="verified")
            code = compile_spec(src)
            self.assertEqual(code, (HERE / "generated" / f"{op.lower()}_verified.py").read_text())
            self.assertNotIn("v_a:", code)
            disabled = compile_spec(src.split("orient ")[0])
            self.assertNotIn("rewrite_compose", disabled)
            bound = "o, x.shape, s" if op == "PAD" else "o, s, x.shape"
            for old, new in [
                ("fits("+bound+")", "fits(o, s, s)"),
                ("  requires all_nonnegative(x.shape)\n", ""), ("  requires all_nonnegative(o)\n", ""),
                ("  requires all_nonnegative(s)\n", ""), ("  requires fits("+bound+")\n", ""),
                ("shape = s", "shape = o"), ("(x, o, s)", "(x, s, o)"),
                ("add_offsets(a, b)", "add_offsets(a, a)"), ("add_offsets(a, b), s", "add_offsets(a, b), m"),
                (f"valid({op}(x, a, m)) and ", ""), ("o: Shape", "o: Axes")]:
                self.assertIn(old, src)
                with self.subTest(op=op, change=old), self.assertRaises(ValueError):
                    compile_spec(src.replace(old, new))

    def test_axis_bounds(self) -> None:
        for mod in (pad_verified, shrink_verified):
            for n, o, s in product(range(-1, 6), repeat=3):
                valid = min(n, o, s) >= 0 and (o+n <= s if mod is pad_verified else o+s <= n)
                self.assertEqual(mod.proven((n,), (o,), (s,)), valid)
                if valid:
                    self.assertEqual(mod.infer_shape((n,), (o,), (s,)), (s,))
                else:
                    with self.assertRaises(ValueError):
                        mod.infer_shape((n,), (o,), (s,))
            self.assertTrue(mod.proven((), (), ()))
            for lengths in product(range(3), repeat=3):
                if len(set(lengths)) > 1:
                    with self.assertRaises(ValueError):
                        mod.infer_shape(*((0,)*k for k in lengths))

    def test_value_equations(self) -> None:
        # Enumerate all one- and two-axis embeddings. Invalid fill is distinct from numeric zero.
        axes = [(n, a, b) for n in range(4) for a, b in product(range(3), repeat=2)]
        for rank in (1, 2):
            for case in product(axes, repeat=rank):
                shape, offsets, ends = zip(*case)
                data = np.arange(np.prod(shape)).reshape(shape)
                padded = np.pad(data, tuple(zip(offsets, ends)), constant_values=-1)
                seq = tuple(data.flat)
                mask = tuple(None if v == -1 else int(v) for v in padded.flat)
                self.assertTrue(pad_verified.preserves(seq, mask, shape, offsets, padded.shape))
                self.assertTrue(shrink_verified.preserves(mask, seq, padded.shape, offsets, shape))
                if mask:
                    self.assertFalse(pad_verified.preserves(seq, (999,)+mask[1:], shape, offsets, padded.shape))
                if seq:
                    self.assertFalse(shrink_verified.preserves(mask, (999,)+seq[1:], padded.shape, offsets, shape))

    def test_staged_merges(self) -> None:
        with TemporaryDirectory() as tmp:
            tree = prepare(HERE.parents[1], Path(tmp))["both"]
            self.assertEqual(run(tree, "test_windows.py", "--staged"), {"PAD": 125, "SHRINK": 125})

def staged() -> dict[str, int]:
    from tinygrad.dtype import dtypes
    from tinygrad.uop import Ops
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import UOp, graph_rewrite, shape_to_shape_arg, sint
    from tinygrad.uop.spec import spec_tensor

    counts = {}
    for op in (Ops.PAD, Ops.SHRINK):
        mod = import_module(f"tinygrad.uop.{op.name.lower()}_generated")
        key = f"_{op.name.lower()}_valid"
        def view(x: UOp, off: sint, size: sint) -> UOp:
            return UOp(op, (x, shape_to_shape_arg((off,)), shape_to_shape_arg((size,))))
        count = 0
        for slot, (a, b, c, d) in enumerate(product(range(3), repeat=4)):
            for n in range(5):
                if a+b > 2 or c+d > 2 or a+b == 0 or c+d == 0:
                    continue
                dims = (n, n+a+b, n+a+b+c+d)
                start, mid, end = dims if op is Ops.PAD else dims[::-1]
                left, right = (a, c) if op is Ops.PAD else (c, a)
                x = UOp.param(1000+slot, dtypes.int, (start,))
                inner = view(x, left, mid)
                outer = view(inner, right, end)
                assert spec_tensor.rewrite(inner) is spec_tensor.rewrite(outer) is True
                result, kept = graph_rewrite(UOp.sink(outer, inner), mop_cleanup, bottom_up=True).src
                assert result is view(x, a+c, end) and kept is inner
                assert result.shape == (end,) and result.__dict__[key] is mod._PROVED
                assert result.dtype == x.dtype and mod.proven(x.shape, (a+c,), (end,))
                count += 1
        counts[op.name] = count
        x = UOp.param(600, dtypes.int, (4,))
        mid, end = (6, 9) if op is Ops.PAD else (3, 2)
        certain = view(x, 1, mid)
        final = view(certain, 1, end)
        _ = certain.shape
        certain.__dict__[key] = object()
        assert mod.rewrite_compose(final, certain, UOp.const(1)) is None
        assert certain.__dict__[key] is mod._PROVED
        bad = view(x, 0, 3 if op is Ops.PAD else 5)
        u = view(x, UOp.variable("uncertain", -1, 1), mid)
        later = view(u, -1, end)
        assert mop_cleanup.rewrite(later) is None and "_shape" not in later.__dict__
        assert u.__dict__[key] is mod._UNKNOWN
        assert mop_cleanup.rewrite(view(certain, UOp.variable("second", -1, 1), end)) is None
        sym = UOp.variable("offset", 0, 1)
        assert (merged := mop_cleanup.rewrite(view(view(x, sym, mid), 1, end))) is not None
        assert merged.shape == (end,) and mod.defined(merged)
        stacked = UOp(op, (certain, UOp(Ops.STACK, (UOp.const(1),)), UOp(Ops.STACK, (UOp.const(end),))))
        assert spec_tensor.rewrite(mop_cleanup.rewrite(stacked)) is True
        for node in (bad, view(bad, 0, end), view(certain, -1, end), view(x, -1, -1),
                     UOp(op, (x, UOp.const(1), shape_to_shape_arg((mid, 9)))),
                     UOp(op, (x, shape_to_shape_arg((1, 9)), UOp.const(mid))),
                     UOp(op, (x, UOp.const(1.0), UOp.const(mid)))):
            try:
                graph_rewrite(node, mop_cleanup, bottom_up=True).shape
            except ValueError:
                assert key not in node.__dict__
            else:
                raise AssertionError(node)
        for malformed in (UOp(op, (x,)), UOp(op, (x, UOp.const(1), UOp.const(mid), UOp.const(1)))):
            assert spec_tensor.rewrite(malformed) is not True
    return counts

if __name__ == "__main__":
    if sys.argv[1:] == ["--staged"]:
        import json
        print(json.dumps(staged()))
    else:
        unittest.main()
