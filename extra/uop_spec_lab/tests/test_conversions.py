"""Proof mutations, symbolic comparisons and conversion laws."""
from __future__ import annotations

from itertools import product
import operator
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

from generated import bitcast_verified as bitcast
from generated import cast_verified as cast
from casts_lab import prepare
from generate import CONVERSIONS, HERE, SPEC, generate
from vocabulary import vocabulary
from grammar import parse
from run import run
from test_verification import decision, load
from tinygrad import UOp, dtypes
from tinygrad.uop import Ops
from tinygrad.uop.spec import spec_shared


def emit(text: str) -> str:
    return generate(text, backend="verified", strategy="transitive")


class TestVocabulary(unittest.TestCase):
    def test_type_declarations(self) -> None:
        source = (SPEC.parent / "types.tdecl").read_text()
        self.assertEqual(vocabulary(source).fields["Tensor"], {"shape": "Shape", "dtype": "DType"})
        for changed in ("type Tensor;\n" + source, source.replace("type Tensor*;", ""),
                        source.replace("shape: Shape", "dtype: Shape"), source.replace("shape: Shape", "shape: Missing"),
                        source + "\nfn rank(Shape) -> Int;", source + "\nfn missing(Missing) -> Tensor;"):
            with self.assertRaises(ValueError):
                vocabulary(changed)

    def test_relations(self) -> None:
        x = UOp.variable("comparison_n", 1, 4)
        for op, cmp in (("==", operator.eq), ("!=", operator.ne), ("<", operator.lt),
                        ("<=", operator.le), (">", operator.gt), (">=", operator.ge)):
            text = SPEC.read_text().replace("  requires", f"  requires product(s) {op} 2\n  requires", 1)
            for backend in ("upat", "uop", "verified"):
                with self.subTest(op=op, backend=backend):
                    mod = load(text, backend)
                    for n in range(5):
                        self.assertEqual(decision(mod, (n,), (n,)), "proved" if cmp(n, 2) else "bad reshape")
                    self.assertEqual(decision(mod, (x,), (x,)), "unknown")
        for bad in ("x", "x.dtype", "42", "rank(s) < 3 < 4"):
            with self.assertRaises(ValueError):
                parse(SPEC.read_text().replace("all_nonnegative(s)", bad))
        for bad in ("rank(s)", "x.dtype <= x.dtype", "rank(s) == x.dtype", "literal(x)"):
            for backend in ("upat", "uop", "verified"):
                with self.assertRaises(ValueError):
                    load(SPEC.read_text().replace("all_nonnegative(s)", bad), backend)


class TestConversions(unittest.TestCase):
    def test_contracts(self) -> None:
        for op in CONVERSIONS:
            text = (HERE / "spec" / f"{op.lower()}.tspec").read_text()
            self.assertEqual(emit(text), (HERE / "generated" / f"{op.lower()}_verified.py").read_text())
            self.assertNotIn("def rewrite_", emit(text.split("orient ")[0]))
            for line in text.splitlines():
                if line.startswith(("  requires", "  derives", "  preserves", "  when")):
                    with self.subTest(line=line), self.assertRaises(ValueError):
                        emit(text.replace(line, ""))
            for old, new in (("and lossless(x.dtype, via)", ""), ("and raw_storage(via)", ""),
                             ("x.dtype == t", "x.dtype != t"), ("in symbolic", "in movement_cleanup"),
                             ("committed(x, via, t)", "CAST(x, t)"), ("itemsize(t) > 0", "itemsize(t) >= 0")):
                if old in text:
                    with self.subTest(old=old), self.assertRaises(ValueError):
                        emit(text.replace(old, new))

    def test_structural_parity(self) -> None:
        x = UOp.param(0, dtypes.int, (4,))
        for (op, mod), src, t in product(((Ops.CAST, cast), (Ops.BITCAST, bitcast)), ((), (x,), (x, x)), (None, 42, dtypes.float)):
            root = UOp(op, src, t)
            self.assertEqual(mod.structure(root), spec_shared.rewrite(root) is True)

    def test_layout(self) -> None:
        types = (dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64)
        for a, via, t, shape in product(types, types, types, ((), (0,), (3,), (2, 4), (8,))):
            x = UOp.param(0, a, shape)
            inner = UOp(Ops.BITCAST, (x,), via)
            root = UOp(Ops.BITCAST, (inner,), t)
            legal = all(shape[-1]*a.itemsize % dt.itemsize == 0 for dt in (via, t)) if shape else a == via == t
            answer = bitcast.rewrite_compose(root)
            self.assertEqual(answer is not None, legal, (a, via, t, shape))
            if legal:
                self.assertIs(answer, x.bitcast(t))
                self.assertEqual(root.shape, shape[:-1] + (shape[-1]*a.itemsize//t.itemsize,) if shape else ())
        x = UOp.param(1, dtypes.uint8, (4,))
        self.assertIsNone(bitcast.rewrite_compose(x.bitcast(dtypes.bool).bitcast(x.dtype)))

    def test_integrated(self) -> None:
        with TemporaryDirectory() as tmp:
            for name, tree in prepare(HERE.parents[1], Path(tmp)).items():
                report = run(tree, "casts_check.py", "--worker")
                self.assertEqual(report["ordered"], [1, 2048., 1.])
                self.assertEqual(report["outer_first"], [257, 2049., 1.5] if name == "handwritten" else report["ordered"])
                self.assertEqual(report["kept_layout"], [name != "handwritten"] * 3)
