"""Grammar, contract mutations and differential checks for the variadic pair."""
from __future__ import annotations

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from generate import HERE, VARIADIC, generate
from grammar import parse
from generated import index_verified as index
from lanes_lab import prepare
from run import run
from generated import stack_verified as stack
from tinygrad import UOp, dtypes
from tinygrad.uop import Ops
from tinygrad.uop.spec import spec_shared
from tinygrad.uop.ops import ParamArg, promo_dtype


def emit(text: str) -> str:
    return generate(text, backend="verified", strategy="transitive")


class TestLanes(unittest.TestCase):
    def test_contracts_and_orientation(self) -> None:
        for op in VARIADIC:
            text = (HERE / "spec" / f"{op.lower()}.tspec").read_text()
            self.assertEqual(emit(text), (HERE / "generated" / f"{op.lower()}_verified.py").read_text())
            self.assertNotIn("def rewrite_", emit(text.split("orient ")[0]))
            self.assertIn("variadic", str(parse(text)[1][1]))
            for line in text.splitlines():
                if line.startswith(("  requires", "  derives", "  preserves")):
                    with self.subTest(line=line), self.assertRaises(ValueError):
                        emit(text.replace(line, ""))
            guard = next(line for line in text.splitlines() if line.startswith("  when "))
            for bad in (text.replace("Tensor*", "Tensor"), text.replace("Tensor*", "Shape*"),
                        text.replace("-> y: Tensor", "-> y: Tensor*"), text.replace(guard, ""),
                        text.replace(guard, guard.split(" and ")[0]), text.replace(guard, "  when " + guard.split(" and ")[1]),
                        text.replace("leading(x)", "one(x)") if op == "STACK" else text.replace("promoted_at(xs, i)", "i"),
                        text.replace("promote(xs)", "stack_shape(xs)") if op == "STACK" else text.replace("access_dtype(x)", "x.dtype")):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    emit(bad)
            with self.assertRaises(ValueError):
                generate(text)

    def test_structural_parity(self) -> None:
        pool = (UOp.const(3), UOp.const(1.25), UOp.invalid(), UOp.param(0, dtypes.int, ()),
                UOp.param(1, dtypes.float, ()), UOp.param(2, dtypes.int, 3), UOp.param(3, dtypes.int, 4))
        for n in range(4):
            for xs in product(pool, repeat=n):
                s = UOp(Ops.STACK, xs)
                self.assertEqual(s.shape, (n, *xs[0].shape) if xs else ())
                self.assertEqual(s.dtype, promo_dtype(xs) if xs else dtypes.void)
                self.assertIs(stack.defined(s), spec_shared.rewrite(s))
                if not stack.defined(s):
                    self.assertNotIn("_stack_valid", s.__dict__)
        for shape in ((2,), (3, 0), (3, 2, 4)):
            src = UOp.param(4, dtypes.int, shape)
            for n in range(3):
                for ii in product(pool, repeat=n):
                    node = UOp(Ops.INDEX, (src, *ii))
                    self.assertEqual(node.shape, sum((i.shape for i in ii), ()) + shape[n:])
                    self.assertEqual(node.dtype, dtypes.int)
                    self.assertIs(index.structure(node), spec_shared.rewrite(node))
                    legal = n <= len(shape) and all(i.op is Ops.CONST and type(i.arg) is int and 0 <= i.arg < d
                                                    for i, d in zip(ii, shape))
                    self.assertEqual(index.defined(node), legal)

    def test_declaration_evidence(self) -> None:
        # A common storage size alone does not imply an equal view or a common dtype.
        size = UOp.const(8)
        for op in (Ops.PARAM, Ops.REFPARAM, Ops.BUFFER, Ops.ALLOC, Ops.EXTERN):
            a, b = (UOp(op, (size,), ParamArg(i, dtypes.int)) for i in (99, 100))
            self.assertTrue(stack.same_declaration((a, b)))
            self.assertTrue(stack.defined(UOp(Ops.STACK, (a, b))))
            for other in (b.replace(src=(UOp.const(7),)), b.replace(arg=ParamArg(1, dtypes.float)),
                          b.replace(arg=ParamArg(1, dtypes.int, image=(1, 2)))):
                self.assertFalse(stack.same_declaration((a, other)))
                root = UOp(Ops.STACK, (a, other))
                self.assertFalse(stack.defined(root))
                self.assertNotIn("_stack_valid", root.__dict__)
        a, b = UOp.param(8, dtypes.int, 8), UOp.param(9, dtypes.int, 8)
        expr = a + b
        self.assertFalse(stack.same_declaration((a, expr)))
        self.assertTrue(stack.defined(UOp(Ops.STACK, (a, expr))))
        image = UOp(Ops.PARAM, (size,), ParamArg(88, dtypes.int, image=(1, 2)))
        lanes = (image.index(0),)
        self.assertEqual(lanes[0].dtype, dtypes.float)
        self.assertIsNone(stack.rewrite_rebuild(UOp(Ops.STACK, lanes), image))

    def test_weak_expressions_and_invalid(self) -> None:
        for v, dt in ((UOp.variable("v", 0, 20) + 1, dtypes.int), (UOp.const(1.5) + 0.5, dtypes.half)):
            y = UOp.const(2, dt)
            for x in (v, UOp.invalid(), y):
                s = UOp(Ops.STACK, (x, y))
                self.assertTrue(stack.defined(s))
                node = UOp(Ops.INDEX, (s, UOp.const(0)))
                self.assertIs(index.rewrite_select(node), x.stack(y).index(0))

    def test_integrated(self) -> None:
        with TemporaryDirectory() as tmp:
            trees = prepare(HERE.parents[1], Path(tmp))
            reports = [run(tree, "lanes_check.py", "--python") for tree in trees.values()]
        self.assertEqual(reports[0]["counts"], reports[2]["counts"])
        self.assertEqual(reports[1]["promotion"], reports[2]["promotion"])
        self.assertEqual(reports[0]["image"], reports[1]["image"])
        self.assertNotEqual(reports[1]["image"], reports[2]["image"])
        self.assertNotEqual(reports[0]["promotion"], reports[2]["promotion"])
