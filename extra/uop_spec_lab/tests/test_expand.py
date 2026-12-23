"""Mutation and proof-boundary tests for the second movement operation."""
from __future__ import annotations

from collections import Counter
from types import ModuleType
import unittest
from unittest.mock import patch

from tinygrad import UOp, dtypes
from tinygrad.uop.ops import Ops, shape_to_shape_arg
from tinygrad.uop.upat import _get_code

from expand_lab import SPEC
from generate import Backend, HERE, generate
import verification

TEXT = SPEC.read_text()
BACKENDS: tuple[Backend, ...] = ("upat", "uop", "verified")

def module(src: str, backend: Backend) -> ModuleType:
    mod = ModuleType("generated_expand")
    exec(compile(generate(src, strategy="transitive", backend=backend), "<expand>", "exec"), mod.__dict__)
    return mod

def view(x: UOp, *p: int | UOp) -> UOp:
    return UOp(Ops.EXPAND, (x, shape_to_shape_arg(p)))

class TestExpand(unittest.TestCase):
    def test_regeneration_and_capture_elimination(self):
        for key in BACKENDS:
            source = generate(TEXT, strategy="transitive", backend=key)
            self.assertEqual(source, (HERE / "generated" / f"expand_{key}.py").read_text())
            self.assertNotIn("_reshape_valid", source)
            line = next(i for i, s in enumerate(TEXT.splitlines(), 1) if "requires all_nonnegative" in s)
            self.assertIn(f"concat(root@{line}, inner1@{line})", source)
            self.assertNotIn("v_a:", source)
            self.assertNotIn("v_b:", source)
            self.assertNotIn("runtime validation", source)
            self.assertEqual(len(module(TEXT.replace("orient compose in movement_cleanup", ""), key).MOVEMENT_RULES), 1)
        upat = module(TEXT, "upat")
        self.assertNotIn("v_b=", _get_code(upat.pattern_compose, False)[0])

    def test_invalid_laws_and_equations(self):
        changes = [
            ("concat(p, x.shape)", "concat(x.shape, p)"),
            ("product(p)", "product(x.shape)"),
            ("repeat(row_major_sequence(x), product(p))", "row_major_sequence(x)"),
            ("concat(b, a)", "concat(a, b)"), ("concat(b, a)", "b"),
            ("concat(b, a)", "concat(b, b)"), ("valid(EXPAND(x, a)) and ", ""),
            ("  requires all_nonnegative(p)\n", ""), ("EXPAND(x, empty())", "EXPAND(x, x.shape)"),
            ("EXPAND(x, concat(b, a))", "RESHAPE(x, concat(b, a))"),
        ]
        for key in BACKENDS:
            for old, new in changes:
                with self.subTest(backend=key, change=old), self.assertRaises(ValueError):
                    generate(TEXT.replace(old, new), strategy="transitive", backend=key)

    def test_graphs_drive_checks(self):
        render = verification.render
        programs: list[Counter] = []
        def capture(program):
            programs.append(Counter(u.op for u in program.toposort(enter_calls=True)))
            return render(program)
        with patch.object(verification, "render", capture):
            module(TEXT, "verified")
        certify, identity, compose = programs
        self.assertEqual(certify[Ops.CMPLT], 1)
        self.assertEqual(certify[Ops.REDUCE], 0)
        self.assertGreater(identity[Ops.OR], 0)
        self.assertEqual(compose[Ops.INDEX], 2)

    def test_two_certifications_and_additional_obligations(self):
        for key in BACKENDS:
            for limit, allowed, count in ((None, True, 2), (2, True, 3), (1, False, 3)):
                rule = "" if limit is None else f"  requires rank(p) <= {limit}\n"
                gen = module(TEXT.replace("  requires", rule + "  requires", 1), key)
                x = UOp.param(3100 + count, dtypes.int, (3,))
                a = view(x, 2)
                b = view(a, 4)
                with patch.object(gen, "_certify", wraps=gen._certify) as certify:
                    y = gen.rewrite_compose(b, a, x)
                    self.assertEqual(certify.call_count, count)
                if allowed:
                    self.assertIs(y, view(x, 4, 2))
                    self.assertEqual(y.shape, (4, 2, 3))
                else:
                    self.assertIsNone(y)
                    self.assertIsNot(view(x, 4, 2).__dict__.get("_expand_valid"), gen._PROVED)
                del y, b, a, x

    def test_noncommuting_prefixes_and_foreign_proofs(self):
        for key in BACKENDS:
            gen = module(TEXT, key)
            x = UOp.param(3210, dtypes.int, (3,))
            a = view(x, 1, 2)
            b = view(a, 3, 4)
            y = gen.rewrite_compose(b, a, x)
            self.assertEqual(y.marg, (3, 4, 1, 2))
            self.assertEqual(y.shape, (3, 4, 1, 2, 3))
            self.assertIsNone(gen.rewrite_compose(b, a, UOp.const(9)))
            self.assertIsNone(gen.rewrite_compose(b, view(x, 9), x))
            strict = module(TEXT.replace("  requires", "  requires rank(p) <= 1\n  requires", 1), key)
            with self.assertRaises(ValueError):
                strict.rewrite_compose(b, a, x)
            self.assertIsNot(a.__dict__["_expand_valid"], strict._PROVED)
            with self.assertRaises(ValueError):
                gen.infer_node(b, (1,))
            with self.assertRaises(ValueError):
                gen.infer_node(UOp(Ops.EXPAND, (x, UOp.const(0.25))))

    def test_symbolic_guard_order_and_cache_lifetime(self):
        for key in BACKENDS:
            gen = module(TEXT, key)
            x = UOp.const(4)
            n = UOp.variable("n_expand", -2, 9)
            a = view(x, n)
            late = view(a, -1)
            self.assertIsNone(gen.rewrite_compose(late, a, x))
            self.assertIs(a.__dict__["_expand_valid"], gen._UNKNOWN)
            self.assertNotIn("_shape", late.__dict__)
            self.assertNotIn("_expand_valid", late.__dict__)
            with self.assertRaises(ValueError):
                gen.infer_node(view(x, n, -1))
            a, y = view(x, 2), view(x, 3, 2)
            _ = y.shape
            before = y.__dict__.copy()
            self.assertIs(gen.rewrite_compose(view(a, 3), a, x), y)
            self.assertEqual(y.__dict__, before)

if __name__ == "__main__":
    unittest.main()
