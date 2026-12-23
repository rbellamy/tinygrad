"""Test the proof generator and its defensive boundary with independently loaded rule sets."""
from __future__ import annotations

from types import ModuleType
import unittest
from unittest.mock import patch

from tinygrad.uop.ops import PatternMatcher, UOp, Ops, shape_to_shape_arg
from tinygrad.uop.uir import parse_uir
from generate import generate, SPEC
from test_bindings import triple

TEXT = SPEC.read_text()

def load(text: str = TEXT) -> ModuleType:
    result = ModuleType("proof_test")
    exec(compile(generate(text, strategy="transitive"), "<proof_test>", "exec"), result.__dict__)
    return result

def view(x: UOp, *dims: int | UOp) -> UOp:
    return UOp(Ops.RESHAPE, (x, shape_to_shape_arg(dims)))

class TestTransitivity(unittest.TestCase):
    def setUp(self) -> None:
        self.x = parse_uir("%x = [21 22 23 24 25 26]")
        self.a = view(self.x, 2, 3)
        self.b = view(self.a, 3, 2)
        self.gen = load()

    def test_transfer_uses_two_proofs_and_no_third_check(self) -> None:
        g = self.gen
        pm = PatternMatcher([g.MOVEMENT_RULES[0]])
        with patch.object(g, "_certify", wraps=g._certify) as certify:
            result = pm.rewrite(self.b)
            self.assertIs(result, view(self.x, 3, 2))
            self.assertIs(result.__dict__["_reshape_valid"], g._PROVED)
            self.assertEqual(result.__dict__["_shape"], (3, 2))
            self.assertEqual(result.shape, (3, 2))
            self.assertTrue(g.defined(result))
            self.assertEqual(certify.call_count, 2)
        self.assertTrue(g._certify(self.x.shape, result.marg))
        self.assertEqual(g.infer_shape(self.x.shape, result.marg), result.shape)

    def test_existing_cached_result_is_not_overwritten(self) -> None:
        g = self.gen
        old = view(self.x, 3, 2)
        self.assertEqual(old.shape, (3, 2))
        before = old.__dict__.copy()
        self.assertIs(PatternMatcher([g.MOVEMENT_RULES[0]]).rewrite(self.b), old)
        self.assertEqual(before, old.__dict__)

    def test_mismatched_binding_cannot_certify(self) -> None:
        wrong = view(self.x, 7)
        self.assertIsNone(self.gen.rewrite_compose(self.b, self.a, self.x, wrong.src[1]))
        self.assertNotIn("_reshape_valid", wrong.__dict__)
        self.assertNotIn("_shape", wrong.__dict__)
        with self.assertRaises(ValueError):
            _ = wrong.shape

    def test_unknown_premise_does_not_publish(self) -> None:
        x = self.x
        n = UOp.variable("n_proof", 1, 8)
        result = view(x, 3, 2)
        self.assertIsNone(PatternMatcher([self.gen.MOVEMENT_RULES[0]]).rewrite(view(view(x, n), 3, 2)))
        self.assertNotIn("_reshape_valid", result.__dict__)
        self.assertNotIn("_shape", result.__dict__)

    def test_variable_names_and_equality_direction(self) -> None:
        spec = triple(False).replace("product(x.shape) == product(s)", "product(s) == product(x.shape)")
        code = generate(spec, strategy="transitive")
        self.assertIn("product(z) ==[root@", code)
        self.assertIn("product(middle) ==[inner1@", code)
        self.assertIn("product(a) ==[inner2@", code)
        self.assertNotIn("runtime validation", code)
        mod = load(spec)
        y = PatternMatcher(mod.MOVEMENT_RULES).rewrite(view(self.b, 1, 6))
        self.assertIs(y.__dict__["_reshape_valid"], mod._PROVED)
        self.assertEqual(y.shape, (1, 6))

    def test_target_bound_transfers_and_stricter_rule_rejects(self) -> None:
        rule = TEXT.replace("  requires", "  requires rank(s) <= 2\n  requires", 1)
        self.assertIn("rank(b) <= 2 | root@", generate(rule, strategy="transitive"))
        mod = load(rule)
        self.assertIsNotNone(PatternMatcher(mod.MOVEMENT_RULES).rewrite(self.b))
        with self.assertRaises(ValueError):
            PatternMatcher(load(rule.replace("<= 2", "<= 1")).MOVEMENT_RULES).rewrite(self.b)

    def test_unproved_extra_constraint_requires_runtime_check(self) -> None:
        rule = TEXT.replace("  requires", "  requires rank(x.shape) <= rank(s)\n  requires", 1)
        self.assertIn("rank(x.shape) <= rank(b) | runtime validation", generate(rule, strategy="transitive"))
        g = load(rule)
        pm = PatternMatcher(g.MOVEMENT_RULES)
        with patch.object(g, "_certify", wraps=g._certify) as certify:
            self.assertIs(pm.rewrite(self.b), view(self.x, 3, 2))
            self.assertEqual(certify.call_count, 3)

    def test_unsound_law_or_missing_hypothesis_rejected(self) -> None:
        for src in (TEXT.replace("== RESHAPE(x, b)", "== RESHAPE(x, a)"),
                    TEXT.replace("valid(RESHAPE(x, a)) and ", ""),
                    TEXT.replace("  requires product(x.shape) == product(s)\n", ""),
                    TEXT.replace("  requires all_nonnegative(s)\n", "")):
            with self.subTest(spec=src), self.assertRaises(ValueError):
                generate(src, strategy="transitive")

if __name__ == "__main__":
    unittest.main()
