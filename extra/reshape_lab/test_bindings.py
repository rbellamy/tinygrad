"""Regression tests for capture elimination. Run with the pinned tinygrad on PYTHONPATH."""
from __future__ import annotations

import hashlib
import inspect
from types import ModuleType
import unittest

from tinygrad.uop.ops import Ops, PatternMatcher, UOp, shape_to_shape_arg
from tinygrad.uop.uir import parse_uir
from tinygrad.uop.upat import _get_code
from generate import SPEC, generate

TEXT = SPEC.read_text()
PRIOR = "72d861fd4f654e6bed3987eb53b3dd27fad504ec30963b0bfc7904bc4a1e4093"

def module(text: str = TEXT, *, eliminate: bool = True) -> ModuleType:
    mod = ModuleType("fixture")
    exec(compile(generate(text, eliminate_dead=eliminate), "<fixture>", "exec"), mod.__dict__)
    return mod

def raw(x: UOp, *dims: int) -> UOp:
    return UOp(Ops.RESHAPE, (x, shape_to_shape_arg(dims)))

def triple(repeated: bool) -> str:
    head = TEXT.split("law identity")[0]
    decl = "t: Tensor, a: Shape, z: Shape" if repeated else "t: Tensor, a: Shape, middle: Shape, z: Shape"
    first = "RESHAPE(t, a)"
    second = f"RESHAPE({first}, {'a' if repeated else 'middle'})"
    third = f"RESHAPE({second}, z)"
    return head + f"""law chain({decl})
  when valid({first}) and valid({second}) and valid({third})
  {third} == RESHAPE(t, z)
orient chain left_to_right in movement_cleanup
"""

class TestBindings(unittest.TestCase):
    def setUp(self) -> None:
        self.x = parse_uir("%x = [1 2 3 4 5 6]")

    def test_previous_output_is_reproducible(self) -> None:
        prior = generate(TEXT, eliminate_dead=False)
        self.assertEqual(hashlib.sha256(prior.encode()).hexdigest(), PRIOR)
        self.assertEqual(generate(TEXT), prior.replace("v_a: UOp, ", "").replace('UPat(name="v_a")', "UPat()"))

    def test_wildcard_preserves_arity(self) -> None:
        g = module()
        self.assertEqual(tuple(inspect.signature(g.rewrite_compose).parameters), ("root", "inner1", "v_x", "v_b"))
        matcher = _get_code(g.pattern_compose, False)[0]
        self.assertIn("len(uop.src[0].src) == 2", matcher)
        self.assertNotIn("v_a=", matcher)
        for compiled in (False, True):
            pm = PatternMatcher([g.MOVEMENT_RULES[0]], compiled=compiled)
            for children in ((self.x,), (self.x, UOp.const(2), UOp.const(3))):
                self.assertIsNone(pm.rewrite(raw(UOp(Ops.RESHAPE, children), 3, 2)))
            self.assertIs(pm.rewrite(raw(raw(self.x, 2, 3), 3, 2)), raw(self.x, 3, 2))

    def test_identity_preserves_attribute_and_operand(self) -> None:
        g = module()
        pm = PatternMatcher([g.MOVEMENT_RULES[1]])
        self.assertIs(pm.rewrite(raw(self.x, 6)), self.x)
        self.assertIsNone(pm.rewrite(raw(self.x, 2, 3)))

    def test_renamed_operands_and_two_dead_captures(self) -> None:
        g = module(triple(False))
        self.assertEqual(tuple(inspect.signature(g.rewrite_chain).parameters),
                         ("root", "inner1", "inner2", "v_t", "v_z"))
        pm = PatternMatcher(g.MOVEMENT_RULES)
        self.assertIs(pm.rewrite(raw(raw(raw(self.x, 6, 1), 2, 3), 3, 2)), raw(self.x, 3, 2))

    def test_repeated_operand_is_a_constraint(self) -> None:
        for enabled in (False, True):
            g = module(triple(True), eliminate=enabled)
            self.assertIn("v_a", inspect.signature(g.rewrite_chain).parameters)
            for compiled in (False, True):
                pm = PatternMatcher(g.MOVEMENT_RULES, compiled=compiled)
                self.assertIsNone(pm.rewrite(raw(raw(raw(self.x, 6, 1), 2, 3), 3, 2)))
                self.assertIs(pm.rewrite(raw(raw(raw(self.x, 2, 3), 2, 3), 3, 2)), raw(self.x, 3, 2))

    def test_guards_and_unbound_variables_remain_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "nested reshape requires validity guards"):
            generate(TEXT.replace("valid(RESHAPE(x, a)) and ", ""))
        with self.assertRaisesRegex(ValueError, "all law variables"):
            generate(TEXT.replace("a: Shape, b: Shape", "a: Shape, b: Shape, spare: Shape"))

if __name__ == "__main__":
    unittest.main()
