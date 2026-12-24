"""Compile-time graph semantics, distinct from tests of the generated callbacks."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from generate import SPEC, expr, generate, guard_terms, parameters, premises, term
from grammar import parse
from tinygrad.uop.ops import Ops, UOp, UPat
from vocabulary import active, apply, pattern_source, resolve, sort_of, variable


class TestSemanticGraph(unittest.TestCase):
    def test_shared_premises_and_simultaneous_substitution(self) -> None:
        # The inner target is named like the formal target. Substitution must
        # not replace the inner shape with the outer one in product(x.shape).
        text = SPEC.read_text().replace("a: Shape", "s: Shape").replace("(x, a)", "(x, s)")
        tree, vocab = resolve(parse(text), SPEC.parent)
        self.addCleanup(active.reset, active.set(vocab))
        law = tree[2]
        env = parameters(law[1])
        lhs, rhs = (expr(t, env) for t in law.children[-2:])
        inner, outer = guard_terms(law, env)
        self.assertIsInstance(lhs, UOp)
        self.assertIs(lhs.op, Ops.RESHAPE)
        self.assertIs(lhs, outer.src_without_body[0])
        self.assertIs(lhs.src[0], inner.src_without_body[0])
        self.assertIs(lhs.src[0].src[0], rhs.src[0])
        equality = premises(tree[0], lhs)[1][1]
        self.assertIs(equality.op, Ops.CMPEQ)
        self.assertEqual(term(equality), "product(s) == product(b)")

    def test_symbols_preserve_sort_and_nullary_calls(self) -> None:
        _, vocab = resolve(parse(SPEC.read_text()), SPEC.parent)
        self.addCleanup(active.reset, active.set(vocab))
        x = variable("invalid", "Tensor")
        self.assertIsNot(x, variable("invalid", "Shape"))
        self.assertIsNot(x, apply("invalid"))
        self.assertEqual(sort_of(apply("STORE", x, x)), "Effect")
        self.assertEqual(sort_of(apply("choose", x, x, x)), "Tensor")

    def test_guarded_reshape_is_not_an_identity(self) -> None:
        text = SPEC.read_text().replace("identity(x: Tensor)\n  RESHAPE(x, x.shape)",
                                        "identity(x: Tensor, s: Shape)\n  when valid(RESHAPE(x, s))\n  RESHAPE(x, s)")
        for backend in ("upat", "uop", "verified"):
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "unproven movement identity"):
                generate(text, strategy="transitive", backend=backend)

    def test_same_sort_does_not_prove_address_identity(self) -> None:
        text = (SPEC.parent / "store.tspec").read_text()
        wrong = text.replace("choose(gate, data, LOAD(addr))", "choose(gate, data, LOAD(data))")
        with self.assertRaisesRegex(ValueError, "conditional"):
            generate(wrong, strategy="transitive", backend="verified")

    def test_host_primitives_reject_consistent_but_wrong_sorts(self) -> None:
        source = (SPEC.parent / "types.tdecl").read_text()
        with TemporaryDirectory() as tmp:
            for decl, wrong in (("dtype: DType", "dtype: Int"), ("product(Shape) -> Int", "product(Shape) -> DType"),
                                ("row_major_sequence(Tensor) -> Sequence", "row_major_sequence(Tensor) -> Shape")):
                (Path(tmp) / "types.tdecl").write_text(source.replace(decl, wrong))
                with self.subTest(decl=wrong), self.assertRaises(ValueError):
                    generate(SPEC.read_text(), base=Path(tmp), strategy="transitive", backend="verified")

    def test_unrepresentable_patterns_fail_closed(self) -> None:
        for pat in (UPat(Ops.CONST, arg=42), UPat.any(UPat(), UPat()), UPat(Ops.STACK, src=UPat())):
            with self.assertRaisesRegex(ValueError, "pattern"):
                pattern_source(pat)
