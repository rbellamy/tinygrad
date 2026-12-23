"""Compare the compiled host verifier, its unspecialized graph and the previous backend."""
from __future__ import annotations

from collections import Counter
from itertools import product
from types import ModuleType
import unittest
from unittest.mock import patch

from tinygrad.uop.ops import Ops, UOp
from tinygrad.uop.uir import parse_uir

from generate import Backend, HERE, SPEC, generate
from strategy_bench import VERIFICATION, orders
from reshape_cases import view
import verification

TEXT = SPEC.read_text()

def load(spec: str = TEXT, backend: Backend = "verified") -> ModuleType:
    mod = ModuleType("test_verifier")
    source = generate(spec, strategy="transitive", backend=backend)
    exec(compile(source, "<test_verifier>", "exec"), mod.__dict__)
    return mod

def decision(mod: ModuleType, x: tuple, s: tuple) -> str:
    try:
        return "proved" if mod._certify(x, s) else "unknown"
    except ValueError as exc:
        return str(exc).split(":")[0]

class TestVerification(unittest.TestCase):
    def test_real_graphs_drive_generation(self):
        render = verification.render
        graphs: list[UOp] = []
        def collect(graph: UOp):
            graphs.append(graph)
            return render(graph)
        with patch.object(verification, "render", collect):
            source = generate(TEXT, strategy="transitive", backend="verified")
        self.assertEqual(source, (HERE / "generated" / "reshape_transitive_verified.py").read_text())
        cert, identity, composition = graphs
        operations = Counter(x.op for x in cert.toposort(enter_calls=True))
        self.assertEqual(operations[Ops.REDUCE], 2)
        self.assertTrue({Ops.CMPLT, Ops.CMPNE, Ops.LINEAR, Ops.STORE, Ops.IF, Ops.ENDIF} <= operations.keys())
        self.assertIn(Ops.CMPEQ, (x.op for x in identity.toposort()))
        self.assertTrue({Ops.AND, Ops.OR, Ops.INDEX} <= {x.op for x in composition.toposort()})
        # Mutating a comparison in the graph must change the verifier the generator emits.
        old = next(x for x in cert.toposort() if x.op is Ops.CMPNE)
        changed = cert.substitute({old: UOp(Ops.CMPEQ, old.src)})
        self.assertIn("prod(x_shape) == prod(s)", render(changed))
        self.assertIn("prod(x_shape) != prod(s)", render(cert))

    def test_three_valued_decisions(self):
        prior = load(backend="uop")
        current = load()
        render = verification.render
        with patch.object(verification, "render", lambda g: render(g, optimize=False)):
            plain = load()
        n = UOp.variable("verifier_n", 1, 8)
        m = UOp.variable("verifier_m", -1, 3)
        shapes = [(), (0,), (1,), (6,), (0, 3), (2, 3), (3, 2), (n,), (n, 2), (2, n),
                  (m,), (m, 0), (0, m), (n + 20,), (n, n), (2**70, 2**65), (2**135,)]
        cases = Counter()
        for before, after in product(shapes, [*shapes, (-2, -3), (m, -1), (0, -1)]):
            expected = decision(prior, before, after)
            cases[expected] += 1
            for candidate in (plain, current):
                self.assertEqual(decision(candidate, before, after), expected, (before, after))
                self.assertEqual(candidate.proven(before, after), expected == "proved")
        self.assertEqual(set(cases), {"proved", "unknown", "bad reshape", "shape can't contain negative numbers"})

    def test_resolver_bypass_only_for_false(self):
        mod = load()
        n = UOp.variable("unknown_extent", 1, 8)
        with patch.object(mod, "resolve", wraps=mod.resolve) as resolve:
            self.assertTrue(mod._certify((6,), (2, 3)))
            self.assertEqual(resolve.call_count, 0)
            self.assertFalse(mod._certify((6,), (n,)))
            self.assertGreaterEqual(resolve.call_count, 2)
        # A later definitive failure overrides an earlier unknown.
        m = UOp.variable("ambiguous_sign", -1, 3)
        with self.assertRaisesRegex(ValueError, "bad reshape"):
            mod._certify((6,), (0, m))

    def test_input_and_binding_identity(self):
        mod = load()
        x = parse_uir("%x = [31 32 33 34 35 36]")
        inner = view(x, 2, 3)
        root = view(inner, 3, 2)
        wrong = view(x, 7)
        with self.assertRaisesRegex(ValueError, "foreign input shape"):
            mod.infer_node(wrong, (7,))
        self.assertNotIn("_reshape_valid", wrong.__dict__)
        self.assertIsNone(mod.rewrite_compose(root, inner, x, wrong.src[1]))
        self.assertIsNone(mod.rewrite_compose(root, inner, view(x, 6), root.src[1]))
        self.assertNotIn("_reshape_valid", wrong.__dict__)
        self.assertNotIn("_shape", wrong.__dict__)
        self.assertEqual(mod.infer_node(inner, x.shape), (2, 3))

    def test_mutated_requirements(self):
        extra = "  requires rank(s) <= 1\n  requires product(s) <= 6\n"
        mod = load(TEXT.replace("  requires", extra + "  requires", 1))
        self.assertTrue(mod._certify((6,), (6,)))
        for before, after in [((6,), (2, 3)), ((7,), (7,))]:
            self.assertEqual(decision(mod, before, after), "bad reshape")
        reverse = load(TEXT.replace("product(x.shape) == product(s)", "product(s) == product(x.shape)"))
        self.assertTrue(reverse._certify((6,), (3, 2)))
        self.assertFalse(reverse.proven((7,), (3, 2)))
        with self.assertRaisesRegex(ValueError, "transitive"):
            generate(TEXT, backend="verified")

    def test_balanced_runs(self):
        rows = orders(3, True, True)
        self.assertEqual(len(rows), 30)
        for column in zip(*rows):
            self.assertEqual(Counter(column), dict.fromkeys(VERIFICATION, 6))
        pairs = Counter((a, b) for row in rows for a, b in zip(row, row[1:]))
        self.assertEqual(pairs, {(a, b): 6 for a in VERIFICATION for b in VERIFICATION if a != b})

if __name__ == "__main__":
    unittest.main()
