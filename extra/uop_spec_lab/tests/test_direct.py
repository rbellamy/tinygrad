"""Direct RESHAPE predicate lowering. The production package is never patched in place."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
import unittest

from generate import HERE, SPEC, generate
from integrate import install
from run import run
from reshape_cases import triple
from tinygrad.uop.ops import Ops, UOp, UPat

TEXT = SPEC.read_text()

def direct(text: str) -> ModuleType:
    source = generate(text, strategy="transitive", backend="uop")
    module = ModuleType("direct_fixture")
    exec(compile(source, "<direct>", "exec"), module.__dict__)
    return module

class TestDirect(unittest.TestCase):
    def test_reproducible(self):
        source = generate(TEXT, strategy="transitive", backend="uop")
        self.assertEqual(source, (HERE / "generated" / "reshape_transitive_uop.py").read_text())
        self.assertNotIn("UPat", source)
        with self.assertRaisesRegex(ValueError, "backend"):
            generate(TEXT, backend="unknown")

    def test_lowered_bindings_and_order(self):
        root = UOp.native("uop", fmt=True).call(inline=True)
        for spec, expected in ((TEXT, ["root", "inner1", "v_x", "v_b"]),
                               (triple(False), ["root", "inner1", "inner2", "v_t", "v_z"]),
                               (triple(True), ["root", "inner1", "inner2", "v_t", "v_a", "v_a", "v_z"])):
            p, _ = direct(spec).MOVEMENT_RULES[0]
            self.assertNotIsInstance(p, UPat)
            self.assertEqual(p.early_reject, {Ops.RESHAPE})
            graph = p.lower_predicate(root)
            self.assertIs(graph.op, Ops.AND)
            self.assertEqual([u.src[0].body.arg.code for u in graph.src if u.op is Ops.STORE], expected)
            self.assertTrue(all(u.op in (Ops.STORE, Ops.CALL) for u in graph.src))

    def test_spec_changes(self):
        module = direct(TEXT.replace("orient compose in movement_cleanup", ""))
        self.assertEqual([p for p, _ in module.MOVEMENT_RULES], [module.pattern_identity])
        self.assertFalse(hasattr(module, "pattern_compose"))
        for change in (TEXT.replace("valid(RESHAPE(x, a)) and ", ""),
                       TEXT.replace("== RESHAPE(x, b)", "== RESHAPE(x, a)"),
                       TEXT.replace("  requires all_nonnegative(s)\n", "")):
            with self.assertRaises(ValueError):
                direct(change)

    def test_native_compilation_and_fallback(self):
        with TemporaryDirectory() as tmp:
            tree = Path(tmp) / "staged"
            patch = install(HERE.parents[1], tree, HERE / "generated" / "reshape_transitive_uop.py")
            self.assertEqual(patch, (HERE / "integration" / "integration-uop.diff").read_text())
            info = run(tree, "strategy_check.py", "--worker", "inspect")
            self.assertEqual((info["transitive_checks"], info["fallback_checks"]), (2, 3))
            self.assertEqual(info["tensor_16_successful_compositions"], 16)
            for name in ("compose", "identity", "structure"):
                self.assertTrue(info[name]["same_instructions"])

if __name__ == "__main__":
    unittest.main()
