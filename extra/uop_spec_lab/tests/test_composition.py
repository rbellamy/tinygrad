"""Generation and scope tests for the optional single-consumer policy."""
from __future__ import annotations

import json
from itertools import permutations, product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from composition import OPS, prepare, spec
from generate import HERE, generate
from run import run

class TestComposition(unittest.TestCase):
    def test_orientation(self) -> None:
        for op in OPS:
            baseline = generate(spec(op, "always"), strategy="transitive", backend="verified")
            path = "reshape_transitive_verified.py" if op == "reshape" else "expand_verified.py"
            self.assertEqual(baseline, (HERE / "generated" / path).read_text())
            off = generate(spec(op, "never"), strategy="transitive", backend="verified")
            self.assertNotIn("rewrite_compose", off)
            self.assertIn("rewrite_identity", off)
            guarded = generate(spec(op, "single"), strategy="transitive", backend="verified")
            self.assertIn("and single_consumer(inner1, root)", guarded)
            self.assertEqual(guarded.count("single_consumer("), 1)
            self.assertLess(guarded.index("defined(root)"), guarded.index("single_consumer("))
            self.assertLess(guarded.index("single_consumer("), guarded.index("result = root.replace"))

    def test_rejected_specs(self) -> None:
        for op in OPS:
            text = spec(op, "single")
            with self.assertRaisesRegex(ValueError, "verified two-node"):
                generate(text, strategy="transitive", backend="uop")
            with self.assertRaisesRegex(ValueError, "verified two-node"):
                generate(text.rstrip() + " if single_consumer", strategy="transitive", backend="verified")
            with self.assertRaises(ValueError):
                generate(text.replace("single_consumer", "any_consumer"), strategy="transitive", backend="verified")
            with self.assertRaisesRegex(ValueError, "validity guards"):
                generate(text.replace(f"valid({op.upper()}(x, a)) and ", ""), strategy="transitive", backend="verified")

    def test_staged_graphs(self) -> None:
        with TemporaryDirectory() as tmp:
            tree = prepare(HERE.parents[1], Path(tmp))["single"]
            self.assertEqual(run(tree, "test_composition.py", "--worker"), list(OPS))

def graph_tests() -> None:
    import tinygrad
    from tinygrad import dtypes
    from tinygrad.uop import expand_generated, reshape_generated
    from tinygrad.uop.consumer import Consumers, active, single_consumer
    from tinygrad.uop.spec import spec_tensor, type_verify
    from tinygrad.uop.movement import mop_cleanup as pm
    from tinygrad.uop.ops import Ops, PatternMatcher, UOp, graph_rewrite, shape_to_shape_arg
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    assert (PatternMatcher([]) + pm).needs_consumers
    x = UOp.param(876, dtypes.int, (6,))

    def view(kind: Ops, base: UOp, *shape: int | UOp) -> UOp:
        return UOp(kind, (base, shape_to_shape_arg(shape)))

    cases = []
    for kind, mod in ((Ops.RESHAPE, reshape_generated), (Ops.EXPAND, expand_generated)):
        reshape = kind is Ops.RESHAPE
        key = f"_{kind.name.lower()}_valid"
        a = view(kind, x, *((2, 3) if reshape else (2,)))
        b = view(kind, a, *((3, 2) if reshape else (4,)))
        c = view(kind, x, *((3, 2) if reshape else (4, 2)))
        cases.append((a, b, c))
        # Same cardinality, different effects. A single parent does not imply exclusive storage.
        for op in (Ops.ADD, Ops.STORE):
            repeated = UOp(op, (a, a))
            if reshape:
                type_verify(repeated, spec_tensor)
                assert repeated.src[0].storage_base is repeated.src[1].storage_base is x
            assert Consumers(repeated, False).discover()[a] is repeated
            assert Consumers(UOp.sink(repeated, b), False).discover()[a] is None
        assert pm.rewrite(b) is None and not single_consumer(a, b)
        shapes = [(1, 6), (6, 1), (2, 3), (3, 2), (1, 2, 3), (3, 1, 2)]
        prefixes = [(i,) for i in range(4)] + list(product(range(4), repeat=2))
        pairs = permutations(shapes, 2) if reshape else product(prefixes, repeat=2)
        for left, right in pairs:
            inner = view(kind, x, *left)
            outer = view(kind, inner, *right)
            shared = UOp.sink(outer, inner)
            assert graph_rewrite(shared, pm, bottom_up=True) is shared
            assert inner.__dict__[key] is outer.__dict__[key] is mod._PROVED
            result = graph_rewrite(outer, pm, bottom_up=True)
            expected = right if reshape else right + left
            assert result is view(kind, x, *expected)
            assert result.shape == outer.shape == (expected if reshape else expected + x.shape)
            assert result.__dict__[key] is mod._PROVED
            assert graph_rewrite(shared, pm) is shared
        for bottom_up in (False, True):
            for walk in (False, True):
                orig = UOp.sink(b, a)
                assert graph_rewrite(orig, pm, bottom_up=bottom_up, walk=walk) is orig
                assert graph_rewrite(b, pm, bottom_up=bottom_up, walk=walk) is c
                assert c.__dict__[key] is mod._PROVED and c.shape == b.shape
                assert graph_rewrite(orig, pm, bottom_up=bottom_up, walk=walk) is orig
                assert active.get() is None
        # Reusing the outer value twice leaves just one parent for a.
        assert graph_rewrite(UOp.sink(b, b), pm).src == (c, c)
        other = view(kind, a, *((1, 6) if reshape else (5,)))
        split = UOp.sink(b, other)
        assert graph_rewrite(split, pm) is split
        # Snapshot semantics decline a synthesized edge even when both original edges qualify.
        deeper = view(kind, b, *((1, 6) if reshape else (5,)))
        mid = graph_rewrite(deeper, pm)
        assert mid.src[0] is c and graph_rewrite(mid, pm).src[0] is x
        # The consumer in an opaque CALL body is counted exactly when that body is visited.
        call = UOp.sink(a).call()
        root = UOp.sink(b, call)
        assert graph_rewrite(root, pm).src[0] is c
        assert graph_rewrite(root, pm, enter_calls=True) is root
        # No scan before checks. A shared invalid inner node must still raise.
        invalid = view(kind, x, 7 if reshape else -1)
        bad = view(kind, invalid, 6 if reshape else 2)
        uncertain = view(kind, x, 1, UOp.variable("extent", 1, 8) if reshape else UOp.variable("prefix", -1, 8))
        unknown = view(kind, uncertain, 3, 2)
        with patch.object(Consumers, "discover", side_effect=AssertionError("unexpected scan")):
            assert graph_rewrite(a, pm) is a
            assert graph_rewrite(unknown, pm) is unknown
            assert uncertain.__dict__[key] is mod._UNKNOWN
            try:
                graph_rewrite(UOp.sink(bad, invalid), pm)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid inner node accepted")
            assert key not in invalid.__dict__ and active.get() is None

    # One lazy discovery serves both rules. A nested rewrite restores its caller's scope.
    (a, b, c), (d, e, f) = cases
    with patch.object(Consumers, "discover", autospec=True, side_effect=Consumers.discover) as scans:
        assert graph_rewrite(UOp.sink(b, e, d), pm).src == (c, e, d)
        assert scans.call_count == 1
    outer = Consumers(UOp.sink(a, b), False)
    token = active.set(outer)
    try:
        assert not single_consumer(a, b)
        assert graph_rewrite(e, pm) is f
        assert active.get() is outer and not single_consumer(a, b)
    finally:
        active.reset(token)

if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        graph_tests()
        print(json.dumps(OPS))
    else:
        unittest.main()
