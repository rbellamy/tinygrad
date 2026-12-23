"""Mutation tests for PERMUTE, its generated proofs and the changing consumer graph."""
from __future__ import annotations

from itertools import permutations, product
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from generate import HERE, generate
from incremental import prepare
from run import run

SPEC = (HERE / "spec" / "permute.tspec").read_text()

class TestIncremental(unittest.TestCase):
    def test_regeneration(self) -> None:
        source = generate(SPEC, strategy="transitive", backend="verified")
        self.assertEqual(source, (HERE / "generated" / "permute_verified.py").read_text())
        self.assertIn("inner1.marg[i] for i in root.marg", source)
        guarded = generate(SPEC.rstrip()+" if single_consumer", strategy="transitive", backend="verified")
        self.assertLess(guarded.index("defined(root)"), guarded.index("single_consumer("))
        self.assertLess(guarded.index("single_consumer("), guarded.index("order = tuple(inner1"))
        self.assertNotIn("v_a:", guarded)
        self.assertNotIn("v_b:", guarded)

    def test_reject_invalid_changes(self) -> None:
        for old,new in [
            ("compose_axes(a, b)", "compose_axes(b, a)"),
            ("compose_axes(a, b)", "a"),
            ("reorder(x.shape, p)", "x.shape"),
            ("reindex(x, p)", "row_major_sequence(x)"),
            ("permutation(p, rank(x.shape))", "permutation(p, 3)"),
            ("requires permutation(p, rank(x.shape))", ""),
            ("requires permutation", "requires rank(x.shape) == 3\n  requires permutation"),
            ("valid(PERMUTE(x, a)) and ", ""),
            ("p: Axes", "p: Shape")]:
            with self.subTest(replace=old), self.assertRaises(ValueError):
                generate(SPEC.replace(old, new), strategy="transitive", backend="verified")

    def test_staged(self) -> None:
        with TemporaryDirectory() as tmp:
            tree = prepare(HERE.parents[1], Path(tmp))["incremental"]
            self.assertEqual(run(tree, "test_incremental.py", "--worker"),
                             {"pairs": 1232, "mutations": 512, "previous": 128})

def axes_tests() -> int:
    import numpy as np
    from tinygrad import Tensor, dtypes
    from tinygrad.codegen.indexing import apply_movement_op
    from tinygrad.uop import permute_generated as mod
    from tinygrad.uop.consumer import active, Consumers
    from tinygrad.uop.ops import Ops, PatternMatcher, UOp, graph_rewrite, shape_to_shape_arg
    from tinygrad.uop.spec import spec_tensor
    pm = PatternMatcher(mod.MOVEMENT_RULES)
    def view(x: UOp, order: tuple) -> UOp:
        return UOp(Ops.PERMUTE, (x, shape_to_shape_arg(order)))

    count = 0
    for slot, shape in enumerate(((2, 3), (2, 2), (2, 3, 4), (2, 2, 2), (2, 3, 1, 2), (2, 0, 2, 1))):
        x = UOp.param(20+slot, dtypes.int, shape)
        data = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
        rank = len(shape)
        idx = tuple(UOp.const(i+100) for i in range(rank))
        for a,b in product(permutations(range(rank)), repeat=2):
            inner = view(x, a)
            outer = view(inner, b)
            assert spec_tensor.rewrite(inner) is spec_tensor.rewrite(outer) is True
            result = graph_rewrite(outer, pm, bottom_up=True)
            expected = data.transpose(a).transpose(b)
            combined = tuple(a[i] for i in b)
            assert result.shape == expected.shape and result.dtype == x.dtype
            if combined == tuple(range(rank)):
                assert result is x
            else:
                assert result is view(x, combined) and result.__dict__["_permute_valid"] is mod._PROVED
            assert mod.preserves(data.tobytes(), expected.tobytes(), shape, combined)
            mid = apply_movement_op(Ops.PERMUTE, inner.shape, b, idx)
            assert apply_movement_op(Ops.PERMUTE, shape, a, mid) == apply_movement_op(Ops.PERMUTE, shape, combined, idx)
            root = UOp.sink(outer, inner)
            assert graph_rewrite(root, pm, bottom_up=True) is root
            count += 1

    raw = bytes(range(8))
    assert not mod.preserves(raw, raw, (2, 2, 2), (1, 0, 2))
    x = UOp.param(500, dtypes.int, (2, 3, 4))
    a = view(x, (2, 0, 1))
    b = view(a, (2, 1, 0))
    assert pm.rewrite(b) is None
    with patch.object(Consumers, "discover", side_effect=AssertionError("invalid premise reached the consumer guard")):
        for axes in ((0, 1, 1), (0, -1, 2), (3, 1, 0), (0, 1), (0, 1, 2, 3),
                     (UOp.variable("unknown_axis", 0, 2), 1, 2)):
            assert not mod.proven(x.shape, axes)
            bad = view(x, axes)
            for node in (view(bad, (0, 1, 2)), view(a, axes)):
                try:
                    graph_rewrite(node, pm, bottom_up=True)
                except ValueError:
                    pass
                else:
                    raise AssertionError("invalid permutation was hidden")
                assert "_permute_valid" not in node.__dict__ and active.get() is None
    for node in (UOp(Ops.PERMUTE, (x,)), UOp(Ops.PERMUTE, (x, UOp.const(0))), view(x, (0, 0, 1))):
        assert spec_tensor.rewrite(node) is not True
    try:
        mod.infer_node(a, tuple(list(x.shape)))
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a foreign predecessor shape")
    token = active.set(Consumers(b, False))
    try:
        assert mod.rewrite_compose(b, a, x.src[0]) is None
        a.__dict__["_permute_valid"] = object()
        assert mod.rewrite_compose(b, a, x) is view(x, (1, 0, 2))
        assert a.__dict__["_permute_valid"] is mod._PROVED
    finally:
        active.reset(token)
    n = UOp.variable("axis_extent", 1, 7)
    assert mod.infer_shape((2, n, 3), (1, 0, 2)) == (n, 2, 3)
    t = Tensor.empty(2, 3, 4)
    assert t.permute(-1, 0, 1).shape == (4, 2, 3)
    assert t.permute(0, 1, 2).uop is t.uop
    return count

def mutations() -> int:
    from tinygrad import dtypes
    from tinygrad.uop.consumer_reuse import Handoff
    from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat, graph_rewrite
    replace = PatternMatcher([(UPat(tuple(Ops), name="node"), lambda ctx, node: ctx.get(node))])
    rng = random.Random(29183)
    for trial in range(512):
        pool = [UOp.param(i, dtypes.int, (8,)) for i in range(8)]
        changes: dict[UOp, UOp] = {}
        for i in range(40):
            a = rng.choice(pool)
            b = a if rng.randrange(4) == 0 else rng.choice(pool)
            node = UOp(Ops.ADD if i%2 else Ops.MUL, (a,b))
            if rng.randrange(3) == 0 and node not in pool:
                # Replacing by an immediate operand strictly decreases the expression.
                changes[node] = rng.choice((a, b))
            pool.append(node)
        # Shared edges, repeated inputs, disconnected old branches and opaque call bodies.
        sink = UOp.sink(*pool[-7:], pool[-1], UOp.sink(*pool[8:13]).call(pool[2], pool[2]))
        enter = bool(trial%2)
        h = Handoff()
        out = graph_rewrite(sink, replace, ctx=changes, collect=h, enter_calls=enter)
        assert out is graph_rewrite(sink, replace, ctx=changes, enter_calls=enter)
        refs: dict[UOp, set[UOp]] = {u: set() for u in out.toposort(enter_calls=enter)}
        for parent in refs:
            for child in parent.src if enter else parent.src_without_body:
                refs[child].add(parent)
        expected = {u: next(iter(v)) if len(v) == 1 else None for u,v in refs.items()}
        assert h.take(out, enter).owners == expected, trial
    return 512

if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        import tinygrad
        from test_reuse import verify
        assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
        print(json.dumps({"pairs": axes_tests(), "mutations": mutations(), "previous": verify("incremental")}))
    else:
        unittest.main()
