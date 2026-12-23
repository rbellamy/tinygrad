"""Compare the new producer handoff with an independent traversal of its result."""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from generate import HERE
from reuse import prepare, REUSE
from run import run

class TestReuse(unittest.TestCase):
    def test_staged_drivers(self) -> None:
        with TemporaryDirectory() as tmp:
            trees = prepare(HERE.parents[1], Path(tmp))
            for policy in REUSE:
                with self.subTest(policy=policy):
                    self.assertEqual(run(trees[policy], "test_reuse.py", "--worker", policy), 128)

def verify(policy: str) -> int:
    import tinygrad
    from tinygrad import dtypes
    from tinygrad.uop.consumer import Consumers, active
    from tinygrad.uop.consumer_reuse import Handoff, FromOrder
    from tinygrad.uop.movement import mop_cleanup
    from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat, graph_rewrite, shape_to_shape_arg
    from test_composition import graph_tests
    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    graph_tests()
    replace = PatternMatcher([(UPat(tuple(Ops), name="node"), lambda ctx, node: ctx.get(node))])
    handoff = Handoff()

    def verify_graph(sink: UOp, substitutions: dict[UOp, UOp], enter: bool = False) -> UOp:
        out = graph_rewrite(sink, replace, ctx=substitutions, enter_calls=enter, collect=handoff)
        assert out is graph_rewrite(sink, replace, ctx=substitutions, enter_calls=enter)
        info = handoff.pending
        assert info is not None and info.sink is out
        assert isinstance(info, FromOrder) == (policy == "order" or (policy == "fused" and sink is not out))
        expected = Consumers(out, enter).discover()
        actual = info.owners if info.owners is not None else info.discover()
        assert all(k in actual and actual[k] is v for k, v in expected.items())
        assert all(u in expected or u is out for u in actual if u.op in (Ops.RESHAPE, Ops.EXPAND))
        reference = graph_rewrite(out, mop_cleanup, bottom_up=True, enter_calls=enter)
        with patch.object(Consumers, "discover", side_effect=AssertionError("unexpected rescan")):
            reused = graph_rewrite(out, mop_cleanup, bottom_up=True, enter_calls=enter, reuse=handoff)
        assert handoff.pending is None and active.get() is None and reference is reused
        return reused

    def move(x: UOp, op: Ops, *dims: int | UOp) -> UOp:
        return UOp(op, (x, shape_to_shape_arg(dims)))

    x, y = (UOp.param(i, dtypes.int, (6,)) for i in (1, 2))
    for op in (Ops.RESHAPE, Ops.EXPAND):
        a = move(x, op, *((2, 3) if op is Ops.RESHAPE else (2,)))
        b = move(a, op, *((3, 2) if op is Ops.RESHAPE else (4,)))
        other = UOp(Ops.NEG, (a,))
        # Every vertex is in one connected component in both graphs. Only the fork has two consumers of a.
        chain = UOp.sink(b, UOp(Ops.NEG, (b,)))
        fork = UOp.sink(b, other)
        assert verify_graph(chain, {}).src[0] is not b
        assert verify_graph(fork, {}) is fork
        # Dead consumers of live nodes must not survive in the ownership index.
        dead = UOp(Ops.NEG, (other,))
        assert verify_graph(UOp.sink(b, dead), {dead: y}).src[0] is not b
        assert verify_graph(UOp.sink(b, y), {y: other}) is fork
        opaque = UOp.sink(b, UOp.sink(a).call())
        assert verify_graph(opaque, {}).src[0] is not b
        assert verify_graph(opaque, {}, True) is opaque
        # A producer on another sink or with a different CALL boundary forces an independent scan.
        for root, enter in ((fork, False), (opaque, True)):
            graph_rewrite(chain if root is fork else root, replace, ctx={}, collect=handoff)
            assert graph_rewrite(root, mop_cleanup, bottom_up=True, enter_calls=enter, reuse=handoff) is root
            assert handoff.pending is None
        for option in ({"walk": True}, {"bottom_up": True}, {"bpm": PatternMatcher([])}):
            graph_rewrite(chain, replace, ctx={}, collect=handoff)
            graph_rewrite(fork, replace, ctx={}, collect=handoff, **option)
            assert handoff.pending is None
        # Validity must short-circuit before consulting even a fully populated ownership map.
        bad = move(move(x, op, 7 if op is Ops.RESHAPE else -1), op, 3, 2)
        graph_rewrite(bad, replace, ctx={}, collect=handoff)
        try:
            graph_rewrite(bad, mop_cleanup, bottom_up=True, reuse=handoff)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid input accepted")
        assert active.get() is None and handoff.pending is None
        unknown = move(move(x, op, 1, UOp.variable("uncertain", -1, 8)), op, 3, 2)
        assert verify_graph(unknown, {}) is unknown

    # Merge inputs, prune subgraphs and introduce new parents. The rewrite order includes aliases and unreachable nodes.
    rng = random.Random(542019)
    for i in range(128):
        sources = [UOp.param(50+j, dtypes.int, (6,)) for j in range(6)]
        outputs, changes = [], {}
        for j, base in enumerate(sources):
            op = rng.choice((Ops.RESHAPE, Ops.EXPAND))
            a = move(base, op, *((2, 3) if op is Ops.RESHAPE else (2,)))
            b = move(a, op, *((3, 2) if op is Ops.RESHAPE else (rng.randrange(1, 7),)))
            branch = UOp(Ops.NEG, (UOp(Ops.NEG, (a,)),))
            outputs.append(b)
            if rng.getrandbits(1):
                outputs.append(branch)
                if rng.getrandbits(1):
                    changes[branch] = y
            if j and rng.getrandbits(1):
                changes[base] = sources[0]
        rng.shuffle(outputs)
        verify_graph(UOp.sink(*outputs), changes, bool(i%2))
    return 128

if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(verify(sys.argv[2])))
    else:
        unittest.main()
