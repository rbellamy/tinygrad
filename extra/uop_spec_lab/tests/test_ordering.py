"""Mutation and graph witnesses for variadic ordering and barrier scopes."""
from __future__ import annotations

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from generate import HERE, ORDERING, generate
from generated import after_verified as after, barrier_verified as barrier
from ordering_lab import prepare
from run import run
from tinygrad import UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import AxisType, Ops, PatternMatcher, UPat, graph_rewrite
from tinygrad.uop.spec import spec_shared
from tinygrad.uop.symbolic import symbolic

# Use stock dispatch for unit tests. test_staged runs the generated predicates in the patched matcher compiler.
implicit = PatternMatcher([(UPat(p.op, name="root"), fn) for p, fn in barrier.IMPLICIT_BARRIERS_RULES])
cleanup = PatternMatcher([(UPat(p.op, name="root"), fn) for p, fn in after.SYMBOLIC_RULES])


def emit(src: str) -> str:
    return generate(src, backend="verified", strategy="transitive")


class TestOrdering(unittest.TestCase):
    def setUp(self) -> None:
        self.local = UOp.placeholder((4,), dtypes.int, slot=90, addrspace=AddrSpace.LOCAL)
        self.other = UOp.placeholder((4,), dtypes.int, slot=91, addrspace=AddrSpace.LOCAL)
        self.buf = UOp.param(92, dtypes.int, 4)

    def test_contracts(self) -> None:
        for op in ORDERING:
            text = (HERE / "spec" / f"{op.lower()}.tspec").read_text()
            self.assertEqual(emit(text), (HERE / "generated" / f"{op.lower()}_verified.py").read_text())
            self.assertNotIn("def rewrite_", emit(text.split("orient ")[0]))
            with self.assertRaises(ValueError):
                generate(text)
            for line in text.splitlines():
                if line.strip().startswith(("use ", "scope ", "derives ", "requires ", "when ", "retain ")):
                    with self.subTest(op=op, line=line), self.assertRaises(ValueError):
                        emit(text.replace(line + "\n", "", 1))
            for a, b in (("as dependency", "as read"), ("as fence", "as workgroup"), (", LOAD", ""),
                         ("normalize(deps)", "deps"), ("returned(x, call), tail", "returned(x, call), single(call)"),
                         ("and pending_local_write(deps)", ""), ("and local_reuse(edge)", ""),
                         ("BARRIER(single(body(edge)))", "body(edge)"), ("in inline_calls", "in symbolic"),
                         ("in implicit_barriers", "in data_invalid"), ("ended(deps)", "ended(single(x))")):
                if a in text:
                    with self.subTest(op=op, mutation=b), self.assertRaises(ValueError):
                        emit(text.replace(a, b))

    def test_roles_ranges_and_scope(self) -> None:
        x = self.buf
        i, j = UOp.range(4, 0), UOp.range(4, 1)
        a, b = x.index(i).store(1).end(i), x.index(j).store(2).end(j)
        wait = a.barrier(b, a, arg="system")
        root = x.after(b).after(wait)
        self.assertEqual(after.uses(root), ((0, "value", root.src[0]), (1, "dependency", wait)))
        self.assertEqual(barrier.uses(wait), tuple((k, "dependency", node) for k, node in enumerate((a, b, a))))
        for module, node in ((after, root), (barrier, wait)):
            self.assertEqual(module.ended_ranges(node.src), (i, j, i))
            self.assertEqual(module.ended_ranges(node.src), node.ended_ranges)
            self.assertEqual(module.infer_shape(node.src), node._shape)
            self.assertIs(module.infer_dtype(node.src), node.dtype)
        self.assertTrue(barrier.structure(UOp(Ops.BARRIER)))
        self.assertFalse(barrier.structure(wait.replace(arg="unknown")))
        self.assertFalse(after.structure(UOp(Ops.AFTER)))
        self.assertFalse(after.structure(wait.after(a)))
        self.assertFalse(barrier.synchronized(wait))
        self.assertTrue(barrier.synchronized(wait.barrier()))
        for value in (x, x.index(0), UOp.const(0), UOp(Ops.NOOP), x.index(0).load() + 1):
            self.assertEqual(after.structure(value.after(a)), spec_shared.rewrite(value.after(a)))

    def test_dependency_boundary(self) -> None:
        x, y = self.buf, self.local
        a, b = x.index(0).store(1), y.index(0).store(2)
        read = x.index(1).load()
        call = UOp.sink(b).call(x)
        deps = (a, b.barrier(), read, call, UOp.const(3), UOp.sink(read, a))
        for d0, d1 in product(deps, repeat=2):
            root = x.after(d0, d1, d0)
            self.assertIs(graph_rewrite(root, cleanup), graph_rewrite(root, symbolic))
        self.assertIs(graph_rewrite(UOp(Ops.AFTER, (x,)), cleanup), x)
        self.assertIs(graph_rewrite(y.after(call), implicit), y.after(call))
        r = UOp.range(4, 0)
        load = x.index(r).load()
        root = x.after(load.reduce(r, arg=Ops.ADD))
        self.assertIs(graph_rewrite(root, cleanup), x.after(UOp(Ops.NOOP).after(load).end(r)))

    def test_private_result_and_tail(self) -> None:
        x = UOp.alloc((4,), dtypes.int)
        a, b = self.buf.index(1).store(8), self.buf.index(2).store(9)
        root = x.after(UOp.sink(x.store(self.buf)), a, b)
        self.assertIs(after.rewrite_inline_output(root), self.buf.after(a, b))

    def test_read_barrier(self) -> None:
        x, y = self.local, self.buf
        write = x.index(0).store(7)
        fence = write.barrier(arg="system")
        for dep in (write, fence, UOp.sink(write, fence), write.barrier(), write.barrier().barrier(arg="system"), y.index(0).store(1)):
            root = x.after(dep)
            out = graph_rewrite(root, implicit)
            self.assertIs(out, x.after(dep.barrier()) if dep in (write, fence, UOp.sink(write, fence)) else root)
            self.assertIs(graph_rewrite(out, implicit), out)
            self.assertIs(graph_rewrite(y.after(dep), implicit), y.after(dep))

    def test_loop_hazards(self) -> None:
        for backedge, count, same, sync in product((False, True), (1, 4), (False, True), ("none", "workgroup", "system")):
            with self.subTest(backedge=backedge, count=count, same=same, sync=sync):
                r = UOp.range(count, 0, AxisType.LOOP)
                write = self.local.index(r).store(1)
                buf = self.local if same else self.other
                body = self.buf.index(r).store(buf.after(write.barrier()).index(0).load())
                if sync != "none":
                    body = body.barrier(arg="system" if sync == "system" else None)
                root = body.backedge(r, r < 2) if backedge else body.end(r)
                required = same and count > 1 and sync != "workgroup"
                expected = root.replace(src=(body.barrier(), *root.src[1:])) if required else root
                self.assertIs(graph_rewrite(root, implicit), expected)
                self.assertIs(graph_rewrite(expected, implicit), expected)

    def test_staged(self) -> None:
        with TemporaryDirectory() as tmp:
            trees = prepare(HERE.parents[1], Path(tmp))
            rows = {key: run(tree, "ordering_check.py", "--worker") for key, tree in trees.items()}
            self.assertEqual(rows["fixed"], rows["generated"])
            self.assertNotEqual(rows["handwritten"]["writes"], rows["generated"]["writes"])
            self.assertNotEqual(rows["handwritten"]["rendered"], rows["generated"]["rendered"])
