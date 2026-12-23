"""Access declarations, negative proofs, operand roles and real compiler integration."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from access_lab import prepare
from generate import ACCESS, HERE, generate
import access_ops
from generated import load_verified as load
from generated import store_verified as store
from run import run
from tinygrad import UOp, dtypes
from tinygrad.helpers import Context
from tinygrad.uop.ops import Ops, ParamArg
from tinygrad.uop.spec import matches_dtype, spec_shared


def emit(text: str) -> str:
    return generate(text, backend="verified", strategy="transitive")


class TestAccess(unittest.TestCase):
    def test_declarations(self) -> None:
        for op in ACCESS:
            src = (HERE / "spec" / f"{op.lower()}.tspec").read_text()
            self.assertEqual(emit(src), (HERE / "generated" / f"{op.lower()}_verified.py").read_text())
            self.assertNotIn("def rewrite_", emit(src.split("orient ")[0]))
            with self.assertRaises(ValueError):
                generate(src)
            for line in src.splitlines():
                if line.strip().startswith(("use ", "derives ", "requires ", "when ")):
                    with self.subTest(op=op, line=line), self.assertRaises(ValueError):
                        emit(src.replace(line + "\n", "", 1))
            for old, new in (("as read", "as write"), ("as write", "as read"), ("as fallback", "as value"),
                             ("as predicate", "as read"), ("gate: Tensor", "gate: DType"), ("as value", "as read"),
                             ("optional (alt: Tensor, gate: Tensor)", "optional (gate: Tensor, alt: Tensor)"),
                             ("use addr as read", "use addr as read\n  use addr as read"),
                             ("done: Effect", "done: Tensor"), ("addr.shape", "addr.dtype"),
                             ("and nonvolatile(addr)", ""), ("and fallback_shape(alt, addr)", ""),
                             ("single_coordinate(addr)", "simple_index(addr)"), ("inverse(gate)", "gate"),
                             ("after_operands(addr, data)", "after_address(addr)"), ("== alt", "== addr"),
                             ("== zero_like(addr)", "== addr"), ("in data_invalid", "in symbolic"),
                             ("in symbolic", "in symbolic if single_consumer"), ("LOAD(addr)))", "LOAD(data)))")):
                if old in src:
                    with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                        emit(src.replace(old, new))
            # Names are bindings. Source order within a scope is independent of operand position.
            self.assertEqual(emit(re.sub(r"\baddr\b", "p", src)), emit(src))

    def test_roles_follow_slots(self) -> None:
        x = UOp.param(0, dtypes.bool, 4).index(0)
        g = UOp.const(True)
        self.assertEqual(store.uses(UOp(Ops.STORE, (x, x, g))), ((0, "write", x), (1, "value", x), (2, "predicate", g)))
        self.assertEqual(load.uses(x.load(g, g)), ((0, "read", x), (1, "fallback", g), (2, "predicate", g)))
        self.assertEqual(load.uses(x.load()), ((0, "read", x),))
        with self.assertRaises(ValueError):
            load.uses(x.load(g))
        with self.assertRaises(ValueError):
            store.uses(x.load())
        for gate in ((), (g,)):
            root = UOp(Ops.STORE, (x, x, *gate))
            touched: list[UOp] = []
            def materialize(operand: UOp) -> UOp:
                touched.append(operand)
                return operand.load()
            self.assertEqual(store.add_value_load(root, materialize).src, (x, x.load(), *gate))
            self.assertEqual(touched, [x])

    def test_structural_parity(self) -> None:
        buf = UOp.param(0, dtypes.int, 4)
        i = buf.index(0)
        gate = UOp.const(False)
        scalar = UOp.const(1, dtypes.int)
        bad = UOp.const(1., dtypes.float)
        for op, mod in ((Ops.LOAD, load), (Ops.STORE, store)):
            for addr, data, g in product((i, i.cast(dtypes.int16), buf.index(UOp.invalid()), buf, scalar),
                                         (scalar, UOp.const(0), UOp.invalid(), bad), (gate, bad)):
                for args in ((addr,), (addr, data), (addr, data, g)):
                    root = UOp(op, args)
                    self.assertEqual(mod.structure(root) is True, spec_shared.rewrite(root) is True)
        for width in (1, 4):
            vector = UOp.param(1, dtypes.int, width)
            malformed = buf.index(UOp.invalid()).load(vector, gate)
            self.assertIs(load.structure(malformed), False)
            self.assertIsNone(load.rewrite_masked_fallback(malformed))

    def test_declaration_proof(self) -> None:
        # The fast case proves both properties without populating recursive shape/dtype caches.
        base = UOp(Ops.PARAM, (UOp.const(8),), ParamArg(73, dtypes.int))
        invalid = UOp(Ops.INDEX, (base, UOp.invalid()))
        self.assertTrue(access_ops.compatible_fallback(invalid, UOp.const(7, dtypes.int)))
        self.assertTrue({"_shape", "dtype"}.isdisjoint(invalid.__dict__))
        self.assertTrue({"_shape", "dtype"}.isdisjoint(base.__dict__))
        image = UOp(Ops.PARAM, (UOp.const(24),), ParamArg(74, dtypes.half, image=(2, 3)))
        targets = [invalid, invalid.cast(dtypes.int16), base.index(UOp.const(0)),
                   base.reshape((2, 4)).index(UOp.invalid()), base.index(UOp.const((0, 1))),
                   image.index(UOp.invalid()), image.index(0, 0, 0), base.after(UOp(Ops.BARRIER)).index(0)]
        alternatives = [UOp.param(i+100, dtype, shape) for i, (dtype, shape) in
                        enumerate(product((dtypes.int, dtypes.int16, dtypes.float, dtypes.half), ((), (1,), (2,), (4,), (3, 4))))]
        for addr, alt in product(targets, [*alternatives, UOp.invalid()]):
            self.assertEqual(access_ops.compatible_fallback(addr, alt), matches_dtype(alt, addr.dtype) and alt._shape == addr._shape)
        a = UOp.variable("compare", 0, 10)
        for gate in (a < 3, a.eq(3), a.ne(3), a, UOp.const(False), UOp.invalid()):
            self.assertEqual(access_ops.boolean(gate), gate.dtype is dtypes.bool)

    def test_gate_reaches_bounds_checker(self) -> None:
        i = UOp.param(0, dtypes.int, 4).index(5)
        gate, value = UOp.const(False), UOp.const(2, dtypes.int)
        with Context(CHECK_OOB=1), patch("tinygrad.uop.spec.validate_index", return_value=False) as validate:
            for mod, root in ((load, i.load(value, gate)), (store, i.store(value, gate)),
                              (load, i.cast(dtypes.int16).load()), (store, i.store(value))):
                self.assertIs(mod.structure(root), False)
                validate.assert_called_once_with(i, gate if len(root.src) == 3 else None)
                validate.reset_mock()

    def test_raw_guards(self) -> None:
        g = UOp.variable("g", 0, 1).ne(0)
        data = UOp.const(1, dtypes.int)
        for volatile in (False, True):
            buf = UOp.param(0, dtypes.int, 4, volatile=volatile)
            addr = buf.index(0)
            for index in (addr, buf.after(UOp(Ops.BARRIER)).index(1), buf.bitcast(dtypes.uint).index(2)):
                root = index.store(index.load())
                answer = store.rewrite_redundant(root)
                self.assertEqual(answer is None, volatile)
                if not volatile:
                    self.assertIs(answer, UOp(Ops.NOOP).after(index))
            self.assertIsNone(store.rewrite_redundant(addr.store(buf.index(1).load())))
            self.assertIsNone(store.rewrite_redundant(addr.store(buf.after(addr.store(data)).index(0).load())))
            for fn, value, cond in ((store.rewrite_write_if, g.where(data, addr.load()), g),
                                    (store.rewrite_write_unless, g.where(addr.load(), data), g.logical_not())):
                out = fn(addr.store(value))
                self.assertIs(out, None if volatile else buf.index(addr.src[1].valid(cond)).store(data))
            invalid = buf.index(UOp.invalid())
            self.assertIs(load.rewrite_masked_zero(invalid.load()), UOp.const(0, buf.dtype))
            self.assertIs(load.rewrite_masked_fallback(invalid.load(data, g)), data)
            self.assertIs(store.rewrite_masked_write(invalid.store(data)), UOp(Ops.NOOP).after(invalid, data))
            self.assertIs(store.rewrite_masked_value(addr.store(UOp.invalid())), UOp(Ops.NOOP).after(addr, UOp.invalid()))

    def test_integrated(self) -> None:
        with TemporaryDirectory() as tmp:
            for name, tree in prepare(HERE.parents[1], Path(tmp)).items():
                result = run(tree, "access_check.py", "--worker")
                self.assertEqual(result["volatile_load_retained"], [name != "handwritten"] * 3)
                self.assertEqual(result["gated"], [10, 11, 12, 0, 0, -1])
