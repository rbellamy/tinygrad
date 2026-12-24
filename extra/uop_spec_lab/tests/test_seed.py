"""A deliberately small interface between the two math rows and the stock late pass."""
from itertools import product
from pathlib import Path
import re
import unittest

from seed import arity, selection
from tinygrad import dtypes
from tinygrad.codegen.decomp.op import get_late_rewrite_patterns
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UOp, UPat
from tinygrad.uop.spec import spec_program, spec_tensor, type_verify

TEX = (Path(__file__).resolve().parents[3] / "spec/tinyspec.tex").read_text()


def equation(op: Ops, source: str = TEX) -> str:
    # Fixture for the document's current table layout. Fail on a missing or duplicate row.
    rhs, = [line.split("&")[1] for line in source.splitlines() if line.startswith(r"\op{" + op.name.title() + "} &")]
    return re.sub(r"\\op\{(\w+)\}", r"\1", rhs.replace("$", "").replace(r"\,", "")).strip()


class TestSeed(unittest.TestCase):
    def test_selection(self) -> None:
        # Only these two reverse directions are authorized by the existing pass.
        sub, mac = (selection(op, equation(op)) for op in (Ops.SUB, Ops.MULACC))
        for neg, minus, fused in product((False, True), repeat=3):
            allowed = tuple(op for enabled, op in ((neg, Ops.NEG), (minus, Ops.SUB), (fused, Ops.MULACC)) if enabled)
            stock = get_late_rewrite_patterns(allowed, True)
            rules = ([sub] if neg and minus else []) + ([mac] if fused else [])
            for compiled in (False, True):
                pm = PatternMatcher(rules, compiled=compiled)
                for dtype in (dtypes.int32, dtypes.float32):
                    a, b, c = (UOp.const(i, dtype) for i in (7, 3, 5))
                    n, m, rev = b.alu(Ops.NEG), a*b, b*a
                    cases = (a+n, n+a, m+c, c+m, rev+c, c+rev, a+b, a*c, a+n.alu(Ops.NEG), n+m)
                    for node in cases:
                        self.assertIs(pm.rewrite(node), stock.rewrite(node))
                    self.assertIs(pm.rewrite(a+n), a.alu(Ops.SUB, b) if neg and minus else None)
                    self.assertIs(pm.rewrite(m+c), a.alu(Ops.MULACC, b, c) if fused else None)

    def test_source_controls_recognition(self) -> None:
        a, b = UOp.const(2), UOp.const(3)
        node = a+b.alu(Ops.NEG)
        changed = TEX.replace(r"\op{Add}($A$, \op{Neg}($B$))", r"\op{Mul}($A$, \op{Neg}($B$))")
        pm = PatternMatcher([selection(Ops.SUB, equation(Ops.SUB, changed))])
        self.assertIsNone(pm.rewrite(node))
        for bad in ("A", "Add(A,A)", "Add(A)", "Add(A,C)", "Load(A,B)", "f.Add(A,B)", "Add(A,B,x=2)", "Add(A,0)"):
            with self.assertRaises(ValueError):
                selection(Ops.SUB, bad)

    def test_unary_guard(self) -> None:
        # Use native classifications to include TRUNC without an operation-specific branch.
        a, b = UOp.const(2.25, dtypes.float), UOp.const(-3.5, dtypes.float)
        guard = PatternMatcher([(UPat(GroupOp.Unary, name="x"), lambda x: False if len(x.src) != arity(x.op) else None)])
        for spec in (spec_tensor, spec_program):
            for op in (Ops.TRUNC, Ops.RECIP):
                type_verify(UOp(op, (a,)), guard + spec)
                with self.assertRaises(RuntimeError):
                    type_verify(UOp(op, (a, b)), guard + spec)
