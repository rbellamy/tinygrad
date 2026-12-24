import unittest
from dataclasses import dataclass
from unittest.mock import patch

from tinygrad.uop.ops import Ops, UPat
from tinygrad.codegen.multi import multi_pm
from extra.uop_spec_lab.investigate import fuzz


@dataclass(frozen=True)
class VectorResult(fuzz.Outcome[tuple[int,...]]):
    first: tuple[int,...]
    second: tuple[int,...]


class TestFuzz(unittest.TestCase):
    def setUp(self):
        self.probe = fuzz.Probe("path",("first","second"),UPat(Ops.ADD),multi_pm)
        self.draw = lambda rng,i:[fuzz.Input("test","int",(1,2,3))]
        self.minimize = lambda s,fails:fuzz.shrink(s,fails,chunk=1,simpler=lambda x:[0])

    def run_cases(self, check):
        return fuzz.campaign(5,2,None,draw=self.draw,probe=self.probe,check=check,minimize=self.minimize)

    def test_vector_witness_and_gaps(self):
        def mutant(s,record):
            return VectorResult(s.values,s.values,tuple(x+int(x==2) for x in s.values))
        report = self.run_cases(mutant)
        self.assertEqual(report["mismatches"],{"first":0,"second":2})
        self.assertEqual(report["missing"],4)
        witness, = report["witnesses"]
        self.assertEqual(witness["values"],(2,))
        self.assertEqual(witness["failures"],("second",))

    def test_check_disappears_without_capture(self):
        def unstable(s,record):
            return VectorResult(s.values,s.values if record is None else (),s.values)
        with self.assertRaisesRegex(RuntimeError,"instrumentation-dependent"): self.run_cases(unstable)

    def test_empty_and_partial_inputs(self):
        self.draw = lambda rng,i:[]
        with self.assertRaisesRegex(ValueError,"Empty campaign"): self.run_cases(None)
        with self.assertRaises(ValueError):
            fuzz.shrink(fuzz.Input("x","y",(1,)),lambda s:True,chunk=2,simpler=lambda x:[])

    def test_disabled_capture_does_not_patch_compiler(self):
        with patch("extra.uop_spec_lab.investigate.fuzz.harvest",side_effect=AssertionError):
            self.assertEqual(self.probe.observe("first",lambda:3,None),3)
