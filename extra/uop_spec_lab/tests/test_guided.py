import math, random, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

from tinygrad import dtypes
from tinygrad.uop.ops import GroupOp, Ops
from extra.uop_spec_lab.investigate import ROOT, comparisons, contracts, domains, primitives, read_uir


class TestGuidance(unittest.TestCase):
    def test_attribution(self):
        # The observed mask follows the spec on unordered operands. A hypothetical ordered implementation
        # would agree with the reference instead. A separate finite lane simulates an implementation defect.
        row = dict(case=0,op="le",source="f32-pair",values=[("nan",0),(2,1)],expected=[-3,-3],
                   mask=[7,7],fused=[7,7],swapped=[7,7])
        report = contracts.audit([row],comparisons.REVERSE)
        self.assertEqual(report["mask_by_relation"]["le"],{"implementation_only":1,"shared_discrepancy":1})
        row.update(mask=[-3,-3],fused=[-3,-3],swapped=[-3,-3])
        report = contracts.audit([row],comparisons.REVERSE)
        self.assertEqual(report["mask_by_relation"]["le"],{"specification_only":1,"agree":1})
        self.assertEqual(contracts.classify(1,2,3),"three_way_disagreement")

    def test_contract_drift(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"spec.tex"
            text = (ROOT/"spec/tinyspec.tex").read_text()
            path.write_text(text.replace(contracts.RECIPES["ge"][0],"new recipe"))
            self.assertEqual(contracts.audit([],comparisons.REVERSE,path)["status"],"unavailable")

    def test_native_signatures(self):
        for count,group in enumerate((GroupOp.Unary,GroupOp.Binary,GroupOp.Ternary),1):
            for op in group: self.assertEqual(len(domains.signature(op,dtypes.int32)),count)
        self.assertEqual(domains.signature(Ops.WHERE,dtypes.float),(dtypes.bool,dtypes.float,dtypes.float))
        with self.assertRaises(ValueError): domains.arity(Ops.AFTER)
        arities = domains.check_arity(GroupOp.Comparison | {Ops.WHERE})
        self.assertEqual(len(arities["rows"]),16)
        self.assertFalse(arities["rejected_valid"])

    def test_domain_edges(self):
        for dt in dtypes.ints:
            xs = domains.values(dt,random.Random(8))
            self.assertEqual((min(xs),max(xs)),(dt.min,dt.max))
        for dt in (dtypes.half,dtypes.float,dtypes.double):
            xs = domains.values(dt,random.Random(8))
            self.assertTrue(any(math.isnan(x) for x in xs))
            self.assertIn("-0.0",list(map(primitives.encode,xs)))
            self.assertTrue(all(math.isnan(x) or dt.const(x)==x for x in xs))
        with self.assertRaises(ValueError): domains.values(dtypes.weakfloat,random.Random(0))

    def test_feedback_uses_actual_coverage(self):
        coverage = dict(opcodes=dict(CMPLT=dict(before=1,after=0),CMPEQ=dict(before=0,after=1),CMPNE=dict(before=0,after=0)))
        with tempfile.TemporaryDirectory() as folder, patch.object(domains,"host_types",return_value=(dtypes.float,)):
            report = primitives.fill_gaps(coverage,3,Path(folder))
            self.assertEqual(report["requested"],["CMPNE"])
            self.assertEqual(report["checked"],1)
            self.assertFalse(report["unobserved"])
            name = report["rows"][0]["stages"][0]["graph"]
            graph = read_uir((Path(folder)/f"{name}.before.uir").read_text())
            self.assertTrue(any(u.op is Ops.CMPNE for u in graph.toposort()))
            coverage["opcodes"]["CMPNE"]["before"] = 1
            self.assertEqual(primitives.fill_gaps(coverage,3)["attempts"],0)

    def test_no_false_coverage(self):
        coverage = dict(opcodes=dict(CMPNE=dict(before=0,after=0),STORE=dict(before=0,after=0)))
        with patch.object(domains,"host_types",return_value=(dtypes.int,)), patch.object(primitives,"type_verify",side_effect=ValueError("invalid")):
            result = primitives.fill_gaps(coverage,0)
        self.assertEqual(result["checked"],0)
        self.assertEqual(result["unobserved"],["CMPNE","STORE"])
        self.assertEqual(len(result["errors"]),2)

    def test_wrong_reference_is_detected(self):
        with patch.dict(primitives.REFERENCES,{Ops.CMPEQ:lambda a,b:a!=b}):
            row = primitives.exercise(Ops.CMPEQ,dtypes.int,0)
        self.assertEqual(len(row["wrong"]),row["lanes"])
