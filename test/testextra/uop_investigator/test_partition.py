import math, unittest
from unittest.mock import patch
from tinygrad.codegen import prepare
from tinygrad import Context, UOp
from tinygrad.uop.ops import Ops, UPat
from tinygrad.uop.uir import render_uir

from extra.uop_investigator import Case, investigate, read_uir
from extra.uop_investigator.fuzz import Partition as Sample, PartitionResult as Result, partition as campaign, generate
from extra.uop_investigator.fuzz import check_partition as check, shrink_partition as shrink
from extra.uop_investigator import harvest


class TestPartition(unittest.TestCase):
    def test_valid_paired_samples(self):
        rows = list(generate(7,30))
        self.assertEqual(rows,list(generate(7,30)))
        self.assertNotEqual(rows,list(generate(8,30)))
        self.assertEqual(len(rows),180)
        for i,row in enumerate(rows):
            self.assertIn(len(row.values),(2,4,8))
            self.assertLessEqual(max(map(abs,row.values)),2048)
            if row.op=="prod": self.assertLessEqual(math.prod(map(abs,row.values)),65504)
            if row.source=="f16": self.assertEqual(rows[i+3],Sample(row.op,"f32",row.values))
        with self.assertRaises(ValueError): list(generate(0,0))

    def test_shrink_preserves_partition(self):
        def failure(s: Sample) -> bool:
            self.assertEqual(len(s.values)%2,0)
            self.assertGreaterEqual(len(s.values),2)
            return sum(s.values)>100
        reduced = shrink(Sample("sum","f16",(0,0,51,52,0,0)),failure)
        self.assertTrue(failure(reduced))
        self.assertEqual(len(reduced.values),2)

    def test_missing_is_separate_from_a_value_mismatch(self):
        def fake(s, capture=None):
            x = s.expected()
            return Result(x,x,x+int(s.source=="f16" and s.op=="sum"),x)
        with patch("extra.uop_investigator.fuzz.check_partition",fake):
            report = campaign(0,2)
        self.assertEqual(report["missing"],24)
        self.assertEqual(report["mismatches"],dict(local=0,sharded=2,disabled=0))
        self.assertEqual(len(report["witnesses"]),1)
        self.assertEqual(report["witnesses"][0]["failures"],("sharded",))

    def test_harvest_and_replay(self):
        prior = prepare.graph_rewrite
        seen = set()
        def verify(cast: int, stage: str, before: UOp, after: UOp) -> None:
            self.assertIs(prepare.graph_rewrite,prior)
            self.assertEqual(stage,"multi_pm")
            self.assertIn(Ops.ALLREDUCE,{u.op for u in after.toposort()})
            case = Case("captured",read_uir(render_uir(before,False)),("multi",))
            report = investigate(Ops.REDUCE,cases=[case])
            self.assertEqual(report.coverage()["status"],"rewrite-observed")
            trial = report.trials[0]
            assert trial.after
            self.assertIs(read_uir(trial.after.uir),after)
            seen.add(cast)
        with Context(ALLREDUCE_CAST=0):
            self.assertEqual(check(Sample("sum","f16",(1,2)),verify),Result(3,3,3,3))
        self.assertEqual(seen,{0,1})
        with self.assertRaises(ValueError), harvest(UPat(Ops.ALLREDUCE),prepare.multi_pm):
            raise ValueError
        self.assertIs(prepare.graph_rewrite,prior)
