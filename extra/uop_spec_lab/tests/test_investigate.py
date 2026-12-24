import json, unittest
from dataclasses import asdict
from unittest.mock import patch

from tinygrad import UOp
from tinygrad.uop.ops import GroupOp, Ops, PatternMatcher, UPat, graph_rewrite
from tinygrad.uop.uir import render_uir
from extra.uop_spec_lab.investigate import PASSES, Case, examples, investigate, read_uir
from extra.uop_spec_lab.investigate.review import score


class TestInvestigate(unittest.TestCase):
    def test_native_input_and_custom_pass(self):
        root = UOp(Ops.ADD,(UOp.const(2),UOp.const(3)))
        rule = UPat(Ops.ADD,src=(UPat(name="x"),UPat()))
        bad = PatternMatcher([(rule,lambda x:x)])
        report = investigate(root,passes={"mutant":bad})
        self.assertEqual(list(report.matches),["input"])
        self.assertEqual(report.coverage()["value_comparisons"],2)
        self.assertEqual(report.coverage()["status"],"value-compared")
        for trial in report.trials:
            self.assertEqual(trial.flags,["scalar-changed"])
            self.assertEqual(trial.before.scalar,"5")
            self.assertIsNotNone(trial.after)
            assert trial.after
            self.assertEqual(trial.after.scalar,"2")
            self.assertEqual(trial.focused,1)
            self.assertIs(read_uir(trial.before.uir),root)
        json.dumps(asdict(report))

    def test_bindings_and_use_slots(self):
        child, other = UOp.const(2), UOp.const(3)
        cases = [Case("same",child+child,("simple",)), Case("other",child+other,("simple",))]
        repeat = UPat(Ops.ADD,src=(UPat(name="x"),UPat(name="x")))
        report = investigate(repeat,cases=cases)
        self.assertEqual(list(report.matches),["same"])
        self.assertEqual(report.matches["same"][0]["bindings"],[{"x":0}])
        match = investigate(UPat.const(2),cases=cases).matches["same"][0]
        self.assertEqual(match["consumers"],1)
        self.assertEqual(match["uses"],[(1,"ADD",0),(1,"ADD",1)])

    def test_axis_oracle_exposes_a_shape_preserving_mutant(self):
        outer = UPat(Ops.PERMUTE, src=(UPat(Ops.PERMUTE,name="inner"),UPat()), name="outer")
        wrong = PatternMatcher([(outer, lambda inner,outer: inner.src[0].permute(tuple(outer.marg[i] for i in inner.marg)))])
        trial = investigate(outer,passes={"mutant":wrong},only="axes/210").trials[0]
        self.assertEqual(trial.flags, ["oracle-changed"])
        self.assertEqual(trial.before.oracle, "(1, 0, 2)")
        assert trial.after
        self.assertEqual(trial.after.oracle, "(0, 2, 1)")

    def test_rule_is_a_filter(self):
        pat = PASSES["inline"].patterns[1][0]
        report = investigate(pat)
        self.assertEqual(set(report.matches),{"deps/1/0","deps/1/1","deps/1/2"})
        self.assertEqual(report.matches["deps/1/1"][0]["bindings"][0].keys(),{"r","t"})
        self.assertTrue(any(t.focused and "write-count-decreased" in t.flags for t in report.trials))
        with self.assertRaises(ValueError): investigate(pat,only="deps/0/1")

    def test_empty_coverage_and_safe_uir(self):
        empty = investigate("WMMA",cases=[])
        self.assertFalse(empty.matches)
        self.assertEqual(empty.coverage()["status"],"unexercised")
        observed = empty.coverage({"boundaries":[{"stage":"kernel"}],"numpy_checked":True})
        self.assertEqual(observed["status"],"observed-only")
        self.assertEqual(observed["value_comparisons"],0)
        self.assertEqual(empty.coverage({"boundaries":[],"numpy_checked":True})["status"],"unexercised")
        with self.assertRaises(ValueError): read_uir("%0 = param 1 slot=0 dtype=`dtypes.float`")
        with self.assertRaises(ValueError): investigate(UOp.const(2),cases=[])
        with self.assertRaises(ValueError): investigate(Ops.ADD,passes={})

    def test_dispatch_agrees_with_uninstrumented_passes(self):
        corpus = {c.name:c for c in examples()}
        report = investigate(UPat(),cases=corpus.values())
        self.assertTrue({op.name for op in GroupOp.ALU}.issubset(report.operations))
        self.assertEqual(len(report.trials),2*sum(len(case.passes) for case in corpus.values()))
        for trial in report.trials:
            root = corpus[trial.case].root
            with self.subTest(case=trial.case,order=trial.bottom_up):
                self.assertIs(read_uir(trial.before.uir),root)
                try: expected = graph_rewrite(root,PASSES[trial.stage],bottom_up=trial.bottom_up)
                except Exception as exc:
                    self.assertEqual(trial.error,f"{type(exc).__name__} {str(exc)[:200]}")
                else:
                    self.assertIsNone(trial.error)
                    assert trial.after is not None
                    self.assertEqual(trial.after.uir,render_uir(expected,False))
                    self.assertEqual(trial.changed,expected is not root)

    def test_discovery_without_historical_results(self):
        from pathlib import Path
        read = Path.read_text
        def isolated(path, *a, **kw):
            if "results" in path.parts or "upstream" in path.parts: self.fail("discovery opened reference data")
            return read(path,*a,**kw)
        with patch.object(Path,"read_text",isolated):
            result = investigate(UPat())
        rows = [asdict(t) for t in result.trials]
        grade = score(rows,False)
        self.assertTrue(all(grade["controls"].values()))
        self.assertTrue(all(v["passed"] for v in grade["signatures"].values()))
        for row in rows: row["flags"] = []
        self.assertFalse(any(v["passed"] for v in score(rows,False)["signatures"].values()))
        for row in rows: row["flags"] = ["scalar-changed"]
        self.assertFalse(any(score(rows,False)["controls"].values()))

    def test_pipeline_preserves_caches(self):
        import tinygrad.codegen as cg
        from extra.uop_spec_lab.investigate.pipeline import trace
        original = cg.to_program_cache, cg.graph_rewrite, cg.memory_coalescing
        data = trace(UPat(Ops.LOAD),"map",measure=1)
        self.assertTrue(data["numpy_checked"])
        self.assertEqual(len(data["samples"]),1)
        self.assertTrue(any(row["stage"]=="memory_coalescing" for row in data["boundaries"]))
        for new,old in zip((cg.to_program_cache,cg.graph_rewrite,cg.memory_coalescing),original,strict=True): self.assertIs(new,old)
