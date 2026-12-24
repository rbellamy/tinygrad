"""Score sealed evidence, without requiring a future compiler to keep producing wrong values."""
import hashlib, json
from pathlib import Path
import numpy as np
from tinygrad.uop.ops import Ops
from extra.uop_spec_lab.investigate import read_uir
from extra.uop_spec_lab.investigate.fuzz import opcode_coverage

HERE = Path(__file__).resolve().parent
RAW = (HERE/"frozen/runs.json").read_bytes()
RUNS = json.loads(RAW)


def test_reference_and_disagreements() -> None:
    assert hashlib.sha256(RAW).hexdigest()==json.loads((HERE/"frozen/manifest.json").read_text())["sha256"]
    reference = dict(lt=np.less,gt=np.greater,le=np.less_equal,ge=np.greater_equal,eq=np.equal,ne=np.not_equal)
    for backend in ("CPU:LLVM","PYTHON"):
        for seed,expected_errors in ((23,18),(71,14)):
            row = RUNS[f"{backend}/{seed}"]
            report = row["report"]
            assert row["exit"]==1 and not row["stderr"] and not report["missing"]
            assert len(report["cases"])==72 and len(report["witnesses"])==4
            assert report["mismatches"]==dict(mask=12,fused=12,swapped=12)
            errors = lanes = 0
            for case in report["cases"]:
                dtype = np.float32 if case["source"].startswith("f32") else np.int32
                a,b = np.array(case["values"],dtype=dtype).T
                expected = np.where(reference[case["op"]](a,b),7,-3)
                np.testing.assert_array_equal(expected,case["expected"])
                assert case["mask"]==case["fused"]==case["swapped"]
                bad = expected!=case["mask"]
                np.testing.assert_array_equal(bad,(np.isnan(a)|np.isnan(b)) & (case["op"] in ("le","ge")))
                errors += int(bad.sum())
                lanes += len(a)
            assert (errors,lanes)==(expected_errors,576)
            for w in report["witnesses"]:
                assert len(w["values"])==1 and "nan" in w["values"][0]
                assert w["mask"]==w["fused"]==w["swapped"]==[7] and w["expected"]==[-3]


def test_graph_coverage() -> None:
    ops = (Ops.CMPLT,Ops.CMPEQ,Ops.CMPNE,Ops.WHERE)
    for op in ops:
        run = RUNS[op.name]
        assert run["exit"]==0
        assert all(t["case"].startswith(("access/","fallback/")) for t in run["report"]["trials"] if t["flags"])
    for name,row in RUNS.items():
        if "/" not in name: continue
        graphs = row["graphs"]
        report = row["report"]
        paths = [ids for c in report["cases"] for ids in c["graphs"].values()]
        assert len(paths)==216 and all(len(ids)==1 for ids in paths)
        assert {ids[0] for ids in paths}==set(range(120))
        assert {g["stage"] for g in report["captures"]}=={"earliest rewrites"}
        counts = opcode_coverage(ops,((read_uir(graphs[f"{i}.before.uir"]),read_uir(graphs[f"{i}.after.uir"])) for i in range(120)))
        assert counts["changed_graphs"]==0
        assert counts["opcodes"]=={op.name:dict(before=n,after=n) for op,n in zip(ops,(60,90,0,72),strict=True)}


def test_manual_controls() -> None:
    for backend in ("CPU","PYTHON"):
        report = json.loads((HERE/f"manual-{backend}.json").read_text())
        rows = report["comparisons"]
        assert sum(r["lanes"] for r in rows)==1080
        assert sum(r["wrong"] for r in rows)==64
        assert all(r["wrong"]==r["wrong_selected"]==(r["unordered"] if r["op"] in ("le","ge") else 0) for r in rows)
        assert not any(r["wrong_ordered"] for r in rows)
        assert not any(r["wrong"] for r in report["selection"].values())
        assert sum(r["verify"]=="ok" and r["evaluate"]=="TypeError" for r in report["arity"])==11
        ne = report["cmpne"]
        assert ne["raw"]==ne["expected"]==ne["ordinary"] and ne["raw_op"]=="CMPNE" and "CMPNE" not in ne["public_ops"]
