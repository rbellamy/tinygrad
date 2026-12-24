"""Validate the historical evidence. No test requires a future compiler to retain the observed bug."""
import hashlib, json, math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def test_masked_runs() -> None:
    raw = (HERE/"frozen/tool.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == json.loads((HERE/"frozen/manifest.json").read_text())["sha256"]
    records = json.loads(raw)
    sizes = {"map":0, "window":22, "softmax":34, "matmul":22, "symbolic":22, "conv":22}
    assert len(records) == 14
    for op in ("REDUCE", "ALLREDUCE"):
        removed = 0
        for case in ("default", *sizes):
            row = records[f"{op}/{case}"]
            result = row["result"]
            assert row["exit"] == 0 and result["operations"][op]["rules"]["tensor"]
            assert not result["matches"] and not result["trials"]
            pipeline = result["pipeline"]
            if case == "default":
                assert pipeline is None
                continue
            assert pipeline["numpy_checked"] and pipeline["baseline"]["BINARY"] and pipeline["workload"] == case
            assert len(pipeline["boundaries"]) == (sizes[case] if op == "REDUCE" else 0)
            for event in pipeline["boundaries"]:
                if event["stage"] == "remove reduces" and event["before"]["matches"] and not event["after"]["matches"]: removed += 1
        assert removed == (6 if op == "REDUCE" else 0)


def test_manual_evidence() -> None:
    for dev in ("PYTHON","CPU"):
        data = json.loads((HERE/f"manual-{dev}.json").read_text())
        assert data["device"] == dev and data["default_cast"] == 1
        assert len(data["ordinary"]) == 30 and all(r["actual"] == r["expected"] for r in data["ordinary"])
        assert len(data["numeric"]) == 21
        errors: Counter[str] = Counter()
        for row in data["numeric"]:
            exact = (sum if row["op"] == "sum" else math.prod)(row["input"])
            assert row["exact"] == exact
            assert row["local"] == row["cast_off"] == dict(shape=[], dtype=row["requested"], values=[exact])
            assert row["cast_on"]["shape"] == [] and row["cast_on"]["dtype"] == row["requested"]
            if row["cast_on"]["values"] != [exact]:
                assert row["source"] == "f16"
                errors[row["requested"]] += 1
        assert errors == {"i32":4, "f32":4}
        assert [row["cast_on"]["values"] for row in data["limits"]] == [["nan"],[256]]
        assert all(r["local"] == r["cast_off"] and r["local"]["values"] == [sum(r["input"])] for r in data["limits"])
        mat = data["materialization"]
        assert mat["lazy"]["values"] == mat["explicit"]["values"] == [2048] and mat["materialized"]["values"] == [2049]
        raw = {r["name"]:r for r in data["raw"]}
        for name in ("axes/-1", "axes/2"):
            assert raw[name]["verify"] is None and raw[name]["shape"]["error"] == "ValueError"
        single, pair = raw["source/single"], raw["source/tuple"]
        assert single["verify"] is pair["verify"] is None
        assert single["helper"]["error"] == "AssertionError" and not single["lowered"] and pair["helper"] and pair["lowered"]
        assert len(data["duplicates"]) == 12
        for r in data["duplicates"]:
            if r["size"] == 1: assert r["actual"] == [2]
            else: assert r["size"] == 3 and r["actual"]["error"] == "RuntimeError"


def test_assisted_replay() -> None:
    data = json.loads((HERE/"assisted.json").read_text())
    supplied = data["supplied"]
    assert len(supplied) == 10 and all(s["trials"] == 12 and not s["flags"] and not s["errors"] for s in supplied.values())
    assert {k for k,v in supplied.items() if v["shape_error"]} == {"axes/-1","axes/2"}
    assert {k for k,v in supplied.items() if v["tensor_error"]} == {"invalid-op"}
    assert {(r["cast"], r["with_reference"]) for r in data["explicit_matcher"]} == {(0,False),(1,False),(0,True),(1,True)}
    for row in data["explicit_matcher"]:
        assert [t["bottom_up"] for t in row["trials"]] == [False,True]
        for t in row["trials"]:
            assert t["fired"] and t["root_dtype"] == ["dtypes.i32"]*2 and t["shape"] == ["()"]*2
            assert t["flags"] == (["oracle-changed"] if row["cast"] and row["with_reference"] else [])
            assert t["reference"] == (["2049", "2048" if row["cast"] else "2049"] if row["with_reference"] else [None, None])
