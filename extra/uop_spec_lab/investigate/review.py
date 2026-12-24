"""Retrospective calibration. Only this module may consult the earlier investigations."""
from __future__ import annotations
from dataclasses import asdict
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
from typing import Any

from . import LAB, ROOT, UPat, investigate

PATCHES = ("conversions","stack-index","stack-rebuild","load-fallback","access","after","barrier")
CONTROLS = ("deps/0/2","deps/1/0","local/group","local/none","lane/u8/normal/0","lane/f16/normal/0",
            "access/0/1/copy","access/0/1/left","access/1/1/write","fallback/0/1","rows/f32/0","bytes/4/u32",
            "round/u8/255","round/f16/2048.0","round/i32/1.0","view/6/6","axes/210")
GAPS = ("public EXPAND negative prefix","public RESHAPE zero-product inference","public PAD/SHRINK pair length",
        "raw window rank truncation","loop-end barrier insertion","verification cache policy")


def collect(tree: Path) -> list[dict[str, Any]]:
    import tinygrad
    if Path(tinygrad.__file__).resolve().parent != tree.resolve()/"tinygrad":
        raise RuntimeError("Unexpected tinygrad package")
    # Freeze all observations before the scoring process reads either the answers or the control labels.
    return [asdict(t) for t in investigate(UPat()).trials]


def expectations(repaired: bool) -> dict[str, tuple[str,Any]]:
    def prior(name: str, variant: str = "fixed") -> dict[str, Any]:
        data = json.loads((LAB/"results"/f"{name}-trace.json").read_text())
        return data["CPU:LLVM"][variant if repaired else "handwritten"]
    casts, access, order = prior("casts"), prior("access"), prior("ordering")
    # The historical "fixed" lane variant repaired selection only. The generated one also repaired reconstruction.
    return {
        "deps/1/2": ("write-count-decreased", order["retained_stores"]),
        "local/system": ("unprotected-local-path", ["system" if "membar" in s else "workgroup"
                                                   for s in order["rendered"]["PTXRenderer"]["system/straight"]]),
        "rows/f16/0": ("dtype-changed", prior("lanes","generated")["image"][1]),
        "access/1/1/copy": ("volatile-access-lost", access["volatile_load_retained"][0]),
        "access/0/2/left": ("shape-changed", str(tuple(access["conditional_store_shapes"][0]))),
        "fallback/0/0": ("shape-changed", access["fallback_rejected"]),
        "bytes/3/u32": ("invalid-shape-erased", casts["kept_layout"][1]),
        **{f"lane/{dtype}/raw/0": ("scalar-changed", str(prior("lanes")["promotion"]["dtypes."+dtype]["raw"]["tensor"]))
           for dtype in ("u8","f16")},
        **{"round/"+key: ("scalar-changed", str(value)) for key,value in
           zip(("u8/257","f16/2049.0","i32/1.5"),casts["outer_first"],strict=True)}
    }


def measured(row: dict[str, Any]) -> Any:
    out = row["after"]
    if out is None: return None
    family = row["case"].split("/")[0]
    if family == "deps": return sum(v for k,v in out["accesses"].items() if "STORE " in k)
    if family == "local": return out["barriers"]
    if family == "rows": return out["dtype"]
    if family == "access":
        if "copy" in row["case"]: return any(k.startswith("volatile LOAD") for k in out["accesses"])
        return out["shape"]
    if family == "fallback": return row["before"]["tensor_error"] is not None
    if family == "bytes": return out["shape_error"] is not None and not row["changed"]
    return out["scalar"]


def score(rows: list[dict[str, Any]], repaired: bool) -> dict[str, Any]:
    index = {(r["case"],r["bottom_up"]):r for r in rows}
    checks = {}
    for case,(flag,expected) in expectations(repaired).items():
        row = index.get((case,case.startswith(("round/","bytes/"))))
        value = measured(row) if row else None
        good = bool(row and not row["error"] and row["after"] and not row["after"]["errors"] and
                    value == expected and (not row["flags"] if repaired else flag in row["flags"]))
        checks[case] = dict(expected=expected, observed=value, flags=row["flags"] if row else [], passed=good)
    controls = {}
    for name in CONTROLS:
        pair = [index.get((name,order)) for order in (False,True)]
        controls[name] = all(r and r["after"] and not (r["error"] or r["flags"] or r["before"]["errors"] or
                             r["after"]["errors"] or r["before"]["tensor_error"] or r["before"]["shape_error"]) for r in pair)
    return dict(signatures=checks, controls=controls, total_trials=len(rows), flagged_trials=sum(bool(r["flags"]) for r in rows),
                rewrite_errors=sum(bool(r["error"]) for r in rows))


def run() -> dict[str, Any]:
    def worker(tree: Path) -> list[dict[str, Any]]:
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(tree),str(ROOT))), SPEC="1", CHECK_OOB="0", PARALLEL="0")
        result = subprocess.check_output([sys.executable,"-B","-P","-m",__spec__.name,"--collect",str(tree)],
                                         cwd=tree, env=env, text=True)
        return json.loads(result)
    stock = worker(ROOT)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        shutil.copytree(ROOT/"tinygrad",path/"tinygrad",ignore=shutil.ignore_patterns("__pycache__"))
        for name in PATCHES:
            subprocess.run(["git","apply","--include=tinygrad/*",str(LAB/"upstream"/f"upstream-{name}.diff")],cwd=path,check=True)
        repaired = worker(path)
    return dict(stock=score(stock,False), repaired=score(repaired,True), outside_scope=GAPS)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--collect"]:
        print(json.dumps(collect(Path(sys.argv[2]))))
    else:
        result = run()
        print(json.dumps(result,indent=2))
        for variant in ("stock","repaired"):
            data = result[variant]
            if not all(data["controls"].values()) or not all(v["passed"] for v in data["signatures"].values()): sys.exit(1)
