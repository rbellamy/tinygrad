"""Isolate PAD and SHRINK for timings. Stage all five movement operations for a separate integration check."""
from __future__ import annotations

from pathlib import Path
import shutil

from composition import swap
from generate import HERE, WINDOWS, generate
from integrate import change

CONFIGS = ("handwritten", "matched", "both")

def stage(tree: Path, merge_pad: bool) -> None:
    out = tree / "tinygrad/uop"
    joint = (out / "permute_generated.py").is_file()
    for op in WINDOWS:
        stem = op.lower()
        spec = (HERE / "spec" / f"{stem}.tspec").read_text()
        code = generate(spec, strategy="transitive", backend="verified")
        if code != (HERE / "generated" / f"{stem}_verified.py").read_text():
            raise ValueError(f"regenerate {stem}_verified.py")
        if op == "PAD" and not merge_pad:
            spec = swap(spec, "orient compose in movement_cleanup\n", "")
            code = generate(spec, strategy="transitive", backend="verified")
        (out / f"{stem}_generated.py").write_text(code)
    for name in ("ops.py", "upat.py"):
        path = out / name
        src = path.read_text()
        if joint:
            src = swap(src, "  _Predicate: TypeAlias = _R | _E | _P",
                       "  from tinygrad.uop.pad_generated import _Predicate as _Pad\n"
                       "  from tinygrad.uop.shrink_generated import _Predicate as _Shrink\n"
                       "  _Predicate: TypeAlias = _R | _E | _P | _Pad | _Shrink")
            if name == "ops.py":
                for op in WINDOWS:
                    src = change(name, src, op=op, reuse_shape=True)
            path.write_text(src)
            continue
        src = change(name, src, op="PAD", direct=True, reuse_shape=True)
        if name == "ops.py":
            src = change(name, src, op="SHRINK", reuse_shape=True)
        else:
            src = swap(src, "if TYPE_CHECKING: from tinygrad.uop.pad_generated", "if TYPE_CHECKING:\n  from tinygrad.uop.pad_generated")
        path.write_text(swap(src, "from tinygrad.uop.pad_generated import _Predicate",
                             "from tinygrad.uop.pad_generated import _Predicate as _Pad\n"
                             "  from tinygrad.uop.shrink_generated import _Predicate as _Shrink\n"
                             "  from typing import TypeAlias\n  _Predicate: TypeAlias = _Pad | _Shrink"))
    for name, start, stop, rules in (
        ("spec.py", "  (UPat((Ops.PAD, Ops.SHRINK)", "  permute_generated.TENSOR_RULE," if joint else "  (UPat(Ops.PERMUTE, name=",
         "  pad_generated.TENSOR_RULE,\n  shrink_generated.TENSOR_RULE,\n"),
        ("movement.py", "  # merge adjacent SHRINKs", "  *reshape_generated.MOVEMENT_RULES," if joint else "  # merge adjacent RESHAPES",
         "  *pad_generated.MOVEMENT_RULES,\n  *shrink_generated.MOVEMENT_RULES,\n")):
        path = out / name
        src = path.read_text()
        old = src[src.index(start):src.index(stop)]
        if "Ops.SHRINK" not in old or len(old) > 400:
            raise ValueError(f"unexpected window rule in {name}")
        path.write_text("from tinygrad.uop import pad_generated, shrink_generated\n" + swap(src, old, rules))

def prepare(repo: Path, base: Path) -> dict[str, Path]:
    trees = {name: base / name for name in CONFIGS}
    for name, tree in trees.items():
        shutil.copytree(repo / "tinygrad", tree / "tinygrad", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if name != "handwritten":
            stage(tree, name == "both")
    return trees

def prepare_all(repo: Path, base: Path) -> Path:
    from composition import prepare as pair
    from incremental import stage_permute
    tree = pair(repo, base, policies=("always",))["always"]
    stage_permute(tree, generate((HERE / "spec" / "permute.tspec").read_text(), strategy="transitive", backend="verified"))
    stage(tree, merge_pad=True)
    return tree
