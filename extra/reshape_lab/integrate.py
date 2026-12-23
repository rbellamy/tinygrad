"""Prepare an isolated source tree. The original checkout is never written."""
from __future__ import annotations

import argparse
import ast
import difflib
from pathlib import Path
import shutil

from generate import OUTPUT

REV = "7fddbdc19be8cb303b821841280d72b9785f3961"

def change(name: str, src: str, *, node_inference: bool = False, direct: bool = False, reuse_shape: bool = False) -> str:
    def swap(old: str, new: str) -> None:
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f"{name}: unexpected source. Check out {REV}")
        src = src.replace(old, new)

    if name == "ops.py":
        if direct:
            # Allow the builder as a dispatch entry without importing the generated module during startup.
            swap("if TYPE_CHECKING:\n  from tinygrad.device import Buffer, BufferSpec, MultiBuffer",
                 "if TYPE_CHECKING:\n  from tinygrad.uop.reshape_generated import _Predicate\n"
                 "  from tinygrad.device import Buffer, BufferSpec, MultiBuffer")
            for signature in ("upat_interpret(p:UPat", "upat_deferred_compile(p:UPat",
                              "patterns:Sequence[tuple[UPat", "patterns:list[tuple[UPat"):
                swap(signature, signature + "|_Predicate")
        start = src.index("        case Ops.RESHAPE:\n")
        end = src.index("        case Ops.EXPAND:\n", start)
        if "bad reshape" not in src[start:end] or end-start > 600:
            raise ValueError("unrecognized shape implementation")
        if reuse_shape:
            # The parent shape is available in this scope. Bind the helper once, after UOp and sint exist.
            swap(src[start:end], "        case Ops.RESHAPE:\n          return _infer_reshape(self, ps)\n")
            return src + "\nfrom tinygrad.uop.reshape_generated import infer_node as _infer_reshape\n"
        swap(src[start:end], """        case Ops.RESHAPE:
          from tinygrad.uop.reshape_generated import infer_node
          return infer_node(self)
""" if node_inference else """        case Ops.RESHAPE:
          from tinygrad.uop.reshape_generated import infer_shape
          return infer_shape(ps, self.marg)
""")
    elif name == "upat.py":
        swap("from typing import Any, Callable", "from typing import Any, Callable, TYPE_CHECKING")
        swap("class UPatCompileError(Exception): pass",
             "if TYPE_CHECKING: from tinygrad.uop.reshape_generated import _Predicate\n\nclass UPatCompileError(Exception): pass")
        for fn in ("upat_compile", "_get_code"):
            swap(f"def {fn}(self:UPat", f'def {fn}(self:"UPat|_Predicate"')
        swap('  ret = _get_clause(self, UOp.native("uop", fmt=True).call(inline=True))',
             '  base = UOp.native("uop", fmt=True).call(inline=True)\n'
             '  ret = self.lower_predicate(base) if hasattr(self, "lower_predicate") else _get_clause(self, base)')
    elif name == "spec.py":
        swap("from tinygrad.uop.uir import render_uir",
             "from tinygrad.uop.uir import render_uir\nfrom tinygrad.uop.reshape_generated import TENSOR_RULE")
        swap("  (UPat((Ops.RESHAPE, Ops.EXPAND), src=", "  TENSOR_RULE,\n  (UPat(Ops.EXPAND, src=")
    elif name == "movement.py":
        swap("mop_cleanup = PatternMatcher([", "from tinygrad.uop.reshape_generated import MOVEMENT_RULES\n\nmop_cleanup = PatternMatcher([")
        start, end = src.index("  # merge adjacent RESHAPES"), src.index("  # merge PERMUTEs")
        if src[start:end].count("Ops.RESHAPE") != 3:
            raise ValueError("unrecognized movement rules")
        swap(src[start:end], "  *MOVEMENT_RULES,\n")
    return src

def install(repo: Path, dest: Path, generated: Path = OUTPUT, *, original_hook: bool = False) -> str:
    package = repo.resolve() / "tinygrad"
    if not (package / "uop/ops.py").is_file() or dest.exists() or package in dest.resolve().parents:
        raise ValueError("need a tinygrad checkout and a new destination outside its package")
    edits: dict[str, str] = {}
    body = ast.parse(generated.read_text()).body
    node_inference = any(isinstance(f, ast.FunctionDef) and f.name == "infer_node" for f in body)
    reuse_shape = not original_hook and any(isinstance(f, ast.FunctionDef) and f.name == "infer_node" and len(f.args.args) == 2 for f in body)
    direct = any(isinstance(f, ast.ClassDef) and f.name == "_Predicate" for f in body)
    patch = ""
    for name in ["ops.py", "spec.py", "movement.py"] + (["upat.py"] if direct else []):
        old = (package / "uop" / name).read_text()
        new = edits[name] = change(name, old, node_inference=node_inference, direct=direct, reuse_shape=reuse_shape)
        path = f"tinygrad/uop/{name}"
        patch += "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    shutil.copytree(package, dest / "tinygrad", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    out = dest / "tinygrad/uop"
    for name, new in edits.items():
        (out / name).write_text(new)
    shutil.copyfile(generated, out / "reshape_generated.py")
    # Use Git's suppressBlankEmpty convention for blank context lines.
    return patch.replace("\n \n", "\n\n")

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("repo", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--generated", type=Path, default=OUTPUT)
    args = cli.parse_args()
    print(install(args.repo, args.dest, args.generated), end="")
