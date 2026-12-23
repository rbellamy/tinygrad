"""Install the verifier and both directions in disposable compiler packages."""
from pathlib import Path
import shutil
import subprocess

from composition import swap
from generate import HERE, VARIADIC, build
from integrate import change

CONFIGS = ("handwritten", "fixed", "generated")


def stage(tree: Path) -> None:
    out = tree / "tinygrad/uop"
    joint = (out / "shrink_generated.py").is_file()
    for op in VARIADIC:
        stem = op.lower()
        module = HERE / f"{stem}_verified.py"
        build(HERE / f"{stem}.tspec", module, True, backend="verified", strategy="transitive")
        shutil.copyfile(module, out / f"{stem}_generated.py")
    for name in ("ops.py", "upat.py"):
        p = out / name
        src = p.read_text()
        if joint:
            anchor = "  _Predicate: TypeAlias = _R | _E | _P | _Pad | _Shrink"
            alias = anchor + " | _Stack | _Index"
        else:
            src = change(name, src, op="STACK", direct=True)
            if name == "upat.py":
                src = swap(src, "if TYPE_CHECKING: from tinygrad.uop.stack_generated", "if TYPE_CHECKING:\n  from tinygrad.uop.stack_generated")
            anchor = "  from tinygrad.uop.stack_generated import _Predicate"
            alias = "  from typing import TypeAlias\n  _Predicate: TypeAlias = _Stack | _Index"
        src = swap(src, anchor, "  from tinygrad.uop.stack_generated import _Predicate as _Stack\n"
                   "  from tinygrad.uop.index_generated import _Predicate as _Index\n" + alias)
        if name == "ops.py":
            for op in VARIADIC:
                for indent, func, args in ((4, "infer_dtype", "src"), (6, "infer_shape", "self.src")):
                    start = src.index("\n" + " "*indent + f"case Ops.{op}:\n") + 1
                    end = src.index(" "*indent + "case Ops.", start+1)
                    if end-start > 400:
                        raise ValueError(f"unexpected {op} implementation")
                    src = swap(src, src[start:end], " "*indent + f"case Ops.{op}: return {op.lower()}_generated.{func}({args})\n")
            src = swap(src, "return self.src[new_srcs[0].val]", "return stack_generated.promoted_at(self, new_srcs[0].val)")
            src += "\nfrom tinygrad.uop import stack_generated, index_generated\n"
        p.write_text(src)
    header = "from tinygrad.uop import stack_generated, index_generated\n"
    p = out / "spec.py"
    src = p.read_text()
    for op, length in (("STACK", 2), ("INDEX", 1)):
        start = src.index(f"  (UPat(Ops.{op}, name=")
        old = "".join(src[start:].splitlines(keepends=True)[:length])
        src = swap(src, old, f"  {op.lower()}_generated.TENSOR_RULE,\n")
    p.write_text(header + src)
    p = out / "movement.py"
    src = p.read_text()
    old = src[src.index("  # STACK on INDEX CONST"):src.index("  # INDEX into STACK past")]
    if old.count("UPat(Ops.") != 5:
        raise ValueError("unexpected cleanup rules")
    # Leave the multi-index tail with tinygrad. Never send a rejected scalar back to an unchecked fold.
    p.write_text(header + swap(src, old, """  *stack_generated.MOVEMENT_RULES,
  *index_generated.MOVEMENT_RULES,
  (UPat(Ops.INDEX, src=(UPat(Ops.STACK, name="a"), UPat.cvar("i"), UPat()), name="idx", allow_any_len=True),
   lambda a,i,idx: stack_generated.promoted_at(a, i.val).index(*idx.src[2:])),
"""))


def prepare(repo: Path, base: Path) -> dict[str, Path]:
    trees = {name: base / name for name in CONFIGS}
    for name, tree in trees.items():
        shutil.copytree(repo / "tinygrad", tree / "tinygrad", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if name == "fixed":
            subprocess.run(["git", "apply", "--include=tinygrad/*", str(HERE / "upstream-stack-index.diff")], cwd=tree, check=True)
            assert "def _stack_lane(" in (tree / "tinygrad/uop/ops.py").read_text()
        if name == "generated":
            stage(tree)
    return trees
