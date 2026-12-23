"""Install the verifier and both directions in disposable compiler packages."""
from pathlib import Path
from typing import Callable
import shutil
import subprocess

from composition import swap
from generate import HERE, VARIADIC, build
from integrate import change

CONFIGS = ("handwritten", "fixed", "generated")


def stage_pair(tree: Path, ops: tuple[str, str], prior: str = "") -> None:
    out = tree / "tinygrad/uop"
    shutil.copyfile(HERE / "type_ops.py", out / "type_ops.py")
    for op in ops:
        stem = op.lower()
        module = HERE / "generated" / f"{stem}_verified.py"
        build(HERE / "spec" / f"{stem}.tspec", module, True, backend="verified", strategy="transitive")
        shutil.copyfile(module, out / f"{stem}_generated.py")
    for name in ("ops.py", "upat.py"):
        p = out / name
        src = p.read_text()
        aliases = " | ".join("_" + op.title() for op in ops)
        if prior:
            anchor = "  _Predicate: TypeAlias = " + prior
            alias = anchor + " | " + aliases
        else:
            src = change(name, src, op=ops[0], direct=True)
            anchor = f"  from tinygrad.uop.{ops[0].lower()}_generated import _Predicate"
            if name == "upat.py":
                src = swap(src, "if TYPE_CHECKING:" + anchor[1:], "if TYPE_CHECKING:\n" + anchor)
            alias = "  from typing import TypeAlias\n  _Predicate: TypeAlias = " + aliases
        imports = "".join(f"  from tinygrad.uop.{op.lower()}_generated import _Predicate as _{op.title()}\n" for op in ops)
        p.write_text(swap(src, anchor, imports + alias))


def stage(tree: Path) -> None:
    out = tree / "tinygrad/uop"
    stage_pair(tree, VARIADIC, "_R | _E | _P | _Pad | _Shrink" if (out / "shrink_generated.py").is_file() else "")
    p = out / "ops.py"
    src = p.read_text()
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


def prepare_versions(repo: Path, base: Path, patch: str | tuple[str, ...], install: Callable[[Path], None]) -> dict[str, Path]:
    trees = {name: base / name for name in CONFIGS}
    for name, tree in trees.items():
        shutil.copytree(repo / "tinygrad", tree / "tinygrad", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if name == "fixed":
            for diff in ((patch,) if isinstance(patch, str) else patch):
                subprocess.run(["git", "apply", "--include=tinygrad/*", str(HERE / "upstream" / diff)], cwd=tree, check=True)
        if name == "generated":
            install(tree)
    return trees


def prepare(repo: Path, base: Path) -> dict[str, Path]:
    return prepare_versions(repo, base, "upstream-stack-index.diff", stage)
