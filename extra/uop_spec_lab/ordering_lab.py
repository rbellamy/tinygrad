"""Install the ordering contracts in disposable source trees only."""
from pathlib import Path
import shutil

from composition import swap
from generate import HERE, ORDERING
from lanes_lab import CONFIGS as CONFIGS, prepare_versions, stage_pair


def stage(tree: Path) -> None:
    out = tree / "tinygrad/uop"
    stage_pair(tree, ORDERING)
    shutil.copyfile(HERE / "ordering_ops.py", out / "ordering_ops.py")
    header = "from tinygrad.uop import after_generated, barrier_generated\n"
    p = out / "spec.py"
    src = p.read_text()
    src = swap(src, src[src.index("  # AFTER on Movement"):src.index("  # a NATIVE")], "  after_generated.TENSOR_RULE,\n\n")
    p.write_text(header + swap(src, "  (UPat(Ops.BARRIER, dtypes.void), lambda: True),", "  barrier_generated.TENSOR_RULE,"))
    p = out / "symbolic.py"
    src = p.read_text()
    src = swap(src, src[src.index("  # an AFTER waits"):src.index('  (UPat(Ops.NOOP, name="n").after')], "  *after_generated.SYMBOLIC_RULES,\n")
    p.write_text("from tinygrad.uop import after_generated\n" + swap(src, "UPat((Ops.AFTER, Ops.END), src=", "UPat(Ops.END, src="))
    p = tree / "tinygrad/codegen/prepare.py"
    src = swap(p.read_text(), ", resolve_returned_after\n", "\n")
    old = '  (UPat(Ops.AFTER, src=(UPat(name="r"), UPat(Ops.SINK, name="t")), allow_any_len=True), resolve_returned_after),'
    p.write_text("from tinygrad.uop import after_generated\n" + swap(src, old, "  *after_generated.INLINE_CALLS_RULES,"))
    p = tree / "tinygrad/codegen/__init__.py"
    src = p.read_text()
    old = src[src.index("def _is_local_store("):src.index("def full_rewrite_to_sink(")]
    p.write_text(swap(src, old, """from tinygrad.uop import barrier_generated
pm_implicit_barriers = PatternMatcher(barrier_generated.IMPLICIT_BARRIERS_RULES)

"""))


def prepare(repo: Path, base: Path) -> dict[str, Path]:
    return prepare_versions(repo, base, ("upstream-after.diff", "upstream-barrier.diff"), stage)
