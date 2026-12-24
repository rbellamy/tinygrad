"""Stage CAST and BITCAST together in isolated copies of tinygrad."""
from pathlib import Path

from composition import swap
from generate import CONVERSIONS
from lanes_lab import CONFIGS as CONFIGS, prepare_versions, stage_pair


def stage(tree: Path) -> None:
    out = tree / "tinygrad/uop"
    stage_pair(tree, CONVERSIONS)
    header = "from tinygrad.uop import cast_generated, bitcast_generated\n"
    p = out / "ops.py"
    src = p.read_text()
    # Retain the concrete-type check beyond stock BITCAST shape inference.
    old = src[src.index("      case Ops.BITCAST:\n"):src.index("    # movement ops change the shape")]
    src = swap(src, old, "      case Ops.BITCAST: return bitcast_generated.infer_shape(self.src[0], self.arg)\n\n")
    p.write_text(src + "\nfrom tinygrad.uop import bitcast_generated\n")
    p = out / "spec.py"
    old = '  (UPat((Ops.BITCAST, Ops.CAST), src=(UPat(),), name="x"), lambda x: isinstance(x.arg, DType)),'
    p.write_text(header + swap(p.read_text(), old, "  cast_generated.TENSOR_RULE,\n  bitcast_generated.TENSOR_RULE,"))
    p = out / "symbolic.py"
    src = p.read_text()
    # Install only the oriented laws. Keep single-constant folds and later symbolic passes intact.
    old = src[src.index("  # collapse committed const conversions"):src.index("  # one rule per spelling")]
    src = swap(src, old, "  *cast_generated.SYMBOLIC_RULES,\n  *bitcast_generated.SYMBOLIC_RULES,\n")
    src = swap(src, src[src.index("  # *** cast/bitcast ***"):src.index("  # a BITCAST reads")], "")
    src = swap(src, src[src.index("  # b.cast(a).cast(b)"):src.index('  (UPat.var("x").cast(dtypes.bool)')], "")
    p.write_text(header + src)


def prepare(repo: Path, base: Path) -> dict[str, Path]:
    return prepare_versions(repo, base, "upstream-conversions.diff", stage)
