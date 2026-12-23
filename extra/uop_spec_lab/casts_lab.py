"""Stage CAST and BITCAST together in isolated copies of tinygrad."""
from pathlib import Path

from composition import swap
from generate import CONVERSIONS
from lanes_lab import CONFIGS as CONFIGS, prepare_versions, stage_pair


def stage(tree: Path) -> None:
    out = tree / "tinygrad/uop"
    prior = "_R | _E | _P | _Pad | _Shrink | _Stack | _Index" if (out / "stack_generated.py").exists() else ""
    stage_pair(tree, CONVERSIONS, prior)
    header = "from tinygrad.uop import cast_generated, bitcast_generated\n"
    p = out / "ops.py"
    src = p.read_text()
    old = src[src.index("    case Ops.CAST | Ops.BITCAST:"):src.index("    case Ops.CONST:", src.index("    case Ops.CAST | Ops.BITCAST:"))]
    src = swap(src, old, """    case Ops.CAST: return cast_generated.infer_dtype(arg)
    case Ops.BITCAST: return bitcast_generated.infer_dtype(arg)
""")
    anchor = "    if self.op in GroupOp.UnaryElementwise:"
    src = swap(src, anchor, """    if self.op is Ops.CAST:
      assert len(self.src) == 1, "unary ops must have 1 src"
      return cast_generated.infer_shape(self.src[0], self.arg)
""" + anchor)
    old = src[src.index("      case Ops.BITCAST:\n"):src.index("    # movement ops change the shape")]
    src = swap(src, old, "      case Ops.BITCAST: return bitcast_generated.infer_shape(self.src[0], self.arg)\n\n")
    p.write_text(src + "\n" + header)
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
