"""Stage both memory operations, including program input/output classification."""
from pathlib import Path
import shutil

from composition import swap
from generate import ACCESS, HERE
from lanes_lab import CONFIGS as CONFIGS, prepare_versions, stage_pair


def stage(tree: Path) -> None:
    out = tree / "tinygrad/uop"
    prior = "_R | _E | _P | _Pad | _Shrink | _Stack | _Index | _Cast | _Bitcast" if (out / "cast_generated.py").exists() else ""
    stage_pair(tree, ACCESS, prior)
    shutil.copyfile(HERE / "access_ops.py", out / "access_ops.py")
    header = "from tinygrad.uop import load_generated, store_generated\n"
    p = out / "ops.py"
    src = p.read_text()
    anchor = "  if op in GroupOp.PassthroughDType:"
    src = swap(src, anchor, """  if op is Ops.LOAD: return load_generated.infer_dtype(src)
  if op is Ops.STORE: return store_generated.infer_dtype(src)
""" + anchor)
    src = swap(src, "    case Ops.STORE | Ops.LINEAR | Ops.SINK", "    case Ops.LINEAR | Ops.SINK")
    src = swap(src, "      # passthrough ops\n", """      case Ops.LOAD: return load_generated.infer_shape(self.src)
      case Ops.STORE: return store_generated.infer_shape(self.src)
      # passthrough ops
""")
    src = swap(src, "Ops.AFTER | Ops.LOAD |", "Ops.AFTER |")
    src = swap(src, "Ops.ALLREDUCE | Ops.STORE | Ops.END", "Ops.ALLREDUCE | Ops.END")
    old = "      if u.op in (Ops.STORE, Ops.LOAD) and (buf:=u.src[0].buf_uop).op is Ops.PARAM: (outs if u.op is Ops.STORE else ins).append(buf.arg.slot)"
    src = swap(src, old, """      if (access:=_access_slots.get(u.op)) is not None and (buf:=u.src[access[0]].buf_uop).op is Ops.PARAM:
        (outs if access[1] else ins).append(buf.arg.slot)""")
    p.write_text(src + "\n" + header + """_access_slots = {Ops.LOAD: (load_generated.ADDRESS, load_generated.WRITES),
                 Ops.STORE: (store_generated.ADDRESS, store_generated.WRITES)}
""")
    p = tree / "tinygrad/codegen/__init__.py"
    old = "lambda x: x.replace(src=(x.src[0], maybe_load(x.src[1]))+x.src[2:])"
    src = swap(p.read_text(), "pm_add_loads = PatternMatcher([", "from tinygrad.uop import store_generated\npm_add_loads = PatternMatcher([")
    p.write_text(swap(src, old, "lambda x: store_generated.add_value_load(x, maybe_load)"))
    p = out / "spec.py"
    src = p.read_text()
    old = src[src.index("  # LOAD(idx) / STORE"):src.index("  # WMMA has")]
    p.write_text(header + swap(src, old, "  load_generated.TENSOR_RULE,\n  store_generated.TENSOR_RULE,\n\n"))
    p = out / "symbolic.py"
    src = p.read_text()
    i = src.index("  # fold gated LOAD/STORE")
    src = swap(src, src[i:src.index("])\n", i)], "  *store_generated.DATA_INVALID_RULES,\n  *load_generated.DATA_INVALID_RULES,\n")
    i = src.index("  # ** load/store folding **")
    src = swap(src, src[i:src.index('  (UPat.var("x") * ((1+', i)], "  *store_generated.SYMBOLIC_RULES,\n  *load_generated.SYMBOLIC_RULES,\n")
    p.write_text(header + src)


def prepare(repo: Path, base: Path) -> dict[str, Path]:
    return prepare_versions(repo, base, ("upstream-access.diff", "upstream-load-fallback.diff"), stage)
