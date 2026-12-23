"""Stage the third movement specification and an incremental producer for the same verified guard."""
from __future__ import annotations

from pathlib import Path
import shutil

from composition import swap
from generate import HERE, generate
from reuse import prepare as prepare_reuse

KEYS = ("handwritten", "single", "order", "fused", "incremental")
GUARDED = KEYS[1:]

def incremental_driver(src: str) -> str:
    src = swap(src, "from tinygrad.uop.consumer_reuse import Handoff",
               "from tinygrad.uop.consumer_reuse import Handoff\nfrom tinygrad.uop.consumer_delta import ParentIndex")
    src = swap(src, "parents:dict[UOp, UOp|None]|None=None) -> UOp:",
               "index:ParentIndex|None=None) -> UOp:\n    parents = index.owners if index is not None else None")
    src = swap(src, "              if parents[x] is not new_n: parents[x] = None",
               "              assert index is not None\n              index.another(x, new_n)")
    src = swap(src, "          stack.append((new_src_n, 0, new_src_n))",
               "          if index is not None: index.replacement(new_src_n)\n          stack.append((new_src_n, 0, new_src_n))")
    return swap(src, """      parents: dict[UOp, UOp|None] = {sink: None}
      result = rewrite_ctx.unified_rewrite(sink, parents)
      collect.publish(sink, result, enter_calls, rewrite_ctx.replace, parents)""",
                """      index = ParentIndex(sink)
      result = rewrite_ctx.unified_rewrite(sink, index)
      collect.pending = index.finish(result, enter_calls)""")

def stage_permute(tree: Path, generated: str) -> None:
    out = tree / "tinygrad/uop"
    (out / "permute_generated.py").write_text(generated)
    for name in ("ops.py", "upat.py"):
        path = out / name
        src = swap(path.read_text(), "  _Predicate: TypeAlias = _R | _E",
                   "  from tinygrad.uop.permute_generated import _Predicate as _P\n  _Predicate: TypeAlias = _R | _E | _P")
        if name == "ops.py":
            start = src.index("        case Ops.PERMUTE:\n")
            end = src.index("        case Ops.", start+1)
            if "invalid permutation" not in src[start:end] or end-start > 400:
                raise ValueError("unrecognized PERMUTE inference")
            src = swap(src, src[start:end], "        case Ops.PERMUTE:\n          return _infer_permute(self, ps)\n")
            src += "\nfrom tinygrad.uop.permute_generated import infer_node as _infer_permute\n"
        path.write_text(src)
    for name, first, last, rule in (
        ("movement.py", "  # merge PERMUTEs", "  # STACK on INDEX CONST", "*permute_generated.MOVEMENT_RULES"),
        ("spec.py", "  (UPat(Ops.PERMUTE, name=", "  # REDUCE has arg", "permute_generated.TENSOR_RULE")):
        path = out / name
        imp = "from tinygrad.uop import reshape_generated, expand_generated"
        src = swap(path.read_text(), imp, imp + ", permute_generated")
        start = src.index(first)
        old = src[start:src.index(last, start)]
        if "Ops.PERMUTE" not in old or len(old) > 400:
            raise ValueError("unrecognized PERMUTE rule")
        path.write_text(swap(src, old, f"  {rule},\n"))
    path = out / "consumer.py"
    if path.exists():
        path.write_text(swap(path.read_text(), "or child.op is Ops.EXPAND:", "or child.op is Ops.EXPAND or child.op is Ops.PERMUTE:"))

def prepare(repo: Path, base: Path) -> dict[str, Path]:
    trees = prepare_reuse(repo, base)
    trees.pop("always")
    text = (HERE / "spec" / "permute.tspec").read_text()
    if generate(text, strategy="transitive", backend="verified") != (HERE / "generated" / "permute_verified.py").read_text():
        raise ValueError("regenerate permute_verified.py")
    text = swap(text, "in movement_cleanup\n", "in movement_cleanup if single_consumer\n")
    guarded = generate(text, strategy="transitive", backend="verified")
    for key in GUARDED[:-1]:
        stage_permute(trees[key], guarded)
    tree = trees["incremental"] = base / "incremental"
    shutil.copytree(trees["fused"], tree)
    ops = tree / "tinygrad/uop/ops.py"
    ops.write_text(incremental_driver(ops.read_text()))
    shutil.copyfile(HERE / "consumer_delta.py", ops.with_name("consumer_delta.py"))
    return trees
