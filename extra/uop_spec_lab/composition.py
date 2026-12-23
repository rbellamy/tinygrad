"""Stage both verified operations together under four scheduling policies, plus stock tinygrad."""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import TYPE_CHECKING

from generate import HERE, generate
from integrate import change

if TYPE_CHECKING:
    from tinygrad import Tensor, UOp

POLICIES = ("handwritten", "never", "always", "mixed", "single")
OPS = ("reshape", "expand")

def spec(op: str, policy: str) -> str:
    if policy not in POLICIES[1:] or op not in OPS:
        raise ValueError((op, policy))
    src = (HERE / f"{op}.tspec").read_text()
    orient = "orient compose left_to_right in movement_cleanup"
    if src.count(orient + "\n") != 1:
        raise ValueError("expected one unconditional composition")
    if policy == "never" or (policy == "mixed" and op == "expand"):
        return src.replace(orient, "")
    if policy == "single":
        return src.replace(orient, orient + " if single_consumer")
    return src

def swap(src: str, old: str, new: str) -> str:
    if src.count(old) != 1:
        raise ValueError(f"unexpected source for {old!r}")
    return src.replace(old, new)

def staged(name: str, src: str, guarded: bool) -> str:
    if name == "spec.py":
        src = swap(src, "from tinygrad.uop.uir import render_uir",
                   "from tinygrad.uop.uir import render_uir\nfrom tinygrad.uop import reshape_generated, expand_generated")
        return swap(src, "  (UPat((Ops.RESHAPE, Ops.EXPAND), src=(UPat(), UPat(dtype=dtypes.ints+(dtypes.weakint, dtypes.void)))), lambda: True),",
                    "  reshape_generated.TENSOR_RULE,\n  expand_generated.TENSOR_RULE,")
    src = change(name, src, direct=True, reuse_shape=True)
    if name == "movement.py":
        src = swap(src, "from tinygrad.uop.reshape_generated import MOVEMENT_RULES",
                   "from tinygrad.uop import reshape_generated, expand_generated")
        return swap(src, "  *MOVEMENT_RULES,", "  *reshape_generated.MOVEMENT_RULES,\n  *expand_generated.MOVEMENT_RULES,")
    src = swap(src, "from tinygrad.uop.reshape_generated import _Predicate",
               "from tinygrad.uop.reshape_generated import _Predicate as _R\n"
               "  from tinygrad.uop.expand_generated import _Predicate as _E\n"
               "  from typing import TypeAlias\n  _Predicate: TypeAlias = _R | _E")
    if name == "upat.py":
        return swap(src, "if TYPE_CHECKING: from tinygrad.uop.reshape_generated", "if TYPE_CHECKING:\n  from tinygrad.uop.reshape_generated")
    src = change(name, src, reuse_shape=True, op="EXPAND")
    if guarded:
        src = swap(src, "class PatternMatcher:", "from tinygrad.uop.consumer import active, Consumers\n\nclass PatternMatcher:")
        src = swap(src, "    for p,fxn in self.patterns:\n",
                   '    self.needs_consumers = any(getattr(p, "needs_consumers", False) for p,_ in self.patterns)\n'
                   "    for p,fxn in self.patterns:\n")
        line = "  return rewrite_ctx.walk_rewrite(sink) if walk else rewrite_ctx.unified_rewrite(sink)"
        src = swap(src, line, """  if pm.needs_consumers or (bpm is not None and bpm.needs_consumers):
    token = active.set(Consumers(sink, enter_calls))
    try:
    """ + line + """
    finally:
      active.reset(token)
""" + line)
    return src

def prepare(repo: Path, base: Path, *, policies: tuple[str, ...] = POLICIES) -> dict[str, Path]:
    trees = {policy: base / policy for policy in policies}
    for policy, tree in trees.items():
        shutil.copytree(repo / "tinygrad", tree / "tinygrad", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if policy == "handwritten":
            continue
        out = tree / "tinygrad/uop"
        for op in OPS:
            source = generate(spec(op, policy), strategy="transitive", backend="verified")
            (out / f"{op}_generated.py").write_text(source)
        if policy == "single":
            shutil.copyfile(HERE / "consumer.py", out / "consumer.py")
        for name in ("ops.py", "spec.py", "movement.py", "upat.py"):
            path = out / name
            path.write_text(staged(name, path.read_text(), policy == "single"))
    return trees

CASES = tuple((op, shared) for op in OPS for shared in (False, True))

def label(op: str, shared: bool) -> str:
    return op + ("_shared" if shared else "_sole")

def merges(policy: str, op: str, shared: bool) -> bool:
    return policy == "always" or (policy == "single" and not shared) or (policy in ("mixed", "handwritten") and op == "reshape")

def tensor_case(op: str, shared: bool, n: int) -> tuple[list[Tensor], UOp, tuple[UOp, ...]]:
    from tinygrad import Tensor
    x = Tensor(list(range(n * (2 if op == "reshape" else 1)))).realize()
    if op == "reshape":
        inner = x.reshape(2, n)
        outer = inner.reshape(n, 2)
    else:
        inner = x.expand(2, n)
        outer = inner.expand(4, 2, n)
    outputs = [(outer + 10).contiguous()]
    if shared:
        outputs.append((inner + 20).contiguous())
    fn, bindings = outputs[0].export(*outputs[1:])
    pairs = [u for u in fn.toposort() if u.op.name == op.upper() and u.src[0].op == u.op]
    assert len(pairs) == 1
    assert sum(pairs[0].src[0] in u.src for u in fn.toposort()) == 1 + shared
    return outputs, fn, bindings
