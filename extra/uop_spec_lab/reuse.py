"""Prepare isolated movement policies. Only Order and Fused change the compiler handoff."""
from __future__ import annotations

from pathlib import Path
import shutil

from composition import prepare as stage_composition, swap
from generate import HERE

KEYS = ("handwritten", "always", "single", "order", "fused")
REUSE = KEYS[-2:]

def driver(src: str, fused: bool) -> str:
    src = swap(src, "from tinygrad.uop.consumer import active, Consumers",
               "from tinygrad.uop.consumer import active, Consumers\nfrom tinygrad.uop.consumer_reuse import Handoff")
    src = swap(src, "                  init_ctx:type|None=None) -> UOp:",
               "                  init_ctx:type|None=None, *, collect:Handoff|None=None, reuse:Handoff|None=None) -> UOp:")
    src = swap(src, "    token = active.set(Consumers(sink, enter_calls))",
               "    token = active.set(reuse.take(sink, enter_calls) if reuse is not None else Consumers(sink, enter_calls))")
    if fused:
        src = swap(src, "  def unified_rewrite(self, root:UOp) -> UOp:",
                   "  def unified_rewrite(self, root:UOp, parents:dict[UOp, UOp|None]|None=None) -> UOp:")
        src = swap(src, "    on_stack = {root}  #", "    on_stack = {root} if parents is None else set()  #")
        src = swap(src, """        for x in reversed(new_n.src[1:] if new_n.op is Ops.CALL and not self.enter_calls else new_n.src):
          if x in on_stack: continue
          stack.append((x, 0, x))
          on_stack.add(x)""", """        inputs = reversed(new_n.src[1:] if new_n.op is Ops.CALL and not self.enter_calls else new_n.src)
        if parents is None:
          for x in inputs:
            if x in on_stack: continue
            stack.append((x, 0, x))
            on_stack.add(x)
        else:
          # The first parent doubles as the existing traversal's "already scheduled" marker.
          for x in inputs:
            if x in parents:
              if parents[x] is not new_n: parents[x] = None
              continue
            parents[x] = new_n
            stack.append((x, 0, x))""")
    start = "  if pm.needs_consumers or (bpm is not None and bpm.needs_consumers):"
    setup = """  if collect is not None:
    collect.pending = None
    if not walk and rewrite_ctx.bpm is None and not pm.needs_consumers:
"""
    setup += ("""      parents: dict[UOp, UOp|None] = {sink: None}
      result = rewrite_ctx.unified_rewrite(sink, parents)
      collect.publish(sink, result, enter_calls, rewrite_ctx.replace, parents)
""" if fused else """      result = rewrite_ctx.unified_rewrite(sink)
      collect.publish(sink, result, enter_calls, rewrite_ctx.replace)
""")
    return swap(src, start, setup + "      return result\n" + start)

def compiler(src: str) -> str:
    src = swap(src, "from tinygrad.uop.movement import mop_cleanup",
               "from tinygrad.uop.movement import mop_cleanup\nfrom tinygrad.uop.consumer_reuse import Handoff")
    src = swap(src, "  tsink = graph_rewrite(tsink, pm_views+pm_inline_calls",
               "  handoff = Handoff()\n  tsink = graph_rewrite(tsink, pm_views+pm_inline_calls")
    src = swap(src, 'name="inline calls")', 'name="inline calls", collect=handoff)')
    return swap(src, 'name="earliest rewrites")', 'name="earliest rewrites", reuse=handoff)')

def prepare(repo: Path, base: Path) -> dict[str, Path]:
    trees = stage_composition(repo, base, policies=KEYS[:-2])
    for k in REUSE:
        tree = trees[k] = base / k
        shutil.copytree(trees["single"], tree)
        ops = tree / "tinygrad/uop/ops.py"
        ops.write_text(driver(ops.read_text(), k == "fused"))
        shutil.copyfile(HERE / "consumer_reuse.py", ops.with_name("consumer_reuse.py"))
        path = tree / "tinygrad/codegen/prepare.py"
        path.write_text(compiler(path.read_text()))
    return trees
