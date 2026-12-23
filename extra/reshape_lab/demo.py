"""Run with PYTHONPATH pointing to either the original tree or the integrated copy."""
from __future__ import annotations
import sys
from types import FrameType
from typing import Any
from tinygrad import Tensor
from tinygrad.uop import Ops
from tinygrad.uop.uir import render_uir

def show(frame: FrameType, event: str, result: Any) -> None:
    if (event == "return" and frame.f_code.co_filename.endswith("reshape_generated.py")
            and frame.f_code.co_name.startswith("rewrite_") and result is not None):
        print(f"Successful {frame.f_code.co_name}")
        print(render_uir(frame.f_locals["root"], color=False))
        print("became")
        print(render_uir(result, color=False))

x = Tensor([1, 2, 3, 4, 5, 6]).realize()
view = x.reshape(2, 3).reshape(3, 2)
z = (view + 10).contiguous()
fn, bindings = z.export()
print("Exported graph")
print(render_uir(fn, color=False))
sys.setprofile(show)
try:
    linear = Tensor.compile(fn)
finally:
    sys.setprofile(None)
program = next(u for u in linear.toposort(enter_calls=True) if u.op is Ops.PROGRAM)
instructions = next(u for u in program.src if u.op is Ops.LINEAR)
print("Kernel")
print(render_uir(instructions, color=False))
Tensor.run(linear, bindings)
print(z.tolist())
