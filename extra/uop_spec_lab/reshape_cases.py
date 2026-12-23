"""Inputs shared by the RESHAPE tests and experiment workers."""
from tinygrad.uop.ops import Ops, UOp, shape_to_shape_arg
from generate import SPEC

def triple(repeated: bool) -> str:
    head = SPEC.read_text().split("law identity")[0]
    decl = "t: Tensor, a: Shape, z: Shape" if repeated else "t: Tensor, a: Shape, middle: Shape, z: Shape"
    first = "RESHAPE(t, a)"
    second = f"RESHAPE({first}, {'a' if repeated else 'middle'})"
    third = f"RESHAPE({second}, z)"
    return head + f"""law chain({decl})
  when valid({first}) and valid({second}) and valid({third})
  {third} == RESHAPE(t, z)
orient chain in movement_cleanup
"""

def view(x: UOp, *dims: int | UOp) -> UOp:
    return UOp(Ops.RESHAPE, (x, shape_to_shape_arg(dims)))
