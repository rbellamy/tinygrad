"""Small input families. Expected outcomes live outside discovery."""
from __future__ import annotations
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product

from tinygrad import UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import GroupOp, Ops, ParamArg, AxisType, shape_to_shape_arg


@dataclass(frozen=True)
class Case:
    name: str
    root: UOp
    passes: tuple[str, ...]
    oracle: Callable[[UOp], str] | None = None


def axes_of(node: UOp) -> str:
    """Track original axis labels. Equal extents conceal an incorrectly composed permutation."""
    axes = tuple(range(len(node.shape)))
    while node.op is Ops.PERMUTE:
        axes = tuple(node.marg[i] for i in axes)
        node = node.src[0]
    return str(axes)


def examples() -> Iterator[Case]:
    movement = ("movement",)
    for size, middle in product((0, 4, 6), (0, 4, 6)):
        x = UOp.param(0, dtypes.int, size)
        view = UOp(Ops.RESHAPE, (x, shape_to_shape_arg((middle,))))
        yield Case(f"view/{size}/{middle}", UOp(Ops.RESHAPE, (view, shape_to_shape_arg((size, 1)))), movement)
    x = UOp.param(0, dtypes.int, (2, 2, 2))
    for axes in ((0, 1, 2), (1, 2, 0), (2, 1, 0)):
        yield Case("axes/"+"".join(map(str, axes)), x.permute((2, 0, 1)).permute(axes), movement, axes_of)
    for size in (1, 2, 3, 4, 8):
        buf = UOp.param(0, dtypes.uint8, size)
        for dt in (dtypes.uint16, dtypes.uint32):
            yield Case(f"bytes/{size}/{dt.name}", buf.bitcast(dt).bitcast(buf.dtype), ("simple",))
        buf = UOp.param(0, dtypes.int, size)
        yield Case(f"window/{size}", buf.pad(((1, 1),)).shrink(((1, size+1),)), ("simple",))
        yield Case(f"broadcast/{size}", buf.reshape((1, size)).expand((2, size)), movement)
    for dt in (dtypes.half, dtypes.float):
        image = UOp(Ops.PARAM, (UOp.const(24),), ParamArg(0, dt, image=(2, 3)))
        for first in (0, 1):
            rows = UOp.stack(image.index(first), image.index(1-first))
            yield Case(f"rows/{dt.name}/{first}", rows, movement)
    for dt, value in ((dtypes.uint8, 255), (dtypes.half, 2048.0)):
        for normalized, lane in product((False, True), (0, 1)):
            x, y = UOp.const(value), UOp.const(0, dt)
            stack = x.stack(y) if normalized else UOp(Ops.STACK, (x, y))
            item = UOp(Ops.INDEX, (stack, UOp.const(lane)))
            expr = (item + UOp.const(type(value)(1))).cast(dtypes.int)
            yield Case(f"lane/{dt.name}/{'normal' if normalized else 'raw'}/{lane}", expr, movement)
    for via, target, values in ((dtypes.uint8, dtypes.int, (0, 255, 256, 257)), (dtypes.half, dtypes.float, (2048., 2049.)),
                                (dtypes.int, dtypes.float, (1., 1.5))):
        for value in values:
            yield Case(f"round/{via.name}/{value}", UOp.const(value).cast(via).cast(target), ("simple",))
    for op in (Ops.ADD, Ops.MUL, Ops.MAX, Ops.CMPLT, Ops.CMPNE):
        for v in (0, 1, 2):
            z = UOp.const(v)
            yield Case(f"repeat/{op.name}/{v}", UOp(op, (z, z)), ("simple",))
    for op in sorted(GroupOp.ALU):
        for v in (1, 2):
            dtype = dtypes.float if op in GroupOp.Unary | {Ops.FDIV, Ops.POW} else dtypes.uint64 if op is Ops.THREEFRY else dtypes.int
            a, b = UOp.const(v, dtype), UOp.const(1, dtype)
            args = (a,) if op in GroupOp.Unary else (a,b) if op in GroupOp.Binary else (a,b,a)
            if op is Ops.WHERE: args = (UOp.const(v == 1),a,b)
            yield Case(f"alu/{op.name}/{v}", UOp(op,args), ("simple",))
    gate = UOp.variable("g", 0, 1).ne(0)
    alt = UOp.const(7, dtypes.int)
    for volatile, rank in product((False, True), (1, 2)):
        address = UOp.param(0, dtypes.int, (4, 5)[:rank], volatile=volatile).index(*(0, 1)[:rank])
        read = address.load()
        for mode, data in (("copy", read), ("left", gate.where(read, alt)), ("right", gate.where(alt, read)), ("write", alt)):
            yield Case(f"access/{int(volatile)}/{rank}/{mode}", address.store(data), ("symbolic",))
    buf = UOp.param(0, dtypes.int, 4)
    for valid, scalar in product((True, False), repeat=2):
        target = buf.index(0 if valid else UOp.invalid())
        yield Case(f"fallback/{int(valid)}/{int(scalar)}", target.load(alt if scalar else buf, gate), ("invalid",))
    stores = [UOp.param(i, dtypes.int, ()).store(i+1) for i in range(3)]
    for packed, count in product((False, True), range(3)):
        first = UOp.sink(stores[0]) if packed else stores[0]
        root = stores[0].src[0].after(first, *stores[1:count+1])
        yield Case(f"deps/{int(packed)}/{count}", root, ("inline",))
    local = UOp.placeholder((4,), dtypes.float, slot=0, addrspace=AddrSpace.LOCAL)
    lane_id = UOp.range(4, 0, AxisType.LOCAL)
    write = local.index(lane_id).store(1.)
    for label, dep in (("none", write), ("group", write.barrier()), ("system", write.barrier(arg="system"))):
        read = local.after(dep).index((lane_id+1)%4).load()
        yield Case(f"local/{label}", read, ("barriers",))
