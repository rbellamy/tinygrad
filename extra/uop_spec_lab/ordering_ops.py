"""Graph queries over existing tinygrad UOps used by the ordering contracts."""
from __future__ import annotations

from collections.abc import Callable
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, GroupOp, Ops, UOp, resolve_returned_after

ORDERABLE = GroupOp.Movement | GroupOp.Defines | {Ops.STAGE, Ops.INDEX, Ops.AFTER, Ops.UNSHARD, Ops.BITCAST,
                                                  Ops.CONST, Ops.CAST, Ops.NOOP, Ops.STACK}


def orderable(x: UOp) -> bool:
    return x.op in ORDERABLE or (x.dtype is not dtypes.void and (x._shape == () or x.addrspace is AddrSpace.ALU))


def normalize(root: UOp, keep: frozenset[Ops]) -> UOp | None:
    # Stable first occurrence order. Let tinygrad's fixed point handle deeper dependencies.
    if len(root.src) == 2 and root.src[1].op in keep:
        return None
    deps: dict[UOp, None] = {}
    for dep in root.src[1:]:
        if dep.op in keep:
            deps[dep] = None
        elif dep.op is Ops.REDUCE:
            deps[UOp(Ops.NOOP).after(dep.src[0]).end(*dep.src[1:])] = None
        else:
            for child in dep.src:
                deps[child] = None
    if not deps:
        return root.src[0]
    src = (root.src[0], *deps)
    return None if src == root.src else root.replace(src=src)


def inline_output(root: UOp) -> UOp | None:
    # tinygrad identifies the unique output store and handles whole private writes.
    result = resolve_returned_after(root.src[0], root.src[1])
    if result is None or len(root.src) == 2:
        return result
    if result.op is Ops.AFTER and result.src[0] is root.src[0]:
        return root.replace(src=result.src + root.src[2:])
    return result.after(*root.src[2:])


def local_store(x: UOp) -> bool:
    return x.op is Ops.STORE and x.src[0].addrspace is AddrSpace.LOCAL


def pending_local_write(deps: tuple[UOp, ...], synchronized: Callable[[UOp], bool]) -> bool:
    # A protected path cannot discharge a sibling dependency. CALL bodies are opaque.
    stack, seen = list(deps), set()
    while stack:
        x = stack.pop()
        if x in seen or synchronized(x):
            continue
        if local_store(x):
            return True
        seen.add(x)
        stack.extend(x.src_without_body)
    return False


def repeating(r: UOp) -> bool:
    return r.axis_type in (AxisType.WEAK, AxisType.LOOP) and r.vmax > 0


def local_reuse(edge: UOp) -> bool:
    ranges = tuple(r for r in edge.ended_ranges if repeating(r))
    if not ranges:
        return False
    nodes = edge.src[0].backward_slice_with_self
    buffers = {x.buf_uop for x in nodes if local_store(x) and any(r in x.ranges for r in ranges)}
    return bool(buffers) and any(x.op is Ops.LOAD and x.src[0].buf_uop in buffers for x in nodes)
