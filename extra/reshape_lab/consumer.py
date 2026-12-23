"""Pass-local ownership for the single_consumer orientation. Installed only in the guarded tree."""
from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING
from tinygrad.uop import Ops

if TYPE_CHECKING:
    from tinygrad.uop.ops import UOp

class Consumers:
    def __init__(self, sink: UOp, enter_calls: bool):
        self.sink, self.enter_calls = sink, enter_calls
        self.owners: dict[UOp, UOp | None] | None = None

    def discover(self) -> dict[UOp, UOp | None]:
        owners: dict[UOp, UOp | None] = {}
        for parent in self.sink.toposort(enter_calls=self.enter_calls):
            for child in parent.src if self.enter_calls else parent.src_without_body:
                if child.op is Ops.RESHAPE or child.op is Ops.EXPAND:
                    if owners.setdefault(child, parent) is not parent:
                        owners[child] = None
        return owners

# A separate scope preserves the caller's ctx and allows nested matcher invocations.
active: ContextVar[Consumers | None] = ContextVar("movement_consumers", default=None)

def single_consumer(inner: UOp, outer: UOp) -> bool:
    if (state := active.get()) is None:
        return False
    if state.owners is None:
        state.owners = state.discover()
    # Newly synthesized edges and direct calls without a graph cannot authorize a merge.
    return state.owners.get(inner) is outer
