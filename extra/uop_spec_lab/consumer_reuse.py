"""One handoff from a source-first unified rewrite to a guarded pass on its exact result."""
from __future__ import annotations

from typing import TYPE_CHECKING
from tinygrad.uop import Ops
from tinygrad.uop.consumer import Consumers

if TYPE_CHECKING:
    from tinygrad.uop.ops import UOp

class FromOrder(Consumers):
    def __init__(self, sink: UOp, enter_calls: bool, order: dict[UOp, UOp], unchanged: bool):
        super().__init__(sink, enter_calls)
        self.order, self.unchanged = order, unchanged

    def discover(self) -> dict[UOp, UOp | None]:
        # Unified rewriting without bpm finalizes each surviving node after its children.
        # Walk that order backwards. The keys of owners double as the reachable set.
        # A dead parent may remain in replace even when one of its children survived.
        owners: dict[UOp, UOp | None] = {self.sink: None}
        unchanged, enter = self.unchanged, self.enter_calls
        for parent in reversed(self.order):
            if not unchanged and parent not in owners:
                continue
            for child in parent.src[1:] if parent.op is Ops.CALL and not enter else parent.src:
                if owners.setdefault(child, parent) is not parent:
                    owners[child] = None
        return owners

class Handoff:
    def __init__(self):
        self.pending: Consumers | None = None

    def publish(self, root: UOp, result: UOp, enter_calls: bool, order: dict[UOp, UOp],
                parents: dict[UOp, UOp | None] | None = None) -> None:
        # A changed graph invalidates the input edges, even for nodes that survived.
        if parents is not None and root is result:
            self.pending = Consumers(result, enter_calls)
            self.pending.owners = parents
        else:
            self.pending = FromOrder(result, enter_calls, order, root is result)

    def take(self, sink: UOp, enter_calls: bool) -> Consumers:
        state, self.pending = self.pending, None
        if state is None or state.sink is not sink or state.enter_calls != enter_calls:
            return Consumers(sink, enter_calls)
        return state
