"""Track the union of input and replacement edges, then retire just the unreachable parents."""
from __future__ import annotations

from typing import TYPE_CHECKING
from tinygrad.uop.consumer import Consumers

if TYPE_CHECKING:
    from tinygrad.uop.ops import UOp

class ParentIndex:
    def __init__(self, root: UOp):
        # A single owner doubles as the scheduling marker. Only shared values need a set.
        self.owners: dict[UOp, UOp | None] = {root: None}
        self.shared: dict[UOp, set[UOp]] = {}
        self.roots = [root]

    def replacement(self, node: UOp) -> None:
        # Replacement roots are scheduled directly, without a parent edge.
        if node not in self.owners:
            self.owners[node] = None
            self.roots.append(node)

    def another(self, child: UOp, parent: UOp) -> None:
        prior = self.owners[child]
        if prior is parent:
            return
        if prior is not None:
            self.shared[child] = {prior, parent}
            self.owners[child] = None
        elif child in self.shared:
            self.shared[child].add(parent)
        else:
            self.owners[child] = parent

    def finish(self, result: UOp, enter_calls: bool) -> Consumers:
        # In the acyclic union, every parentless node was either a scheduled root
        # or lost its last incoming edge here. Preserve the selected output root.
        owners, shared, pending = self.owners, self.shared, self.roots
        while pending:
            parent = pending.pop()
            if parent is result or parent not in owners or owners[parent] is not None or parent in shared:
                continue
            del owners[parent]
            for child in parent.src if enter_calls else parent.src_without_body:
                if owners.get(child) is parent:
                    owners[child] = None
                    pending.append(child)
                elif child in shared:
                    others = shared[child]
                    others.discard(parent)
                    if len(others) == 1:
                        owners[child] = others.pop()
                        del shared[child]
        state = Consumers(result, enter_calls)
        state.owners = owners
        return state
