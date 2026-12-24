"""Build-only experiment for explicit ALU equations such as SUB = ADD(A, NEG(B))."""
import ast
from collections.abc import Callable
from tinygrad.uop.ops import GroupOp, Ops, UOp, UPat


def arity(op: Ops) -> int:
    for count, group in enumerate((GroupOp.Unary, GroupOp.Binary, GroupOp.Ternary), 1):
        if op in group:
            return count
    raise ValueError(f"expected an ALU operation, got {op}")


def selection(target: Ops, expression: str) -> tuple[UPat, Callable[..., UOp]]:
    """The caller chooses the direction, target capabilities and pass priority."""
    operands = tuple("ABC"[:arity(target)])
    seen: set[str] = set()

    def term(node: ast.expr) -> UPat:
        if isinstance(node, ast.Name) and node.id in operands:
            seen.add(node.id)
            return UPat.var(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            op = Ops.__members__.get(node.func.id.upper())
            if op is not None and len(node.args) == arity(op):
                first, *rest = map(term, node.args)
                return first.alu(op, *rest)
        raise ValueError(f"invalid term at column {node.col_offset + 1}")

    pattern = term(ast.parse(expression, mode="eval").body)
    if pattern.op is None or seen != set(operands):
        raise ValueError(f"expected an expression using {operands}")

    # Default arguments survive tinygrad's callback serialization. Closures do not.
    def emit(op: Ops = target, order: tuple[str, ...] = operands, **args: UOp) -> UOp:
        return args["A"].alu(op, *(args[name] for name in order[1:]))
    return pattern, emit
