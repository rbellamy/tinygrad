"""Lower checked movement obligations to host-side UOps and compile them ahead of time.

As in upat.py, NATIVE/CALL denotes Python primitives. LINEAR preserves check
order. These programs operate on shape tuples, never on device buffers.
"""
from __future__ import annotations

from typing import TYPE_CHECKING
from tinygrad.uop import Ops
from tinygrad.uop.ops import PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.upat import pm_renderer

if TYPE_CHECKING:
    from generate import Expr

def atom(name: str) -> UOp:
    return UOp.native(name, fmt=True).call(inline=True)

def call(template: str, *args: UOp) -> UOp:
    return UOp.native(template, fmt=True).call(*args)

def scalar(e: Expr, names: dict[str, str]) -> UOp:
    if e.name == "empty()":
        return atom("()")
    if e.name == "concat" and e.args:
        return call("({0} + {1})", *(scalar(x, names) for x in e.args))
    if not e.args:
        return atom(e.name if e.name.isdecimal() else names[e.name])
    if e.name == "shape":
        return atom(names[e.args[0].name] + "_shape")
    x = scalar(e.args[0], names)
    if e.name == "product":
        return UOp(Ops.REDUCE, (x,), arg=(Ops.MUL, (0,)))
    if e.name == "rank":
        return call("len({0})", x)
    raise ValueError(f"unsupported verifier expression {e}")

def requirement(left: Expr, relation: str, right: Expr | None, names: dict[str, str], line: int, op: str = "RESHAPE") -> UOp:
    """A false violation proves the clause. An unknown must still run later checks."""
    if op == "PERMUTE" and left.name == "permutation" and right is None:
        axes, rank = (scalar(arg, names) for arg in left.args)
        invalid = call("any(type(i) is not int for i in {0}) or sorted({0}) != list(range({1}))", axes, rank)
        branch = UOp(Ops.IF, (invalid,))
        return UOp(Ops.LINEAR, (atom(f"# line {line}"), branch, atom('raise ValueError(f"invalid permutation {s} for {x_shape}")'),
                                 UOp(Ops.ENDIF, (branch,))))
    if right is None and left.name == "fits" and op in ("PAD", "SHRINK"):
        # A strict zip rejects unequal ranks, including a trailing axis in either operand.
        shape = call("zip({0}, {1}, {2}, strict=True)", *(scalar(arg, names) for arg in left.args))
        end = call("({0} + {1})", atom("offset"), atom("extent"))
        violation = UOp(Ops.CMPLT, (atom("limit"), end))
        message = f"invalid {op.lower()} at offset {{o}}"
    elif right is None:
        if left.name != "all_nonnegative":
            raise ValueError("expected a dimension predicate")
        shape = scalar(left.args[0], names)
        violation = UOp(Ops.CMPLT, (atom("d"), atom("0")))
        message = "shape can't contain negative numbers"
    else:
        x, y = scalar(left, names), scalar(right, names)
        # 'a <= b' fails when b < a. Symbolic UOp.__eq__ is identity, so use != for equality.
        if relation == "==":
            violation = UOp(Ops.CMPNE, (x, y))
        elif relation == "<=":
            violation = UOp(Ops.CMPLT, (y, x))
        else:
            raise ValueError(f"unsupported verifier relation {relation}")
        message = f"bad {op.lower()}"
    bad = atom("bad")
    may_fail = UOp(Ops.IF, (call("resolve({0}, True)", bad),))
    must_fail = UOp(Ops.IF, (call("resolve({0}, False)", bad),))
    clause = UOp(Ops.LINEAR, (
        UOp(Ops.STORE, (bad, violation)), may_fail, must_fail,
        atom(f'raise ValueError(f"{message}: {{x_shape}} -> {{s}}")'), UOp(Ops.ENDIF, (must_fail,)),
        UOp(Ops.STORE, (atom("complete"), atom("False"))), UOp(Ops.ENDIF, (may_fail,)),
    ))
    if right is None:
        target = "offset, extent, limit" if left.name == "fits" else "d"
        clause = call("for " + target + " in {0}:\n{1}", shape, clause)
    return UOp(Ops.LINEAR, (atom(f"# line {line}"), clause))

def certification(clauses: list[UOp]) -> UOp:
    return UOp(Ops.LINEAR, (UOp(Ops.STORE, (atom("complete"), atom("True"))), *clauses, atom("return complete")))

def guards(nodes: list[str], attrs: list[tuple[str, str]], links: list[tuple[str, int, str]], op: str = "RESHAPE",
           sole_edge: tuple[str, str] | None = None) -> UOp:
    """Keep the source order. The first unknown must short-circuit before the next shape read."""
    checks: list[UOp] = []
    for name in dict.fromkeys(nodes):
        node = atom(name)
        token = call(f'{{0}}.__dict__.get("_{op.lower()}_valid")', node)
        checks.append(UOp(Ops.OR, (call("{0} is {1}", token, atom("_PROVED")), call("defined({0})", node))))
    for parent, operand in attrs:
        checks.extend([call("{0}._shape is not None", atom(operand)),
                       UOp(Ops.CMPEQ, (call("{0}.shape", atom(parent)), call("{0}.shape", atom(operand))))])
    for parent, index, value in links:
        checks.append(call("{0} is {1}", atom(parent).index(index), atom(value)))
    if not checks:
        raise ValueError("unguarded rewrite")
    # Profitability comes last. Even a skipped candidate must pass the original validity checks.
    if sole_edge:
        checks.append(call("single_consumer({0}, {1})", atom(sole_edge[0]), atom(sole_edge[1])))
    stop = UOp(Ops.IF, (call("not {0}", UOp(Ops.AND, tuple(checks))),))
    return UOp(Ops.LINEAR, (stop, atom("return None"), UOp(Ops.ENDIF, (stop,))))

def specialize(u: UOp) -> UOp | None:
    # resolve(False, True) is always False. Bypass the resolver for concrete successes.
    # Keep both polarities for symbolic comparisons, including comparisons simplified to a constant.
    test = u.src[0]
    if test.op is Ops.CALL and test.body.arg.code == "resolve({0}, True)":
        return UOp(Ops.IF, (UOp(Ops.AND, (call("{0} is not False", test.src[1]), test)),))
    return None

def lower_expr(u: UOp) -> UOp:
    if u.op is Ops.REDUCE:
        if u.arg != (Ops.MUL, (0,)):
            raise ValueError("expected a shape product")
        return call("prod({0})", *u.src)
    op = {Ops.CMPLT: "<", Ops.CMPNE: "!=", Ops.CMPEQ: "=="}[u.op]
    return call("{0} " + op + " {1}", *u.src)

# Tinygrad renders the expression subgraphs. Keep control flow outside pm_proc,
# which is allowed to reorder STORE bindings in structural pattern predicates.
_SPECIALIZE = PatternMatcher([(UPat(Ops.IF, name="u"), specialize)], compiled=False)
_RENDER = PatternMatcher([(UPat((Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.REDUCE), name="u"), lower_expr),
                          *pm_renderer.patterns], compiled=False)

def render(program: UOp, *, optimize: bool = True) -> str:
    if optimize:
        program = graph_rewrite(program, _SPECIALIZE)
    out = graph_rewrite(program, _RENDER, ctx={})
    lines: list[str] = []
    def emit(u: UOp, depth: int) -> None:
        if u.op is Ops.LINEAR:
            stack: list[UOp] = []
            for stmt in u.src:
                if stmt.op is Ops.ENDIF:
                    if not stack or stack.pop() is not stmt.src[0]:
                        raise ValueError("unbalanced verifier branch")
                    continue
                emit(stmt, depth + len(stack))
                if stmt.op is Ops.IF:
                    stack.append(stmt)
            if stack:
                raise ValueError("missing verifier ENDIF")
            return
        indent = "    " * depth
        if u.op is Ops.IF:
            lines.append(f"{indent}if {inline(u.src[0])}:")
        elif u.op is Ops.STORE:
            lines.append(f"{indent}{inline(u.src[0])} = {inline(u.src[1])}")
        elif u.op is Ops.CALL and not u.arg.inline and u.body.arg.code.startswith("for "):
            lines.append(indent + u.body.arg.code.splitlines()[0].format(inline(u.src[1])))
            emit(u.src[2], depth + 1)
        else:
            lines.append(indent + inline(u))

    def inline(u: UOp) -> str:
        if u.op is not Ops.CALL or not u.arg.inline:
            raise ValueError(f"unlowered verifier node {u.op}")
        code: str = u.body.arg.code
        return code

    emit(out, 1)
    return "\n".join(lines)
