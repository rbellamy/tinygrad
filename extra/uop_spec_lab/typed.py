"""Shared contract checker and direct matcher emitter for typed tensor operations."""
from __future__ import annotations

from vocabulary import active
from generate import UOP_HELPERS, Expr, check, expr, identifier, parameters, predicate, predicate_args
from grammar import Node
from tinygrad.uop import Ops
from tinygrad.uop.ops import UOp
from verification import atom, call, render


def apply(name: str, *args: Expr) -> Expr:
    return Expr(name, active.get().signatures[name][1], args)


def conjunction(tests: list[UOp]) -> UOp:
    return tests[0] if len(tests) == 1 else UOp(Ops.AND, tuple(tests))


def returning(value: UOp) -> str:
    return render(call("return {0}", value))


def contract(n: Node, required: set[Expr], shape: Expr, dtype: Expr, values: Expr,
             observation: str = "row_major_sequence") -> list[Expr]:
    """Check an operation against the discharged premises of its supported lowering."""
    op, env, out = n[0].text, parameters(n[1]), identifier(n[2][0])
    check((tuple(env.values()), "Tensor") == active.get().signatures[op], n, f"bad {op} signature")
    check(out not in env, n, "expected fresh Tensor result")
    attrs = {"shape": shape, "dtype": dtype}
    tests: list[Expr] = []
    preserved = False
    for clause in n.children[3:]:
        c = clause[0]
        if c.tag == "require":
            a, relation, b = predicate_args(c[0], env)
            req = Expr(relation, "Bool", (a, b)) if b is not None else a
            check(req in required, c, f"unsupported or duplicate {op} premise")
            required.remove(req)
            tests.append(req)
        elif c.tag == "derive":
            key, value = c[0][1].text, expr(c[1], env)
            check(c[0][0].text == out and active.get().fields["Tensor"].get(key) == value.kind and attrs.pop(key, None) == value,
                  c, f"bad {op} attribute {key}")
        else:
            lhs, rhs = (expr(t, {**env, out: "Tensor"}) for t in c.children)
            check(not preserved and lhs == apply(observation, Expr(out, "Tensor")) and rhs == values, c, f"bad {op} value equation")
            preserved = True
    check(not required and not attrs and preserved, n, f"incomplete {op} contract")
    return tests


def module(op: str, imports: str, body: str, support: str = "type_ops") -> str:
    pattern = predicate("structure_pattern", op, ['_bind("root", uop)'], [])
    return f'''"""Generated from {op.lower()}.tspec. Use generate.py --strategy transitive --backend verified."""
from typing import Callable, TYPE_CHECKING
from tinygrad.dtype import DType, dtypes
from tinygrad.uop.ops import Ops, UOp, sint
{imports}
if TYPE_CHECKING or __package__ == "tinygrad.uop":
    from tinygrad.uop import {support} as types
else:
    import {support} as types

{body}

{UOP_HELPERS}{pattern}

TENSOR_RULE = (structure_pattern, structure)
'''


def rewrite(n: Node, op: str, terms: list[str], early: list[str], args: str, tests: list[UOp], answer: str, imports: str = "") -> str:
    name = identifier(n[0])
    guard = UOp(Ops.IF, (call("not {0}", conjunction(tests)),))
    action = render(UOp(Ops.LINEAR, (guard, atom("return None"), UOp(Ops.ENDIF, (guard,)), atom(f"return {answer}"))))
    pattern = predicate("pattern_" + name, op, terms, early)
    return f"""
{imports}
# {name} (line {n.line})
def rewrite_{name}({args}) -> UOp | None:
{action}

{pattern}
"""
