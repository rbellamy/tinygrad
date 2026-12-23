"""Lower the two verified variadic laws to the existing host-side UOp backend."""
from __future__ import annotations

from generate import Expr, check, expr, parameters, validity
from grammar import Node
from tinygrad.uop import Ops
from tinygrad.uop.ops import UOp
from typed import apply, conjunction, contract, module, returning, rewrite
from verification import atom, call, render


def emit_operation(n: Node) -> str:
    op, env = n[0].text, parameters(n[1])
    args = tuple(Expr(k, v) for k, v in env.items())
    x, seq = args[0], args[-1]
    stack = op == "STACK"
    # Each intrinsic has one typed domain. Check operand identity in addition to type.
    if stack:
        required = {apply("same_shape", seq), apply("compatible", seq)}
        attrs = {"shape": apply("stack_shape", seq), "dtype": apply("promote", seq)}
        values = apply("promoted_concat", seq)
    else:
        required = {apply("index_types", seq), apply("in_bounds", x, seq)}
        attrs = {"shape": apply("index_shape", Expr("shape", "Shape", (x,)), seq), "dtype": apply("access_dtype", x)}
        values = apply("gather", x, seq)
    equations = {
        "stack_shape": "(len(src),) + src[0].shape if src else ()",
        "promote": "promo_dtype(src) if src else dtypes.void",
        "index_shape": "tuple(d for i in src[1:] for d in i.shape) + src[0].shape[len(src)-1:]",
        "access_dtype": "types.access_dtype(src[0])",
    }
    xs, ii = atom("root.src"), atom("root.src[1:]")
    checks = {
        "same_shape": call("all_same([x.shape for x in {0}])", xs),
        "compatible": call("all(x.dtype == root.dtype or x.base.is_invalid or x.dtype == weak_dtype(root.dtype) for x in {0})", xs),
        "index_types": call("all(dtypes.is_int(i.dtype) or i.base.is_invalid for i in {0})", ii),
        "in_bounds": call("len({0}) <= len(shape) and all(i.op is Ops.CONST and not i.src and type(i.arg) is int "
                          "and type(d) is int and 0 <= i.arg < d for i, d in zip({0}, shape))", ii),
    }
    # spec_shared accepts dynamic and masked indices. Rewrite evidence is deliberately stricter.
    tests = [] if stack else [atom("bool(root.src)")]
    proof = [atom(f"root.op is Ops.{op}"), atom("structure(root) is True")]
    for req in contract(n, required, attrs["shape"], attrs["dtype"], values):
        (proof if req.name == "in_bounds" else tests).append(checks[req.name])
    derived = {k: returning(atom(equations[v.name])) for k, v in attrs.items()}
    imports = ("from tinygrad.dtype import weak_dtype\nfrom tinygrad.helpers import all_same\nfrom tinygrad.uop.ops import promo_dtype"
               if stack else "")
    structure = conjunction(tests)
    if stack:
        # Verified by spec_shared or on demand. Only a successful scan can publish this local fact.
        structure_code = """    if root.__dict__.get("_stack_valid") is _PROVED:
        return True
    if root.src and same_declaration(root.src):
        root.__dict__["_stack_valid"] = _PROVED
        return True
""" + render(UOp(Ops.STORE, (atom("ok"), structure))) + """
    if ok:
        root.__dict__["_stack_valid"] = _PROVED
    return ok"""
    else:
        structure_code = returning(call("{0} or None", structure))
    shape = "" if stack else "    if not root.src:\n        return False\n    shape = root.src[0].shape\n"
    lane = "_PROVED = object()\nsame_declaration = types.same_declaration\npromoted_at = types.promoted_at\n\n" if stack else ""
    return module(op, imports, f'''def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...]:
{derived["shape"]}

def infer_dtype(src: tuple[UOp, ...]) -> DType:
{derived["dtype"]}

{lane}def structure(root: UOp) -> bool | None:
{structure_code}

def defined(root: UOp) -> bool:
{shape}{returning(conjunction(proof))}''')


def emit_law(n: Node, op: str) -> str:
    env = parameters(n[1])
    lhs, rhs = (expr(t, env) for t in n.children[-2:])
    check(n[2].tag == "guard", n, "missing validity premises")
    guards = validity(n, env)
    variables = tuple(Expr(k, v) for k, v in env.items())
    terms, imports = ['_bind("root", uop)'], ""
    if op == "STACK":
        check(tuple(env.values()) == ("Tensor",), n, "expected one tensor")
        x, = variables
        inner = apply("each_index", x, apply("leading", x))
        expected, replacement = apply("STACK", inner), x
        early = ["Ops.INDEX"]
        terms.append('UOp.native("bool({0}.src)", fmt=True).call(uop)')
        # One common source and complete enumeration prove equal slice shapes, bounds and order.
        # An image PARAM can have a different access dtype even when the shapes match.
        terms.extend(['*_node(uop.index(0), Ops.INDEX, 2)', '_bind("source", uop.index(0).index(0))'])
        args = "root: UOp, source: UOp"
        tests = [atom("bool(source.shape)"), atom("len(root.src) == source.shape[0]"),
                 atom("root.src[0].dtype == source.dtype"),
                 atom("all(t.op is Ops.INDEX and len(t.src) == 2 and t.src[0] is source and t.src[1].op is Ops.CONST "
                      "and not t.src[1].src and type(t.src[1].arg) is int and t.src[1].arg == j for j, t in enumerate(root.src))")]
        answer = "source"
    else:
        check(tuple(env.values()) == ("Tensor*", "Tensor"), n, "expected operands and scalar index")
        xs, i = variables
        inner = apply("STACK", xs)
        expected, replacement = apply("INDEX", inner, apply("one", i)), apply("promoted_at", xs, i)
        early = ["Ops.STACK", "Ops.CONST"]
        terms.extend(['*_node(uop, Ops.INDEX, 2)',
                      'UOp.native("{0}.op is {1}", fmt=True).call(uop.index(0), UOp(Ops.PYLITERAL, arg=Ops.STACK))',
                      '*_node(uop.index(1), Ops.CONST, 0)'])
        imports = ("from typing import TYPE_CHECKING\nif TYPE_CHECKING or __package__ == \"tinygrad.uop\":\n    from tinygrad.uop.stack_generated import defined as stack_defined, promoted_at\n"
                   "else:\n    from generated.stack_verified import defined as stack_defined, promoted_at\n")
        args = "root: UOp"
        # Specialize in_bounds for a single CONST. The leading extent is exactly the variadic arity.
        tests = [atom("type(root.src[1].arg) is int"), atom("0 <= root.src[1].arg < len(root.src[0].src)"),
                 atom("stack_defined(root.src[0])")]
        answer = "promoted_at(root.src[0], root.src[1].arg)"
    check(lhs == expected and rhs == replacement, n, f"unsupported {op} law or incorrect replacement")
    check(len(guards) == 2 and set(guards) == {inner, lhs}, n, "both matched operations must be valid")
    return rewrite(n, op, terms, early, args, tests, answer, imports)
