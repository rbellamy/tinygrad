"""Type conversions use symbolic cleanup. The dtype argument is metadata, never a graph edge."""
from generate import Expr, check, guard_terms, parameters, expr
from grammar import Node
from typed import apply, conjunction, contract, module, returning, rewrite
from verification import atom


def emit_operation(n: Node) -> str:
    op, env = n[0].text, parameters(n[1])
    check(tuple(env.values()) == ("Tensor", "DType"), n, f"bad {op} operands")
    x, t = (Expr(k, v) for k, v in env.items())
    src = Expr("dtype", "DType", (x,))
    if op == "CAST":
        tests = contract(n, {apply("numeric", src), apply("numeric", t)}, Expr("shape", "Shape", (x,)), t, apply("convert", x, t))
        shape = "x._shape"
    else:
        width = Expr(">", "Bool", (apply("itemsize", t), Expr("0", "Int")))
        tests = contract(n, {apply("concrete", src), apply("concrete", t), width, apply("fits_bytes", x, t)},
                         apply("rescale", x, t), t, apply("storage_bytes", x), "storage_bytes")
        shape = "types.rescale(x, t)"
    code = {"numeric": "types.NUMERIC", "concrete": "types.CONCRETE"}
    checks = [atom(f"root.op is Ops.{op}"), atom("structure(root)")]
    for test in tests:
        if test.name in code:
            name = "root.arg" if test.args[0] == t else "types.dtype_of(root.src[0])"
            checks.append(atom(f"{name} in {code[test.name]}"))
        elif test.name == "fits_bytes":
            checks.append(atom("types.fits_bytes(root.src[0], root.arg)"))
        else:
            checks.append(atom(f"root.arg.itemsize {test.name} {test.args[1].name}"))
    return module(op, "from tinygrad.dtype import can_lossless_cast" if op == "CAST" else "", f'''def structure(root: UOp) -> bool:
    return len(root.src) == 1 and isinstance(root.arg, DType)

def infer_dtype(target: DType) -> DType:
    assert isinstance(target, DType)
    return target

def infer_shape(x: UOp, t: DType) -> tuple[sint, ...] | None:
    return {shape}

def defined(root: UOp) -> bool:
{returning(conjunction(checks))}''')


def emit_law(n: Node, op: str) -> str:
    env = parameters(n[1])
    lhs, rhs = (expr(t, env) for t in n.children[-2:])
    nested = bool(lhs.args[0].args)
    check(tuple(env.values()) == (("Tensor", "DType", "DType") if nested else ("Tensor", "DType")), n, "invalid cast bindings")
    args = tuple(Expr(k, v) for k, v in env.items())
    x, via, t = args[0], args[1], args[-1]
    dt = Expr("dtype", "DType", (x,))
    inner = apply(op, x, via) if nested else x
    check(lhs == apply(op, inner, t), n, "incorrect conversion chain")
    terms = [f"*_node(uop, Ops.{op}, 1)", '_bind("root", uop)']
    early = []
    needed = {Expr("valid", "Bool", (lhs,)): "defined(root)"}
    if nested:
        terms.append(f"*_node(uop.index(0), Ops.{op}, 1)")
        early.append(f"Ops.{op}")
        needed[Expr("valid", "Bool", (inner,))] = "defined(root.src[0])"
    if not nested or (op == "CAST" and rhs == x):
        check(rhs == x, n, "incorrect conversion identity")
        answer = "root.src[0].src[0]" if nested else "root.src[0]"
        needed[Expr("==", "Bool", (dt, t))] = f"types.dtype_of({answer}) == root.arg"
        if nested:
            needed[apply("lossless", dt, via)] = "can_lossless_cast(root.arg, root.src[0].arg)"
    elif op == "CAST":
        check(rhs == apply("committed", x, via, t), n, "the first rounding step is required")
        terms.append("*_node(uop.index(0).index(0), Ops.CONST, 0)")
        needed.update({apply("literal", x): "not root.src[0].src[0].is_invalid",
                       apply("concrete", via): "root.src[0].arg in types.CONCRETE", apply("concrete", t): "root.arg in types.CONCRETE"})
        answer = "root.const_like(root.src[0].arg.const(root.src[0].src[0].val))"
    else:
        check(rhs == apply(op, x, t), n, "incorrect BITCAST composition")
        needed[apply("raw_storage", via)] = "root.src[0].arg is not dtypes.bool"
        answer = "root.src[0].src[0].bitcast(root.arg)"
    guards = guard_terms(n, env)
    check(len(guards) == len(needed) and set(guards) == needed.keys(), n, f"incomplete or unsupported {op} proof")
    # A failed identity test must not request the layout of an invalid intermediate.
    # The matcher already checked arity. Prove inner validity before inspecting outer layout.
    order = [g for g in guards if g.name == "=="]
    if nested:
        order.append(Expr("valid", "Bool", (inner,)))
    order += [g for g in guards if g not in order]
    return rewrite(n, op, terms, early, "root: UOp", [atom(needed[g]) for g in order], answer)
