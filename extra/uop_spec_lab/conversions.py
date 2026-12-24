"""Type conversions use symbolic cleanup. The dtype argument is metadata, never a graph edge."""
from generate import atom, check, parameters
from grammar import Node
from tinygrad.uop.ops import Ops, UOp, UPat
from vocabulary import apply, comparison, field, symbol, valid, variables
from typed import conjunction, contract, module, returning, rewrite


def definition(n: Node) -> str:
    op, env = n[0].text, parameters(n[1])
    check(tuple(env.values()) == ("Tensor", "DType"), n, f"bad {op} operands")
    x, t = variables(env)
    src = field(x, "dtype")
    if op == "CAST":
        tests = contract(n, {apply("numeric", src), apply("numeric", t)}, field(x, "shape"), t, apply("convert", x, t))
        layout = ""
    else:
        width = comparison(">", apply("itemsize", t), UOp.const(0))
        tests = contract(n, {apply("concrete", src), apply("concrete", t), width, apply("fits_bytes", x, t)},
                         apply("rescale", x, t), t, apply("storage_bytes", x), "storage_bytes")
        layout = """def infer_shape(x: UOp, t: DType) -> tuple[sint, ...] | None:
    return types.rescale(x, t)

"""
    code = {"numeric": "types.NUMERIC", "concrete": "types.CONCRETE"}
    checks = [atom(f"root.op is Ops.{op}"), atom("structure(root)")]
    for test in tests:
        if symbol(test) in code:
            name = "root.arg" if test.src_without_body[0] == t else "types.dtype_of(root.src[0])"
            checks.append(atom(f"{name} in {code[symbol(test)]}"))
        elif symbol(test) == "fits_bytes":
            checks.append(atom("types.fits_bytes(root.src[0], root.arg)"))
        else:
            checks.append(atom(f"root.arg.itemsize {symbol(test)} {symbol(test.src_without_body[1])}"))
    imports = ("from tinygrad.dtype import DType, can_lossless_cast" if op == "CAST" else
               "from tinygrad.dtype import DType, dtypes\nfrom tinygrad.uop.ops import sint")
    return module(op, imports, f'''def structure(root: UOp) -> bool:
    return len(root.src) == 1 and isinstance(root.arg, DType)

{layout}def defined(root: UOp) -> bool:
{returning(conjunction(checks))}''')


def law(n: Node, op: str, env: dict[str, str], lhs: UOp, rhs: UOp, guards: list[UOp]) -> tuple[str, Ops, str]:
    nested = bool(lhs.src[0].src)
    check(tuple(env.values()) == (("Tensor", "DType", "DType") if nested else ("Tensor", "DType")), n, "invalid cast bindings")
    args = variables(env)
    x, via, t = args[0], args[1], args[-1]
    dt = field(x, "dtype")
    inner = apply(op, x, via) if nested else x
    check(lhs == apply(op, inner, t), n, "incorrect conversion chain")
    leaf = UPat()
    needed = {valid(lhs): "defined(root)"}
    if nested:
        needed[valid(inner)] = "defined(root.src[0])"
    if not nested or (op == "CAST" and rhs == x):
        check(rhs == x, n, "incorrect conversion identity")
        answer = "root.src[0].src[0]" if nested else "root.src[0]"
        needed[UOp(Ops.CMPEQ, (dt, t))] = f"types.dtype_of({answer}) == root.arg"
        if nested:
            needed[apply("lossless", dt, via)] = "can_lossless_cast(root.arg, root.src[0].arg)"
    elif op == "CAST":
        check(rhs == apply("committed", x, via, t), n, "the first rounding step is required")
        leaf = UPat(Ops.CONST, src=())
        needed.update({apply("literal", x): "not root.src[0].src[0].is_invalid",
                       apply("concrete", via): "root.src[0].arg in types.CONCRETE", apply("concrete", t): "root.arg in types.CONCRETE"})
        answer = "root.const_like(root.src[0].arg.const(root.src[0].src[0].val))"
    else:
        check(rhs == apply(op, x, t), n, "incorrect BITCAST composition")
        needed[apply("raw_storage", via)] = "root.src[0].arg is not dtypes.bool"
        answer = "root.src[0].src[0].bitcast(root.arg)"
    check(len(guards) == len(needed) and set(guards) == needed.keys(), n, f"incomplete or unsupported {op} proof")
    # A failed identity test must not request the layout of an invalid intermediate.
    # The matcher already checked arity. Prove inner validity before inspecting outer layout.
    order = [g for g in guards if g.op is Ops.CMPEQ]
    if nested:
        order.append(valid(inner))
    order += [g for g in guards if g not in order]
    child = UPat(lhs.op, src=(leaf,)) if nested else leaf
    pattern = UPat(lhs.op, src=(child,), name="root")
    return "symbolic", lhs.op, rewrite(n, pattern, "root: UOp", [atom(needed[g]) for g in order], answer)
