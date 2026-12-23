"""Compile operand roles, structural checks and effect-preserving memory laws."""
from __future__ import annotations

import json

from vocabulary import active
from generate import Expr, check, expr, guard_terms, identifier, parameters, predicate_args, type_name
from grammar import Node
from typed import apply, module, rewrite
from verification import atom


def definition(n: Node) -> str:
    op, base, result = n[0].text, parameters(n[1]), identifier(n[2][0])
    kind = type_name(n[2][1])
    check((tuple(base.values()), kind) == active.get().signatures[op], n, f"incorrect {op} signature")
    clauses = [c[0] for c in n.children[3:]]
    groups = [c for c in clauses if c.tag == "optional"]
    check(len(groups) == 1, n, "expected one optional group")
    group = groups[0]
    extra = parameters(group[0])
    env = base | extra
    check(len(env) == 3 and not base.keys() & extra.keys() and result not in env and set(env.values()) == {"Tensor"},
          n, "expected three distinct tensor operands and a fresh result")
    roles: dict[str, str] = {}
    attrs: dict[str, Expr] = {}
    requirements: list[list[Expr]] = [[], []]
    for i, (bindings, scope, body) in enumerate(((base, base, clauses), (extra, env, [c[0] for c in group.children[1:]]))):
        for c in body:
            if c.tag == "use":
                name = c[0].text
                check(name in bindings and name not in roles, c, f"unknown or duplicate operand use {name}")
                roles[name] = c[1].text
            elif c.tag == "require":
                a, _, b = predicate_args(c[0], scope)
                check(b is None and a not in requirements[i], c, "expected a unique access predicate")
                requirements[i].append(a)
            elif c.tag == "derive":
                key, value = c[0][1].text, expr(c[1], base)
                check(c[0][0].text == result and key not in attrs and active.get().fields[kind].get(key) == value.kind, c, "bad result attribute")
                attrs[key] = value
            else:
                check(c is group, c, "unsupported access clause")
    # Operand order is tinygrad's ABI. Role declarations may be written in any order.
    read = op == "LOAD"
    order = tuple(roles.get(k) for k in env)
    expected = ("read", "fallback", "predicate") if read else ("write", "value", "predicate")
    check(order == expected, n, f"{op} requires operand roles {expected}")
    slots = {role: index for index, role in enumerate(order)}
    addr, value, gate = (Expr(k, v) for k, v in env.items())
    dtype = Expr("dtype", "DType", (addr,))
    check(attrs == {"shape": Expr("shape", "Shape", (addr,)), "dtype": dtype if read else apply("void_type")},
          n, "incorrect access shape or dtype")
    required = [{apply("load_address" if read else "store_address", addr)}, {apply("boolean", gate)}]
    required[int(read)].add(apply("matches_dtype" if read else "assignable", value, dtype))
    if read:
        required[1].add(apply("fallback_shape", value, addr))
    check(all(set(actual) == want for actual, want in zip(requirements, required)), n, "incorrect access constraints")
    mode, payload, condition = order
    address = slots[mode]
    # Keep narrow matcher semantics. Unknown forms fall through to later spec rules.
    verify = f"""    if len(root.src) not in ({len(base)}, {len(env)}):
        return None
    addr, gate = root.src[{address}], None
"""
    if not read:
        verify += f"""    if not types.assignable(root.src[{slots[payload]}], addr.dtype):
        return False
"""
    verify += f"""    if len(root.src) == {len(env)}:
        gate = root.src[{slots[condition]}]
        if not types.boolean(gate):
            return None
"""
    if read:
        verify += f"""        if not types.compatible_fallback(addr, root.src[{slots[payload]}]):
            return False
"""
    source = module(op, "", f'''ROLES = ({", ".join(map(json.dumps, order))})
ADDRESS = {address}
WRITES = {mode == "write"}


def uses(root: UOp) -> tuple[tuple[int, str, UOp], ...]:
    if root.op is not Ops.{op} or len(root.src) not in ({len(base)}, {len(env)}):
        raise ValueError("wrong {op} form")
    return tuple((i, ROLES[i], src) for i, src in enumerate(root.src))


def infer_dtype(src: tuple[UOp, ...]) -> DType:
    return {"src[ADDRESS].dtype" if read else "dtypes.void"}


def infer_shape(src: tuple[UOp, ...]) -> tuple[sint, ...] | None:
    return src[ADDRESS]._shape


def structure(root: UOp) -> bool | None:
{verify}    return types.check_address(addr, gate, WRITES)''', support="access_ops")
    if not read:
        # pm_add_loads materializes the data operand. Never turn a target or a gate into a LOAD.
        operands = [f"maybe_load(x.src[{i}])" if role == "value" else f"x.src[{i}]" for i, role in enumerate(order[:len(base)])]
        source += f"""
def add_value_load(x: UOp, maybe_load: Callable[[UOp], UOp]) -> UOp:
    return x.replace(src=({", ".join(operands)}) + x.src[{len(base)}:])
"""
    return source


def law(n: Node, op: str) -> tuple[str, str]:
    env = parameters(n[1])
    lhs, rhs = (expr(t, env) for t in n.children[-2:])
    check(lhs.name in (("LOAD", "gated_load") if op == "LOAD" else ("STORE",)) and lhs.kind == rhs.kind, n, "wrong access equation")
    guards = guard_terms(n, env)
    # Map pattern variables to source paths, testing repeated variables by node identity.
    refs: dict[Expr, str] = {}
    terms: list[str] = []
    early: list[str] = []
    tests: list[str] = []

    def visit(e: Expr, path: str, uop: str, depth: int) -> None:
        if not e.args:
            if e == apply("invalid"):
                tests.append(path + ".is_invalid")
            elif e in refs:
                tests.append(f"{path} is {refs[e]}")
            else:
                check(e.name in env, n, "unbound access operand")
                refs[e] = path
            return
        name = {"choose": "WHERE", "gated_load": "LOAD"}.get(e.name, e.name)
        check(name in ("LOAD", "STORE", "WHERE"), n, "unsupported access pattern")
        terms.append(f"*_node({uop}, Ops.{name}, {len(e.args)})")
        if depth == 1:
            early.append("Ops." + name)
        for i, arg in enumerate(e.args):
            visit(arg, f"{path}.src[{i}]", f"{uop}.index({i})", depth+1)

    visit(lhs, "root", "uop", 0)
    terms.append('_bind("root", uop)')
    check(len(refs) == len(env) and all(a.kind == "Tensor" for a in refs), n, "unused access binding")
    addr = lhs.args[0]
    check(addr in refs, n, "expected a bound address")
    a = refs[addr]
    need: dict[Expr, str] = {}
    target = "data_invalid"
    if op == "LOAD":
        need[apply("invalid_index", addr)] = f"types.invalid_index({a})"
        if len(lhs.args) == 1:
            check(rhs == apply("zero_like", addr), n, "ungated invalid loads require a typed zero")
            answer = "root.const_like(0)"
        else:
            _, alt, gate = lhs.args
            check(len(refs) == 3 and rhs == alt, n, "expected the gated fallback")
            need[apply("boolean", gate)] = f"types.boolean({refs[gate]})"
            proof = f"types.compatible_fallback({a}, {refs[alt]})"
            need[apply("matches_dtype", alt, Expr("dtype", "DType", (addr,)))] = proof
            need[apply("fallback_shape", alt, addr)] = proof
            answer = refs[alt]
    else:
        data = lhs.args[1]
        if data in refs:
            check(addr != data and rhs == apply("after_operands", addr, data), n, "must keep both dependencies")
            if apply("invalid_value", data) in guards:
                need[apply("invalid_value", data)] = f"{refs[data]}.is_invalid"
                early.append("Ops.CONST")
            else:
                need[apply("invalid_index", addr)] = f"types.invalid_index({a})"
            answer = "UOp(Ops.NOOP).after(*root.src)"
        else:
            target = "symbolic"
            load = apply("LOAD", addr)
            if data == load:
                check(rhs == apply("after_address", addr), n, "must keep the address dependency")
                need[apply("simple_index", addr)] = f"{a}.op is Ops.INDEX"
                answer = f"UOp(Ops.NOOP).after({a})"
            else:
                check(data.name == "choose" and len(refs) == 3, n, "expected a conditional update")
                gate, yes, no = data.args
                check(gate in refs, n, "expected a bound gate")
                cond, kept = (apply("inverse", gate), no) if yes == load else (gate, yes)
                check(kept in refs and (yes == load or no in (load, apply("invalid"))) and
                      rhs == apply("STORE", apply("masked", addr, cond), kept), n, "wrong conditional address, value or polarity")
                need[apply("single_coordinate", addr)] = f"{a}.op is Ops.INDEX and len({a}.src) == 2"
                need[apply("boolean", gate)] = f"types.boolean({refs[gate]})"
                mask = refs[gate] + (".logical_not()" if cond != gate else "")
                answer = f"{a}.src[0].index({a}.src[1].valid({mask})).store({refs[kept]})"
            if data == load or load in data.args:
                need[apply("nonvolatile", addr)] = f"types.nonvolatile({a})"
    check(len(guards) == len(need) and set(guards) == need.keys(), n, f"missing or unsupported {op} proof")
    tests.extend(dict.fromkeys(need.values()))  # a single primitive can establish multiple premises
    return target, rewrite(n, op, terms, early, "root: UOp", [atom(t) for t in tests], answer)


def emit(tree: Node) -> str:
    op = tree[0][0].text
    output = definition(tree[0])
    laws: dict[str, tuple[str, str]] = {}
    enabled: dict[str, list[str]] = {"data_invalid": [], "symbolic": []}
    for n in tree.children[1:]:
        name = identifier(n[0])
        if n.tag == "law":
            check(name not in laws, n, "duplicate access law")
            laws[name] = law(n, op)
        else:
            check(len(n.children) == 2 and name in laws and n[1].text == laws[name][0], n, "wrong access pass or guard")
            chosen = enabled[n[1].text]
            check(name not in chosen, n, "duplicate orientation")
            chosen.append(name)
            output += laws[name][1]
    for key, names in enabled.items():
        output += f"\n{key.upper()}_RULES: list[tuple[_Predicate, Callable]] = [\n"
        output += "".join(f"    (pattern_{name}, rewrite_{name}),\n" for name in names) + "]\n"
    return output
