"""Compile operand roles, structural checks and effect-preserving memory laws."""
from __future__ import annotations

import json

from vocabulary import active, apply, field, sort_of, symbol, variables
from generate import atom, check, expr, identifier, parameters, predicate_args, type_name
from grammar import Node
from tinygrad.uop.ops import Ops, UOp, UPat
from typed import module, rewrite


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
    attrs: dict[str, UOp] = {}
    requirements: list[list[UOp]] = [[], []]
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
                check(c[0][0].text == result and key not in attrs and active.get().fields[kind].get(key) == sort_of(value), c, "bad result attribute")
                attrs[key] = value
            else:
                check(c is group, c, "unsupported access clause")
    # Operand order is tinygrad's ABI. Role declarations may be written in any order.
    read = op == "LOAD"
    order = tuple(roles.get(k) for k in env)
    expected = ("read", "fallback", "predicate") if read else ("write", "value", "predicate")
    check(order == expected, n, f"{op} requires operand roles {expected}")
    slots = {role: index for index, role in enumerate(order)}
    addr, value, gate = variables(env)
    dtype = field(addr, "dtype")
    check(attrs == {"shape": field(addr, "shape"), "dtype": dtype if read else apply("void_type")},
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


def law(n: Node, op: str, env: dict[str, str], lhs: UOp, rhs: UOp, guards: list[UOp]) -> tuple[str, Ops, str]:
    # Map pattern variables to source paths, testing repeated variables by node identity.
    refs: dict[UOp, str] = {}
    tests: list[str] = []

    def visit(e: UOp, path: str) -> UPat:
        if not e.src_without_body:
            if e == apply("invalid"):
                tests.append(path + ".is_invalid")
            elif e in refs:
                tests.append(f"{path} is {refs[e]}")
            else:
                check(e.op is Ops.PYLITERAL and symbol(e) in env, n, "unbound access operand")
                refs[e] = path
            return UPat(Ops.CONST) if apply("invalid_value", e) in guards else UPat()
        check(e.op in (Ops.LOAD, Ops.STORE, Ops.WHERE), n, "unsupported access pattern")
        children = tuple(visit(arg, f"{path}.src[{i}]") for i, arg in enumerate(e.src))
        return UPat(e.op, src=children, name="root" if path == "root" else None)

    pattern = visit(lhs, "root")
    check(len(refs) == len(env) and all(sort_of(a) == "Tensor" for a in refs), n, "unused access binding")
    addr = lhs.src[0]
    check(addr in refs, n, "expected a bound address")
    a = refs[addr]
    need: dict[UOp, str] = {}
    target = "data_invalid"
    if op == "LOAD":
        need[apply("invalid_index", addr)] = f"types.invalid_index({a})"
        if len(lhs.src) == 1:
            check(rhs == apply("zero_like", addr), n, "ungated invalid loads require a typed zero")
            answer = "root.const_like(0)"
        else:
            _, alt, gate = lhs.src
            check(len(refs) == 3 and rhs == alt, n, "expected the gated fallback")
            need[apply("boolean", gate)] = f"types.boolean({refs[gate]})"
            proof = f"types.compatible_fallback({a}, {refs[alt]})"
            need[apply("matches_dtype", alt, field(addr, "dtype"))] = proof
            need[apply("fallback_shape", alt, addr)] = proof
            answer = refs[alt]
    else:
        data = lhs.src[1]
        if data in refs:
            check(addr is not data and rhs == apply("after_operands", addr, data), n, "must keep both dependencies")
            if apply("invalid_value", data) in guards:
                need[apply("invalid_value", data)] = f"{refs[data]}.is_invalid"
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
                check(data.op is Ops.WHERE and len(refs) == 3, n, "expected a conditional update")
                gate, yes, no = data.src
                check(gate in refs, n, "expected a bound gate")
                cond, kept = (apply("inverse", gate), no) if yes == load else (gate, yes)
                check(kept in refs and (yes == load or no in (load, apply("invalid"))) and
                      rhs == apply("STORE", apply("masked", addr, cond), kept), n, "wrong conditional address, value or polarity")
                need[apply("single_coordinate", addr)] = f"{a}.op is Ops.INDEX and len({a}.src) == 2"
                need[apply("boolean", gate)] = f"types.boolean({refs[gate]})"
                mask = refs[gate] + (".logical_not()" if cond is not gate else "")
                answer = f"{a}.src[0].index({a}.src[1].valid({mask})).store({refs[kept]})"
            if data == load or load in data.src:
                need[apply("nonvolatile", addr)] = f"types.nonvolatile({a})"
    check(len(guards) == len(need) and set(guards) == need.keys(), n, f"missing or unsupported {op} proof")
    tests.extend(dict.fromkeys(need.values()))  # a single primitive can establish multiple premises
    return target, lhs.op, rewrite(n, pattern, "root: UOp", [atom(t) for t in tests], answer)
