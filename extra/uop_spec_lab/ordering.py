"""Check dependency and synchronization laws, then emit existing tinygrad matcher predicates."""
from __future__ import annotations

import json

from generate import atom, check, expr, identifier, items, parameters, predicate_args, type_name
from grammar import Node
from tinygrad.uop.ops import Ops, UOp, UPat
from typed import module, rewrite
from vocabulary import active, apply, field, sort_of, variables


def definition(n: Node) -> str:
    op, env, result = n[0].text, parameters(n[1]), identifier(n[2][0])
    after = op == "AFTER"
    kinds = ("Node", "Node*") if after else ("Node*",)
    check((tuple(env.values()), type_name(n[2][1])) == active.get().signatures[op] == (kinds, "Node") and result not in env,
          n, f"incorrect {op} signature or result")
    operands = variables(env)
    value, deps = operands[0], operands[-1]
    expected = {"shape": field(value, "shape") if after else apply("no_shape"),
                "dtype": field(value, "dtype") if after else apply("void_type"),
                "ended_ranges": apply("ended", deps)}
    uses: dict[str, str] = {}
    scopes: dict[str, str] = {}
    kept: tuple[str, ...] = ()
    requires = {apply("orderable", value)} if after else set()
    for clause in n.children[3:]:
        c = clause[0]
        if c.tag == "use":
            key = c[0].text
            check(key in env and key not in uses, c, "unknown or duplicate use")
            uses[key] = c[1].text
        elif c.tag == "derive":
            key, attr = c[0][1].text, expr(c[1], env)
            check(c[0][0].text == result and active.get().fields["Node"].get(key) == sort_of(attr) and expected.pop(key, None) == attr,
                  c, f"incorrect {op} attribute {key}")
        elif c.tag == "require":
            req, _, rhs = predicate_args(c[0], env)
            check(rhs is None and req in requires, c, f"unexpected {op} requirement")
            requires.remove(req)
        elif c.tag == "scope":
            check(not after and c[0].text not in scopes, c, "unsupported or duplicate scope")
            scopes[c[0].text] = c[1].text
        else:
            check(after and c.tag == "retain" and not kept, c, "unexpected ordering declaration")
            kept = tuple(x.text for x in items(c))
    roles = tuple(uses.get(k) for k in env)
    check(roles == (("value", "dependency") if after else ("dependency",)), n, f"wrong {op} operand roles")
    check(not expected and not requires, n, f"incomplete {op} contract")
    start = roles.index("dependency")
    if after:
        check(set(kept) == {"Effect", "RANGE", "END", "BACKEDGE", "LINEAR", "STAGE", "LOAD"} and len(kept) == len(set(kept)),
              n, "unsafe dependency boundary")
        names = ", ".join("Ops." + k for k in kept if k != "Effect")
        constants = f"KEEP = frozenset(GroupOp.Effect | {{{names}}})"
        verify = "bool(root.src) and types.orderable(root.src[0])"
    else:
        check(scopes == {"default": "workgroup", "system": "fence"}, n, "unsupported synchronization scopes")
        table = ", ".join(("None" if k == "default" else json.dumps(k)) + ": " + json.dumps(v) for k, v in scopes.items())
        constants = f'''SCOPES = {{{table}}}


def synchronized(node: UOp) -> bool:
    return node.op is Ops.BARRIER and SCOPES.get(node.arg) == "workgroup"
'''
        verify = "root.arg in SCOPES and root.dtype is dtypes.void"
    imports = "from tinygrad.uop.ops import GroupOp" if after else "from tinygrad.dtype import AddrSpace, dtypes"
    return module(op, imports, f'''DEPENDENCIES = {start}
{constants.rstrip()}


def uses(root: UOp) -> tuple[tuple[int, str, UOp], ...]:
    if root.op is not Ops.{op} or len(root.src) < DEPENDENCIES:
        raise ValueError("wrong {op} form")
    return tuple((i, "dependency" if i >= DEPENDENCIES else "value", x) for i, x in enumerate(root.src))


def structure(root: UOp) -> bool:
    return {verify}''', support="ordering_ops")


def law(n: Node, op: str, env: dict[str, str], lhs: UOp, rhs: UOp, guards: list[UOp]) -> tuple[str, Ops, str]:
    params = variables(env)
    dispatch = Ops.AFTER
    match op, tuple(env.values()):
        case "AFTER", ("Node", "Node*"):
            x, deps = params
            left, right = apply("AFTER", x, deps), apply("AFTER", x, apply("normalize", deps))
            needed: set[UOp] = set()
            target, tests, answer = "symbolic", ["bool(root.src)"], "types.normalize(root, KEEP)"
        case "AFTER", ("Node", "Node", "Node*"):
            x, call, tail = params
            left = apply("AFTER", x, apply("prepend", call, tail))
            right = apply("AFTER", apply("returned", x, call), tail)
            needed = {apply("unique_output", x, call)}
            target, tests, answer = "inline_calls", ["len(root.src) >= 2", "root.src[1].op is Ops.SINK"], "types.inline_output(root)"
        case "BARRIER", ("Node", "Node*"):
            x, deps = params
            left = apply("AFTER", x, deps)
            right = apply("AFTER", x, apply("single", apply("BARRIER", deps)))
            needed = {apply("local", x), apply("pending_local_write", deps)}
            target = "implicit_barriers"
            tests = ["root.addrspace is AddrSpace.LOCAL", "types.pending_local_write(root.src[1:], synchronized)"]
            answer = "root.src[0].after(UOp(Ops.BARRIER, src=root.src[1:]))"
        case "BARRIER", ("LoopEnd",):
            left, = params
            right = apply("with_body", left, apply("BARRIER", apply("single", apply("body", left))))
            needed = {apply("unprotected_loop", left), apply("local_reuse", left)}
            dispatch, target = Ops.END, "implicit_barriers"
            tests = ["not synchronized(root.src[0])", "types.local_reuse(root)"]
            answer = "root.replace(src=(root.src[0].barrier(),) + root.src[1:])"
        case _:
            raise n.fail(f"unsupported {op} law")
    # Both sides of a BARRIER law can be AFTER nodes from the same import.
    check(sort_of(lhs) == ("LoopEnd" if dispatch is Ops.END else "Node"), n, "wrong ordering result sort")
    check(lhs is left and rhs is right, n, f"unsafe {op} equation")
    check(len(guards) == len(needed) and set(guards) == needed, n, f"missing or unsupported {op} proof")
    return target, dispatch, rewrite(n, UPat(dispatch, name="root"), "root: UOp", [atom(t) for t in tests], answer)
