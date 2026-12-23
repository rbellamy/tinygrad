"""Compile the tensor/shape subset into tinygrad's Python interfaces."""
from __future__ import annotations

import argparse
import keyword
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from grammar import Node, parse

Strategy = Literal["independent", "cse", "facts", "transitive"]
STRATEGIES: tuple[Strategy, ...] = ("independent", "cse", "facts", "transitive")

HERE = Path(__file__).resolve().parent
SPEC, OUTPUT = HERE / "reshape.tspec", HERE / "reshape_generated.py"
SIG = {"all_nonnegative": (("Shape",), "Bool"), "rank": (("Shape",), "Int"),
       "product": (("Shape",), "Int"), "row_major_sequence": (("Tensor",), "Sequence"),
       "RESHAPE": (("Tensor", "Shape"), "Tensor")}

def check(ok: bool, at: Node, message: str) -> None:
    if not ok:
        raise at.fail(message)

def identifier(n: Node) -> str:
    check(not keyword.iskeyword(n.text) and not n.text.startswith("_"), n, f"reserved identifier {n.text}")
    return n.text

def parameters(n: Node) -> dict[str, str]:
    env: dict[str, str] = {}
    for binding in (n[0], *(tail[0] for tail in n.children[1:])):
        name, kind = identifier(binding[0]), binding[1].text
        check(name not in env and kind in ("Tensor", "Shape"), binding, f"duplicate or invalid binding {name}: {kind}")
        env[name] = kind
    return env

@dataclass(frozen=True)
class Expr:
    name: str
    kind: str
    args: tuple[Expr, ...] = ()

def expr(node: Node, env: dict[str, str]) -> Expr:
    n = node[0]
    if n.tag == "NAT":
        return Expr(str(int(n.text)), "Int")
    if n.tag == "call":
        key = n[0].text
        check(key in SIG, n, f"unknown function {key}")
        args = tuple(expr(t, env) for t in (n[1], *(child[0] for child in n.children[2:])))
        expected, result = SIG[key]
        check(tuple(a.kind for a in args) == expected, n, f"{key} expects {expected}")
        return Expr(key, result, args)
    key = n.text
    check(key in env, n, f"unbound operand {key}")
    value = Expr(key, env[key])
    if n.tag == "attribute":
        field = n[1].text
        check(value.kind == "Tensor" and field in ("shape", "dtype"), n, f"unsupported attribute {key}.{field}")
        return Expr(field, field.capitalize(), (value,))
    return value

def scalar(e: Expr, names: dict[str, str]) -> str:
    if not e.args:
        return e.name if e.name.isdecimal() else names[e.name]
    if e.name == "shape":
        return names[e.args[0].name] + "_shape"
    if e.name in ("product", "rank"):
        fn = "prod" if e.name == "product" else "len"
        return f"{fn}({scalar(e.args[0], names)})"
    raise ValueError(f"unsupported scalar expression {e}")

@dataclass(frozen=True)
class Requirement:
    # A dimension predicate must hold for each element. A scalar mismatch must be false.
    predicate: str
    message: str
    dimensions: str | None = None

    def rejection(self) -> str:
        if self.dimensions is not None:
            return f"not all(resolve({self.predicate}) for d in {self.dimensions})"
        return f"resolve({self.predicate}, False)"

    def proof(self) -> str:
        if self.dimensions is not None:
            return f"all(resolve({self.predicate}, False) for d in {self.dimensions})"
        return f"not resolve({self.predicate}, True)"

    def certify(self, error: str, line: int) -> list[str]:
        # Try strict resolution first. Only an inconclusive or failing result needs a second test.
        if self.dimensions is not None:
            return [f"    for d in {self.dimensions}:  # line {line}", f"        ok = {self.predicate}",
                    "        if not resolve(ok, False):", "            if not resolve(ok, True):",
                    f"                {error}", "            complete = False"]
        return [f"    mismatch = {self.predicate}  # line {line}", "    if resolve(mismatch, True):",
                "        if resolve(mismatch, False):", f"            {error}", "        complete = False"]

def condition(node: Node, env: dict[str, str], names: dict[str, str]) -> Requirement:
    a = expr(node[0], env)
    if len(node.children) == 1:
        check(a.name == "all_nonnegative" and a.kind == "Bool", node, "expected a Boolean predicate")
        shape = scalar(a.args[0], names)
        return Requirement("d >= 0", "shape can't contain negative numbers", shape)
    cmp = node[1]
    b = expr(cmp[1], env)
    check(a.kind == b.kind == "Int", node, "comparisons require integers")
    # UOp.__eq__ is object identity. Use tinygrad's symbolic != with the appropriate default.
    opposite = {"==": "!=", "<=": ">"}[cmp[0].text]
    code = f"{scalar(a, names)} {opposite} {scalar(b, names)}"
    return Requirement(code, "bad reshape")

def operation(n: Node, strategy: Strategy) -> str:
    key = n[0].text
    env = parameters(n[1])
    out = identifier(n[2][0])
    check(key == "RESHAPE" and tuple(env.values()) == SIG[key][0], n, "adapter supports RESHAPE(Tensor, Shape)")
    check(out not in env and n[2][1].text == "Tensor", n[2], "expected fresh Tensor result")
    src, target = env
    names = {src: "x", target: "s"}
    attrs: dict[str, Expr] = {}
    checks, proofs, observations = [], [], []
    for clause in n.children[3:]:
        c = clause[0]
        if c.tag == "require":
            req = condition(c[0], env, names)
            error = f'raise ValueError(f"{req.message}: {{x_shape}} -> {{s}}")'
            if strategy in ("facts", "transitive"):
                checks.extend(req.certify(error, c.line))
            else:
                checks.append(f"    if {req.rejection()}:  # line {c.line}\n        {error}")
            proofs.append(req.proof())
        elif c.tag == "derive":
            name = c[0][1].text
            check(c[0][0].text == out and name not in attrs, c, f"wrong result or duplicate attribute {name}")
            value = expr(c[1], env)
            check((name, value.kind) in (("shape", "Shape"), ("dtype", "Dtype")), c, f"wrong type for {name}")
            attrs[name] = value
        else:
            left, right = (expr(t, {**env, out: "Tensor"}) for t in c.children)
            check(left.kind == right.kind == "Sequence" and
                  {left.args[0].name, right.args[0].name} == {src, out}, c, "expected input/output sequence equality")
            observations.append(f"    return {names.get(left.args[0].name, 'y')} == {names.get(right.args[0].name, 'y')}")
    check(set(attrs) == {"shape", "dtype"}, n, "missing shape or dtype equation")
    check(attrs["dtype"] == Expr("dtype", "Dtype", (Expr(src, "Tensor"),)), n, "only input dtype passthrough supported")
    check(attrs["shape"] == Expr(target, "Shape"), n, "this adapter expects target-shape inference")
    check(len(observations) == 1, n, "expected one observable sequence equation")
    check(bool(checks), n, "missing constraints")
    patterns = {"Tensor": "UPat()", "Shape": "UPat(dtype=dtypes.ints + (dtypes.weakint, dtypes.void))"}
    operands = ", ".join(patterns[k] for k in env.values())
    if strategy in ("facts", "transitive"):
        inference = f'''# The tokens belong to this loaded specification. They carry no graph references.
_PROVED, _UNKNOWN = object(), object()

def _certify(x_shape: Shape, s: Shape) -> bool:
    complete = True
{chr(10).join(checks)}
    return complete

def infer_shape(x_shape: Shape, s: Shape) -> Shape:
    _certify(x_shape, s)
    return s

def infer_node(node: UOp) -> Shape:
    # Only publish after every requirement runs. Exceptions leave no new evidence.
    s = node.marg
    complete = _certify(node.src[0].shape, s)
    node.__dict__["_reshape_valid"] = _PROVED if complete else _UNKNOWN
    return s

'''
        helper = '''def defined(node: UOp) -> bool:
    # A cached shape alone may have come from another spec. Revalidate in that case.
    _ = node.shape
    state = node.__dict__.get("_reshape_valid")
    if state is _PROVED:
        return True
    if state is _UNKNOWN:
        return False
    infer_node(node)
    return node.__dict__["_reshape_valid"] is _PROVED

'''
    else:
        inference = f'''def infer_shape(x_shape: Shape, s: Shape) -> Shape:
{chr(10).join(checks)}
    return {scalar(attrs["shape"], names)}

'''
        helper = '' if strategy == "cse" else '''def defined(node: UOp) -> bool:
    # Force validation first, including intermediate nodes. Cached by UOp._shape.
    before, after = node.src[0].shape, node.shape
    return (all_int(before) and all_int(after)) or proven(before, after)

'''
    imports = "all_int, prod" if strategy not in ("facts", "transitive") else "prod"
    flag = "" if strategy == "independent" else f" --strategy {strategy} --out reshape_{strategy}.py"
    return f'''"""Generated from reshape.tspec. Regenerate with python3 generate.py{flag}."""
from tinygrad.dtype import dtypes
from tinygrad.helpers import {imports}
from tinygrad.uop.ops import GroupOp, Ops, UOp, UPat, resolve, sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.{key} in GroupOp.PassthroughDType

def structure() -> bool:
    return True

TENSOR_RULE = (UPat(Ops.{key}, src=({operands})), structure)

{inference}def proven(x_shape: Shape, s: Shape) -> bool:
    return {" and ".join(proofs)}

{helper}def preserves(x: bytes, y: bytes) -> bool:
    """Test only. Supply logical row-major bytes with matching element types."""
{observations[0]}
'''

def emit_guards(guards: list[Expr], captures: dict[Expr, str], tests: list[str], strategy: Strategy) -> str:
    """Share values by matched expression. Never move a later shape read before an earlier guard."""
    lines: list[str] = []
    if strategy == "cse":
        seen: dict[Expr, int] = {}
        for op in dict.fromkeys(guards):
            child = op.args[0]
            for value in (child, op):
                if value not in seen:
                    i = seen[value] = len(seen)
                    ref = captures[value] if value in captures else captures[op] + ".src[0]"
                    lines.extend([f"    s{i} = {ref}.shape", f"    c{i} = all_int(s{i})"])
            a, b = seen[child], seen[op]
            lines.extend([f"    if not ((c{a} and c{b}) or proven(s{a}, s{b})):", "        return None"])
    elif strategy in ("facts", "transitive"):
        for op in dict.fromkeys(guards):
            v = captures[op]
            lines.extend([f'    if {v}.__dict__.get("_reshape_valid") is not _PROVED and not defined({v}):',
                          "        return None"])
    else:
        tests = [f"defined({captures[op]})" for op in guards] + tests
    if tests:
        lines.extend(["    if not (" + " and ".join(tests) + "):", "        return None"])
    return "\n".join(lines)

@dataclass(frozen=True)
class Obligation:
    left: Expr
    relation: str
    right: Expr | None

def term(e: Expr) -> str:
    if not e.args:
        return e.name
    if e.name == "shape":
        return term(e.args[0]) + ".shape"
    return f"{e.name}({', '.join(map(term, e.args))})"

def premises(operation: Node, op: Expr) -> list[tuple[int, Obligation]]:
    """Instantiate each requires clause. The checked y.shape = s reduces a nested input."""
    env = parameters(operation[1])
    src, dest = env
    x, target = op.args
    before = x.args[1] if x.args else Expr("shape", "Shape", (x,))

    def substitute(e: Expr) -> Expr:
        if not e.args:
            return target if e.name == dest else e
        if e.name == "shape" and e.args[0].name == src:
            return before
        return Expr(e.name, e.kind, tuple(map(substitute, e.args)))

    clauses = []
    for clause in operation.children[3:]:
        if (require := clause[0]).tag != "require":
            continue
        cond = require[0]
        left = substitute(expr(cond[0], env))
        if len(cond.children) == 1:
            obligation = Obligation(left, "", None)
        else:
            obligation = Obligation(left, cond[1][0].text, substitute(expr(cond[1][1], env)))
        clauses.append((require.line, obligation))
    return clauses

def derive(operation: Node, lhs: Expr, rhs: Expr, guards: list[Expr], captures: dict[Expr, str],
           bindings: dict[str, str], output: str) -> str:
    """Compile an equality proof over semantic expressions, never over strings or UOp values."""
    chain = []
    base = lhs
    while base.args:
        chain.append(base)
        base = base.args[0]
    check(rhs.args == (base, lhs.args[1]), operation, "composition must retain the original input and final target")
    check(set(chain) == set(guards), operation, "every link needs its own validity guard")
    facts: dict[Obligation, str] = {}
    edges: dict[Expr, list[tuple[Expr, str]]] = {}
    for op in dict.fromkeys(guards):
        for line, pred in premises(operation, op):
            source = f"{captures[op]}@{line}"
            facts.setdefault(pred, source)
            if pred.relation == "==" and pred.right is not None:
                edges.setdefault(pred.left, []).append((pred.right, source))
                edges.setdefault(pred.right, []).append((pred.left, source))

    def explain(goal: Obligation) -> str | None:
        if goal in facts:
            return facts[goal]
        if goal.relation != "==" or goal.right is None:
            return None
        queue = deque([(goal.left, term(goal.left))])
        seen = {goal.left}
        while queue:
            current, path = queue.popleft()
            if current == goal.right:
                return path
            for nxt, witness in edges.get(current, []):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, f"{path} ==[{witness}] {term(nxt)}"))
        return None

    goals = premises(operation, rhs)
    before = Expr("shape", "Shape", (base,))
    counts = {Expr("product", "Int", (arg,)) for arg in (before, rhs.args[1])}
    check(any(g.relation == "==" and {g.left, g.right} == counts for _, g in goals), operation,
          "composition requires element-count equality")
    check(any(g.left == Expr("all_nonnegative", "Bool", (rhs.args[1],)) for _, g in goals), operation,
          "composition requires nonnegative targets")
    lines = []
    complete = True
    for line, goal in goals:
        why = explain(goal)
        label = term(goal.left)
        if goal.right is not None:
            label += f" {goal.relation} {term(goal.right)}"
        lines.append(f"    # requires {line} | {label} | {why or 'runtime validation'}")
        complete &= why is not None
    lines.append(f"    result = {output}")
    if not complete:
        # Additional independent constraints can restrict the domain of composition.
        lines.extend(["    try:", "        return result if defined(result) else None",
                      "    except ValueError:", "        return None"])
    else:
        # Only matched nodes may justify a cache write, even for a direct callback call.
        links = [f"{captures[op]}.src[0] is {captures[op.args[0]] if op.args[0].args else bindings[base.name]}"
                 for op in chain]
        links.append(f"root.src[1] is {bindings[rhs.args[1].name]}")
        lines.insert(-1, '    if not (' + " and ".join(links) + '):\n        return None')
        lines.extend(['    if "_shape" not in (cache := result.__dict__):',
                      '        # Same target. All declared constraints follow from the proven chain.',
                      '        cache["_shape"] = root.shape',
                      '        cache["_reshape_valid"] = _PROVED',
                      '    return result'])
    return "\n".join(lines)

def law(n: Node, *, eliminate_dead: bool = True, strategy: Strategy = "independent",
        operation_spec: Node | None = None) -> tuple[str, str]:
    name, env = identifier(n[0]), parameters(n[1])
    lhs, rhs = (expr(t, env) for t in n.children[-2:])
    check(lhs.name == "RESHAPE" and lhs.args != () and rhs.kind == "Tensor", n, "expected a tensor equality")
    captures: dict[Expr, str] = {}
    attributes: list[tuple[str, Expr]] = []
    bindings: dict[str, str] = {}
    live: set[str] = set()

    def collect(e: Expr, parent: str = "") -> None:
        if not e.args:
            # A repeated name is an identity constraint even if the callback ignores it.
            if e.name in bindings:
                live.add(e.name)
            bindings[e.name] = "v_" + e.name
            return
        if e.name == "shape":
            attributes.append((parent, e.args[0]))
            return
        check(e.name == "RESHAPE", n, "only operation patterns and .shape supported")
        var = "root" if not captures else f"inner{len(captures)}"
        captures[e] = var
        for arg in e.args:
            collect(arg, var)

    collect(lhs)
    check(set(bindings) == set(env), n, "all law variables must be captured by the pattern")
    if not eliminate_dead:
        live.update(bindings)

    def read(operand: Expr) -> str:
        live.add(operand.name)
        return bindings[operand.name]

    guards: list[Expr] = []
    tests: list[str] = []
    if n[2].tag == "guard":
        for term in n[2].children:
            value = expr(term[0] if term.tag == "validity" else term[0][0], env)
            check(value in captures, term, "valid() must refer to a matched operation")
            guards.append(value)
    check(len(captures) == 1 or set(guards) == set(captures), n,
          "nested reshape requires validity guards for each matched operation")
    for parent, operand in attributes:
        check(not operand.args and operand.name in bindings, n, "attribute needs a bound tensor")
        ref = read(operand)
        tests.extend((f"{ref}._shape is not None", f"{parent}.shape == {ref}.shape"))
    if rhs.args:
        check(rhs.name == lhs.name and all(not t.args and t.name in bindings for t in rhs.args), n, "expected a flat replacement")
        output = "root.replace(src=(" + ", ".join(read(t) for t in rhs.args) + "))"
    else:
        output = read(rhs)
    check((len(captures) > 1 or not rhs.args) and bool(guards or tests), n, "law must be guarded and reduce the pattern")

    # valid(op) reads the matched op, not a separate argument for every descendant.
    # Keep all operand positions. One ordered map controls names and parameters.
    retained = {key: var for key, var in bindings.items() if key in live}

    def pattern(e: Expr) -> str:
        if not e.args:
            return f'UPat(name="{retained[e.name]}")' if e.name in retained else "UPat()"
        if e.name == "shape":
            return "UPat()"
        children = ", ".join(pattern(arg) for arg in e.args)
        return f'UPat(Ops.{e.name}, src=({children}), name="{captures[e]}")'

    match = pattern(lhs)
    args = ", ".join(f"{v}: UOp" for v in (*captures.values(), *retained.values()))
    guard = emit_guards(guards, captures, tests, strategy)
    action = f"    return {output}"
    if strategy == "transitive" and rhs.args:
        if operation_spec is None:
            raise ValueError("transitivity requires an operation declaration")
        action = derive(operation_spec, lhs, rhs, guards, captures, bindings, output)
    code = f'''
# {name} (line {n.line})
def rewrite_{name}({args}) -> UOp | None:
{guard}
{action}

pattern_{name} = {match}
'''
    return name, code

def generate(text: str, *, eliminate_dead: bool = True, strategy: Strategy = "independent") -> str:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown validation strategy {strategy}")
    tree = parse(text)
    output = operation(tree[0], strategy)
    laws: dict[str, str] = {}
    enabled: list[str] = []
    for n in tree.children[1:]:
        name = n[0].text
        if n.tag == "law":
            check(name not in laws, n, f"duplicate law {name}")
            try:
                laws[name] = law(n, eliminate_dead=eliminate_dead, strategy=strategy, operation_spec=tree[0])[1]
            except ValueError as error:
                raise ValueError(f"{error} [law {name}]") from error
        else:
            check(name in laws and name not in enabled, n, f"unknown or duplicate orientation {name}")
            enabled.append(name)
    output += "".join(laws[name] for name in enabled)
    output += "\nMOVEMENT_RULES = [\n"
    output += "".join(f"    (pattern_{name}, rewrite_{name}),\n" for name in enabled)
    return output + "]\n"

def build(spec: Path = SPEC, dest: Path = OUTPUT, verify: bool = False, *,
          eliminate_dead: bool = True, strategy: Strategy = "independent") -> None:
    try:
        code = generate(spec.read_text(), eliminate_dead=eliminate_dead, strategy=strategy)
    except ValueError as exc:
        raise ValueError(f"{spec.name}:{exc}") from exc
    compile(code, str(dest), "exec")
    if verify:
        if not dest.exists() or dest.read_bytes() != code.encode():
            raise ValueError(f"stale {dest.name}")
        return
    with NamedTemporaryFile("w", dir=dest.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
    Path(tmp.name).replace(dest)
    dest.chmod(0o644)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--strategy", choices=STRATEGIES, default="independent")
    parser.add_argument("--keep-dead-bindings", action="store_true", help="reproduce the original matcher for comparison")
    args = parser.parse_args()
    try:
        dest = args.out or (OUTPUT if args.strategy == "independent" else HERE / f"reshape_{args.strategy}.py")
        build(args.spec, dest, args.check, eliminate_dead=not args.keep_dead_bindings, strategy=args.strategy)
    except ValueError as e:
        parser.error(str(e))
