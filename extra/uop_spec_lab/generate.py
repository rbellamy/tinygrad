"""Compile the tensor/shape subset into tinygrad's Python interfaces."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from grammar import Node, build_parsers, parse, write_generated
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat, graph_rewrite
from tinygrad.uop.upat import pm_renderer
from vocabulary import (ACCESS, CONVERSIONS, ORDERING, VARIADIC, WINDOWS, active, apply, check, comparison, field, identifier, intrinsic, items,
                        pattern_source, resolve, sort_of, symbol, type_name, valid, variable, variables)

Strategy = Literal["independent", "cse", "facts", "transitive"]
STRATEGIES: tuple[Strategy, ...] = ("independent", "cse", "facts", "transitive")
Backend = Literal["upat", "uop", "verified"]

HERE = Path(__file__).resolve().parent
SPEC, OUTPUT = HERE / "spec" / "reshape.tspec", HERE / "generated" / "reshape_generated.py"

def parameters(n: Node) -> dict[str, str]:
    env: dict[str, str] = {}
    for binding in items(n):
        name, t = identifier(binding[0]), type_name(binding[1])
        check(name not in env and t in active.get().kinds, binding, f"duplicate or invalid binding {name}: {t}")
        env[name] = t
    return env

EMPTY = UOp.native(("empty", "Shape")).call()

def result_shape(op: UOp) -> UOp:
    if op.op is Ops.PYLITERAL:
        return field(op, "shape")
    if op.op.name in WINDOWS:
        return op.src[2]
    x, target = op.src
    if op.op is Ops.PERMUTE:
        return apply("reorder", result_shape(x), target)
    return apply("concat", target, result_shape(x)) if op.op is Ops.EXPAND else target

def expr(node: Node, env: dict[str, str]) -> UOp:
    n = node[0]
    if n.tag == "NAT":
        return UOp.const(int(n.text))
    if n.tag == "call":
        key = n[0].text
        check(key in active.get().signatures, n, f"unknown function {key}")
        args = tuple(expr(t, env) for t in items(n[1])) if len(n.children) > 1 else ()
        expected, _ = active.get().signatures[key]
        check(tuple(map(sort_of, args)) == expected, n, f"{key} expects {expected}")
        return apply(key, *args)
    key = n.text
    check(key in env, n, f"unbound operand {key}")
    value = variable(key, env[key])
    if n.tag == "attribute":
        attr = n[1].text
        check(attr in active.get().fields[env[key]], n, f"unsupported attribute {key}.{attr}")
        return field(value, attr)
    return value

# Both the plain expression backend and ordered verifier lower through
# tinygrad's host renderer. Control flow stays in verification.py.
def atom(name: str) -> UOp:
    return UOp.native(name, fmt=True).call(inline=True)

def call(template: str, *args: UOp) -> UOp:
    return UOp.native(template, fmt=True).call(*args)

def scalar_graph(e: UOp, names: dict[str, str]) -> UOp:
    if e is EMPTY:
        return atom("()")
    if symbol(e) == "concat" and e.src:
        return call("({0} + {1})", *(scalar_graph(x, names) for x in e.src_without_body))
    if not e.src:
        return atom(symbol(e) if symbol(e).isdecimal() else names[symbol(e)])
    if symbol(e) == ".shape":
        return atom(names[symbol(e.src_without_body[0])] + "_shape")
    x = scalar_graph(e.src_without_body[0], names)
    if symbol(e) == "product":
        return UOp(Ops.REDUCE, (x,), arg=(Ops.MUL, (0,)))
    if symbol(e) == "rank":
        return call("len({0})", x)
    raise ValueError(f"unsupported verifier expression {e}")

def lower_expr(u: UOp) -> UOp:
    if u.op is Ops.REDUCE:
        if u.arg != (Ops.MUL, (0,)):
            raise ValueError("expected a shape product")
        return call("prod({0})", *u.src)
    op = {Ops.CMPLT: "<", Ops.CMPNE: "!=", Ops.CMPEQ: "=="}[u.op]
    return call("{0} " + op + " {1}", *u.src)

RENDER = PatternMatcher([(UPat((Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.REDUCE), name="u"), lower_expr),
                          *pm_renderer.patterns], compiled=False)

def scalar(e: UOp, names: dict[str, str]) -> str:
    result = graph_rewrite(scalar_graph(e, names), RENDER, ctx={})
    if result.op is not Ops.CALL or not result.arg.inline:
        raise ValueError(f"unlowered scalar {result.op}")
    return result.body.arg.code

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

def predicate_args(node: Node, env: dict[str, str]) -> tuple[UOp, str, UOp | None]:
    cmp = node[0]
    if cmp.tag == "call":
        value = expr(node, env)
        check(sort_of(value) == "Bool", node, "expected a Boolean predicate")
        return value, "", None
    a, relation, b = expr(cmp[0], env), cmp[1].text, expr(cmp[2], env)
    capability = active.get().kinds[sort_of(a)]
    check(sort_of(a) == sort_of(b) and (capability == "ordered" or (capability == "equatable" and relation in ("==", "!="))),
          cmp, f"invalid comparison {sort_of(a)} {relation} {sort_of(b)}")
    return a, relation, b

def guard_terms(n: Node, env: dict[str, str]) -> list[UOp]:
    guards = []
    for t in items(n[2]) if n[2].tag == "guard" else ():
        if t[0].tag == "validity":
            guards.append(valid(expr(t[0][0], env)))
        else:
            a, relation, b = predicate_args(t[0], env)
            guards.append(comparison(relation, a, b) if b is not None else a)
    return guards

def validity(n: Node, guards: list[UOp]) -> list[UOp]:
    check(all(symbol(g) == "valid" for g in guards), n, "expected validity guards")
    return [g.src_without_body[0] for g in guards]

def violation(relation: str) -> tuple[str, bool, bool]:
    # Mismatch primitive, swap operands, complement result. UOp == is object identity.
    if relation not in ("==", "!=", "<", ">", "<=", ">="):
        raise ValueError(f"unsupported verifier relation {relation}")
    return ("!=" if relation in ("==", "!=") else "<", relation in (">", "<="), relation in ("!=", "<", ">"))

def condition(a: UOp, relation: str, b: UOp | None, names: dict[str, str]) -> Requirement:
    if b is None:
        if symbol(a) != "all_nonnegative":
            raise ValueError("expected a dimension predicate")
        return Requirement("d >= 0", "shape can't contain negative numbers", scalar(a.src_without_body[0], names))
    op, swap, invert = violation(relation)
    left, right = (b, a) if swap else (a, b)
    code = f"{scalar(left, names)} {op} {scalar(right, names)}"
    if invert:
        code = f"({code}) != True"
    return Requirement(code, "bad reshape")

# The direct backend emits lazy builders for tinygrad's existing predicate IR.
# Only dispatch metadata is needed until the first match in PatternMatcher.
UOP_HELPERS = '''class _Predicate:
    def __init__(self, op: Ops, early: set[Ops], lower: Callable[[UOp], UOp]):
        self.op, self.early_reject, self.lower_predicate = (op,), early, lower
        self.location = (lower.__code__.co_filename, lower.__code__.co_firstlineno)

    def match(self, *_):
        raise RuntimeError("direct predicates require compiled matching (UPAT_COMPILE=1)")

def _node(value: UOp, op: Ops, arity: int) -> tuple[UOp, UOp]:
    return (UOp.native("{0}.op is {1}", fmt=True).call(value, UOp(Ops.PYLITERAL, arg=op)),
            UOp.native("len({0}.src) == " + str(arity), fmt=True).call(value))

def _bind(name: str, value: UOp) -> UOp:
    return UOp(Ops.STORE, src=(UOp.native(name, fmt=True).call(inline=True), value))

'''

def predicate(name: str, root_op: str, terms: list[str], early: list[str]) -> str:
    body = ",\n        ".join(terms)
    required = "{" + ", ".join(early) + "}" if early else "set()"
    return f'''def _lower_{name}(uop: UOp) -> UOp:
    return UOp(Ops.AND, src=(
        {body},
    ))

{name} = _Predicate(Ops.{root_op}, {required}, _lower_{name})'''

def lower_law(name: str, pattern: UPat) -> str:
    """The historical direct backend consumes the same ordered pattern."""
    terms: list[str] = []
    def visit(p: UPat, path: str) -> None:
        if p.op:
            terms.append(f"*_node({path}, Ops.{p.op[0].name}, {p.required_len})")
        if p.name:
            terms.append(f'_bind("{p.name}", {path})')
        if p.src:
            for i, child in enumerate(p.src[0]):
                visit(child, f"{path}.index({i})")
    visit(pattern, "uop")
    assert pattern.op
    early = [f"Ops.{op.name}" for op in sorted(pattern.early_reject)]
    return predicate("pattern_" + name, pattern.op[0].name, terms, early)

PREFIX_HELPER = '''def _concat_axes(a: UOp, b: UOp) -> UOp | None:
    # Retain existing symbolic operands. A singleton axis can be encoded without STACK.
    left = a.src if a.op is Ops.STACK else (a,)
    right = b.src if b.op is Ops.STACK else (b,)
    if not left:
        return b
    if not right:
        return a
    if a.dtype != b.dtype:
        return None
    return UOp(Ops.STACK, left + right)

'''

def operation(n: Node, strategy: Strategy, backend: Backend) -> str:
    key = n[0].text
    env = parameters(n[1])
    out = identifier(n[2][0])
    window = key in WINDOWS
    check(key in ("RESHAPE", "EXPAND", "PERMUTE", *WINDOWS) and (tuple(env.values()), "Tensor") == active.get().signatures[key],
          n, "unsupported movement signature")
    check(not window or backend == "verified", n, f"{key} requires the verified backend")
    permute = key == "PERMUTE"
    check(not permute or backend == "verified", n, "PERMUTE requires the verified backend")
    expand = key == "EXPAND"
    check(not expand or strategy == "transitive", n, "EXPAND requires the transitive strategy")
    token = f"_{key.lower()}_valid"
    check(out not in env, n[2], "expected fresh Tensor result")
    operands = variables(env)
    x, s = operands[0], operands[-1]
    names = dict(zip(env, ("x", "o", "s") if window else ("x", "s"), strict=True))
    if window:
        o, shape = operands[1], result_shape(x)
        inside, outside = (shape, s) if key == "PAD" else (s, shape)
        needed = {apply("all_nonnegative", v) for v in (o, s, shape)}
        needed.add(apply("fits", o, inside, outside))
    y = variable(out, "Tensor")
    nonnegative = False
    attrs: dict[str, UOp] = {}
    checks, proofs, observations = [], [], []
    clauses: list[UOp] = []
    for clause in n.children[3:]:
        c = clause[0]
        if c.tag == "require":
            args = predicate_args(c[0], env)
            if window:
                check(args[0] in needed and args[2] is None, c, f"unsupported or duplicate {key} obligation")
                needed.remove(args[0])
            else:
                check(symbol(args[0]) != "fits", c, "fits requires a window operation")
            if permute:
                rank = apply("rank", field(x, "shape"))
                check(not clauses and args == (apply("permutation", s, rank), "", None), c,
                      "PERMUTE requires exactly a bijection over the input rank")
            nonnegative |= args[0] == apply("all_nonnegative", s)
            if backend == "verified":
                from verification import requirement
                clauses.append(requirement(*args, names, c.line, key))
                continue
            req = condition(*args, names)
            message = "bad expand" if expand and req.message == "bad reshape" else req.message
            error = f'raise ValueError(f"{message}: {{x_shape}} -> {{s}}")'
            if strategy in ("facts", "transitive"):
                checks.extend(req.certify(error, c.line))
            else:
                checks.append(f"    if {req.rejection()}:  # line {c.line}\n        {error}")
            proofs.append(req.proof())
        elif c.tag == "derive":
            name = c[0][1].text
            check(c[0][0].text == out and name not in attrs, c, f"wrong result or duplicate attribute {name}")
            value = expr(c[1], env)
            check(active.get().fields["Tensor"].get(name) == sort_of(value), c, f"wrong type for {name}")
            attrs[name] = value
        else:
            left, right = (expr(t, {**env, out: "Tensor"}) for t in c.children)
            sequence = apply("row_major_sequence", x)
            if expand:
                sequence = apply("repeat", sequence, apply("product", s))
            if permute:
                sequence = apply("reindex", x, s)
            if window:
                sequence = apply("place_invalid" if key == "PAD" else "slice_at", *operands)
            check(sort_of(left) == sort_of(right) == "Sequence", c, "expected Sequence observations")
            check({left, right} == {apply("row_major_sequence", y), sequence}, c,
                  "expected input/output sequence equation for " + key)
            a, b = (names.get(symbol(side.src_without_body[0]), "y") for side in (left, right))
            observations.append("    return y == x * prod(s)" if expand else f"    return {a} == {b}")
    check(set(attrs) == {"shape", "dtype"}, n, "missing shape or dtype equation")
    check(attrs["dtype"] is field(x, "dtype"), n, "only input dtype passthrough supported")
    check(attrs["shape"] == result_shape(apply(key, *operands)), n, f"incorrect {key} shape equation")
    check(not window or not needed, n, f"incomplete {key} obligations")
    check(not expand or nonnegative, n, "EXPAND requires nonnegative prefixes")
    check(len(observations) == 1, n, "expected one observable sequence equation")
    check(bool(checks or clauses), n, "missing constraints")
    shape_types = "dtypes.ints + (dtypes.weakint, dtypes.void)"
    if backend == "uop":  # Historical direct-lowering control for RESHAPE and EXPAND.
        terms = [f"*_node(uop, Ops.{key}, {len(env)})"]
        terms.append('UOp.native("{0}.dtype in {1}", fmt=True).call('
                     f'uop.index(1), UOp(Ops.PYLITERAL, arg=frozenset({shape_types})))')
        tensor_rule = UOP_HELPERS + predicate("structure_pattern", key, terms, []) + "\nTENSOR_RULE = (structure_pattern, structure)"
    else:
        patterns = {"Tensor": "UPat()", "Shape": f"UPat(dtype={shape_types})", "Axes": 'UPat(name="axes")'}
        sources = ", ".join(f'UPat(name="arg{i}")' if window and k == "Shape" else patterns[k] for i, k in enumerate(env.values()))
        tensor_rule = f"TENSOR_RULE = (UPat(Ops.{key}, src=({sources})), structure)"
    if strategy in ("facts", "transitive"):
        if backend == "verified":
            from verification import certification, render
            certify = render(certification(clauses))
        else:
            certify = "\n".join(["    complete = True", *checks, "    return complete"])
        bound = expand or backend == "verified"
        shape_arg = ", ps: Shape | None = None" if bound else ""
        shape_check = ('    if ps is not None and ps is not node.src[0]._shape:\n'
                       '        raise ValueError("foreign input shape")\n') if bound else ""
        shape_value = "node.src[0].shape if ps is None else ps" if bound else "node.src[0].shape"
        if permute:
            shape_check = ('    if node.op is not Ops.PERMUTE or len(node.src) != 2 or not _constant_axes(node.src[1]):\n'
                           '        raise ValueError("invalid PERMUTE operands")\n' + shape_check +
                           '    if ps is None:\n        ps = node.src[0].shape\n')
            shape_value = "ps"
        if expand:
            shape_check = ('    if node.op is not OPERATION or len(node.src) != 2 or node.src[1].dtype not in _AXIS_DTYPES:\n'
                           '        raise ValueError("invalid EXPAND operands")\n' + shape_check +
                           '    if ps is None:\n        ps = node.src[0].shape\n')
            shape_value = "ps"
        shape_args = "x_shape: Shape, o: Shape, s: Shape" if window else "x_shape: Shape, s: Shape"
        call_args = "o, s" if window else "s"
        unpack = "s = node.marg"
        if window:
            shape_check = (f'    if node.op is not Ops.{key} or len(node.src) != 3 or not structure(node.src[1], node.src[2]):\n'
                           f'        raise ValueError("invalid {key} operands")\n' + shape_check)
            unpack = "o, s = node.src[1].as_shape, node.src[2].as_shape"
        inference = f'''# The tokens belong to this loaded specification. They carry no graph references.
_PROVED, _UNKNOWN = object(), object()

def _certify({shape_args}) -> bool:
{certify}

def infer_shape({shape_args}) -> Shape:
    _certify(x_shape, {call_args})
    return {"tuple(x_shape[int(i)] for i in s)" if permute else "s + x_shape" if expand else "s"}

def infer_node(node: UOp{shape_arg}) -> Shape:
    # Only publish after every requirement runs. Exceptions leave no new evidence.
{shape_check}    {unpack}
    complete = _certify({shape_value}, {call_args})
    node.__dict__["{token}"] = _PROVED if complete else _UNKNOWN
    return {"tuple(ps[int(i)] for i in s)" if permute else "s + ps" if expand else "s"}

'''
        helper = f'''def defined(node: UOp) -> bool:
    # A cached shape alone may have come from another spec. Revalidate in that case.
    _ = node.shape
    state = node.__dict__.get("{token}")
    if state is _PROVED:
        return True
    if state is _UNKNOWN:
        return False
    infer_node(node)
    return node.__dict__["{token}"] is _PROVED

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
    proof_body = "    return " + " and ".join(proofs)
    if backend == "verified":
        proof_body = f"    try:\n        return _certify(x_shape, {call_args})\n    except ValueError:\n        return False"
    if backend != "upat":
        flag = f" --strategy {strategy} --backend {backend}"
    if expand:
        flag = f" --spec spec/expand.tspec --strategy transitive --backend {backend}"
        tensor_rule = f"OPERATION = Ops.EXPAND\n_AXIS_DTYPES = frozenset({shape_types})\n\n" + tensor_rule
        helper += PREFIX_HELPER
    structure = "def structure() -> bool:\n    return True"
    observable = f'''def preserves(x: bytes, y: bytes{", s: tuple[int, ...]" if expand else ""}) -> bool:
    """Test only. Supply logical row-major bytes with matching element types."""
{observations[0]}'''
    if permute:
        flag = " --spec spec/permute.tspec --strategy transitive --backend verified"
        structure = '''def _constant_axes(axes: UOp) -> bool:
    return (axes.op is Ops.STACK and len(axes.src) >= 2 and
            all(v.op is Ops.CONST and v.dtype == dtypes.weakint and type(v.arg) is int for v in axes.src))

def structure(axes: UOp) -> bool:
    return _constant_axes(axes) and sorted(v.arg for v in axes.src) == list(range(len(axes.src)))'''
        observable = '''def preserves(x: bytes, y: bytes, shape: tuple[int, ...], order: tuple[int, ...]) -> bool:
    """Test the reindex equation on row-major, one-byte elements."""
    from itertools import product
    if len(x) != prod(shape) or not proven(shape, order):
        return False
    strides = tuple(prod(shape[i+1:]) for i in order)
    return y == bytes(x[sum(i*s for i,s in zip(idx, strides))] for idx in product(*(range(shape[j]) for j in order)))'''
    if window:
        flag = f" --spec spec/{key.lower()}.tspec --strategy transitive --backend verified"
        structure = f'''_AXIS_DTYPES = frozenset({shape_types})

def structure(arg1: UOp, arg2: UOp) -> bool:
    if arg1.dtype not in _AXIS_DTYPES or arg2.dtype not in _AXIS_DTYPES:
        return False
    if arg1.op is Ops.STACK:
        return (arg2.op is Ops.STACK and len(arg1.src) == len(arg2.src) and
                all(v.op is Ops.CONST or v._shape == () for v in arg1.src + arg2.src))
    return arg2.op is not Ops.STACK and arg1._shape == arg2._shape == ()'''
        observable = f'''def preserves(x: tuple[int | None, ...], y: tuple[int | None, ...], shape: tuple[int, ...],
              o: tuple[int, ...], s: tuple[int, ...]) -> bool:
    """Concrete row-major oracle. None represents an invalid lane before fill selection."""
    from itertools import product
    if len(x) != prod(shape) or len(y) != prod(s) or not proven(shape, o, s):
        return False
    for value, index in zip(y, product(*(range(n) for n in s)), strict=True):
        flat = 0
        for i, off, n in zip(index, o, shape, strict=True):
            j = i {"-" if key == "PAD" else "+"} off
            if not 0 <= j < n:
                if value is not None:
                    return False
                break
            flat = flat * n + j
        else:
            if x[flat] != value:
                return False
    return True'''
    native = "UPat, " if backend != "uop" else ""
    return f'''"""Generated from {key.lower()}.tspec. Regenerate with python3 generate.py{flag}."""
{"from typing import Callable" + chr(10) if backend != "upat" else ""}from tinygrad.dtype import dtypes
from {"math" if backend == "verified" else "tinygrad.helpers"} import {imports}
from tinygrad.uop.ops import GroupOp, Ops, UOp, {native}{"resolve, " if not permute else ""}{"shape_to_shape_arg, " if window else ""}sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.{key} in GroupOp.PassthroughDType

{structure}

{tensor_rule}

{inference}def proven(x_shape: Shape, {"o: Shape, " if window else ""}s: Shape) -> bool:
{proof_body}

{helper}{observable}
'''

def emit_guards(guards: list[UOp], captures: dict[UOp, str], tests: list[str], strategy: Strategy) -> str:
    """Share values by matched expression. Never move a later shape read before an earlier guard."""
    lines: list[str] = []
    if strategy == "cse":
        seen: dict[UOp, int] = {}
        for op in dict.fromkeys(guards):
            child = op.src[0]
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
            lines.extend([f'    if {v}.__dict__.get("_{symbol(op).lower()}_valid") is not _PROVED and not defined({v}):',
                          "        return None"])
    else:
        tests = [f"defined({captures[op]})" for op in guards] + tests
    if tests:
        lines.extend(["    if not (" + " and ".join(tests) + "):", "        return None"])
    return "\n".join(lines)

def term(e: UOp) -> str:
    if not e.src: return symbol(e)
    key, args = symbol(e), e.src_without_body
    if key.startswith("."): return term(args[0]) + key
    if e.op is Ops.CMPEQ or key in ("!=", "<", ">", "<=", ">="):
        return f"{term(args[0])} {'==' if e.op is Ops.CMPEQ else key} {term(args[1])}"
    return f"{key}({', '.join(map(term, args))})"

def premises(operation: Node, op: UOp) -> list[tuple[int, UOp]]:
    """Instantiate formal operands simultaneously, including colliding law names."""
    env = parameters(operation[1])
    src, dest = variables(env)
    cache = {dest: op.src[1], field(src, "shape"): result_shape(op.src[0])}
    clauses = []
    for clause in operation.children[3:]:
        if (require := clause[0]).tag == "require":
            a, relation, b = predicate_args(require[0], env)
            fact = comparison(relation, a, b) if b is not None else a
            clauses.append((require.line, fact.topovisit(lambda u: u.replace(src=tuple(cache[s] for s in u.src)), cache)))
    return clauses

_NONNEG_CONCAT = intrinsic("all_nonnegative", "Bool").call(
    intrinsic("concat", "Shape").call(UPat.var("left"), UPat.var("right")))

def derive(operation: Node, lhs: UOp, rhs: UOp, guards: list[UOp], captures: dict[UOp, str],
           bindings: dict[str, str], output: str, *, verified: bool = False) -> str:
    """Prove equality by following shared semantic UOps and preserving the source witnesses."""
    chain = []
    base = lhs
    while base.src:
        chain.append(base)
        base = base.src[0]
    expand = lhs.op is Ops.EXPAND
    if lhs.op.name in WINDOWS:
        check(len(chain) == 2 and set(chain) == set(guards), operation, "need two verified windows")
        inner = chain[1]
        offsets = apply("add_offsets", inner.src[1], lhs.src[1])
        check(rhs.src == (base, offsets, lhs.src[2]), operation, "expected summed offsets and outer size")
        return f"""    # Compose containment by adding the two offsets on each axis.
    a, b = {captures[inner]}.src[1].as_shape, root.src[1].as_shape
    offsets = tuple(i + j for i, j in zip(a, b, strict=True))
    axes = shape_to_shape_arg(offsets)
    if len(offsets) == 1 and root.src[2].op is Ops.STACK:
        axes = UOp(Ops.STACK, (axes,))
    result = root.replace(src=({bindings[symbol(base)]}, axes, root.src[2]))
    if not all(type(i) is int for i in offsets):
        return result if defined(result) else None
    if "_shape" not in (cache := result.__dict__):
        cache["_shape"] = root.shape
        cache["_{lhs.op.name.lower()}_valid"] = _PROVED
    return result"""
    if lhs.op is Ops.PERMUTE:
        check(len(chain) == 2 and set(chain) == set(guards), operation, "need two verified permutations")
        inner = chain[1]
        axes = apply("compose_axes", inner.src[1], lhs.src[1])
        check(rhs.src == (base, axes), operation, "expected inner axes indexed by outer axes")
        return f"""    # Both orders are bijections on the same rank. Composition preserves bijectivity.
    order = tuple({captures[inner]}.marg[i] for i in root.marg)
    if order == tuple(range(len(order))):
        return {bindings[symbol(base)]}
    axes = UOp(Ops.STACK, tuple({captures[inner]}.src[1].src[i] for i in root.marg))
    result = {output}
    if "_shape" not in (cache := result.__dict__):
        cache["_shape"] = root.shape
        cache["_permute_valid"] = _PROVED
    return result"""
    if expand:
        check(len(chain) == 2 and rhs.src == (base, apply("concat", lhs.src[1], chain[1].src[1])), operation,
              "composition must prepend the outer prefix before the inner prefix")
    else:
        check(rhs.src[0] is base, operation, "composition must retain the original input")
    check(set(chain) == set(guards), operation, "every link needs its own validity guard")
    facts: dict[UOp, str] = {}
    edges: dict[UOp, list[tuple[UOp, str]]] = {}
    for op in dict.fromkeys(guards):
        for line, pred in premises(operation, op):
            source = f"{captures[op]}@{line}"
            facts.setdefault(pred, source)
            if pred.op is Ops.CMPEQ:
                x, y = pred.src
                edges.setdefault(x, []).append((y, source))
                edges.setdefault(y, []).append((x, source))

    def explain(goal: UOp) -> str | None:
        if goal in facts:
            return facts[goal]
        if match := _NONNEG_CONCAT.match(goal, {}):
            parts = [explain(apply("all_nonnegative", match[0][k])) for k in ("left", "right")]
            return "concat(" + ", ".join(str(p) for p in parts) + ")" if all(parts) else None
        if goal.op is not Ops.CMPEQ:
            return None
        left, right = goal.src
        queue = deque([(left, term(left))])
        seen = {left}
        while queue:
            current, path = queue.popleft()
            if current is right:
                return path
            for nxt, witness in edges.get(current, []):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, f"{path} ==[{witness}] {term(nxt)}"))
        return None

    goals = premises(operation, rhs)
    before = field(base, "shape")
    counts = {apply("product", arg) for arg in (before, rhs.src[1])}
    check(expand or any(g.op is Ops.CMPEQ and set(g.src) == counts for _, g in goals), operation,
          "composition requires element-count equality")
    check(any(g is apply("all_nonnegative", rhs.src[1]) for _, g in goals), operation,
          "composition requires nonnegative targets")
    lines = []
    complete = True
    for line, goal in goals:
        why = explain(goal)
        label = term(goal)
        lines.append(f"    # requires {line} | {label} | {why or 'runtime validation'}")
        complete &= why is not None
    make = [f"    result = {output}"]
    if expand:
        make = [f"    axes = _concat_axes(root.src[1], {captures[chain[1]]}.src[1])",
                "    if axes is None:", "        return None", *make]
    if not verified and (complete or expand):
        links = [f"{p}.src[{i}] is {v}" for p, i, v in proof_links(lhs, rhs, captures, bindings)]
        lines.append('    if not (' + " and ".join(links) + '):\n        return None')
    lines.extend(make)
    if not complete:
        # Additional independent constraints can restrict the domain of composition.
        lines.extend(["    try:", "        return result if defined(result) else None",
                      "    except ValueError:", "        return None"])
    else:
        # Only matched nodes may justify a cache write, even for a direct callback call.
        lines.extend(['    if "_shape" not in (cache := result.__dict__):',
                      '        # Prefix concatenation preserves shape and all declared constraints.' if expand else
                      '        # Same target. All declared constraints follow from the proven chain.',
                      '        cache["_shape"] = root.shape',
                      f'        cache["_{lhs.op.name.lower()}_valid"] = _PROVED',
                      '    return result'])
    return "\n".join(lines)

def proof_links(lhs: UOp, rhs: UOp, captures: dict[UOp, str], bindings: dict[str, str]) -> list[tuple[str, int, str]]:
    links = []
    while lhs.src:
        child = lhs.src[0]
        links.append((captures[lhs], 0, captures[child] if child.src else bindings[symbol(child)]))
        lhs = child
    # A constructed prefix reads each matched node directly. There is no target capture to verify.
    return links if rhs.src[1].src else [*links, ("root", 1, bindings[symbol(rhs.src[1])])]

# Match the law itself before emitting a runtime matcher. Repeated x means
# the same semantic node, even when the author renames the operand.
_X = UPat(Ops.PYLITERAL, name="x")
_IDENTITY = UPat.any(UPat(Ops.RESHAPE, src=(_X, intrinsic(".shape", "Shape").call(_X))),
                     UPat(Ops.EXPAND, src=(_X, intrinsic("empty", "Shape").call())))

def movement(n: Node, env: dict[str, str], lhs: UOp, rhs: UOp, guards: list[UOp], operation_spec: Node,
             eliminate_dead: bool, strategy: Strategy, backend: Backend, single: bool) -> str:
    name, op = identifier(n[0]), operation_spec[0].text
    captures: dict[UOp, str] = {}
    attributes: list[tuple[str, UOp]] = []
    bindings: dict[str, str] = {}
    # Keep repeated operands as identity constraints. Computed axes read
    # the matched nodes directly, so only a flat replacement needs them.
    retained: dict[str, None] = {}
    uses = Counter(v for u in lhs.toposort() for v in u.src if v.op is Ops.PYLITERAL)
    reads = rhs.src if rhs.op is Ops.RESHAPE else rhs.src[:1] if rhs.src else (rhs,)
    def pattern(e: UOp, parent: str = "") -> UPat:
        if e is EMPTY:
            check(op == "EXPAND", n, "empty prefix is only supported in EXPAND")
            return UPat(Ops.STACK, src=())
        if e.op is Ops.PYLITERAL:
            bindings[symbol(e)] = var = "v_" + symbol(e)
            if eliminate_dead and uses[e] == 1 and e not in reads:
                return UPat()
            retained[var] = None
            return UPat(name=var)
        if symbol(e) == ".shape":
            attributes.append((parent, e.src_without_body[0]))
            return UPat()
        check(e.op is lhs.op, n, "expected a pattern for the declared operation")
        var = "root" if not captures else f"inner{len(captures)}"
        captures[e] = var
        return UPat(e.op, src=tuple(pattern(child, var) for child in e.src), name=var)

    pat = pattern(lhs)
    if single:
        check(backend == "verified" and len(captures) == 2 and bool(rhs.src), n,
              "single_consumer requires a verified two-node composition")
    check(set(bindings) == set(env), n, "all law variables must be captured by the pattern")
    tests: list[str] = []
    for value in guards:
        check(value in captures, n, "valid() must refer to a matched operation")
    subject = "nested reshape" if op == "RESHAPE" else op.lower()
    check((len(captures) == 1 and op == "RESHAPE") or set(guards) == set(captures), n,
          f"{subject} requires validity guards for each matched operation")
    for parent, operand in attributes:
        check(not operand.src and symbol(operand) in bindings, n, "attribute needs a bound tensor")
        ref = bindings[symbol(operand)]
        tests.extend((f"{ref}._shape is not None", f"{parent}.shape == {ref}.shape"))
    check(op not in ("PERMUTE", *WINDOWS) or bool(rhs.src), n, f"only {op} composition is supported")
    if op in ("EXPAND", "PERMUTE", *WINDOWS) and rhs.src:
        check(rhs.op is lhs.op and rhs.src[0].op is Ops.PYLITERAL, n, f"expected a flat {op}")
        output = f"root.replace(src=({bindings[symbol(rhs.src[0])]}, axes))"
    elif rhs.src:
        check(rhs.op is lhs.op and all(t.op is Ops.PYLITERAL for t in rhs.src), n, "expected a flat replacement")
        check(rhs.src[1] is lhs.src[1], n, "composition must retain the final target")
        output = "root.replace(src=(" + ", ".join(bindings[symbol(t)] for t in rhs.src) + "))"
    else:
        check(bool(_IDENTITY.match(lhs, {"x": rhs})), n, "unproven movement identity")
        output = bindings[symbol(rhs)]
    check((len(captures) > 1 or not rhs.src) and bool(guards or tests), n, "law must be guarded and reduce the pattern")

    match = lower_law(name, pat) if backend == "uop" else f"pattern_{name} = {pattern_source(pat)}"
    args = ", ".join(f"{v}: UOp" for v in (*captures.values(), *retained))
    action = f"    return {output}"
    if strategy == "transitive" and rhs.src:
        action = derive(operation_spec, lhs, rhs, guards, captures, bindings, output, verified=backend == "verified")
    if backend == "verified":
        from verification import guards as guard_graph, render
        links = proof_links(lhs, rhs, captures, bindings) if rhs.src else []
        edge = (captures[lhs.src[0]], captures[lhs]) if single else None
        guard = render(guard_graph([captures[g] for g in guards], [(p, bindings[symbol(o)]) for p, o in attributes], links, op, edge))
        if single:
            match += f'\nsetattr(pattern_{name}, "needs_consumers", True)'
    else:
        guard = emit_guards(guards, captures, tests, strategy)
    code = f'''
# {name} (line {n.line})
def rewrite_{name}({args}) -> UOp | None:
{guard}
{action}

{match}
'''
    return code

def generate(text: str, *, base: Path = SPEC.parent, eliminate_dead: bool = True,
             strategy: Strategy = "independent", backend: Backend = "upat") -> str:
    if backend not in ("upat", "uop", "verified"):
        raise ValueError(f"unknown backend {backend}")
    if backend == "verified" and strategy != "transitive":
        raise ValueError("the verified backend requires the transitive strategy")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown validation strategy {strategy}")
    tree, vocab = resolve(parse(text), base)
    token = active.set(vocab)
    try:
        return emit_module(tree, eliminate_dead, strategy, backend)
    except KeyError as exc:
        raise tree[0].fail(f"missing declaration {exc}") from exc
    finally:
        active.reset(token)


class Family(Protocol):
    def definition(self, n: Node) -> str: ...
    def law(self, n: Node, op: str, env: dict[str, str], lhs: UOp, rhs: UOp, guards: list[UOp]) -> tuple[str, Ops, str]: ...

def emit_module(tree: Node, eliminate_dead: bool, strategy: Strategy, backend: Backend) -> str:
    decl, op = tree[0], tree[0][0].text
    check(op in active.get().signatures, decl, f"undeclared operation {op}")
    if op not in ACCESS + ORDERING:
        check(type_name(decl[2][1]) == "Tensor", decl, "expected a single result")
        check(all(c[0].tag not in ("use", "optional", "retain", "scope") for c in decl.children[3:]), decl, "unexpected access declaration")
    # Family hooks discharge domain-specific obligations. One driver owns
    # declaration order, lexical scope, law typing and pass registration.
    family: Family | None
    passes: tuple[str, ...] = ("movement_cleanup",)
    if op in ACCESS:
        import access
        family, passes = access, ("data_invalid", "symbolic")
    elif op in ORDERING:
        import ordering
        family, passes = ordering, ("symbolic", "inline_calls") if op == "AFTER" else ("implicit_barriers",)
    elif op in CONVERSIONS:
        import conversions
        family, passes = conversions, ("symbolic",)
    elif op in VARIADIC:
        import variadic
        family = variadic
    else:
        family = None
    restricted = {n[0].text for n in tree.children if n.tag == "orientation" and len(n.children) == 3}
    if family:
        check(backend == "verified" and not restricted, decl, f"{op} requires verified lowering without single_consumer")
        output = family.definition(decl)
    else:
        output = operation(decl, strategy, backend)
        if restricted:
            output += "\nfrom tinygrad.uop.consumer import single_consumer\n"
    laws: dict[str, tuple[str, Ops, str]] = {}
    tables: dict[str, list[str]] = {target: [] for target in passes}
    enabled: set[str] = set()
    for n in tree.children[1:]:
        name = identifier(n[0])
        if n.tag == "law":
            check(name not in laws, n, f"duplicate law {name}")
            try:
                env = parameters(n[1])
                lhs, rhs = (expr(t, env) for t in n.children[-2:])
                check(sort_of(lhs) == sort_of(rhs), n, "mismatched equation sorts")
                if op not in ORDERING:
                    check(lhs.op is Ops[op] and bool(lhs.src), n, f"expected a {op} pattern")
                guards = guard_terms(n, env)
                if family:
                    laws[name] = family.law(n, op, env, lhs, rhs, guards)
                else:
                    code = movement(n, env, lhs, rhs, validity(n, guards), decl, eliminate_dead, strategy, backend, name in restricted)
                    laws[name] = "movement_cleanup", lhs.op, code
            except ValueError as error:
                raise ValueError(f"{error} [law {name}]") from error
        else:
            check(name in laws and name not in enabled, n, f"unknown or duplicate orientation {name}")
            target, dispatch, code = laws[name]
            check(n[1].text == target, n, f"expected {target} pass")
            enabled.add(name)
            output += code
            tables[target].append(f"(pattern_{name}, rewrite_{name})")
            if dispatch is Ops.END:
                tables[target].append(f'(UPat(Ops.BACKEDGE, name="root"), rewrite_{name})')
    matcher = "_Predicate" if backend == "uop" else "UPat"
    annotation = f": list[tuple[{matcher}, Callable]]" if backend != "upat" else ""
    for key, entries in tables.items():
        table = "MOVEMENT" if key == "movement_cleanup" else key.upper()
        output += f"\n{table}_RULES{annotation} = [\n"
        output += "".join(f"    {entry},\n" for entry in entries) + "]\n"
    return output

def build(spec: Path = SPEC, dest: Path = OUTPUT, verify: bool = False, *,
          eliminate_dead: bool = True, strategy: Strategy = "independent", backend: Backend = "upat") -> None:
    try:
        code = generate(spec.read_text(), base=spec.parent, eliminate_dead=eliminate_dead, strategy=strategy, backend=backend)
    except ValueError as exc:
        raise ValueError(f"{spec.name}:{exc}") from exc
    write_generated(code, dest, verify)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--spec", type=Path, default=SPEC)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--strategy", choices=STRATEGIES, default="independent")
    parser.add_argument("--backend", choices=("upat", "uop", "verified"), default="upat")
    parser.add_argument("--keep-dead-bindings", action="store_true", help="reproduce the original matcher for comparison")
    args = parser.parse_args()
    try:
        build_parsers(verify=args.check)
        default = OUTPUT if args.strategy == "independent" else HERE / "generated" / f"reshape_{args.strategy}.py"
        if args.backend != "upat":
            default = HERE / "generated" / f"reshape_{args.strategy}_{args.backend}.py"
        if args.spec.stem in ("expand", "permute", "pad", "shrink", "stack", "index", "cast", "bitcast", "load", "store", "after", "barrier"):
            default = HERE / "generated" / f"{args.spec.stem}_{args.backend}.py"
        build(args.spec, args.out or default, args.check, eliminate_dead=not args.keep_dead_bindings, strategy=args.strategy, backend=args.backend)
    except ValueError as e:
        parser.error(str(e))
