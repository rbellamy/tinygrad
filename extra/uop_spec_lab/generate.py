"""Compile the tensor/shape subset into tinygrad's Python interfaces."""
from __future__ import annotations

import argparse
import keyword
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from grammar import Node, build_parsers, parse, write_generated

if TYPE_CHECKING:
    from tinygrad.uop.ops import UOp

Strategy = Literal["independent", "cse", "facts", "transitive"]
STRATEGIES: tuple[Strategy, ...] = ("independent", "cse", "facts", "transitive")
Backend = Literal["upat", "uop", "verified"]

HERE = Path(__file__).resolve().parent
SPEC, OUTPUT = HERE / "spec" / "reshape.tspec", HERE / "generated" / "reshape_generated.py"
WINDOWS = ("PAD", "SHRINK")
VARIADIC = ("STACK", "INDEX")
CONVERSIONS = ("CAST", "BITCAST")
ACCESS = ("LOAD", "STORE")
TYPES = HERE / "spec" / "types.tdecl"

def check(ok: bool, at: Node, message: str) -> None:
    if not ok:
        raise at.fail(message)

def identifier(n: Node) -> str:
    check(n.text.isidentifier(), n, f"invalid Python identifier {n.text!r}")
    check(not keyword.iskeyword(n.text) and not n.text.startswith("_"), n, f"reserved identifier {n.text}")
    return n.text

def items(n: Node) -> tuple[Node, ...]:
    return (n[0], *(tail[0] for tail in n.children[1:]))

def type_name(n: Node) -> str:
    return n[0].text + ("*" if len(n.children) > 1 else "")

def vocabulary(text: str) -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, tuple[tuple[str, ...], str]]]:
    tree = parse(text)[0]
    check(tree.tag == "vocabulary", tree, "expected type declarations")
    kinds: dict[str, str] = {}
    fields: dict[str, dict[str, str]] = {}
    signatures: dict[str, tuple[tuple[str, ...], str]] = {}
    for n in tree.children:
        if n.tag == "type_decl":
            t = type_name(n[0])
            check(t not in kinds and (not t.endswith("*") or t[:-1] in kinds), n, f"duplicate type or missing element type {t}")
            kinds[t] = next((c.text for c in n.children if c.tag == "capability"), "")
            fields[t] = {}
            if n.children[-1].tag == "fields":
                for b in items(n.children[-1][0]):
                    name = identifier(b[0])
                    check(name not in fields[t], b, f"duplicate field {name}")
                    fields[t][name] = type_name(b[1])
        else:
            name = identifier(n[0])
            params = tuple(type_name(x) for x in items(n[1])) if len(n.children) == 3 else ()
            out = type_name(n.children[-1])
            check(name not in signatures and all(t in kinds for t in (*params, out)), n, f"invalid signature {name}")
            signatures[name] = params, out
    for t, attrs in fields.items():
        check(all(k in kinds for k in attrs.values()), tree, f"unknown field type on {t}")
    return kinds, fields, signatures

KINDS, FIELDS, SIG = vocabulary(TYPES.read_text())

def parameters(n: Node) -> dict[str, str]:
    env: dict[str, str] = {}
    for binding in items(n):
        name, t = identifier(binding[0]), type_name(binding[1])
        check(name not in env and t in KINDS, binding, f"duplicate or invalid binding {name}: {t}")
        env[name] = t
    return env

@dataclass(frozen=True)
class Expr:
    name: str
    kind: str
    args: tuple[Expr, ...] = ()

EMPTY = Expr("empty()", "Shape")

def concat(a: Expr, b: Expr) -> Expr:
    return Expr("concat", "Shape", (a, b))

def result_shape(op: Expr) -> Expr:
    if not op.args:
        return Expr("shape", "Shape", (op,))
    if op.name in WINDOWS:
        return op.args[2]
    x, target = op.args
    if op.name == "PERMUTE":
        return Expr("reorder", "Shape", (result_shape(x), target))
    return concat(target, result_shape(x)) if op.name == "EXPAND" else target

def expr(node: Node, env: dict[str, str]) -> Expr:
    n = node[0]
    if n.tag == "NAT":
        return Expr(str(int(n.text)), "Int")
    if n.tag == "call":
        key = n[0].text
        check(key in SIG, n, f"unknown function {key}")
        args = tuple(expr(t, env) for t in items(n[1])) if len(n.children) > 1 else ()
        expected, result = SIG[key]
        check(tuple(a.kind for a in args) == expected, n, f"{key} expects {expected}")
        return EMPTY if key == "empty" else Expr(key, result, args)
    key = n.text
    check(key in env, n, f"unbound operand {key}")
    value = Expr(key, env[key])
    if n.tag == "attribute":
        field = n[1].text
        check(field in FIELDS[value.kind], n, f"unsupported attribute {key}.{field}")
        return Expr(field, FIELDS[value.kind][field], (value,))
    return value

def scalar(e: Expr, names: dict[str, str]) -> str:
    if e == EMPTY:
        return "()"
    if e.name == "concat" and e.args:
        return "(" + " + ".join(scalar(x, names) for x in e.args) + ")"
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

def predicate_args(node: Node, env: dict[str, str]) -> tuple[Expr, str, Expr | None]:
    cmp = node[0]
    if cmp.tag == "call":
        value = expr(node, env)
        check(value.kind == "Bool", node, "expected a Boolean predicate")
        return value, "", None
    a, relation, b = expr(cmp[0], env), cmp[1].text, expr(cmp[2], env)
    capability = KINDS[a.kind]
    check(a.kind == b.kind and (capability == "ordered" or (capability == "equatable" and relation in ("==", "!="))),
          cmp, f"invalid comparison {a.kind} {relation} {b.kind}")
    return a, relation, b

def guard_terms(n: Node, env: dict[str, str]) -> list[Expr]:
    guards = []
    for t in items(n[2]) if n[2].tag == "guard" else ():
        if t[0].tag == "validity":
            guards.append(Expr("valid", "Bool", (expr(t[0][0], env),)))
        else:
            a, relation, b = predicate_args(t[0], env)
            guards.append(Expr(relation, "Bool", (a, b)) if b is not None else a)
    return guards

def validity(n: Node, env: dict[str, str]) -> list[Expr]:
    guards = guard_terms(n, env)
    check(all(g.name == "valid" for g in guards), n, "expected validity guards")
    return [g.args[0] for g in guards]

def violation(relation: str) -> tuple[str, bool, bool]:
    # Mismatch primitive, swap operands, complement result. UOp == is object identity.
    if relation not in ("==", "!=", "<", ">", "<=", ">="):
        raise ValueError(f"unsupported verifier relation {relation}")
    return ("!=" if relation in ("==", "!=") else "<", relation in (">", "<="), relation in ("!=", "<", ">"))

def condition(a: Expr, relation: str, b: Expr | None, names: dict[str, str]) -> Requirement:
    if b is None:
        if a.name != "all_nonnegative":
            raise ValueError("expected a dimension predicate")
        return Requirement("d >= 0", "shape can't contain negative numbers", scalar(a.args[0], names))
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

def lower_law(name: str, lhs: Expr, captures: dict[Expr, str], retained: dict[str, str]) -> str:
    terms: list[str] = []

    def visit(e: Expr, path: str) -> None:
        if e == EMPTY:
            terms.append(f"*_node({path}, Ops.STACK, 0)")
        elif not e.args:
            if e.name in retained:
                terms.append(f'_bind("{retained[e.name]}", {path})')
        elif e.name != "shape":  # Attribute equality stays in the checked callback.
            # Check each parent's arity before dereferencing children. Duplicate
            # STOREs become identity tests in tinygrad's pm_proc.
            terms.extend([f"*_node({path}, Ops.{e.name}, {len(e.args)})", f'_bind("{captures[e]}", {path})'])
            for i, child in enumerate(e.args):
                visit(child, f"{path}.index({i})")

    visit(lhs, "uop")
    early = ["Ops.STACK" if a == EMPTY else f"Ops.{a.name}" for a in lhs.args if a == EMPTY or (a.args and a.name != "shape")]
    return predicate("pattern_" + name, lhs.name, terms, early)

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
    check(type_name(n[2][1]) == "Tensor", n[2], "expected a single result")
    if key in VARIADIC + CONVERSIONS:
        if key in VARIADIC:
            from variadic import emit_operation
        else:
            from conversions import emit_operation
        check(backend == "verified", n, f"{key} requires the verified backend")
        return emit_operation(n)
    window = key in WINDOWS
    check(key in ("RESHAPE", "EXPAND", "PERMUTE", *WINDOWS) and tuple(env.values()) == SIG[key][0], n, "unsupported movement signature")
    check(not window or backend == "verified", n, f"{key} requires the verified backend")
    permute = key == "PERMUTE"
    check(not permute or backend == "verified", n, "PERMUTE requires the verified backend")
    expand = key == "EXPAND"
    check(not expand or strategy == "transitive", n, "EXPAND requires the transitive strategy")
    token = f"_{key.lower()}_valid"
    check(out not in env and n[2][1].text == "Tensor", n[2], "expected fresh Tensor result")
    operands = tuple(Expr(k, v) for k, v in env.items())
    x, s = operands[0], operands[-1]
    src = x.name
    names = dict(zip(env, ("x", "o", "s") if window else ("x", "s"), strict=True))
    if window:
        o, shape = operands[1], result_shape(x)
        inside, outside = (shape, s) if key == "PAD" else (s, shape)
        needed = {Expr("all_nonnegative", "Bool", (v,)) for v in (o, s, shape)}
        needed.add(Expr("fits", "Bool", (o, inside, outside)))
    y = Expr(out, "Tensor")
    nonnegative = False
    attrs: dict[str, Expr] = {}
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
                check(args[0].name != "fits", c, "fits requires a window operation")
            if permute:
                rank = Expr("rank", "Int", (Expr("shape", "Shape", (x,)),))
                check(not clauses and args == (Expr("permutation", "Bool", (s, rank)), "", None), c,
                      "PERMUTE requires exactly a bijection over the input rank")
            nonnegative |= args[0] == Expr("all_nonnegative", "Bool", (s,))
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
            check(FIELDS["Tensor"].get(name) == value.kind, c, f"wrong type for {name}")
            attrs[name] = value
        else:
            left, right = (expr(t, {**env, out: "Tensor"}) for t in c.children)
            sequence = Expr("row_major_sequence", "Sequence", (x,))
            if expand:
                sequence = Expr("repeat", "Sequence", (sequence, Expr("product", "Int", (s,))))
            if permute:
                sequence = Expr("reindex", "Sequence", (x, s))
            if window:
                sequence = Expr("place_invalid" if key == "PAD" else "slice_at", "Sequence", operands)
            check({left, right} == {Expr("row_major_sequence", "Sequence", (y,)), sequence}, c,
                  "expected input/output sequence equation for " + key)
            observations.append("    return y == x * prod(s)" if expand else
                                f"    return {names.get(left.args[0].name, 'y')} == {names.get(right.args[0].name, 'y')}")
    check(set(attrs) == {"shape", "dtype"}, n, "missing shape or dtype equation")
    check(attrs["dtype"] == Expr("dtype", "DType", (Expr(src, "Tensor"),)), n, "only input dtype passthrough supported")
    check(attrs["shape"] == result_shape(Expr(key, "Tensor", operands)), n, f"incorrect {key} shape equation")
    check(not window or not needed, n, f"incomplete {key} obligations")
    check(not expand or nonnegative, n, "EXPAND requires nonnegative prefixes")
    check(len(observations) == 1, n, "expected one observable sequence equation")
    check(bool(checks or clauses), n, "missing constraints")
    shape_types = "dtypes.ints + (dtypes.weakint, dtypes.void)"
    if backend != "upat":
        terms = [f"*_node(uop, Ops.{key}, {len(env)})"]
        for i, kind in enumerate(env.values()):
            if kind == "Shape" and window:
                terms.append(f'_bind("arg{i}", uop.index({i}))')
            elif kind == "Shape":
                terms.append('UOp.native("{0}.dtype in {1}", fmt=True).call('
                             f'uop.index({i}), UOp(Ops.PYLITERAL, arg=frozenset({shape_types})))')
            if kind == "Axes":
                terms.append(f'_bind("axes", uop.index({i}))')
        tensor_rule = UOP_HELPERS + predicate("structure_pattern", key, terms, []) + "\nTENSOR_RULE = (structure_pattern, structure)"
    else:
        patterns = {"Tensor": "UPat()", "Shape": f"UPat(dtype={shape_types})"}
        sources = ", ".join(patterns[k] for k in env.values())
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
    return f'''"""Generated from {key.lower()}.tspec. Regenerate with python3 generate.py{flag}."""
{"from typing import Callable" + chr(10) if backend != "upat" else ""}from tinygrad.dtype import dtypes
from {"math" if backend == "verified" else "tinygrad.helpers"} import {imports}
from tinygrad.uop.ops import GroupOp, Ops, UOp, {"UPat, " if backend == "upat" else ""}{"resolve, " if not permute else ""}{"shape_to_shape_arg, " if window else ""}sint

Shape = tuple[sint, ...]
# The existing dtype dispatcher already implements y.dtype = x.dtype.
assert Ops.{key} in GroupOp.PassthroughDType

{structure}

{tensor_rule}

{inference}def proven(x_shape: Shape, {"o: Shape, " if window else ""}s: Shape) -> bool:
{proof_body}

{helper}{observable}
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
            lines.extend([f'    if {v}.__dict__.get("_{op.name.lower()}_valid") is not _PROVED and not defined({v}):',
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
    """Instantiate each requires clause using the checked shape equation of its input."""
    env = parameters(operation[1])
    src, dest = env
    x, target = op.args
    before = result_shape(x)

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
        a, relation, b = predicate_args(cond, env)
        obligation = Obligation(substitute(a), relation, None if b is None else substitute(b))
        clauses.append((require.line, obligation))
    return clauses

def derive(operation: Node, lhs: Expr, rhs: Expr, guards: list[Expr], captures: dict[Expr, str],
           bindings: dict[str, str], output: str, *, verified: bool = False) -> str:
    """Compile an equality proof over semantic expressions, never over strings or UOp values."""
    chain = []
    base = lhs
    while base.args:
        chain.append(base)
        base = base.args[0]
    expand = lhs.name == "EXPAND"
    if lhs.name in WINDOWS:
        check(len(chain) == 2 and set(chain) == set(guards), operation, "need two verified windows")
        inner = chain[1]
        offsets = Expr("add_offsets", "Shape", (inner.args[1], lhs.args[1]))
        check(rhs.args == (base, offsets, lhs.args[2]), operation, "expected summed offsets and outer size")
        return f"""    # Compose containment by adding the two offsets on each axis.
    a, b = {captures[inner]}.src[1].as_shape, root.src[1].as_shape
    offsets = tuple(i + j for i, j in zip(a, b, strict=True))
    axes = shape_to_shape_arg(offsets)
    if len(offsets) == 1 and root.src[2].op is Ops.STACK:
        axes = UOp(Ops.STACK, (axes,))
    result = root.replace(src=({bindings[base.name]}, axes, root.src[2]))
    if not all(type(i) is int for i in offsets):
        return result if defined(result) else None
    if "_shape" not in (cache := result.__dict__):
        cache["_shape"] = root.shape
        cache["_{lhs.name.lower()}_valid"] = _PROVED
    return result"""
    if lhs.name == "PERMUTE":
        check(len(chain) == 2 and set(chain) == set(guards), operation, "need two verified permutations")
        inner = chain[1]
        axes = Expr("compose_axes", "Axes", (inner.args[1], lhs.args[1]))
        check(rhs.args == (base, axes), operation, "expected inner axes indexed by outer axes")
        return f"""    # Both orders are bijections on the same rank. Composition preserves bijectivity.
    order = tuple({captures[inner]}.marg[i] for i in root.marg)
    if order == tuple(range(len(order))):
        return {bindings[base.name]}
    axes = UOp(Ops.STACK, tuple({captures[inner]}.src[1].src[i] for i in root.marg))
    result = {output}
    if "_shape" not in (cache := result.__dict__):
        cache["_shape"] = root.shape
        cache["_permute_valid"] = _PROVED
    return result"""
    if expand:
        check(len(chain) == 2 and rhs.args == (base, concat(lhs.args[1], chain[1].args[1])), operation,
              "composition must prepend the outer prefix before the inner prefix")
    else:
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
        if goal.left.name == "all_nonnegative" and goal.left.args[0].name == "concat" and goal.left.args[0].args:
            parts = [explain(Obligation(Expr("all_nonnegative", "Bool", (part,)), "", None))
                     for part in goal.left.args[0].args]
            return "concat(" + ", ".join(str(p) for p in parts) + ")" if all(parts) else None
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
    check(expand or any(g.relation == "==" and {g.left, g.right} == counts for _, g in goals), operation,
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
                      f'        cache["_{lhs.name.lower()}_valid"] = _PROVED',
                      '    return result'])
    return "\n".join(lines)

def proof_links(lhs: Expr, rhs: Expr, captures: dict[Expr, str], bindings: dict[str, str]) -> list[tuple[str, int, str]]:
    links = []
    while lhs.args:
        child = lhs.args[0]
        links.append((captures[lhs], 0, captures[child] if child.args else bindings[child.name]))
        lhs = child
    # A constructed prefix reads each matched node directly. There is no target capture to verify.
    return links if rhs.args[1].args else [*links, ("root", 1, bindings[rhs.args[1].name])]

def law(n: Node, *, eliminate_dead: bool = True, strategy: Strategy = "independent",
        operation_spec: Node | None = None, backend: Backend = "upat", single: bool = False) -> tuple[str, str]:
    name, env = identifier(n[0]), parameters(n[1])
    lhs, rhs = (expr(t, env) for t in n.children[-2:])
    op = operation_spec[0].text if operation_spec else "RESHAPE"
    check(lhs.name == op and lhs.args != () and rhs.kind == "Tensor", n, "expected a tensor equality")
    if op in VARIADIC + CONVERSIONS:
        if op in VARIADIC:
            from variadic import emit_law
        else:
            from conversions import emit_law
        check(not single, n, "these laws do not support single_consumer")
        return name, emit_law(n, op)
    captures: dict[Expr, str] = {}
    attributes: list[tuple[str, Expr]] = []
    bindings: dict[str, str] = {}
    live: set[str] = set()

    def collect(e: Expr, parent: str = "") -> None:
        if e == EMPTY:
            check(op == "EXPAND", n, "empty prefix is only supported in EXPAND")
            return
        if not e.args:
            # A repeated name is an identity constraint even if the callback ignores it.
            if e.name in bindings:
                live.add(e.name)
            bindings[e.name] = "v_" + e.name
            return
        if e.name == "shape":
            attributes.append((parent, e.args[0]))
            return
        check(e.name == op, n, "expected a pattern for the declared operation")
        var = "root" if not captures else f"inner{len(captures)}"
        captures[e] = var
        for arg in e.args:
            collect(arg, var)

    collect(lhs)
    if single:
        check(backend == "verified" and len(captures) == 2 and bool(rhs.args), n,
              "single_consumer requires a verified two-node composition")
    check(set(bindings) == set(env), n, "all law variables must be captured by the pattern")
    if not eliminate_dead:
        live.update(bindings)

    def read(operand: Expr) -> str:
        live.add(operand.name)
        return bindings[operand.name]

    guards = validity(n, env)
    tests: list[str] = []
    for value in guards:
        check(value in captures, n, "valid() must refer to a matched operation")
    subject = "nested reshape" if op == "RESHAPE" else op.lower()
    check((len(captures) == 1 and op == "RESHAPE") or set(guards) == set(captures), n,
          f"{subject} requires validity guards for each matched operation")
    for parent, operand in attributes:
        check(not operand.args and operand.name in bindings, n, "attribute needs a bound tensor")
        ref = read(operand)
        tests.extend((f"{ref}._shape is not None", f"{parent}.shape == {ref}.shape"))
    check(op not in ("PERMUTE", *WINDOWS) or bool(rhs.args), n, f"only {op} composition is supported")
    if op in ("EXPAND", "PERMUTE", *WINDOWS) and rhs.args:
        check(rhs.name == op and not rhs.args[0].args and rhs.args[0].name in bindings, n, f"expected a flat {op}")
        output = f"root.replace(src=({read(rhs.args[0])}, axes))"
    elif rhs.args:
        check(rhs.name == lhs.name and all(not t.args and t.name in bindings for t in rhs.args), n, "expected a flat replacement")
        output = "root.replace(src=(" + ", ".join(read(t) for t in rhs.args) + "))"
    else:
        if op == "EXPAND":
            check(lhs.args == (rhs, EMPTY), n, "only the empty prefix is an identity")
        output = read(rhs)
    check((len(captures) > 1 or not rhs.args) and bool(guards or tests), n, "law must be guarded and reduce the pattern")

    # valid(op) reads the matched op, not a separate argument for every descendant.
    # Keep all operand positions. One ordered map controls names and parameters.
    retained = {key: var for key, var in bindings.items() if key in live}

    def pattern(e: Expr) -> str:
        if e == EMPTY:
            return "UPat(Ops.STACK, src=())"
        if not e.args:
            return f'UPat(name="{retained[e.name]}")' if e.name in retained else "UPat()"
        if e.name == "shape":
            return "UPat()"
        children = ", ".join(pattern(arg) for arg in e.args)
        return f'UPat(Ops.{e.name}, src=({children}), name="{captures[e]}")'

    match = lower_law(name, lhs, captures, retained) if backend != "upat" else f"pattern_{name} = {pattern(lhs)}"
    args = ", ".join(f"{v}: UOp" for v in (*captures.values(), *retained.values()))
    action = f"    return {output}"
    if strategy == "transitive" and rhs.args:
        if operation_spec is None:
            raise ValueError("transitivity requires an operation declaration")
        action = derive(operation_spec, lhs, rhs, guards, captures, bindings, output, verified=backend == "verified")
    if backend == "verified":
        from verification import guards as guard_graph, render
        links = proof_links(lhs, rhs, captures, bindings) if rhs.args else []
        edge = (captures[lhs.args[0]], captures[lhs]) if single else None
        guard = render(guard_graph([captures[g] for g in guards], [(p, bindings[o.name]) for p, o in attributes], links, op, edge))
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
    return name, code

def generate(text: str, *, eliminate_dead: bool = True, strategy: Strategy = "independent", backend: Backend = "upat") -> str:
    if backend not in ("upat", "uop", "verified"):
        raise ValueError(f"unknown backend {backend}")
    if backend == "verified" and strategy != "transitive":
        raise ValueError("the verified backend requires the transitive strategy")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown validation strategy {strategy}")
    tree = parse(text)
    check(tree[0].tag == "operation", tree, "expected operation")
    if tree[0][0].text in ACCESS:
        check(backend == "verified", tree, "access operations require the verified backend")
        from access import emit
        return emit(tree)
    check(all(c[0].tag not in ("use", "optional") for c in tree[0].children[3:]), tree[0], "unexpected access declaration")
    output = operation(tree[0], strategy, backend)
    restricted = {n[0].text for n in tree.children if n.tag == "orientation" and len(n.children) == 3}
    if restricted:
        output += "\nfrom tinygrad.uop.consumer import single_consumer\n"
    laws: dict[str, str] = {}
    enabled: list[str] = []
    for n in tree.children[1:]:
        name = n[0].text
        if n.tag == "law":
            check(name not in laws, n, f"duplicate law {name}")
            try:
                laws[name] = law(n, eliminate_dead=eliminate_dead, strategy=strategy, operation_spec=tree[0],
                                 backend=backend, single=name in restricted)[1]
            except ValueError as error:
                raise ValueError(f"{error} [law {name}]") from error
        else:
            target = "symbolic" if tree[0][0].text in CONVERSIONS else "movement_cleanup"
            check(n[1].text == target, n, f"expected {target} pass")
            check(name in laws and name not in enabled, n, f"unknown or duplicate orientation {name}")
            enabled.append(name)
    output += "".join(laws[name] for name in enabled)
    annotation = ": list[tuple[_Predicate, Callable]]" if backend != "upat" else ""
    table = "SYMBOLIC_RULES" if tree[0][0].text in CONVERSIONS else "MOVEMENT_RULES"
    output += f"\n{table}{annotation} = [\n"
    output += "".join(f"    (pattern_{name}, rewrite_{name}),\n" for name in enabled)
    return output + "]\n"

def build(spec: Path = SPEC, dest: Path = OUTPUT, verify: bool = False, *,
          eliminate_dead: bool = True, strategy: Strategy = "independent", backend: Backend = "upat") -> None:
    try:
        code = generate(spec.read_text(), eliminate_dead=eliminate_dead, strategy=strategy, backend=backend)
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
        if args.spec.stem in ("expand", "permute", "pad", "shrink", "stack", "index", "cast", "bitcast", "load", "store"):
            default = HERE / "generated" / f"{args.spec.stem}_{args.backend}.py"
        build(args.spec, args.out or default, args.check, eliminate_dead=not args.keep_dead_bindings, strategy=args.strategy, backend=args.backend)
    except ValueError as e:
        parser.error(str(e))
