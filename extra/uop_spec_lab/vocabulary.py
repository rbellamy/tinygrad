"""Resolve declaration files for one compilation. Imports never execute code."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
import keyword
from pathlib import Path

from grammar import Node, parse
from tinygrad.uop import GroupOp
from tinygrad.uop.ops import NativeInfo, Ops, UOp, UPat


@dataclass(frozen=True)
class Vocabulary:
    kinds: dict[str, str]
    fields: dict[str, dict[str, str]]
    signatures: dict[str, tuple[tuple[str, ...], str]]


active: ContextVar[Vocabulary] = ContextVar("active")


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

def vocabulary(text: str) -> Vocabulary:
    return declarations({"<string>": parse(text)[0]})


def declarations(files: dict[str, Node]) -> Vocabulary:
    kinds: dict[str, str] = {}
    fields: dict[str, dict[str, str]] = {}
    signatures: dict[str, tuple[tuple[str, ...], str]] = {}
    # Collect all declarations first. References may cross files in either direction.
    by_name: dict[str, tuple[str, Node]] = {}
    for path, tree in files.items():
        check(tree.tag == "vocabulary", tree, f"{path} must contain declarations")
        for n in tree.children:
            key = type_name(n[0]) if n.tag == "type_decl" else identifier(n[0])
            if key in by_name:
                raise n.fail(f"{path}: duplicate declaration {key} from {by_name[key][0]}")
            by_name[key] = path, n
            if n.tag == "type_decl":
                kinds[key] = next((c.text for c in n.children if c.tag == "capability"), "")
                fields[key] = {}
    for key, (path, n) in by_name.items():
        if n.tag == "type_decl":
            check(not key.endswith("*") or key[:-1] in kinds, n, f"{path}: missing element type for {key}")
            if n.children[-1].tag == "fields":
                for b in items(n.children[-1][0]):
                    name, kind = identifier(b[0]), type_name(b[1])
                    check(name not in fields[key] and kind in kinds, b, f"{path}: duplicate or invalid field {key}.{name}")
                    fields[key][name] = kind
        else:
            params = tuple(type_name(x) for x in items(n[1])) if len(n.children) == 3 else ()
            out = type_name(n.children[-1])
            check(all(t in kinds for t in (*params, out)), n, f"{path}: invalid signature {key}")
            signatures[key] = params, out
    return Vocabulary(kinds, fields, signatures)


def resolve(tree: Node, base: Path) -> tuple[Node, Vocabulary]:
    files: dict[str, Node] = {}
    for n in tree.children:
        if n.tag != "import_decl":
            break
        name = Path(n[0].text[1:-1])
        check(not name.is_absolute(), n, "expected a relative import")
        path = (base / name).resolve()
        check(str(path) not in files, n, f"duplicate import {name}")
        try:
            files[str(path)] = parse(path.read_text(encoding="utf-8"))[0]
        except (OSError, ValueError) as exc:
            raise n.fail(f"cannot import {name}: {exc}") from exc
    check(bool(files), tree, "expected an operation with imports")
    return replace(tree, children=tree.children[len(files):]), declarations(files)


# These UOps are a compile-time graph. Specification sorts never use tensor dtype.
def variable(name: str, kind: str) -> UOp:
    return UOp(Ops.PYLITERAL, arg=(name, kind))

def variables(env: dict[str, str]) -> tuple[UOp, ...]:
    return tuple(variable(k, v) for k, v in env.items())

def field(x: UOp, key: str) -> UOp:
    # Source and expected terms share constructors. The host field must
    # independently justify its sort, even when both sides say x.dtype.
    owner = sort_of(x)
    kind = active.get().fields[owner][key]
    expected = {"dtype": "DType", "shape": "MaybeShape" if owner == "Node" else "Shape", "ended_ranges": "Node*"}
    if kind != expected[key]:
        raise ValueError(f"{owner}.{key} must have sort {expected[key]}")
    return UOp.native(("." + key, kind)).call(x)

def intrinsic(key: str, kind: str) -> UPat:
    return UPat(Ops.NATIVE, arg=NativeInfo((key, kind)))

def valid(x: UOp) -> UOp:
    return UOp.native(("valid", "Bool")).call(x)

def comparison(relation: str, a: UOp, b: UOp) -> UOp:
    return UOp(Ops.CMPEQ, (a, b)) if relation == "==" else UOp.native((relation, "Bool")).call(a, b)

# Only these constructors denote graph operations. A declaration called CALL
# or CONST must never be confused with the encoding of an intrinsic or literal.
WINDOWS = ("PAD", "SHRINK")
VARIADIC = ("STACK", "INDEX")
CONVERSIONS = ("CAST", "BITCAST")
ACCESS = ("LOAD", "STORE")
ORDERING = ("AFTER", "BARRIER")
CONSTRUCTORS = {op.name: op for op in GroupOp.Movement}
CONSTRUCTORS.update({key: Ops[key] for key in VARIADIC + CONVERSIONS + ACCESS + ORDERING})
CONSTRUCTORS.update(choose=Ops.WHERE, gated_load=Ops.LOAD)

def apply(key: str, *args: UOp) -> UOp:
    kind = active.get().signatures[key][1]
    if key in ("product", "rank", "itemsize") and kind != "Int":
        raise ValueError(f"{key} must return Int")
    if key in CONSTRUCTORS:
        return UOp(CONSTRUCTORS[key], args, arg=kind)
    return UOp.native((key, kind)).call(*args)

def symbol(x: UOp) -> str:
    if x.op is Ops.PYLITERAL: return x.arg[0]
    if x.op is Ops.CONST: return str(x.arg)
    if x.op is Ops.CALL: return x.body.arg.code[0]
    return x.op.name

def sort_of(x: UOp) -> str:
    if x.op is Ops.PYLITERAL: return x.arg[1]
    if x.op is Ops.CONST: return "Int"
    if x.op is Ops.CALL: return x.body.arg.code[1]
    if x.op is Ops.CMPEQ: return "Bool"
    return x.arg


def pattern_source(p: UPat) -> str:
    """Serialize only ordered structural patterns. Fail closed for richer predicates."""
    if p.arg is not None or p.match_dtype or p.is_any or p.custom_early_reject is not None or (p.op is not None and len(p.op) != 1):
        raise ValueError("unsupported structural pattern")
    args = [f"Ops.{p.op[0].name}"] if p.op else []
    if p.src is not None:
        if len(p.src) != 1 or not isinstance(p.src[0], tuple):
            raise ValueError("expected ordered pattern sources")
        children = ", ".join(map(pattern_source, p.src[0]))
        # Keep the existing access emitter's trailing commas for byte comparisons.
        comma = "," if p.required_len == 1 or (children and p.op in ((Ops.LOAD,), (Ops.STORE,), (Ops.WHERE,))) else ""
        args.append(f"src=({children}{comma})")
        if not p.strict_length:
            args.append("allow_any_len=True")
    if p.name is not None:
        args.append(f'name="{p.name}"')
    return "UPat(" + ", ".join(args) + ")"
