"""Resolve declaration files for one compilation. Imports never execute code."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, replace
import keyword
from pathlib import Path

from grammar import Node, parse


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
