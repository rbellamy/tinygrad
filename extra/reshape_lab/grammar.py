"""Small EBNF reader for the build tool. Inputs are data, never Python expressions."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Node:
    tag: str
    text: str
    line: int
    col: int
    children: tuple[Node, ...] = ()

    def __getitem__(self, index: int) -> Node:
        return self.children[index]

    def fail(self, message: str) -> ValueError:
        return ValueError(f"{self.line}:{self.col}: {message}")

# No nested grouping in the meta-grammar. Terminals are quoted, including punctuation.
def grammar(path: Path) -> dict[str, list[list[str]]]:
    rules: dict[str, list[list[str]]] = {}
    for no, line in enumerate(path.read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, _, rhs = line.partition("=")
        name = name.strip()
        if not name.isidentifier() or name in rules or not rhs.endswith(";"):
            raise ValueError(f"{path}:{no}: malformed or duplicate production")
        rules[name] = [alt.split() for alt in rhs[:-1].split("|")]
    for name, choices in rules.items():
        for seq in choices:
            if not seq:
                raise ValueError(f"{name}: empty sequence")
            for part in seq:
                key = part.rstrip("?*+")
                if key not in rules and key not in ("NAME", "NAT") and not re.fullmatch(r'"[^"]+"', key):
                    raise ValueError(f"{name}: unknown symbol {part}")
    return rules

def parse(source: str, path: Path = Path(__file__).with_name("rules.ebnf")) -> Node:
    rules = grammar(path)
    tokens: list[Node] = []
    for i, line in enumerate(source.splitlines(), 1):
        for m in re.finditer(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+|->|==|<=|\S", line.split("#", 1)[0]):
            s = m[0]
            tag = "NAME" if s.isidentifier() else "NAT" if s.isdecimal() else "literal"
            tokens.append(Node(tag, s, i, m.start()+1))
    eof = Node("EOF", "<end>", source.count("\n")+1, 1)
    tokens.append(eof)
    farthest = 0
    expected: set[str] = set()

    def read(key: str, pos: int) -> tuple[Node, int] | None:
        nonlocal farthest
        token = tokens[pos]
        if key not in rules:
            if token.tag == key or key == f'"{token.text}"':
                return token, pos+1
            if pos > farthest:
                farthest = pos
                expected.clear()
            if pos == farthest:
                expected.add(key)
            return None
        for seq in rules[key]:
            cur, children = pos, []
            for part in seq:
                base = part.rstrip("+*?")
                suffix = part[len(base):]
                start = cur
                while (found := read(base, cur)) is not None:
                    child, nxt = found
                    if nxt <= cur:
                        raise ValueError(f"{base}: non-consuming production")
                    cur = nxt
                    if not base.startswith('"'):
                        children.append(child)
                    if suffix not in ("+", "*"):
                        break
                if cur == start and suffix not in ("?", "*"):
                    break
            else:
                return Node(key, token.text, token.line, token.col, tuple(children)), cur
        return None

    result = read("file", 0)
    if result is None or result[1] != len(tokens)-1:
        bad = tokens[farthest]
        raise bad.fail(f"expected {' or '.join(sorted(expected))}, got {bad.text!r}")
    return result[0]
