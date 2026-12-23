"""Small EBNF reader for the build tool. Inputs are data, never Python expressions."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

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

RULES = Path(__file__).with_name("rules.ebnf")
GENERATED = RULES.with_name("lexer_generated.py")
Productions = dict[str, list[list[str]]]
LexRules = tuple[tuple[str, str, bool], ...]

# Bootstrap syntax for the EBNF file itself. Quotes and character classes protect meta-characters.
_META = re.compile(r'"[^"]*"|\[(?:\\.|[^\\\]])*\]|#.*|\w+|\S')
_NEWLINE = re.compile(r"\r\n?|\n")

def lexical_pattern(parts: list[str]) -> str:
    pattern = ""
    i = 0
    while i < len(parts):
        atom = parts[i]
        if atom.startswith('"') and len(atom) > 2:
            pattern += "(?:" + re.escape(atom[1:-1]) + ")"
        elif atom.startswith("[") and atom.endswith("]"):
            pattern += atom
        else:
            raise ValueError(f"expected a quoted string or character class, got {atom!r}")
        i += 1
        if i < len(parts) and parts[i] in ("?", "*", "+"):
            pattern += parts[i]
            i += 1
    if re.compile(pattern).match(""):
        raise ValueError("lexical rule can match empty input")
    return pattern

def grammar(path: Path) -> tuple[Productions, LexRules]:
    rules: Productions = {}
    tokens: dict[str, tuple[str, bool]] = {}
    literals: set[str] = set()
    for no, line in enumerate(path.read_text().splitlines(), 1):
        parts = _META.findall(line)
        if parts and parts[-1].startswith("#"):
            parts.pop()
        if not parts:
            continue
        mode = parts.pop(0) if parts[0] in ("token", "skip") else None
        if len(parts) < 4 or parts[1] != "=" or parts[-1] != ";" or not parts[0].isidentifier():
            raise ValueError(f"{path}:{no}: malformed rule")
        name, rhs = parts[0], parts[2:-1]
        if name in rules or name in tokens or name in ("EOF", "literal"):
            raise ValueError(f"{path}:{no}: duplicate or reserved rule {name}")
        if mode:
            try:
                tokens[name] = lexical_pattern(rhs), mode == "skip"
            except (ValueError, re.error) as exc:
                raise ValueError(f"{path}:{no}: {name}: {exc}") from exc
            continue
        choices: list[list[str]] = [[]]
        for part in rhs:
            if part == "|":
                choices.append([])
            elif part in ("?", "*", "+") and choices[-1]:
                choices[-1][-1] += part
            else:
                choices[-1].append(part)
        rules[name] = choices
    for name, choices in rules.items():
        for seq in choices:
            if not seq:
                raise ValueError(f"{name}: empty sequence")
            for part in seq:
                key = part[:-1] if part.endswith(("?", "*", "+")) else part
                if key.startswith('"') and key.endswith('"') and len(key) > 2:
                    literals.add(key[1:-1])
                elif key not in rules and (key not in tokens or tokens[key][1]):
                    raise ValueError(f"{name}: unknown or skipped symbol {part}")
    lex = [(tag, pattern, skip) for tag, (pattern, skip) in tokens.items()]
    if literals:
        ordered = sorted(literals, key=lambda s: (-len(s), s))
        lex.append(("literal", "|".join(map(re.escape, ordered)), False))
    return rules, tuple(lex)

class Lexer:
    def __init__(self, rules: LexRules):
        self.rules = rules
        self.patterns = [(tag, re.compile(pattern), skip) for tag, pattern, skip in rules]

    def __call__(self, source: str) -> list[Node]:
        tokens: list[Node] = []
        pos, line, start = 0, 1, 0
        while pos < len(source):
            end, tag, skip = pos, "", False
            for key, pattern, discard in self.patterns:
                if (m := pattern.match(source, pos)) and m.end() > end:
                    end, tag, skip = m.end(), key, discard
            if end == pos:
                raise ValueError(f"{line}:{pos-start+1}: unexpected character {source[pos]!r}")
            if not skip:
                tokens.append(Node(tag, source[pos:end], line, pos-start+1))
            for br in _NEWLINE.finditer(source, pos, end):
                line, start = line+1, br.end()
            pos = end
        tokens.append(Node("EOF", "<end>", line, pos-start+1))
        return tokens

def build_lexer(path: Path = RULES, dest: Path = GENERATED, *, verify: bool = False) -> None:
    _, rules = grammar(path)
    rows = "".join(f"    ({json.dumps(tag)}, {json.dumps(pat)}, {skip}),\n" for tag, pat, skip in rules)
    code = ('"""Generated from rules.ebnf by grammar.py. Each row gives the token, pattern and skip flag."""\n'
            'from grammar import Lexer\n\nlex = Lexer((\n' + rows + '))\n')
    write_generated(code, dest, verify)

def write_generated(code: str, dest: Path, verify: bool) -> None:
    compile(code, str(dest), "exec")
    if dest.exists() and dest.read_bytes() == code.encode():
        return
    if verify:
        raise ValueError(f"stale {dest.name}")
    with NamedTemporaryFile("w", dir=dest.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
    Path(tmp.name).replace(dest)
    dest.chmod(0o644)

@lru_cache(maxsize=8)
def lexer(rules: LexRules) -> Lexer:
    # A missing or stale artifact must never override an edited grammar.
    if GENERATED.is_file():
        from lexer_generated import lex
        if lex.rules == rules:
            return lex
    return Lexer(rules)

def parse(source: str, path: Path = RULES) -> Node:
    rules, patterns = grammar(path)
    tokens = lexer(patterns)(source)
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

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Generate the specification lexer")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    try:
        build_lexer(verify=args.check)
    except ValueError as exc:
        cli.error(str(exc))
