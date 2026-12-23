"""Self-hosting EBNF compiler. Grammar inputs are data, never Python expressions."""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter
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

RULES = Path(__file__).with_name("spec") / "rules.ebnf"
META = RULES.with_name("metagrammar.ebnf")
SEED = Path(__file__).with_name("generated") / "metaparser_generated.py"
GENERATED = Path(__file__).with_name("generated") / "parser_generated.py"
Productions = dict[str, list[list[str]]]
LexRules = tuple[tuple[str, str, bool], ...]

_NEWLINE = re.compile(r"\r\n?|\n")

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

@dataclass(frozen=True)
class Parser:
    lex: Lexer
    rules: Productions

    def __call__(self, source: str) -> Node:
        rules, tokens = self.rules, self.lex(source)
        farthest = 0
        expected: set[str] = set()

        def read(key: str, pos: int) -> tuple[Node, int] | None:
            nonlocal farthest
            token = tokens[pos]
            if key not in rules:
                if token.tag != "EOF" and (token.tag == key or key == f'"{token.text}"'):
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
            if result and result[1] >= farthest:
                raise tokens[result[1]].fail("expected end of input")
            bad = tokens[farthest]
            raise bad.fail(f"expected {' or '.join(sorted(expected))}, got {bad.text!r}")
        return result[0]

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

def branches(first: Node, *rest: Node) -> tuple[Node, ...]:
    # The first branch stands alone. Subsequent branches follow a quoted "|".
    return first, *(alt[0] for alt in rest)

def pattern(node: Node) -> str:
    if node.tag == "STRING":
        return "(?:" + re.escape(node.text[1:-1]) + ")"
    if node.tag in ("CLASS", "suffix"):
        return node.text
    if node.tag == "group":
        return "(?:" + "|".join(map(pattern, branches(*node.children))) + ")"
    return "".join(map(pattern, node.children))

def compile_grammar(tree: Node) -> Parser:
    rules: Productions = {}
    tokens: dict[str, tuple[str, bool]] = {}
    literals: set[str] = set()
    for declaration in tree.children:
        rule = declaration[0]
        lexical = rule.tag == "lexical"
        name = rule[1 if lexical else 0].text
        if name in rules or name in tokens or name in ("EOF", "literal"):
            raise rule.fail(f"duplicate or reserved rule {name}")
        if lexical:
            regex = "".join(map(pattern, rule.children[2:]))
            try:
                if re.compile(regex).match(""):
                    raise rule.fail(f"{name} can match empty input")
            except re.error as exc:
                raise rule.fail(f"{name}: {exc}") from exc
            tokens[name] = regex, rule[0].text == "skip"
        else:
            seqs = branches(*rule.children[1:])
            rules[name] = [["".join(x.text for x in item.children) for item in seq.children] for seq in seqs]
    if "file" not in rules:
        raise ValueError("missing file production")
    # A production can recurse only after consuming a token. Optional prefixes may be absent.
    leading: TopologicalSorter[str] = TopologicalSorter()
    for name, choices in rules.items():
        for seq in choices:
            prefix = True
            for part in seq:
                key = part.rstrip("?*+")
                if key.startswith('"'):
                    literals.add(key[1:-1])
                elif key not in rules and (key not in tokens or tokens[key][1]):
                    raise ValueError(f"{name}: unknown or skipped symbol {part}")
                elif prefix and key in rules:
                    leading.add(name, key)
                prefix = prefix and part.endswith(("?", "*"))
    try:
        leading.prepare()
    except CycleError as exc:
        raise ValueError(f"left recursion: {' -> '.join(exc.args[1])}") from exc
    lex = [(tag, regex, skip) for tag, (regex, skip) in tokens.items()]
    if literals:
        ordered = sorted(literals, key=lambda s: (-len(s), s))
        lex.append(("literal", "|".join(map(re.escape, ordered)), False))
    return Parser(Lexer(tuple(lex)), rules)

def render(parser: Parser) -> str:
    rows = "".join(f"    ({json.dumps(tag)}, {json.dumps(pat)}, {skip}),\n" for tag, pat, skip in parser.lex.rules)
    rules = "".join(f"    {json.dumps(k)}: {json.dumps(v)},\n" for k,v in parser.rules.items())
    return ('"""Generated by grammar.py. Edit the corresponding .ebnf file."""\n'
            'from grammar import Lexer, Parser\n\nlex = Lexer((\n' + rows + '))\n\nparse = Parser(lex, {\n' + rules + '})\n')

@lru_cache(maxsize=2)
def bootstrap(source: str) -> Parser:
    # The checked-in parser is the only bootstrap input besides the metagrammar.
    if not SEED.is_file():
        raise ValueError(f"missing bootstrap seed {SEED.name}")
    from generated.metaparser_generated import parse as seed
    first = compile_grammar(seed(source))
    second = compile_grammar(first(source))
    if render(first) != render(second):
        raise ValueError("metagrammar did not reach a fixed point")
    return second

@lru_cache(maxsize=8)
def _compile(meta: str, source: str) -> Parser:
    parser = compile_grammar(bootstrap(meta)(source))
    if GENERATED.is_file() and GENERATED.read_text() == render(parser):
        from generated.parser_generated import parse as saved
        # A long-lived interpreter may have imported a previous version.
        if saved.rules == parser.rules and saved.lex.rules == parser.lex.rules:
            return saved
    return parser

def grammar(path: Path = RULES) -> Parser:
    return _compile(META.read_text(), path.read_text())

def parse(source: str, path: Path = RULES) -> Node:
    return grammar(path)(source)

def build_parsers(path: Path = RULES, dest: Path = GENERATED, *, verify: bool = False) -> None:
    meta = bootstrap(META.read_text())
    spec = grammar(path)
    write_generated(render(meta), SEED, verify)
    write_generated(render(spec), dest, verify)

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Regenerate the EBNF and operation parsers")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    try:
        build_parsers(verify=args.check)
    except ValueError as exc:
        cli.error(str(exc))
