"""Compare with the pre-bootstrap lab in git. This experiment is separate from regeneration."""
from __future__ import annotations

from dataclasses import astuple
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Callable

from generate import Backend, HERE, SPEC, build
from grammar import GENERATED, META, RULES, SEED, Node, build_parsers, compile_grammar, render
from generated.parser_generated import lex, parse

BASE = "9c240feeb5585d8d2718cf00bdf2d6ed0a58996c"

def previous(name: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{BASE}:extra/uop_spec_lab/{name}"], cwd=HERE)

def lines(source: bytes) -> int:
    return sum(bool(s.strip()) and not s.lstrip().startswith(b"#") for s in source.splitlines())

def outcome(reader: Callable[[str], Node], text: str) -> tuple[object, ...] | None:
    try:
        return astuple(reader(text))
    except ValueError:
        return None

def compare(tmp: Path) -> None:
    old = tmp / "old.py"
    old.write_bytes(previous("grammar.py"))
    spec = importlib.util.spec_from_file_location("old", old)
    assert spec and spec.loader
    original = sys.modules["old"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    # Pass today's grammar to both readers, including the variadic binding production.

    # Reconstruct the seed independently. The original reader predates lexical groups.
    # A simpler class suffices to tokenize the text of the new, grouped CLASS definition.
    starter = tmp / "starter.ebnf"
    starter.write_text("".join(r'token CLASS = "[" [^\x5d\r\n]+ "]" ;' + "\n" if line.startswith("token CLASS ")
                               else line for line in META.read_text().splitlines(keepends=True)))
    initial = compile_grammar(original.parse(META.read_text(), starter))
    assert render(initial).encode() == SEED.read_bytes()
    build_parsers(verify=True)
    print("Independent seed reconstruction and fixed point verified")

    rejected = accepted = 0
    for path in [*sorted((HERE / "spec").glob("*.tdecl")), *sorted((HERE / "spec").glob("*.tspec"))]:
        source = path.read_text()
        assert astuple(original.parse(source, RULES)) == astuple(parse(source)), path
        offsets = [0]
        for line in source.splitlines(keepends=True):
            offsets.append(offsets[-1] + len(line))
        for token in lex(source)[:-1]:
            i = offsets[token.line-1] + token.col-1
            assert source[i:i+len(token.text)] == token.text
            changed = source[:i] + source[i+len(token.text):]
            result = outcome(parse, changed)
            assert result == outcome(lambda text: original.parse(text, RULES), changed), (path, token)
            if result is None:
                rejected += 1
            else:
                accepted += 1
    print(f"Identical trees for the specifications and {accepted} deletions, {rejected} shared rejections")

    for strategy in ("independent", "cse", "facts", "transitive"):
        stem = "generated" if strategy == "independent" else strategy
        build(SPEC, HERE / "generated" / f"reshape_{stem}.py", verify=True, strategy=strategy)
    targets: dict[str, tuple[Backend, ...]] = {
        "reshape": ("uop", "verified"), "expand": ("upat", "uop", "verified"), "permute": ("verified",),
        "pad": ("verified",), "shrink": ("verified",), "stack": ("verified",), "index": ("verified",), "cast": ("verified",), "bitcast": ("verified",),
        "load": ("verified",), "store": ("verified",), "after": ("verified",), "barrier": ("verified",)}
    for op, backends in targets.items():
        stem = "reshape_transitive" if op == "reshape" else op
        for backend in backends:
            build(HERE / "spec" / f"{op}.tspec", HERE / "generated" / f"{stem}_{backend}.py", verify=True, strategy="transitive", backend=backend)
    print(4 + sum(map(len, targets.values())), "generated operation modules match")
    print("Nonblank lines excluding full-line comments, before -> after")
    print("  Handwritten frontend Python", lines(old.read_bytes()), "->", lines((HERE / "grammar.py").read_bytes()))
    print("  Operation generator", lines(previous("generate.py")), "->", lines((HERE / "generate.py").read_bytes()))
    print("  Metagrammar", 0, "->", lines(META.read_bytes()))
    print("  Generated tables", lines(previous("lexer_generated.py")), "->", lines(SEED.read_bytes()) + lines(GENERATED.read_bytes()))

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    with TemporaryDirectory() as directory:
        compare(Path(directory))
