"""Print a deterministic differential-test snapshot. Run in each lab checkout independently."""
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from generate import SPEC, generate
from generated.parser_generated import lex, parse
from vocabulary import items, resolve, type_name


def mutations(text: str, base: Path) -> Iterator[tuple[str, str]]:
    tree, vocab = resolve(parse(text), base)
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    tokens = lex(text)[:-1]
    for t in tokens:
        i = offsets[t.line - 1] + t.col - 1
        assert text[i:i+len(t.text)] == t.text
        yield f"token {t.line} {t.col}", text[:i] + text[i+len(t.text):]
    for i, line in enumerate(lines):
        if line.strip() and not line.lstrip().startswith("#"):
            yield f"line {i+1}", "".join(lines[:i] + lines[i+1:])
    for law in tree.children:
        if law.tag != "law":
            continue
        kinds = {b[0].text: type_name(b[1]) for b in items(law[1])}
        for t in tokens:
            if law.line < t.line <= law.children[-1].line and t.text in kinds:
                for name, kind in kinds.items():
                    if name != t.text and kinds[t.text].rstrip("*") == kind.rstrip("*"):
                        i = offsets[t.line - 1] + t.col - 1
                        category = "operand" if kinds[t.text] == kind else "variadic"
                        yield f"{category} {t.line} {t.col} {name}", text[:i] + name + text[i+len(t.text):]

    # Perturb one declared return or field type at a time. A name appearing in
    # the source can also refer to an unused declaration, e.g. Effect.shape.
    for path in sorted(base.glob("*.tdecl")):
        if path.name not in text:
            continue
        source = path.read_text()
        for match in re.finditer(r"fn (\w+)\(.*?\) -> (\w+\*?);|\b(shape|dtype|ended_ranges): (\w+\*?)", source):
            group = 2 if match[1] else 4
            if not re.search(r"\b" + (match[1] or match[3]) + r"\b", text):
                continue
            for kind in sorted(vocab.kinds):
                if kind != match[group]:
                    path.write_text(source[:match.start(group)] + kind + source[match.end(group):])
                    yield f"sort {path.name} {match.start()} {kind}", text
            path.write_text(source)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for declaration in SPEC.parent.glob("*.tdecl"):
            (root / declaration.name).write_bytes(declaration.read_bytes())
        for spec in sorted(SPEC.parent.glob("*.tspec")):
            for case, changed in mutations(spec.read_text(), root):
                try:
                    result = sha256(generate(changed, base=root, strategy="transitive", backend="verified").encode()).hexdigest()
                except ValueError:
                    result = "reject"
                print(spec.stem, case, result)
