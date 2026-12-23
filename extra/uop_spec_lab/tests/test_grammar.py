"""Exercise the self-hosting metagrammar and generated specification parser."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from grammar import GENERATED, META, RULES, SEED, Node, build_parsers, compile_grammar, grammar, parse, render
from generated.metaparser_generated import parse as seed
from generated.parser_generated import lex, parse as spec_parser

TEXT = RULES.read_text()

class TestGrammar(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "spec").mkdir()
        (self.root / "generated").mkdir()
        self.path = self.root / "spec/rules.ebnf"
        self.dest = self.root / "generated/parser_generated.py"

    def copy(self, name: str) -> None:
        base = "spec" if name.endswith((".tspec", ".tdecl", ".ebnf")) else "generated" if name.endswith("_generated.py") else ""
        shutil.copyfile(RULES.parents[1] / base / name, self.root / base / name)

    def test_self_hosting(self) -> None:
        first = compile_grammar(seed(META.read_text()))
        second = compile_grammar(first(META.read_text()))
        for stage in (first, second):
            self.assertEqual(render(stage).encode(), SEED.read_bytes())
            self.assertEqual(render(compile_grammar(stage(TEXT))).encode(), GENERATED.read_bytes())
        for path in RULES.parent.glob("*.tspec"):
            self.assertEqual(parse(path.read_text()), spec_parser(path.read_text()))

    def test_clean_bootstrap(self) -> None:
        for src in (RULES.with_name("grammar.py"), META, RULES, SEED):
            self.copy(src.name)
        def clean(*args: str) -> None:
            subprocess.run([sys.executable, "-B", "-S", *args], cwd=self.root, env={}, check=True)
        self.assertFalse(self.dest.exists())
        clean("grammar.py")
        clean("grammar.py", "--check")
        self.assertEqual(self.dest.with_name(SEED.name).read_bytes(), SEED.read_bytes())
        self.assertEqual(self.dest.read_bytes(), GENERATED.read_bytes())
        sources = [RULES.with_name("types.tdecl"), *sorted(RULES.parent.glob("*.tspec"))]
        clean("-c", "from pathlib import Path; import sys; from generated.parser_generated import parse; "
              "assert [parse(Path(p).read_text())[0].tag for p in sys.argv[1:]] == ['vocabulary'] + ['import_decl']*(len(sys.argv)-2)",
              *map(str, sources))

    def test_metagrammar_edit_in_clean_interpreters(self) -> None:
        for name in ("grammar.py", "metagrammar.ebnf", "metaparser_generated.py", "rules.ebnf"):
            self.copy(name)
        def build(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run([sys.executable, "-B", "-S", "grammar.py", *args],
                                  cwd=self.root, capture_output=True, text=True)
        meta, saved = self.path.with_name(META.name), self.dest.with_name(SEED.name)
        # Only the newly generated reader can skip this comment in rules.ebnf.
        self.path.write_text("// new comment\n" + TEXT)
        self.assertNotEqual(build().returncode, 0)
        meta.write_text(META.read_text() + 'skip LINE = "//" [^\\r\\n]* ;\n')
        self.assertIn("stale metaparser_generated.py", build("--check").stderr)
        self.assertEqual(saved.read_bytes(), SEED.read_bytes())
        self.assertFalse(self.dest.exists())
        build().check_returncode()
        self.assertNotEqual(saved.read_bytes(), SEED.read_bytes())
        self.assertEqual(self.dest.read_bytes(), GENERATED.read_bytes())
        build("--check").check_returncode()
        # A grammar that cannot read itself must not poison the next build.
        old = saved.read_bytes()
        meta.write_text(META.read_text().replace("[A-Za-z_]", "[A-Z]"))
        self.assertNotEqual(build().returncode, 0)
        self.assertEqual(saved.read_bytes(), old)
        self.assertEqual(self.dest.read_bytes(), GENERATED.read_bytes())

    def test_regeneration(self) -> None:
        self.assertIs(grammar(RULES), spec_parser)
        self.path.write_text(TEXT)
        build_parsers(self.path, self.dest)
        self.assertEqual(self.dest.read_bytes(), GENERATED.read_bytes())
        self.path.write_text(TEXT.replace("[0-9]+", "[0-7]+"))
        with self.assertRaisesRegex(ValueError, "stale parser_generated.py"):
            build_parsers(self.path, self.dest, verify=True)
        self.assertEqual(self.dest.read_bytes(), GENERATED.read_bytes())
        build_parsers(self.path, self.dest)
        build_parsers(self.path, self.dest, verify=True)
        self.assertNotEqual(self.dest.read_bytes(), GENERATED.read_bytes())

    def test_generator_bootstraps_and_checks_the_parser(self) -> None:
        for name in ("grammar.py", "generate.py", "vocabulary.py", "types.tdecl", "reshape.tspec", "rules.ebnf", "metagrammar.ebnf", "metaparser_generated.py"):
            self.copy(name)
        def build(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run([sys.executable, "-B", "-S", "generate.py", *args],
                                  cwd=self.root, capture_output=True, text=True)
        build().check_returncode()
        original = self.dest.read_bytes()
        self.assertEqual(original, GENERATED.read_bytes())
        self.assertEqual(self.dest.with_name("reshape_generated.py").read_bytes(), SEED.with_name("reshape_generated.py").read_bytes())
        # Change only the productions. An unchanged token table must not hide a stale parser.
        self.path.write_text(TEXT.replace("law*", "law+"))
        self.assertIn("stale parser_generated.py", build("--check").stderr)
        self.path.write_text(TEXT.replace('"==" | "!="', '"==" | "!=" | "@="'))
        stale = build("--check")
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("stale parser_generated.py", stale.stderr)
        self.assertEqual(self.dest.read_bytes(), original)
        build().check_returncode()
        build("--check").check_returncode()
        self.assertNotEqual(self.dest.read_bytes(), original)
        spec = self.path.with_name("reshape.tspec")
        spec.write_text(spec.read_text().replace("  requires", "  requires rank(s) @= 1\n  requires", 1))
        unsupported = build()
        self.assertNotEqual(unsupported.returncode, 0)
        self.assertIn("unsupported verifier relation @=", unsupported.stderr)

    def test_tokens(self) -> None:
        tokens = lex("operation operation2 _var9(0,023)==x=y<=z->r")
        self.assertEqual([(t.tag, t.text) for t in tokens], [
            ("NAME", "operation"), ("NAME", "operation2"), ("NAME", "_var9"), ("literal", "("),
            ("NAT", "0"), ("literal", ","), ("NAT", "023"), ("literal", ")"), ("literal", "=="),
            ("NAME", "x"), ("literal", "="), ("NAME", "y"), ("literal", "<="), ("NAME", "z"),
            ("literal", "->"), ("NAME", "r"), ("EOF", "<end>")])

    def test_locations(self) -> None:
        for newline in ("\n", "\r", "\r\n"):
            with self.subTest(newline=newline):
                self.assertEqual(lex(f"x# == @ {newline}\t  12 #z"), [
                    Node("NAME", "x", 1, 1), Node("NAT", "12", 2, 4), Node("EOF", "<end>", 2, 9)])
        for char in ("@", "-", "λ", "٢"):
            with self.subTest(char=char), self.assertRaisesRegex(ValueError, "2:3: unexpected character"):
                lex("# comment\n  " + char)

    def test_grammar_drives_every_rule(self) -> None:
        edited = (TEXT.replace("NAME", "IDENT").replace("[A-Za-z_]", "[A-Za-z_$]")
                  .replace("[0-9]+", "[0-7]+").replace(r"[\s]+", r"[\s~]+")
                  .replace('"#"', '"//"').replace('"==" | "!="', '"==" | "!=" | "@="'))
        self.path.write_text(edited)
        spec = 'import "abc";\n' + "operation~$X(s: Shape)->y: Tensor { // #\n requires rank(s)@=7 }"
        with self.assertRaises(ValueError):
            parse(spec)
        self.assertEqual(parse(spec, self.path)[1][0], Node("IDENT", "$X", 2, 11))
        for bad in (spec.replace("7", "8"), spec.replace("//", "#")):
            with self.assertRaisesRegex(ValueError, "unexpected character"):
                parse(bad, self.path)
        self.path.write_text(TEXT)
        with self.assertRaises(ValueError):
            parse(spec, self.path)

    def test_literals_and_ties(self) -> None:
        self.path.write_text('file = FIRST "||" "|" ";" ; # comment\ntoken FIRST = [#a] ;\ntoken SECOND = "a" ;')
        self.assertEqual(parse("a|||;", self.path)[0].tag, "FIRST")
        self.assertEqual(parse("#|||;", self.path)[0].text, "#")

    def test_bad_grammar(self) -> None:
        for rule, reason in [
            ("token NAME = [a]+ ;", "duplicate"), ("skip ZERO = [a]* ;", "empty input"),
            ("token BAD = [z-a] ;", "bad character range"), ("token BAD = NAME ;", "CLASS"),
            ("other = UNBOUND ;", "unknown"), ("other = WHITESPACE ;", "skipped"),
            ("other = other NAME ;", "left recursion"),
            ("other = NAME? next ;\nnext = other ;", "left recursion"),
            ("other = NAME** ;", "expected"), ('other = "" ;', "unexpected character")]:
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, reason):
                self.path.write_text(TEXT + rule + "\n")
                grammar(self.path)

    def test_grouped_lexical_pattern_and_escaped_bracket(self) -> None:
        self.path.write_text(r"""file = ID+ ;
token ID = ([A-Z] | [\]]) [0-9]* ;
skip WS = [ ]+ ;""")
        self.assertEqual([n.text for n in parse("A12 ]7 Z", self.path).children], ["A12", "]7", "Z"])
        self.path.write_text(self.path.read_text().replace("ID+", "ID"))
        with self.assertRaisesRegex(ValueError, "1:3: expected end of input"):
            parse("A B", self.path)

if __name__ == "__main__":
    unittest.main()
