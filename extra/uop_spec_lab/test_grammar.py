"""Exercise the generated specification lexer and changes to the grammar alone."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from grammar import GENERATED, RULES, Node, build_lexer, grammar, lexer, parse
from lexer_generated import lex

TEXT = RULES.read_text()

class TestGrammar(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "rules.ebnf"
        self.dest = self.path.with_name("lexer_generated.py")

    def test_regeneration(self) -> None:
        self.assertIs(lexer(grammar(RULES)[1]), lex)
        self.path.write_text(TEXT)
        build_lexer(self.path, self.dest)
        self.assertEqual(self.dest.read_bytes(), GENERATED.read_bytes())
        self.path.write_text(TEXT.replace("[0-9]+", "[0-7]+"))
        with self.assertRaisesRegex(ValueError, "stale lexer_generated.py"):
            build_lexer(self.path, self.dest, verify=True)
        self.assertEqual(self.dest.read_bytes(), GENERATED.read_bytes())
        build_lexer(self.path, self.dest)
        build_lexer(self.path, self.dest, verify=True)
        self.assertNotEqual(self.dest.read_bytes(), GENERATED.read_bytes())

    def test_generator_bootstraps_and_checks_the_lexer(self) -> None:
        for name in ("grammar.py", "generate.py", "reshape.tspec", "rules.ebnf"):
            shutil.copyfile(RULES.with_name(name), self.path.with_name(name))
        def build(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run([sys.executable, "-B", "generate.py", *args],
                                  cwd=self.path.parent, capture_output=True, text=True)
        build().check_returncode()
        original = self.dest.read_bytes()
        self.path.write_text(TEXT.replace('"==" | "<="', '"==" | "<=" | ">="'))
        stale = build("--check")
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("stale lexer_generated.py", stale.stderr)
        self.assertEqual(self.dest.read_bytes(), original)
        build().check_returncode()
        build("--check").check_returncode()
        self.assertNotEqual(self.dest.read_bytes(), original)
        spec = self.path.with_name("reshape.tspec")
        spec.write_text(spec.read_text().replace("  requires", "  requires rank(s) >= 1\n  requires", 1))
        unsupported = build()
        self.assertNotEqual(unsupported.returncode, 0)
        self.assertIn("unsupported verifier relation >=", unsupported.stderr)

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
                  .replace('"#"', '"//"').replace('"==" | "<="', '"==" | "<=" | ">="'))
        self.path.write_text(edited)
        spec = "operation~$X(s: Shape)->y: Tensor { // #\n requires rank(s)>=7 }"
        with self.assertRaises(ValueError):
            parse(spec)
        self.assertEqual(parse(spec, self.path)[0][0], Node("IDENT", "$X", 1, 11))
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
            ("token BAD = [z-a] ;", "bad character range"), ("token BAD = NAME ;", "character class"),
            ("other = UNBOUND ;", "unknown"), ("other = WHITESPACE ;", "skipped"),
            ("other = NAME** ;", "unknown"), ('other = "" ;', "unknown")]:
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, reason):
                self.path.write_text(TEXT + rule + "\n")
                grammar(self.path)

if __name__ == "__main__":
    unittest.main()
