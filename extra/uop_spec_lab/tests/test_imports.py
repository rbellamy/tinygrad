"""Operation-local vocabulary resolution and invalidation."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from generate import OUTPUT, SPEC, build, generate


class TestImports(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.spec = root / "ops" / "reshape.tspec"
        self.spec.parent.mkdir()
        self.dest = root / "out.py"
        self.text = SPEC.read_text().replace('"types.tdecl"', '"../custom.tdecl"')
        self.spec.write_text(self.text)
        self.types = root / "custom.tdecl"
        self.source = (SPEC.parent / "types.tdecl").read_text()
        self.types.write_text(self.source)

    def test_relative_and_fresh(self) -> None:
        build(self.spec, self.dest)
        self.assertEqual(self.dest.read_bytes(), OUTPUT.read_bytes())
        self.types.write_text(self.source.replace("fn product(", "fn volume("))
        with self.assertRaisesRegex(ValueError, "unknown function product"):
            build(self.spec, self.dest)
        self.types.unlink()
        with self.assertRaisesRegex(ValueError, "reshape.tspec:1:1: cannot import ../custom"):
            build(self.spec, self.dest)
        self.assertEqual(self.dest.read_bytes(), OUTPUT.read_bytes())

    def test_no_default_or_leaks(self) -> None:
        with self.assertRaisesRegex(ValueError, "import"):
            generate(self.text.split("\n", 1)[1])
        self.types.write_text(self.source.replace("fn RESHAPE(", "fn VIEW("))
        def compile_one(i: int) -> bool:
            if i % 2:
                return generate(SPEC.read_text()) == OUTPUT.read_text()
            with self.assertRaisesRegex(ValueError, "undeclared operation RESHAPE"):
                generate(self.text, base=self.spec.parent)
            return True
        with ThreadPoolExecutor(max_workers=4) as executor:
            self.assertTrue(all(executor.map(compile_one, range(12))))

    def test_separate_signatures(self) -> None:
        types, signatures = self.source.split("fn ", 1)
        self.types.write_text(types)
        imports = 'import "functions.tdecl";\n'
        funcs = self.spec.with_name("functions.tdecl")
        funcs.write_text("fn " + signatures)
        self.spec.write_text(imports + self.text)
        build(self.spec, self.dest)
        funcs.write_text("type Tensor;\nfn " + signatures)
        with self.assertRaisesRegex(ValueError, "duplicate declaration Tensor"):
            build(self.spec, self.dest)
        for other, error in (("../ops/../custom.tdecl", "duplicate import"), ("reshape.tspec", "must contain declarations"),
                             ("/absolute.tdecl", "relative import")):
            with self.assertRaisesRegex(ValueError, error):
                generate(f'import "{other}";\n' + self.text, base=self.spec.parent)
