"""Cold-start regeneration and full-package checks on both stock matcher paths."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from access_lab import stage as access
from casts_lab import stage as casts
from generate import HERE
from lanes_lab import stage as lanes
from ordering_lab import stage as ordering
from run import env
from windows_lab import prepare_all

REPO = HERE.parents[1]


class TestReduction(unittest.TestCase):
    def test_clean_build(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(HERE / "spec", root / "spec")
            for name in "grammar vocabulary generate verification typed variadic conversions access ordering".split():
                shutil.copyfile(HERE / f"{name}.py", root / f"{name}.py")
            (root / "generated").mkdir()
            seed = Path("generated/metaparser_generated.py")
            shutil.copyfile(HERE / seed, root / seed)
            # Only stock tinygrad is on PYTHONPATH. No prior parser or op modules.
            subprocess.run([sys.executable, "-B", "-S", "-c", """
from generate import HERE, build, build_parsers
build_parsers()
for path in (HERE / "spec").glob("*.tspec"):
    stem = "reshape_transitive" if path.stem == "reshape" else path.stem
    build(path, HERE / "generated" / f"{stem}_verified.py", strategy="transitive", backend="verified")
"""], cwd=root, env={"PYTHONPATH": str(REPO)}, check=True)
            expected = {seed.name, "parser_generated.py"} | {p.name for p in (HERE / "generated").glob("*_verified.py")}
            self.assertEqual({p.name for p in (root / "generated").iterdir()}, expected)
            for name in expected:
                self.assertEqual((root / "generated" / name).read_bytes(), (HERE / "generated" / name).read_bytes(), name)

    def test_stock_dispatch(self) -> None:
        with TemporaryDirectory() as tmp:
            tree = prepare_all(REPO, Path(tmp))
            for stage in (lanes, casts, access, ordering):
                stage(tree)
            path = "tinygrad/uop/upat.py"
            self.assertEqual((tree / path).read_bytes(), (REPO / path).read_bytes())
            self.assertNotIn("_Predicate", (tree / "tinygrad/uop/ops.py").read_text())
            for script, flag in (("windows", "--joint"), ("lanes", "--python"), ("casts", "--worker"),
                                 ("access", "--worker"), ("ordering", "--worker")):
                with self.subTest(family=script):
                    cmd = [sys.executable, str(HERE / f"{script}_check.py"), flag]
                    outputs = [subprocess.check_output(cmd, cwd=tree, env={**env(tree), "UPAT_COMPILE": mode}) for mode in ("0", "1")]
                    self.assertEqual(json.loads(outputs[0]), json.loads(outputs[1]))
