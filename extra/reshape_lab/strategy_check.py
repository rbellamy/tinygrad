"""Differential, oracle and proof-lifetime checks for the four generated strategies."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import Any
import weakref

from generate import SPEC, STRATEGIES, Strategy, generate
from run import run, source_digest
from strategy_bench import CHAIN, prepare

def checks(strategy: Strategy) -> dict[str, Any]:
    from tinygrad.uop import reshape_generated as gen
    from tinygrad.uop.ops import Ops, PatternMatcher, UOp, shape_to_shape_arg
    from tinygrad.uop.uir import parse_uir
    from test_bindings import triple

    def raw(x: UOp, *s: Any) -> UOp:
        return UOp(Ops.RESHAPE, (x, shape_to_shape_arg(s)))

    def load(text: str) -> ModuleType:
        mod = ModuleType("test_spec")
        exec(compile(generate(text, strategy=strategy), "<test_spec>", "exec"), mod.__dict__)
        return mod

    original = SPEC.read_text()
    root = parse_uir(CHAIN)
    inner, x = root.src[0], root.src[0].src[0]
    pm = PatternMatcher([gen.MOVEMENT_RULES[0]])
    assert not any("_shape" in u.__dict__ for u in (root, inner))
    assert pm.rewrite(root) is raw(x, 3, 2)
    assert pm.rewrite(root) is raw(x, 3, 2)
    n = UOp.variable("n", 1, 8)
    uncertain = raw(x, n)
    guarded = raw(uncertain, 3, 2)
    assert pm.rewrite(guarded) is None and pm.rewrite(guarded) is None
    assert pm.rewrite(raw(inner, n)) is None
    # An unresolved first guard must not force a later, invalid shape.
    later = raw(uncertain, -2, -3)
    assert pm.rewrite(later) is None and "_shape" not in later.__dict__
    symbolic = UOp(Ops.EXPAND, (UOp.const(1), shape_to_shape_arg((n, 2))))
    proven = raw(raw(symbolic, 2, n), n, 2)
    assert pm.rewrite(proven) is raw(symbolic, n, 2)

    # Check both nested shapes against an independent integer oracle. Include invalid
    # intermediates followed by valid results, singleton axes, zero extents and scalars.
    shapes = [s for rank in range(3) for s in itertools.product(range(5), repeat=rank)]
    shapes.extend([(6,), (2, 1, 3), (0, 2, 0), (-1, -6)])
    empty = UOp(Ops.EXPAND, (UOp.const(1), shape_to_shape_arg((0,))))
    # Zero product is known even though one dimension might be negative.
    sign = UOp.variable("sign", -1, 8)
    ambiguous = raw(empty, 0, sign)
    assert ambiguous.shape == (0, sign)
    assert pm.rewrite(raw(ambiguous, 2, 0)) is None
    assert pm.rewrite(raw(raw(empty, 0, n), 2, 0)) is raw(empty, 2, 0)
    total = legal = 0
    for base in (x, UOp.const(1), empty):
        size = math.prod(base.shape)
        for a, b in itertools.product(shapes, repeat=2):
            ok = all(d >= 0 for d in a + b) and math.prod(a) == math.prod(b) == size
            node = raw(raw(base, *a), *b)
            try:
                got = pm.rewrite(node)
            except ValueError:
                assert not ok, (base.shape, a, b)
            else:
                assert ok and got is raw(base, *b), (base.shape, a, b)
                legal += 1
            total += 1

    # Repeated variable names are equality constraints. Extra guard occurrences are pure.
    for repeated in (False, True):
        mod = load(triple(repeated))
        for compile_matcher in (False, True):
            matcher = PatternMatcher(mod.MOVEMENT_RULES, compiled=compile_matcher)
            assert matcher.rewrite(raw(raw(inner, 2, 3), 3, 2)) is raw(x, 3, 2)
            alternate = raw(raw(inner, 6, 1), 3, 2)
            assert matcher.rewrite(alternate) is (None if repeated else raw(x, 3, 2))
    reversed_guards = original.replace("valid(RESHAPE(x, a)) and valid(RESHAPE(RESHAPE(x, a), b))",
        "valid(RESHAPE(RESHAPE(x, a), b)) and valid(RESHAPE(x, a)) and valid(RESHAPE(x, a))")
    reverse = PatternMatcher(load(reversed_guards).MOVEMENT_RULES)
    assert reverse.rewrite(root) is raw(x, 3, 2)
    try:
        generate(original.replace("valid(RESHAPE(x, a)) and ", ""), strategy=strategy)
    except ValueError as error:
        assert "validity guards" in str(error)
    else:
        raise AssertionError("missing guard accepted")

    result = {"chain_cases": total, "legal_chains": legal, "unknown_declined": True,
              "symbolic_proven_accepted": True, "unknown_sign_declined": True, "guard_order_preserved": True,
              "deeper_laws": True}
    if strategy in ("facts", "transitive"):
        key = "_reshape_valid"
        # The reversed law just populated the same nodes using a different module.
        assert inner.__dict__[key] is not gen._PROVED
        assert pm.rewrite(root) is raw(x, 3, 2)
        assert uncertain.__dict__[key] is gen._UNKNOWN
        assert ambiguous.__dict__[key] is gen._UNKNOWN
        assert all(u.__dict__[key] is gen._PROVED for u in (inner, root, proven))
        # An unrelated token cannot authorize a rewrite and a missing one forces revalidation.
        uncertain.__dict__[key] = object()
        assert pm.rewrite(guarded) is None and uncertain.__dict__[key] is gen._UNKNOWN
        del inner.__dict__[key]
        assert pm.rewrite(root) is raw(x, 3, 2) and inner.__dict__[key] is gen._PROVED
        # A distinct specification requiring rank <= 1 cannot reuse the previous proof.
        strict = load(original.replace("  requires", "  requires rank(s) <= 1\n  requires", 1))
        assert strict._PROVED is not gen._PROVED
        try:
            PatternMatcher(strict.MOVEMENT_RULES).rewrite(root)
        except ValueError:
            pass
        else:
            raise AssertionError("foreign proof accepted")
        assert inner.__dict__[key] is not strict._PROVED
        changed = root.replace(src=(inner, shape_to_shape_arg((7,))))
        assert key not in changed.__dict__
        for _ in range(2):
            try:
                pm.rewrite(changed)
            except ValueError:
                assert key not in changed.__dict__
            else:
                raise AssertionError("invalid replacement accepted")
        transient = raw(x, 1, 1, 1, 6, 1)
        assert transient.shape == (1, 1, 1, 6, 1) and transient.__dict__[key] is gen._PROVED
        ref = weakref.ref(transient)
        del transient
        gc.collect()
        assert ref() is None
        result.update(missing_revalidated=True, foreign_revalidated=True, replaced_node_unproved=True,
                      invalid_not_certified=True, transient_node_collected=True)
    return result

def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path)
    cli.add_argument("--cpu", action="store_true", help="also test CPU:LLVM")
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    if not __debug__:
        cli.error("enable assertions")
    repo = args.repo.resolve()
    result: dict[str, Any] = {"source_sha256": source_digest(repo)}
    with TemporaryDirectory() as tmp:
        trees = prepare(repo, Path(tmp))
        result["proof_tests"] = {k: run(trees[k], "strategy_check.py", "--worker", k) for k in STRATEGIES}
        for dev in (["PYTHON", "CPU:LLVM"] if args.cpu else ["PYTHON"]):
            records = {k: run(tree, "exercise.py", "baseline" if k == "handwritten" else "generated", dev=dev)
                       for k, tree in trees.items()}
            base = records["handwritten"]["tensor"]
            for key, record in records.items():
                for field in ("output", "reshape_values", "export", "instructions"):
                    assert record["tensor"][field] == base[field], (key, field)
                if args.cpu and dev == "CPU:LLVM":
                    for field in ("llvm", "object_sha256"):
                        assert record["tensor"]["native"][field] == base["native"][field]
                if key != "handwritten":
                    assert record["graphs"] == records["independent"]["graphs"]
            result[dev] = records
            print(dev, "all five variants passed", flush=True)
    assert result["source_sha256"] == source_digest(repo)
    print(json.dumps(result["proof_tests"], indent=2))
    if args.save:
        args.save.write_text(json.dumps(result, indent=2) + "\n")

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(checks(sys.argv[2])))
    else:
        main()
