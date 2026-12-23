"""Differential checks and generator reuse for CAST and BITCAST."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Any

from casts_lab import prepare, stage
from generate import HERE
from lanes_check import generation_lines
from run import run


def reuse() -> dict[str, Any]:
    trace = generation_lines()
    a, b = trace["cast"], trace["bitcast"]
    lanes = trace["stack"] | trace["index"]
    covered = {"cast": a, "bitcast": b, "both": a & b, "pair": a | b, "shared_with_lanes": (a | b) & lanes,
               "all_four": a & b & trace["stack"] & trace["index"]}
    return {key: dict(sorted(Counter(f for f, _ in lines).items())) for key, lines in covered.items()}


def size() -> dict[str, Any]:
    # The git tree of the STACK/INDEX report. Independent of local and remote commit metadata.
    base = "d2a3e8861a7dd8a9a79195f0129f6d43be11cceb"
    before = ("grammar.py", "generate.py", "verification.py", "variadic.py")
    def measure(src: bytes) -> int:
        return sum(bool(s.strip()) and not s.lstrip().startswith(b"#") for s in src.splitlines())
    return {"base_tree": base,
            "before": {p: measure(subprocess.check_output(["git", "show", f"{base}:extra/uop_spec_lab/{p}"], cwd=HERE)) for p in before},
            "after": {p: measure((HERE / p).read_bytes()) for p in (*before, "typed.py", "conversions.py", "type_ops.py")}}


def exercise() -> dict[str, Any]:
    import tinygrad
    from tinygrad import UOp, Tensor, dtypes
    from tinygrad.uop.ops import graph_rewrite
    from tinygrad.uop.spec import spec_tensor, type_verify
    from tinygrad.uop.symbolic import sym_simple

    assert Path(tinygrad.__file__).resolve().parent == Path.cwd() / "tinygrad"
    fixed = Path.cwd().name != "handwritten"
    outer_first, ordered, kept = [], [], []
    for val, via, target, want in ((257, dtypes.uint8, dtypes.int, 1), (2049., dtypes.half, dtypes.float, 2048.),
                                   (1.5, dtypes.int, dtypes.float, 1.)):
        root = UOp.const(val).cast(via).cast(target)
        type_verify(root, spec_tensor)
        for bottom_up, observed in ((True, outer_first), (False, ordered)):
            out = graph_rewrite(root, sym_simple, bottom_up=bottom_up)
            observed.append(out.val)
            assert out.dtype == target and out.val == (val if bottom_up and not fixed else want)
    for shape in ((), (3,), (UOp.variable("n", 1, 8),)):
        x = UOp.param(2, dtypes.uint8, shape)
        root = x.bitcast(dtypes.uint32).bitcast(x.dtype)
        type_verify(root, spec_tensor)
        out = graph_rewrite(root, sym_simple, bottom_up=True)
        assert out is (root if fixed else x)
        kept.append(out is root)
        if not shape or isinstance(shape[-1], int):
            try:
                _ = root.shape
            except RuntimeError as exc:
                assert "unsupported size" in str(exc)
            else:
                raise AssertionError("invalid layout accepted")
    x = UOp.param(3, dtypes.uint8, (4,))
    assert graph_rewrite(x.bitcast(dtypes.uint32).bitcast(x.dtype), sym_simple, bottom_up=True) is x
    wrapped = Tensor([257, -1, 0, 511], dtype=dtypes.int).cast(dtypes.uint8).cast(dtypes.int).tolist()
    assert wrapped == [1, 255, 0, 255]
    values = [1., -0., -2.5, 0.125]
    bits = Tensor(values, dtype=dtypes.float).bitcast(dtypes.uint32).tolist()
    assert bits == list(struct.unpack("=4I", struct.pack("=4f", *values)))
    data = list(range(8))
    words = Tensor(data, dtype=dtypes.uint8).bitcast(dtypes.uint32)
    assert words.shape == (2,) and words.tolist() == list(struct.unpack("=2I", bytes(data)))
    assert words.bitcast(dtypes.uint8).tolist() == data
    return {"outer_first": outer_first, "ordered": ordered, "kept_layout": kept, "wrapped": wrapped, "bits": bits, "words": words.tolist()}


if __name__ == "__main__":
    if not __debug__ or sys.version_info[:2] != (3, 11):
        raise RuntimeError("use Python 3.11 and assertions")
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(exercise()))
    else:
        from lanes_lab import stage as stage_lanes
        from windows_lab import prepare_all
        cli = argparse.ArgumentParser()
        cli.add_argument("repo", type=Path)
        cli.add_argument("--save", type=Path, required=True)
        args = cli.parse_args()
        results = {"generation": reuse(), "size": size()}
        with TemporaryDirectory() as tmp:
            trees = prepare(args.repo.resolve(), Path(tmp))
            trees["joint"] = prepare_all(args.repo.resolve(), Path(tmp))
            stage_lanes(trees["joint"])
            stage(trees["joint"])
            for dev in ("PYTHON", "CPU:LLVM"):
                results[dev] = {k: run(tree, "casts_check.py", "--worker", dev=dev) for k, tree in trees.items()}
                results[dev]["first_seven"] = run(trees["joint"], "lanes_check.py", "--python" if dev == "PYTHON" else "--native", dev=dev)
                print(dev, "passed")
        args.save.write_text(json.dumps(results, indent=2) + "\n")
