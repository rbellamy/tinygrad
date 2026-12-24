# Native UOps and UPat in the specification compiler

**The expression tree can go. The domain checks still do most of the work.** This experiment replaces the lab's `Expr` and `Obligation` classes, builds all 26 rewrite patterns as UPat objects, and shares one law and pass driver across 13 specifications. The net saving across the nine build files is 21 physical Python lines (1.1%). The larger benefit is that a rule author can use tinygrad's own binding semantics to check a law before generating code.

The comparison starts at [the previous native matcher experiment](https://github.com/rbellamy/tinygrad/commit/120136594f53ff06e5ce4b6a1e04f7a499cca9f2). The grammar, declarations, operation files, generated Python, staging machinery and stock tinygrad are unchanged. This is an opt-in experiment under `extra/`. The input is the existing attributed operation language. There is still no translation from `tinyspec.tex`.

## A concrete failure the prototype prevents

Consider a proposed replacement for the [RESHAPE identity](../spec/reshape.tspec).

```text
law identity(x: Tensor, s: Shape)
  when valid(RESHAPE(x, s))
  RESHAPE(x, s) == x
```

Six elements fit in either shape. The old generator accepted this law and both stock matcher modes rewrote a valid (2, 3) view to the (6,) input in a six-element example. This is a bug in the experimental generator. The checked-in identity uses `x.shape`, and the example provides no evidence of a bug in stock tinygrad.

The new compiler binds the intended result before checking the symbolic left side. Here is the RESHAPE half of the [actual identity check](../generate.py), with the EXPAND alternative omitted.

```python
x = UPat(Ops.PYLITERAL, name="x")
identity = UPat(Ops.RESHAPE, src=(x, intrinsic(".shape", "Shape").call(x)))
check(bool(identity.match(lhs, {"x": rhs})), n, "unproven movement identity")
```

A successful match requires the input, the owner of the shape and the replacement to be the same semantic variable. A free target shape fails. A renamed operand works. EXPAND has its own identity, the empty prefix. The runtime matcher still checks the actual shape before returning a tensor. The [regressions](../tests/test_semantics.py) exercise all three backends.

## What tinygrad supplies

| Concept | Representation or owner |
|---|---|
| Source locations, names in scope, imports and signatures | Existing EBNF parser and [vocabulary](../vocabulary.py) |
| Bound operand | `Ops.PYLITERAL` with a name and specification sort |
| Natural number | Integer `UOp.const` |
| Operation term | Its native opcode and ordered source nodes. The argument carries a specification sort. `choose` maps to WHERE and `gated_load` to LOAD. |
| Fields, named predicates and other primitives | NATIVE and CALL with a symbolic pair of name and result sort. No source text executes. |
| Equality obligation | CMPEQ node. Other source relations keep their spelling for diagnostics and ordered lowering. |
| Instantiating a requires clause | `UOp.topovisit` with the substitution map already populated, so replacements are simultaneous |
| Proof search | UPat recognizes nonnegative concatenation. The existing equality search still retains witness lines, and unresolved obligations still trigger runtime checks. |
| Runtime rewrite pattern | Ordered UPat and a checked Python callback. The historical direct backend reads the same pattern. |
| Pass registration | One [module driver](../generate.py) checks sort agreement, duplicate laws, guard eligibility and pass selection, then preserves orientation order. |

These UOps are compile-time templates. A CAST template has a type operand, while the corresponding runtime node stores its target dtype in metadata. Asking tinygrad to infer the runtime shape or dtype of a template would conflate those two representations. The builder relies on interning and compares the identities of live nodes. In particular, Python `!=` on UOps builds a graph.

The compiler still needs independent knowledge of the result sorts of host fields, integer functions, observations and ordering rules. A first pass trusted an imported declaration on both sides of a check. Changing the declared type of `Tensor.dtype` made both sides agree on the wrong type. Mutating the declaration files caught this weakness. This is also why the prototype retains explicit binding checks, a small structural pattern serializer and a restricted mapping of operation names.

## Code accounting

| Handwritten files | Previous lines | Prototype lines | Change |
|---|---:|---:|---:|
| access.py | 200 | 172 | −28 |
| ordering.py | 143 | 119 | −24 |
| conversions.py | 83 | 81 | −2 |
| variadic.py | 99 | 97 | −2 |
| **Four family files** | **525** | **469** | **−56** |
| typed.py | 84 | 80 | −4 |
| generate.py and verification.py | 1,019 | 978 | −41 |
| grammar.py | 228 | 228 | 0 |
| vocabulary.py | 87 | 167 | +80 |
| **Nine build files** | **1,943** | **1,922** | **−21** |

Physical lines include blank lines, comments and templates. Excluding blank and full-line comment lines gives 1,718 to 1,690. The previous nine files contained 124 occurrences of `Expr` and six of `Obligation`, including annotations. Both counts are now zero. The new audit and regression files add 135 Python lines, so total Python in the lab grows by 114 lines. There is no claim of a runtime speedup.

Of the 56 lines saved in the four family files, 52 came from access and ordering. Their duplicate module drivers are gone. The two typed families each lost only two lines. The remaining hooks still implement the following decisions.

| Family | Examples of handwritten decisions |
|---|---|
| Movement, in generate.py | Target shape, prefix order, offset arithmetic, permutation composition, proof transfer and cache publication |
| STACK and INDEX | Variadic enumeration, bounds and type promotion |
| CAST and BITCAST | Committed intermediate rounding, lossless conversions and byte layout |
| LOAD and STORE | Address identity, gate polarity, volatile access and dependency preservation |
| AFTER and BARRIER | Effect retention, call outputs, synchronization scope and END/BACKEDGE handling |

The next test of generality should be a new law authored entirely in an existing specification. A useful candidate is an additional law in one of the typed families. Count the changes to the generator and the independent tests needed to prove it. A new opcode with unfamiliar side effects will still need a host implementation.

## Evidence

The lab ran on CPython 3.11.18 in Linux. All 91 tests and 266 subtests passed. The seven integration runners passed on PYTHON and CPU:LLVM, including five RESHAPE variants. No physical GPU was used.

The parser seed rebuilt to a fixed point. All 20 operation modules matched byte for byte, including the 13 verified modules and seven historical controls. A separate parser comparison matched on 3,146 token deletions across operation and declaration files.

The generator comparison used the verified transitive backend. It tested 4,245 changes against each implementation. No previous rejection became an acceptance and every case accepted by both produced identical bytes.

| Mutation | Both rejected | Both emitted identical code | Newly rejected |
|---|---:|---:|---:|
| Delete one operation-file token | 2,255 | 0 | 0 |
| Delete one noncomment source line | 200 | 26 | 0 |
| Replace one law operand with another of the same sort | 213 | 0 | 0 |
| Exchange a single operand and a variadic binding with the same base type | 27 | 0 | 0 |
| Change an imported field or function result sort | 1,128 | 320 | 76 |
| **Total** | **3,823** | **346** | **76** |

The 26 accepted line deletions remove orientations. Those laws are no longer scheduled. “Identical” compares the old and new compiler on the same edited input. Declaration cases include name matches for unused fields, comments and other signatures. The 76 stricter results cover 56 changes to sequence observations, 12 to the result of AFTER in BARRIER rules, and eight to the empty EXPAND prefix. The unsafe RESHAPE law above is a separate, multi-edit test.

The tests cover finite cases and known failure modes. Equal output on the shipped files cannot establish correctness of every possible new law. The mutation cases compare acceptance and emitted bytes, without requiring the wording of rejection diagnostics to match.

## Reproduce

Use the repository root and Python 3.11. The parser still bootstraps with the standard library and the checked-in seed. All operation generators now import the local tinygrad checkout. No new third-party runtime package is required.

```bash
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 CHECK_OOB=0
LAB=extra/uop_spec_lab
python3.11 -B -S "$LAB/compare_frontends.py"
python3.11 -m pytest -q -n12 "$LAB/tests"
traces=$(mktemp -d)
python3.11 "$LAB/strategy_check.py" . --cpu --verification --save "$traces/strategy.json"
for family in expand windows lanes casts access ordering; do
  python3.11 "$LAB/${family}_check.py" . --save "$traces/$family.json"
done
```

Run the [same snapshot tool](../compare_semantics.py) against each generator in a fresh interpreter. The script uses temporary copies of the declarations. The parent commit is the previous native matcher experiment.

```bash
BASE=120136594f53ff06e5ce4b6a1e04f7a499cca9f2
tmp=$(mktemp -d)
git archive "$BASE" "$LAB" | tar -x -C "$tmp"
script="$PWD/$LAB/compare_semantics.py"
(cd "$tmp/$LAB" && python3.11 -B -S < "$script") > "$tmp/previous"
(cd "$LAB" && python3.11 -B -S < "$script") > "$tmp/current"
python3.11 - "$tmp/previous" "$tmp/current" <<'PY'
from collections import Counter
from pathlib import Path
import sys
def results(path):
    return dict(line.rsplit(" ", 1) for line in Path(path).read_text().splitlines())
old, new = map(results, sys.argv[1:])
assert old.keys() == new.keys()
assert all(old[k] == new[k] or new[k] == "reject" for k in old)
print(Counter((k.split()[1], "stricter" if old[k] != new[k] else
               "rejected" if new[k] == "reject" else "identical") for k in old))
PY
```
