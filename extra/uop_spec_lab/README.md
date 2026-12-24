# UOp specification lab

**[Investigate a UOp or UPat](investigate/README.md)** with native tinygrad matchers, before and after graphs, standalone reproducers, workload traces and calibration against prior findings. From the repository root, start with `python3.11 -m extra.uop_spec_lab.investigate AFTER`.

Check shape and dtype contracts and generate structural checks and rewrites for all five members of [GroupOp.Movement](../../tinygrad/uop/__init__.py), plus [STACK](spec/stack.tspec), [INDEX](spec/index.tspec), [CAST](spec/cast.tspec), [BITCAST](spec/bitcast.tspec), [LOAD](spec/load.tspec), [STORE](spec/store.tspec), [AFTER](spec/after.tspec) and [BARRIER](spec/barrier.tspec). The [RESHAPE](spec/reshape.tspec), [EXPAND](spec/expand.tspec), [PERMUTE](spec/permute.tspec), [PAD](spec/pad.tspec) and [SHRINK](spec/shrink.tspec) specifications share a parser and generator. [Read the original RESHAPE measurements and proof limits](results/reshape-transitivity.md).

This directory is an opt-in lab. The installer stages copies of the tinygrad package in temporary directories. The default compiler in the checkout stays unchanged.

For each UOp, [review findings against stock tinygrad](upstream/README.md). Record reproducible fixes, test opportunities, open questions and measurements separately from changes to the generator.

## Native specification semantics

[Results, code accounting and reproduction](results/native-semantics.md) · [Regression tests](tests/test_semantics.py) · [Mutation comparison](compare_semantics.py)

The generator represents specification terms and proof obligations with UOps. UPat checks selected laws during generation and describes all 26 runtime rewrite patterns. The [shared driver](generate.py) registers rules in source order. Family hooks still decide which equations are sound. For the commands below, run `export PYTHONPATH="$PWD"` from the repository root so every operation backend can import the local tinygrad checkout.

## Native matcher reduction

[Architecture, exact counts and reproduction](results/architecture-reduction.md) · [Small equation experiment](seed.py) · [Cold build and stock dispatch tests](tests/test_reduction.py)

All 13 verified modules now emit native UPat patterns. Tinygrad supplies eight dtype cases, seven shape cases and both ended-range cases. The earlier reports and timings describe historical snapshots. The explicit direct UOp control for RESHAPE and EXPAND still stages a matcher patch for comparison.

## Directory guide

| Directory | Purpose |
|---|---|
| [spec](spec/) | Edit the grammars, vocabulary and operation contracts here. |
| [generated](generated/) | Inspect the bootstrap seed, parser tables and emitted modules. |
| [tests](tests/) | Exercise contracts, proof mutations and staged compilers. |
| [integration](integration/) | Review the original tinygrad staging diffs. |
| [results](results/) | Compare measurements, traces and experiment notes. |
| [upstream](upstream/) | Review standalone patches and regression evidence. |

The lab root holds the generator, runtime primitives and standalone experiment scripts.

## AFTER and BARRIER

[Results and limits](results/ordering-results.md) · [Raw timings](results/ordering-fresh.json) · [Execution and rendering trace](results/ordering-trace.json) · [Independent fixes](upstream/README.md#after-and-barrier)

Read [AFTER](spec/after.tspec) and [BARRIER](spec/barrier.tspec) beside their [ordering vocabulary](spec/ordering.tdecl). AFTER forwards the value at slot zero and preserves a variable number of dependency edges. BARRIER distinguishes a system fence from a workgroup rendezvous. The [generator](ordering.py) checks the supported equations and emits [AFTER](generated/after_verified.py) and [BARRIER](generated/barrier_verified.py) matchers for existing compiler passes.

Run from the repository root on Linux with CPython 3.11, Git history, tinygrad's test dependencies and CPU LLVM. Replace 3 with an available logical CPU.

```bash
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 CHECK_OOB=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
python3.11 -B -S "$LAB/grammar.py" --check
for op in after barrier; do
  python3.11 -B -S "$LAB/generate.py" --spec "$LAB/spec/$op.tspec" --strategy transitive --backend verified --check
done
python3.11 -B -S "$LAB/compare_frontends.py"
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/ordering_check.py" . --save /tmp/ordering-trace.json
python3.11 -B -S "$LAB/fresh_probe.py" . --ordering --blocks 12 --cpu 3 --save /tmp/ordering-fresh.json
```

The timing run compares stock tinygrad, handwritten tinygrad with both fixes and the generated pair on equivalent outputs. The integration check also installs all 13 generated operations in one package. Remove `--check` from the generation commands to update emitted files.

## LOAD and STORE

[Access semantics and timings](results/access-results.md) · [Fresh samples](results/access-fresh.json) · [Initial samples](results/access-initial.json) · [Checks](results/access-trace.json) · [Upstream findings](upstream/README.md#load-and-store)

[LOAD](spec/load.tspec) and [STORE](spec/store.tspec) declare an access role for each operand. The [generator](access.py) checks the declarations against the tinygrad calling convention. The [installer](access_lab.py) stages shape, dtype, verification, load insertion, symbolic simplification and program read/write classification. The lab emits no extra graph representation. Its pass-local single-consumer guard still counts distinct parents.

Run from the repository root with CPython 3.11, Git history and CPU LLVM. Use an available logical CPU. The parser and generated modules require no new runtime packages. The test suite uses tinygrad's test dependencies. The bounds-checking tests in the upstream suite also use Z3.

```bash
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 CHECK_OOB=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
python3.11 -B -S "$LAB/grammar.py" --check
for op in load store; do
  python3.11 -B -S "$LAB/generate.py" --strategy transitive --backend verified --spec "$LAB/spec/$op.tspec" --check
done
python3.11 -B -S "$LAB/compare_frontends.py"
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/access_check.py" . --save /tmp/access-trace.json
python3.11 -B -S "$LAB/fresh_probe.py" . --access --blocks 12 --cpu 3 --save /tmp/access-fresh.json
```

Remove `--check` to regenerate. The [initial version](https://github.com/rbellamy/tinygrad/commit/e4d66c64f600e00b6f3e2accb8c03f3f86998636) resolves fallback shape and dtype through the general UOp properties.

## CAST and BITCAST

[Results and limits](results/casts-results.md) · [Raw samples](results/casts-fresh.json) · [Backend checks and reuse](results/casts-trace.json) · [Upstream candidates](upstream/README.md#cast-and-bitcast)

The [declarations](spec/types.tdecl) describe the type of each operand, field and intrinsic. The [typed generator](typed.py) checks the four contracts and emits direct matcher predicates and rewrite guards. [Conversion lowering](conversions.py) supplies the supported CAST and BITCAST equations. The [installer](casts_lab.py) hooks those into dtype and shape inference, the shared structural verifier and the symbolic simplifier in temporary packages. The tinygrad pattern compiler still performs the final compilation.

Run from the repository root on Linux with Python 3.11, Git history, NumPy, pytest, pytest-xdist and CPU LLVM. Select an available CPU for timing. Regenerating a parser requires the standard library and the checked-in seed. Operation generation also imports the local tinygrad checkout.

```bash
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
python3.11 -B -S "$LAB/grammar.py" --check
for op in stack index cast bitcast; do
  python3.11 -B -S "$LAB/generate.py" --strategy transitive --backend verified --spec "$LAB/spec/$op.tspec" --check
done
python3.11 -B -S "$LAB/compare_frontends.py"
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/casts_check.py" . --save /tmp/casts-trace.json
python3.11 -B -S "$LAB/fresh_probe.py" . --casts --blocks 12 --cpu 3 --save /tmp/casts-fresh.json
```

Omit `--check` when regenerating. The two historical comparisons read older trees from Git. The timed worker uses only the staged package and standard library.

## STACK and INDEX

[Results and proof boundaries](results/lanes-results.md) · [Generated STACK](generated/stack_verified.py) · [Generated INDEX](generated/index_verified.py) · [Upstream candidates](upstream/README.md#stack-and-index)

The operation grammar accepts a typed sequence with `Tensor*`. The two declarations, both laws, and their orientation are in [stack.tspec](spec/stack.tspec) and [index.tspec](spec/index.tspec). The [variadic backend](variadic.py) uses the existing typed expressions, host UOp renderer and tinygrad matcher compiler. Only disposable packages receive the new rules. Run on Linux from the repository root with Python 3.11, Git and CPU LLVM. Select an available logical CPU. The lab tests also use NumPy, pytest and pytest-xdist.

```bash
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
for op in stack index; do
  python3.11 -B -S "$LAB/generate.py" --spec "$LAB/spec/$op.tspec" --strategy transitive --backend verified --check
done
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 -B -S "$LAB/lanes_check.py" . --save /tmp/lanes-trace.json
python3.11 -B -S "$LAB/fresh_probe.py" . --lanes --cpu 3 --blocks 12 --save /tmp/lanes-fresh.json
```

Remove `--check` to regenerate. The fixed timing control applies the [weak-lane patch](upstream/upstream-stack-index.diff) only. The separate [image test and patch](upstream/upstream-stack-rebuild.diff) stay outside those timings.

## PAD and SHRINK

[Fresh graph results and proof limits](results/window-results.md) · [Generated PAD](generated/pad_verified.py) · [Generated SHRINK](generated/shrink_verified.py) · [Value checks](windows_check.py) · [Candidate upstream patches](upstream/README.md#pad-and-shrink)

The [installer](windows_lab.py) stages the two operations together and leaves all other movement rules at stock settings. The matched configuration keeps stock's choice of merges. The third configuration also merges nested PADs. Run from the repository root with CPython 3.11, NumPy, pytest, pytest-xdist and CPU LLVM. Select an available logical CPU for the timing run.

```bash
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
for op in pad shrink; do
  python3.11 "$LAB/generate.py" --spec "$LAB/spec/$op.tspec" --strategy transitive --backend verified --check
done
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/windows_check.py" . --save /tmp/window-trace.json
python3.11 "$LAB/fresh_probe.py" . --windows --cpu 3 --blocks 12 --save /tmp/window-fresh.json
```

Drop the check flag to regenerate. The [tests](tests/test_windows.py) mutate the specifications, compare both operations to independent integer and NumPy oracles and run the verified callbacks inside staged tinygrad.

## Self-hosting EBNF parser

[metagrammar.ebnf](spec/metagrammar.ebnf) describes the EBNF dialect used in both grammar files. [rules.ebnf](spec/rules.ebnf) describes the language of the type declarations and thirteen specifications. The two generated modules contain token and production tables for the same handwritten [lexer and parser engine](grammar.py). Regeneration and parsing use the Python standard library.

1. The checked-in [metaparser](generated/metaparser_generated.py) reads the metagrammar. This seed is required on a clean checkout. Restore it from Git if it is lost.
2. The compiler builds a new metaparser and uses it to read the same file. It requires byte-identical Python from both generations before writing either module.
3. The resulting metaparser reads `rules.ebnf` and builds the [operation parser](generated/parser_generated.py). Each specification explicitly [imports its declarations](#explicit-vocabulary-imports). [generate.py](generate.py) still checks types, recognizes supported laws and emits tinygrad code.

Run from the repository root. The `-S` flag disables Python site initialization.

```bash
python3.11 -B -S extra/uop_spec_lab/grammar.py
python3.11 -B -S extra/uop_spec_lab/grammar.py --check
python3.11 -B -S extra/uop_spec_lab/compare_frontends.py
```

The first command regenerates both parsers. The second checks both without writing files. The `generate.py` CLI also runs these steps in build or check mode for the selected operation. Calling `parse` directly compiles an edited grammar in memory when the saved operation parser is missing or stale.

The [parser comparison](compare_frontends.py) needs Git history. It reads the previous handwritten EBNF reader at `9c240fe` and uses a simpler character class to read the new metagrammar independently. It checks the resulting seed, compares parse trees including source locations, removes each token in turn and checks all twenty operation modules against the checked-in outputs.

### Original three-operation results on Python 3.11

Both readers produced identical trees for RESHAPE, EXPAND and PERMUTE. Across 436 single-token deletions, both rejected 428 and returned identical trees for eight. All six RESHAPE modules, three EXPAND modules and one PERMUTE module regenerated byte for byte. These checks cover the existing corpus and its mutations. They do not establish equivalence for every input.

| Nonblank lines excluding full-line comments | Before | After |
| --- | ---: | ---: |
| Handwritten frontend Python | 184 | 201 |
| Metagrammar | 0 | 20 |
| Operation generator | 647 | 647 |
| Generated lexer and parser tables | 9 | 61 |

The frontend adds 37 maintained lines counting the metagrammar. This count excludes tests, the comparison script and the unchanged operation grammar. A [test](tests/test_grammar.py) adds `//` comments to the EBNF dialect with one `skip` declaration, then rebuilds the operation parser in a fresh interpreter. This demonstrates where self-hosting helps when changing the grammar language.

The [five-operation experiment](results/window-results.md) retains the same grammar. Both readers agreed on 766 deletions, including 752 shared rejections. All twelve modules regenerated byte for byte.

### Explicit vocabulary imports

Every operation begins with one or more declarations such as `import "types.tdecl";`. The grammar accepts both operation files and declaration files. [vocabulary.py](vocabulary.py) resolves imports relative to the importing file, merges declarations and checks all references. File names are arbitrary. Declaration files contain types or signatures and cannot import other files. Duplicate imports, conflicting names, missing files and unresolved references fail generation. There is no implicit prelude.

Use `build(spec, dest)` for files. In-memory `generate(text, base=directory)` accepts a directory for imports and defaults to the lab's [spec](spec/) directory for inline experiments. Each compilation has a separate vocabulary. Regeneration rereads the files. Generated code has no dependency on the parser or declaration files.

### Grammar conventions

The start production is `file`. Alternatives are ordered. Postfix `?`, `*` and `+` mean optional, zero or more, and one or more. A `token` rule emits a named token. A `skip` rule consumes text while retaining line and column information. Lexical rules support quoted strings, Python regular expression character classes and parenthesized alternatives. The scanner takes the longest match across rules. Ties go to the first declared rule, with quoted terminals last. Keywords remain usable as names in identifier positions.

[BITCAST](spec/bitcast.tspec) uses a `NAT` in `requires itemsize(t) > 0`. A predicate must be a Boolean call or a comparison. Ordered integers support `==`, `!=`, `<`, `<=`, `>` and `>=`. Equatable dtypes support `==` and `!=`. A specific fold can require a stronger premise than the type checker does. For example, CAST identity requires equal dtypes. An edited law with unequal dtypes passes type checking and fails proof checking. The [tests](tests/test_conversions.py) exercise all six relations in the three RESHAPE backends, including indeterminate symbolic inputs.

[types.tdecl](spec/types.tdecl) declares `Tensor` with shape and dtype fields. Runtime bindings are UOps. `Tensor*` explicitly permits a sequence of tensor operands. Python implements the primitive operations and the checker for supported equations. A signature by itself cannot introduce a new lowering. A law uses `when` with conjunctive premises. General disjunction and negation would need proof rules.

An orientation such as `orient compose in movement_cleanup if single_consumer` activates the law as written. The other supported passes are `symbolic` and `data_invalid`. The generator rejects the wrong pass for an operation. The optional [consumer guard](consumer.py) requires one distinct immediate parent in the current traversal. It runs after validity checks. No reverse rewrite or alternative consumer policy is implemented. [What a consumer proves](results/casts-results.md#what-a-consumer-proves) describes the boundary between graph uses, buffer effects and execution order.

## Incremental consumer tracking and PERMUTE

[Experiment and results](results/mutation-results.md) · [PERMUTE specification](spec/permute.tspec) · [Generated Python](generated/permute_verified.py) · [Parent index](consumer_delta.py)

The verified backend supports PERMUTE with concrete axes, symbolic dimension sizes and composition by indexing the inner axis order with the outer one. The [three-operation installer](incremental.py) enables the same optional single-consumer orientation for all three operations. It compares the previous Scan, Order and Fused strategies with an incremental update when the graph changes.

```bash
# From the repository root in a CPython 3.11 environment with NumPy, pytest, pytest-xdist and CPU:LLVM.
# Select a logical CPU in your process affinity mask.
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
CPU=3
python3.11 "$LAB/generate.py" --spec "$LAB/spec/permute.tspec" --strategy transitive --backend verified --check
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/mutation_check.py" . --save /tmp/mutation-trace.json
python3.11 "$LAB/fresh_probe.py" . --mutation --cpu "$CPU" --blocks 10 --save /tmp/mutation-fresh.json
python3.11 "$LAB/mutation_cost.py" . --cpu "$CPU" --save /tmp/mutation-cost.json
```

To reproduce the targeted upstream tests in all five isolated trees, continue in the same shell.

```bash
STAGE=$(mktemp -d)
PYTHONPATH="$PWD:$LAB" python3.11 -c 'import sys
from pathlib import Path
from incremental import prepare
prepare(Path.cwd(), Path(sys.argv[1]))' "$STAGE"
for policy in handwritten single order fused incremental; do
  cp -r test pyproject.toml conftest.py "$STAGE/$policy/"
  (cd "$STAGE/$policy" && PYTHONPATH="$PWD" DEV=CPU:LLVM PARALLEL=0 CACHELEVEL=0 SCACHE=0 CCACHE=0 \
    python3.11 -m pytest -q -n12 test/null/test_pattern_matcher.py test/null/test_symbolic_tensor.py \
    test/null/test_uop_graph.py test/runtime/test_export.py test/runtime/test_range_movement.py)
done
```

## Reusing consumer information

[Results on larger graphs](results/reuse-results.md) compare the original scan with reuse of the previous rewrite's node order and direct parent tracking in its existing traversal. All three use the same generated verifiers. The [staging code](reuse.py) wires a [single-use handoff](consumer_reuse.py) from inlining to earliest rewrites.

```bash
# From the repository root with CPython 3.11 and CPU:LLVM. Pick an available logical CPU.
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/reuse_check.py" . --save /tmp/reuse-trace.json
python3.11 "$LAB/fresh_probe.py" . --reuse --cpu 3 --blocks 10 --save /tmp/reuse-fresh.json
python3.11 "$LAB/reuse_cost.py" . --cpu 3 --save /tmp/reuse-cost.json
```

## When should two movements compose?

[Single-consumer results](results/composition-results.md) compare stock tinygrad and four composition policies with both generated verifiers installed together. The optional `if single_consumer` clause belongs to the rewrite orientation. It leaves validity and proof derivation unchanged.

```bash
# From the repository root. CPU:LLVM is required. Pick an available logical CPU.
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/composition_check.py" . --save /tmp/composition-trace.json
python3.11 "$LAB/fresh_probe.py" . --composition --cpu 3 --blocks 12 --save /tmp/composition-fresh.json
```

To inspect the generated modules and all five packages, run this from the same shell. Each directory contains a standalone staged `tinygrad` package.

```bash
PYTHONPATH="$PWD:$LAB" python3.11 - <<'PY'
from pathlib import Path
from tempfile import mkdtemp
from composition import prepare
print(prepare(Path.cwd(), Path(mkdtemp())))
PY
```

## EXPAND

[Results, reuse and verification](results/expand-results.md) · [Generated UPat](generated/expand_upat.py) · [Direct predicate UOps](generated/expand_uop.py) · [Verifier UOps](generated/expand_verified.py)

The fork's EXPAND UOp prepends axes. The tensor API handles alignment and singleton broadcasting separately. The lab checks nonnegative prefixes and adds two optional movement laws. Stock tinygrad has neither EXPAND cleanup law. The fresh-graph harness therefore compares the four backends, a [handwritten control](expand_control.py) doing the same checked merge, and workloads with the stock rules.

```bash
# From the repository root on CPython 3.11. Choose an available logical CPU.
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
LAB=extra/uop_spec_lab
for backend in upat uop verified; do
  python3.11 "$LAB/generate.py" --spec "$LAB/spec/expand.tspec" --strategy transitive --backend "$backend" --check
done
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/expand_check.py" . --save /tmp/expand-trace.json
python3.11 "$LAB/measure_reuse.py" --save /tmp/expand-reuse.json
python3.11 "$LAB/fresh_probe.py" . --expand --cpu 3 --blocks 16 --save /tmp/expand-fresh.json
```

Omit `--check` to regenerate the Python modules. The reuse script needs Git history through the preceding RESHAPE experiment. The CPU checks use LLVM. To inspect a single implementation in isolation, run the following from the same shell.

```bash
TMP="$(mktemp -d)"
python3.11 "$LAB/integrate.py" . "$TMP/trial" --generated "$LAB/generated/expand_verified.py"
(cd "$TMP/trial" && PYTHONPATH="$PWD" python3.11 -c 'from tinygrad import Tensor; print(Tensor([1,2,3]).expand(2,3).expand(4,2,3).tolist())')
```

## UOp verification

[Read the four-way comparison](results/reshape-verification-uops.md) and inspect the [lowering](verification.py), [generated module](generated/reshape_transitive_verified.py) or [verification graphs](results/verification-trace.json). This backend uses tinygrad at generation time. It compiles the ordered shape checks and rewrite guards ahead of time and still builds the structural matcher on first use.

```bash
# From the root of the fork. Adjust CPU affinity to suit the host.
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1
LAB=extra/uop_spec_lab
python3.11 "$LAB/generate.py" --backend verified --strategy transitive --check
python3.11 -m pytest -x -q -n12 "$LAB/tests"
python3.11 "$LAB/strategy_check.py" . --verification --cpu --save /tmp/verification-trace.json
python3.11 "$LAB/strategy_bench.py" . --verification --cycles 3 --cpu 3 --save /tmp/verification-timing.json
python3.11 "$LAB/strategy_bench.py" . --verification --first-use --cycles 2 --cpu 3 --save /tmp/verification-first-use.json
python3.11 "$LAB/fresh_probe.py" . --blocks 10 --cpu 3 --save /tmp/verification-fresh.json
```

The four implementations are `handwritten`, `upat`, `uop` and `verified`. The control named `original_hook` runs the exact same generated verifier with the previous shape-inference hook. Each verification cycle runs ten balanced rounds across those five configurations. The focused probe alternates workers after each pair of fresh graph batches and reports both process CPU time and wall time. Omit `--check` to regenerate the checked-in module. The original three-way comparison below remains available.

## Direct predicate UOps

[Compare the three paths](results/reshape-direct-uops.md) on CPython 3.11. The generator can now lower the same typed laws either to UPat or directly to the UOp predicates consumed by tinygrad's pattern compiler. Both generated variants in this comparison use the transitive verification strategy.

```bash
# From the repository root. Omit --cpu 3 on systems where that CPU is unavailable.
LAB=extra/uop_spec_lab
python3.11 "$LAB/generate.py" --backend uop --strategy transitive --check
PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 python3.11 -m pytest -x -q -n12 "$LAB/tests"
python3.11 "$LAB/strategy_check.py" . --backends --cpu --save /tmp/backend-trace.json
python3.11 "$LAB/strategy_bench.py" . --backends --cycles 4 --cpu 3 --save /tmp/backend-timing.json
python3.11 "$LAB/strategy_bench.py" . --first-use --cycles 4 --cpu 3 --save /tmp/backend-first-use.json
```

To try [the generated builders](generated/reshape_transitive_uop.py) in the demo below, substitute `reshape_transitive_uop.py` for `reshape_transitive.py`. [The staging adapter](integration/integration-uop.diff) adds one entry point for predicate builders in `upat.py`. Direct rules require `UPAT_COMPILE=1`. The interpreted UPat path remains available with the default `--backend upat`.

## Run with Python 3.11

Use the repository root as the working directory. The tested base is [rbellamy/tinygrad at 7fddbdc19be8](https://github.com/rbellamy/tinygrad/commit/7fddbdc19be8cb303b821841280d72b9785f3961). All backends now use the local tinygrad checkout during generation.

```bash
TG="$PWD"
export PYTHONPATH="$TG"
LAB="$TG/extra/uop_spec_lab"
python3.11 -V
for mode in independent cse facts transitive; do
  python3.11 "$LAB/generate.py" --strategy "$mode" --check
done
PYTHONPATH="$TG:$LAB" DEV=PYTHON SPEC=1 python3.11 "$LAB/tests/test_bindings.py"
PYTHONPATH="$TG:$LAB" DEV=PYTHON SPEC=1 python3.11 "$LAB/tests/test_transitivity.py"
python3.11 "$LAB/strategy_check.py" "$TG" --save /tmp/reshape-trace.json
python3.11 "$LAB/strategy_profile.py" "$TG" --save /tmp/reshape-profile.json
python3.11 "$LAB/strategy_bench.py" "$TG" --cycles 2 --save /tmp/reshape-timing.json
```

For the checker, add `--cpu` to run native LLVM validation in addition to the Python backend. For benchmarking, `--cpu 3` pins workers to CPU 3 on Linux. Select an allowed CPU. Run timing separately from tests. The benchmark expects CPython 3.11 and uses sequential workers. All scripts need assertions enabled.

To edit the operation, change the specification and omit `--check` when regenerating. The supplied grammar accepts a narrow typed vocabulary. Extending that vocabulary also requires implementing the primitive semantics. To try a single integration, run the following from the same shell.

```bash
python3.11 "$LAB/generate.py" --strategy transitive
TMP="$(mktemp -d)"
python3.11 "$LAB/integrate.py" "$TG" "$TMP/trial" --generated "$LAB/generated/reshape_transitive.py"
PYTHONPATH="$TMP/trial" DEV=PYTHON SPEC=1 SCACHE=0 PARALLEL=0 python3.11 "$LAB/demo.py"
```

## Generation and execution

| Strategy | Generated module | What happens at composition |
|---|---|---|
| independent (default) | [reshape_generated.py](generated/reshape_generated.py) | Check each operation independently. |
| cse | [reshape_cse.py](generated/reshape_cse.py) | Common subexpression elimination shares shape reads and dimension classification within a callback. |
| facts | [reshape_facts.py](generated/reshape_facts.py) | Consume results established by shape inference. |
| transitive | [reshape_transitive.py](generated/reshape_transitive.py) | Also derive and publish the replacement shape and proof when all requirements follow. |

The [grammar](spec/rules.ebnf) drives [the reader](grammar.py). The [generator](generate.py) validates bindings and emits Python. It removes unused captures while retaining operand positions and names that enforce node identity. Tinygrad then compiles the generated UPat into its matcher. The integration patches show the existing hooks for [plain inference](integration/integration.diff) and [node-based inference](integration/integration-facts.diff). All other passes, code generation and device execution stay with tinygrad.

## Evidence

- [strategy_check.py](strategy_check.py) compares all five implementations. [transitive-trace.json](results/transitive-trace.json) contains UIR, generated matcher bodies, verification outcomes and CPU artifacts.
- [strategy_profile.py](strategy_profile.py) captures [which nodes run inference](results/transitive-profile.json) with timing disabled.
- [strategy_bench.py](strategy_bench.py) records [raw samples, source digests and paired intervals](results/transitive-timing.json).
- [test_transitivity.py](tests/test_transitivity.py) covers proof transport, changed specifications, unsupported premises, and the runtime fallback. [test_bindings.py](tests/test_bindings.py) covers the pattern optimizer.
- The earlier independent implementation is still available through `run.py`. The earlier `bench.py` and `guard_bench.py` address dead-binding elimination and the cost of validation. Only the latter diagnostic uses in-memory controls with guards disabled. The four generated strategies always retain the premise checks.
