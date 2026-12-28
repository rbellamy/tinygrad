# UOp investigator

`extra.uop_investigator` is a developer tool for testing tinygrad `UOp` graphs, `UPat` rewrite rules, specifications, and compiler passes. Given a rule or opcode, it builds valid native test inputs, runs each input through the matcher, checks scalar outputs with an independent Python interpreter, and opens decisions in tinygrad Viz.

It lives entirely under `extra/`, adds no runtime dependency, and installs no matcher into tinygrad. Run from the repository root with CPython 3.11+ (3.11 is the pinned test environment).

For internals and module boundaries see [DESIGN.md](DESIGN.md). For verified compiler bugs and lessons from past studies see [FINDINGS.md](FINDINGS.md). For benchmark baselines see [BENCHMARKS.md](../../test/testextra/uop_investigator/BENCHMARKS.md).

## Quick start

```sh
python -m extra.uop_investigator
python -m extra.uop_investigator inspect AFTER --list-cases
python -m extra.uop_investigator inspect --rule inline:1 --case deps/1/1
python -m extra.uop_investigator fuzz --ops WHERE --dtype weakint --list
python -m extra.uop_investigator fuzz --ops WHERE --dtype weakint --budget 128 \
  --seed 19 --seed 47 --seed 83 --bundled \
  --corpus /tmp/where-corpus.json --report /tmp/where-first.json
```

Start a second process with the same `--corpus` and new seeds to reuse saved examples (every reused graph is always re-dispatched and re-checked):

```sh
python -m extra.uop_investigator fuzz --ops WHERE --dtype weakint --budget 128 \
  --seed 113 --seed 137 --seed 173 \
  --corpus /tmp/where-corpus.json --report /tmp/where-second.json
```

Without `--corpus` or `--bundled`, every run starts **cold** (no saved examples read or written). `--bundled` loads missing target keys from the [480 target-specific UIR graphs](seeds/learned.json) retained from earlier experiments (15 targets × 32 unique graphs per target; 48 contain ambiguous bindings and are replayed for structure only, never credited as semantically equal). For a strict control with no learned inputs, mined vocabulary, or relation proposals, omit corpus flags and pass `--no-vocabulary --no-relations`.

## Reproduce or inspect a finding

Reports store full input UIR, isolated and ordered replacement UIR, winning registration index, and independent scalar checks. UIR is the portable representation across commits.

```sh
python -m extra.uop_investigator replay /tmp/where-first.json \
  --target symbolic/91/WHERE/weakint/ddcfea015c34a5c9 --seed 19 --probe 0

# Inspect a standalone trusted UIR graph in both traversal orders
python -m extra.uop_investigator inspect --uir graph.uir --pass symbolic
python -m extra.uop_investigator inspect --uir graph.uir --pass symbolic --repro
```

`inspect --repro` emits a standalone Python script using only native tinygrad, suitable for filing a minimal bug report.

## Explain a rule decision in tinygrad Viz

Add `--viz` (and optionally `--compare-probe`) to `replay` to open one or two ordered root dispatches in tinygrad Viz on `http://127.0.0.1:8000` (override with `PORT`):

```sh
report=$(mktemp -d)/mul.json
python -m extra.uop_investigator fuzz --rule 136 --dtype int8 --seed 137 --budget 32 \
  --no-vocabulary --no-relations --oracle-limit 256 --report "$report"
python -m extra.uop_investigator replay "$report" --target symbolic/136/MUL/int8/9a1724e4b6d86f7e \
  --seed 137 --probe 1 --compare-probe 25 --oracle-limit 256 --viz
```

Select **symbolic · rule 136** in the browser:

- **Probe 1 · replace** — press `→` to see the replacement, UIR diff, and winning pattern.
- **Probe 25 · decline** — the graph stays unchanged because no rule won.
- **Compare decisions** — isolated/ordered outcomes, actual call order, winner, scalar check, drift, `Bool return` helpers, and executed `Condition` branches.
- **Input diff** — here the only change is the multiplier (`-4` → `-5`). Distributing `(2x - 15) * k` overflows `int8` at `-150` when `k = -5`, so `fits` returns `False` and `all(...)` short-circuits.

Viz records **Condition** outcomes by tracing executed Python conditional jumps (no expression is re-evaluated). It falls back to `unknown` when a result is cached, runs in native code, or another debugger/profiler is attached.

A second example shows operand retry in rule 101 (`max(x, y) -> x` when `x.vmin >= y.vmax`):

```sh
report=$(mktemp -d)/max.json
python -m extra.uop_investigator fuzz --ops MAX --dtype weakint int8 \
  --seed 29 --seed 71 --budget 128 --oracle-limit 256 --report "$report"
python -m extra.uop_investigator replay "$report" --target symbolic/101/MAX/int8/6985556bd3baa5b2 \
  --seed 71 --probe 85 --compare-probe 119 --oracle-limit 256 --viz
```

## Commands

| Command | Purpose |
| --- | --- |
| `inspect` | Inspect native passes, rules, `UPat` bindings, use slots, fixed-point rewrites in both traversal orders, and compiler workloads. |
| `fuzz` | Build scalar charts from live `UPat`s, vary boundaries and relations, prioritize sparse outcomes, and preserve one-coordinate contrasts. |
| `replay` | Re-run saved probes with drift detection and independent scalar checks; pass `--viz` for graphs and branch traces. |
| `synthesize` | Construct structural witnesses for pass or spec patterns (`tensor`, `program`, `full`) without running target rewrite callbacks. |
| `rules` | Generate structural hit/near-miss plans, score isolated vs. ordered dispatch, sweep literals, and inspect traversals. |
| `guards` | Compare uniform vs. guided search for callback replace/decline splits. |
| `vocabulary` | Mine typed expression fragments from live patterns and compiler workloads; compare vocabulary policies. |
| `primitives`, `comparisons`, `partition` | Run device-execution property checks against independent references and capture preparation graphs. |

Scalar commands (`fuzz`, `replay`, `inspect` without workloads) run without NumPy or a device compiler, including under `python3.11 -B -S`. Workload and device modes need a supported device (tested on `CPU:LLVM`).

## Concepts

- **Chart (structural template):** A single `UPat` can match multiple shapes (e.g., operand permutations or disjunction branches). By default, `fuzz` builds up to **4 templates** (`--solutions 4`) per target; each template is a *chart* whose shared variable names stay tied as one editable coordinate. All charts share the target's probe budget and deduplicate identical graphs.
- **Target:** One `(stage, rule_index, root_op, preferred_dtype, pattern_hash)` tuple.
- **Isolated vs. ordered dispatch:** *Isolated* calls only the selected rule; *ordered* runs the full matcher in registration order (where an earlier rule may preempt the target).
- **Dispatch outcomes:** `replace` (returned a different `UOp`), `decline` (returned `None`), `identity` (returned the input unchanged), `skipped` (preempted or never reached), `error` (raised an exception).
- **Contrast / unit boundary:** A pair of `replace` and `decline` observations in the same chart, seed, and run that differ in one coordinate. A *unit boundary* means exactly one literal or interval endpoint differs by `1` after alpha-renaming.
- **Ambiguous binding:** Distinct `PARAM` nodes sharing the same `(addrspace, slot_or_name)`. They remain replayable structurally but never earn semantic `equal` credit.
- **Cold vs. warm:** *Cold* starts with no prior corpus or bundled seeds; *warm* replays retained inputs from a snapshot (up to ¼ of the budget).
- **`weakint`:** tinygrad's unbounded-width symbolic integer dtype used during simplification. Note: the current scalar oracle checks `dt.min <= v <= dt.max` on `weakint` intermediates too (see [DESIGN.md](DESIGN.md#evaluator-semantics)).

## Python API

```python
from tinygrad import UOp
from tinygrad.uop.ops import Ops, PatternMatcher, UPat
from extra.uop_investigator import Case, investigate
from extra.uop_investigator.campaign import run, targets

x = UOp.const(3)
p = UPat(Ops.ADD, src=(UPat.var("x"), UPat.var("x")))
report = investigate(p, cases=[Case("shared", x + x, ("simple",))])
print(report.coverage())

# Custom matcher with an intentionally wrong rewrite
pm = PatternMatcher([(p, lambda x: x)])
chosen = targets(pm, "custom", {Ops.ADD}, [], ["weakint"])
evidence, corpus_update = run(pm, chosen, seeds=[19], budget=32, prior={}, vocabulary=None)
```

## Exit codes

- `0`: completed with no monitored discrepancies or dispatch errors.
- `1`: dispatch/verification/value discrepancy, replay decision drift, or failed corpus write.
- `2`: invalid invocation or zero exercised targets.

## Tests

```sh
export PYTHONPATH=. DEV=CPU:LLVM SPEC=1 CHECK_OOB=0 PYTHONHASHSEED=0
UPAT_COMPILE=1 python3.11 -m pytest -q -n12 test/testextra/uop_investigator
UPAT_COMPILE=0 python3.11 -m pytest -q -n12 test/testextra/uop_investigator
python3.11 -m mypy extra/uop_investigator --follow-imports=silent
python3.11 -m ruff check extra/uop_investigator/*.py test/testextra/uop_investigator/*.py
```

## Scope & Limits

- **Bounded search, not a proof:** Structural synthesis caps at 256 holes, 32 sources/hole, 4,096 propagated obligations, and 128 attempted assignments per target. `unresolved` means "not found within bounds," not UNSAT.
- **Finite scalar oracle:** Checks integer/Boolean root replacements over at most `--oracle-limit` assignments (default `4096`). Does not model memory effects, floating-point rounding, or prove equivalence outside the checked grid.
- **Pure-callback assumption:** `Trace.dispatch` cross-checks every instrumented call against stock `PatternMatcher.rewrite`, executing callbacks twice. Stateful callbacks need a separate harness.
- **Trusted local UIR:** Backtick Python repr literals are disabled in `read_uir`, but the tool is still a local developer utility, not a sandbox.
- **Legacy module renames:** `pipeline` → `extra.uop_investigator` (`trace`, `harvest`); `guards` → `rules`; `corpus` → `vocabulary`; `partition` and `comparisons` → `fuzz`.
