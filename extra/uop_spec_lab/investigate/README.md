# Investigate a UOp or UPat

Start with an operation, a native pattern or a graph. Follow a finding to the actual callback, test the opposite traversal order, inspect the observable change, then take a small Python reproducer back to stock tinygrad. The lab never installs a matcher or changes the compiler in your working tree.

[Example scan](results/scan.txt) · [FDIV observations](results/fdiv.json) · [Historical comparison](results/calibration.json)

## Generate rewrite hits and near misses

Use [rewrite coverage](rules.py) for scalar ALU patterns. From the fork root, run `PYTHONPATH=. python3.11 -m extra.uop_spec_lab.investigate.rules --rule 37 --plan /tmp/rule.json`. Then run the same module with `--replay /tmp/rule.json --save /tmp/trace.json --explore /tmp/pairs.json --graphs /tmp/graphs.json`. The last two options are independent follow-ups. The [blind bitwise study](blind_rules/README.md) explains which registered rule wins, how to interpret a matching decline and why traversal order matters.

## Find when a matching callback changes its decision

Run `PYTHONPATH=. python3.11 -m extra.uop_spec_lab.investigate.guards --rule 122 --seeds 19`. For a family use `--ops DIV MOD` instead of a rule index. The [search](guards.py) compares uniform sampling with local changes around inputs that reach the target. It prints verified UIR for each paired replacement and decline. Use `--save /tmp/guards.json` for probe coordinates, target decisions, and winning registrations. The [blind study](blind_guards/README.md) compares against the manual examples and checks the values of successful rewrites.

## Discover the input vocabulary

Run `PYTHONPATH=. python3.11 -m extra.uop_spec_lab.investigate.vocabulary --ops CMPLT --mine /tmp/vocabulary.json` on the CPU LLVM backend. Then run the same module with `--ops CMPLT --catalog /tmp/vocabulary.json --save /tmp/probes.json`. The [controlled comparison](blind_vocab/README.md) measures graph diversity, actual guard contrasts, and which behaviors are representable within the new domain. The [miner](vocabulary.py) records source registrations and compiler pass inputs for each fragment.

## Spend a fixed probe budget on coverage

The [sampler](sampling.py) can preserve useful examples, prioritize new graph structures and rare matcher outcomes, and derive integer literals from operand types. Use `DEV=CPU:CLANG DISABLE_FAST_IDIV=0 PYTHONPATH=. python3.11 -m extra.uop_spec_lab.investigate.blind_sampling.run --methods no_retain --save /tmp/late` for a first investigation. Use `--methods all --keep` to export productive UIR for later replay with `--archive`. Every replay consumes a probe. The [Clang study](blind_sampling/README.md) compares all six policies and separates actual declines from earlier winners.

## Keep useful graphs between runs

Run `PYTHONPATH=. python3.11 -m extra.uop_spec_lab.investigate.corpus_study.run` to exercise the four guarded CMPLT rules and both general DIV/MOD cases. The [persistent corpus](corpus.py) starts with [192 learned graphs](corpus_study/frozen/learned.json). It keeps pairs together, reruns both sides, reports changes, and saves a refreshed snapshot. Use `--save /tmp/trial` for the exact starting inputs and observations. See the [comparison and replay instructions](corpus_study/README.md).

## Test transfer to a new UPat family

The [WHERE study](blind_transfer/README.md) compares starting cold, transplanting compatible UOps from the previous 192 graphs and learning from a separate WHERE run. The [relation generator](relations.py) can reuse a condition in a branch and build two expressions from the same value. The [final corpus](blind_transfer/balanced/related-corpus.json) covers all ten manual contrasts with both branch choices feasible. Use a fresh process for the rerun.

## Walk through a finding

Run these commands from the fork root with Python 3.11. Use the ordinary tinygrad checkout. The first steps need no generator or external parser.

```bash
export PYTHONPATH="$PWD" SPEC=1 CHECK_OOB=0 UPAT_COMPILE=1 PARALLEL=0
lab=extra.uop_spec_lab.investigate
python3.11 -m "$lab" AFTER --list-cases
python3.11 -m "$lab" --rule inline:1 --case deps/1/1
python3.11 -m "$lab" --rule inline:1 --case deps/1/1 --repro
```

1. **Locate the contract.** The inventory lists native groups, direct mentions in [tinyspec.tex](../../../spec/tinyspec.tex), the optional lab contract and rule indices in seven matchers and two verifiers. An index is local to this revision. Use `--json` for pattern locations. The inventory covers registered root patterns. It can miss nested uses or dynamically constructed matchers.
2. **Narrow to a binding.** The second command selects the UPat at position 1 of [pm_inline_calls](../../../tinygrad/codegen/prepare.py#L177). It accepts extra dependencies but binds just the value and the first SINK. The graph still has its other operands. Node numbers for bindings and uses refer to topological positions, including constants. Compact UIR omits inline literals from its numbering.
3. **Check both orders.** The input has two observable destination slots. The result retains only slot zero. The callback location is reported when a rule actually returns a new node. Compare `--case deps/1/0` with no tail or `AFTER --case deps/0/1` with a direct first write. The prior [runtime witness](../results/ordering-results.md) establishes that this can leave the second buffer stale.
4. **Reproduce outside the lab.** The third command prints Python that imports only stock tinygrad. It verifies the input, runs the full selected matcher in both orders and prints the resulting UIR or exception. It checks the UIR round trip before export. It does not run arbitrary graphs on a device or package custom oracles.
5. **Classify the evidence.** Keep malformed inputs, verifier acceptance, pass-local changes, actual wrong execution, target instructions and performance measurements separate. Reduce to the smallest observable difference and write a regression with a control. Confirm the relevant phase's preconditions before proposing a fix.

```bash
python3.11 -m "$lab" --scan
python3.11 -m "$lab" INDEX --case lane/u8/raw/0 --json
python3.11 -m "$lab" --rule movement:5 --list-cases
python3.11 -m "$lab" FDIV --case alu/FDIV/2
python3.11 -m "$lab" --uir my_graph.uir --pass simple
```

Choose `--pass` from movement, simple, symbolic, invalid, inline, barriers or multi. Without an override, each built-in case supplies its intended matcher. A concrete UIR graph tries the first six matchers independently. Select multi explicitly for prepared multi-device graphs. Plain UIR does not accept embedded Python literals. Use trusted local graphs. The CLI uses tinygrad's native parser and compiler, without a sandbox.

## Read coverage

The CLI and `Report.coverage()` separate matching fixtures, completed trials, focused rewrites, before/after value comparisons and observed pipeline boundaries. A workload can pass its end-to-end NumPy check without exercising the selection. A null boundary count means no workload ran. Zero means the trace saw no match.

The status describes the strongest evidence anywhere in the selection. For a broad scan inspect individual subjects before drawing conclusions. `unexercised` means no trials or matched boundaries. `observed-only` means the trace saw the selection. `trial-only` means a trial completed without a focused rewrite. `rewrite-observed` means a focused rewrite ran. `value-compared` counts completed focused trials with an oracle or scalar comparison on the enclosing graph. The comparison can fail. Inspect the flags and incomplete count independently.

## Run a property campaign

The [coverage-guided follow-up](guidance.md) checks the specification, execution and external reference separately. It uses native signatures and dtype limits to generate directed probes for missing comparison opcodes. The same generator can run on its own.

```bash
DEV=CPU:LLVM python3.11 -m extra.uop_spec_lab.investigate.primitives CMPNE WHERE --seed 23
```

The [shared runner](fuzz.py) drives both the [partition](partition.py) and [comparison](comparisons.py) adapters. The [masked comparison study](blind_comparisons/README.md) records the before-and-after results, scope and missed checks.

```bash
DEV=CPU:LLVM python3.11 -m extra.uop_spec_lab.investigate.comparisons --seed 23 --rounds 3
```

To add another family, define these parts in a small adapter.

1. Subclass `Input` with typed values. Supply `draw(rng, round_index)` to choose valid inputs and controls. Use the supplied RNG.
2. Subclass `Outcome` with one field per comparable path. Compute `expected` independently. Compare an externally observable value, with appropriate normalization for the domain.
3. Bind a `Probe` to an actual preparation matcher, traversal order, UPat and required paths. Use `probe.observe(path, call, capture)` around each selected execution under its real settings. A missing capture counts separately from a value mismatch. For multi-op patterns inspect the individual opcode counts too.
4. Supply a validity-preserving minimizer. The built-in shrinker deletes groups of elements and tries replacements in order. Preserve the operation and source labels. The runner keeps the first witness per operation, source and set of failing paths.
5. Pass the adapter functions to `fuzz.campaign` and `fuzz.main`. Keep the historical outcomes outside the adapter. Verify controls, saved UIR, and the reduced witness in a fresh process.

### Partition invariance

[Results and replay instructions](partition.md) · [Seeded campaign](partition.py) · [Isolated regression and guard](../upstream/upstream-allreduce.diff)

```bash
DEV=CPU:LLVM python3.11 -m extra.uop_spec_lab.investigate.partition --seed 0 --rounds 6
```

The reduction campaign executes public Tensor programs and captures their real preparation graphs. It returns a failure status on the pinned compiler. Arbitrary UIR inputs remain rewrite-only.

## Work in Python

```python
from tinygrad import UOp
from tinygrad.uop.ops import Ops, UPat
from extra.uop_spec_lab.investigate import Case, investigate

x = UOp.const(3)
graph = x + x
single = investigate(graph)
by_op = investigate(Ops.AFTER)

same = UPat(Ops.ADD, src=(UPat(name="x"), UPat(name="x")))
report = investigate(same, cases=[Case("shared", graph, ("simple",))])
print(report.matches)
for trial in report.trials:
    print(trial.stage, trial.bottom_up, trial.fired, trial.flags, trial.error)
```

Use `investigate(pattern, cases=..., passes={"candidate": matcher})` for a context-free PatternMatcher. Provide a fourth `Case` argument, a callable from a root UOp to a stable string, to check an independent observable on both sides. For example, [axes_of](probes.py) follows original axis labels through permutations. Reversing the composition order on a cube preserves shape but changes these labels. The [mutation test](../tests/test_investigate.py) catches that error.

Pattern matching filters whole input graphs and retains their consumers. The selected matcher still runs in priority order. A signal can originate elsewhere in the graph. `focused` counts replacements on matching nodes. Text prioritizes those when available. JSON retains context-only signals, cases with no change, bindings, edge slots, distinct parent counts, before and after UIR, validation errors and failing callback locations. A match alone establishes no rewrite. No matching input means a coverage gap.

## Follow into the real pipeline

```bash
export DEV=CPU:LLVM OPENBLAS_NUM_THREADS=1
python3.11 -m "$lab" LOAD --workload map --measure 5
python3.11 -m "$lab" STORE --workload matmul --size 3 --json
```

This mode needs NumPy and CPU LLVM. It runs one of the six [audit workloads](../../compiler_audit/cases.py) on new inputs in a single worker. The subject selects nodes at named preparation, rangeification, scheduling, kernel lowering and coalescing boundaries. It never substitutes the supplied graph for a workload. Text shows changes in matched counts. JSON includes all boundaries with matches. An unchanged count can hide a replacement.

On the initial broadcast case, two shaped LOADs become 20 scalar LOADs and later five four-lane LOADs. These are static graph counts. All six workloads passed their NumPy oracles and matched the source and binary hashes of the corresponding uninstrumented builds in the recorded run.

Optional measurements use N further fresh exports in the warmed interpreter with schedule, program and compiler caches disabled for compilation. Each sample records compile wall time and an average of 12 synchronized executions after a warmup. The command reports medians for this baseline only. For an optimization claim, compare equivalent inputs in alternating order and measure compile and execution times independently. See the [paired audit](../../compiler_audit/README.md).

## Measure the investigator

```bash
python3.11 -m "$lab.review"
UPAT_COMPILE=0 python3.11 -m "$lab.review"
python3.11 -m pytest -q -n12 extra/uop_spec_lab/tests
```

[The scorer](review.py) runs discovery twice in separate processes. One uses the checked-out compiler. The other uses a temporary package with seven [independent fixes](../upstream/) applied using Git. It checks which package was imported. Only after collecting both sets of observations does it read the saved CPU LLVM traces for [ordering](../results/ordering-trace.json), [lanes](../results/lanes-trace.json), [conversions](../results/casts-trace.json) and [memory access](../results/access-trace.json). For image reconstruction the corrected reference comes from the earlier generated variant, because the earlier handwritten control only repaired lane selection.

| Check | Stock | Patched copy |
|---|---:|---:|
| Matches the selected historical outcomes | 12/12 | 12/12 |
| Controls with no unexpected signal or error in either traversal order | 17/17 | 17/17 |
| Trials carrying a review signal | 50/304 | 6/304 |
| Trials where the rewrite raised | 10/304 | 10/304 |

The 12 comparisons cover the AFTER dependency count, a system fence, image access dtype, volatile access, STORE coordinates, LOAD fallback, BITCAST layout, two lane promotions and three conversions. The scorer checks both the observed value and the expected signal. A silently disabled checker misses the positive cases. A checker that flags everything fails the controls. The two UPat modes produced identical scores.

This is retrospective calibration. Earlier investigations informed the probes. The score measures specified symptoms on selected examples, including some graph-level proxies for prior execution or rendering evidence. It gives no estimate of recall on unseen bugs. The [152 fixtures](probes.py) exercise 46 distinct opcodes, including every member of GroupOp.ALU in this revision, through 304 order-specific trials. This is partial coverage of each operation. The remaining six flags on the patched copy concern invalid intermediate reshapes. Six exceptions are rejections of those malformed inputs in the other order. Four more come from FDIV. Neither category was part of the seven fixes.

### A lead outside the original operation set

The generic ALU sweep exposed constant FDIV. Both tensor and program checks accepted the graph. During the [constant fold](../../../tinygrad/uop/symbolic.py#L164), [exec_alu](../../../tinygrad/uop/ops.py#L1428) tried to look up FDIV in a table without that key. A standalone check in both matcher modes reproduced the exception on PYTHON and CPU LLVM. Ordinary Tensor division returned 2.0. This is a raw UOp reproducer. Whether that stage should receive FDIV needs investigation.

```python
from tinygrad import Tensor, UOp, dtypes
from tinygrad.uop import Ops
from tinygrad.uop.spec import spec_program, spec_tensor, type_verify

root = UOp(Ops.FDIV, (UOp.const(2., dtypes.float), UOp.const(1., dtypes.float)))
type_verify(root, spec_tensor)
type_verify(root, spec_program)
print((Tensor([2.]) / Tensor([1.])).item())
print(Tensor(root).item())  # KeyError on the audited revision
```

## Limits and extension policy

* The engine uses native UOps and UPat. The scalar comparison uses tinygrad's dtype conversions and ALU primitives on a small closed expression fragment. Unsupported terms return no scalar. There is no independent proof of those primitives. The tensor and program checks are reported separately because they apply at different phases.
* Address counts refer to reachable graph nodes by storage kind and slot. Loss of a write can be legal. The barrier probe looks for a local dependency path without a workgroup barrier. It cannot establish aliasing, lane uniformity or a race. No GPU hardware was involved.
* Public Tensor argument validation, loop-end barrier insertion, raw window rank truncation and cache policy transitions still need other probes. The inventory and workload trace do not cover all compiler passes.
* Add an independent observable, a passing control and a failing input before adding a new historical expectation. Preserve the first result on an unseen operation before adapting the probes. When evaluating the next version, keep at least one family out of development and report missed cases separately.
