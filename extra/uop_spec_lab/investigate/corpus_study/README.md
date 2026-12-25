# What the persistent corpus recovered

The earlier sampler found **2 of 7 CMPLT distinctions and 9 of 12 DIV/MOD return sites**. Replaying previous automated witnesses brought that to **4 and 12**. A new mutation of a shared parameter found the remaining three signed comparison cases. On the next launch, replay alone recovered **all 19** on every seed by the tenth probe per target.

[Corpus](../corpus.py) · [Learned inputs](frozen/learned.json) · [Examples of all 19 contrasts](frozen/examples.json) · [Scores](frozen/scores.json) · [Protocol](protocol.md)

## Use it

From the fork root with Python 3.11, run the following command. The first launch seeds the local file automatically from the checked-in learned inputs.

```bash
PYTHONPATH=. python3.11 -m extra.uop_spec_lab.investigate.corpus_study.run
```

The default file is `$XDG_CACHE_HOME/tinygrad/symbolic-corpus-v1.json`, falling back to `~/.cache/tinygrad/symbolic-corpus-v1.json`. Use `--corpus PATH` to choose a durable project or CI location. Use `--save DIRECTORY` to capture the starting snapshot, each probe and any changed pair outcomes. Each trial reports the first reached replacement/decline pair, counts and unavailable entries. The historical mechanism scorer runs separately.

The [runner](run.py) seeds missing targets only. On an unused file, `--seed-from empty` starts cold. Other choices are `raw`, `bounded`, `census` and the default `learned`. To compare independent settings, use a fresh file per setting. The default serves the six symbolic targets in this study. The reusable corpus accepts other native UPat search spaces and caller-chosen keys.

## Same budget, different starting knowledge

We used the [previous transfer targets and metrics](../blind_sampling/transfer.py) at [827afb0](https://github.com/rbellamy/tinygrad/commit/827afb08c42f049d6934f444b663442d6c6ea505). CMPLT uses registrations 103, 104, 107 and 109. DIV and MOD exercise the two opcodes of registration 123. Each policy gets 128 distinct verified graphs per target per seed, 2,304 total. Seeds 19, 47 and 83 all read the same starting snapshot. At most 32 probes per target go to replay. Each probe must pass the scalar verifier, round-trip through UIR and bind the target. Both isolated and ordered results are checked against uninstrumented dispatch.

A contrast requires changing one binding with the same callback actually replacing one graph and declining the other. An earlier winner earns no decline credit. We used the [previous CMPLT criteria](../blind_vocab/manual.md) and [outer DIV/MOD return sites](../blind_guards/manual.py). The [scorer](audit.py) reads the manual records after sampling. No handwritten input was imported into the corpus.

| Starting evidence and search | CMPLT /7 | DIV + MOD /12 | Reached by replay alone | Total across three seeds /57 |
|---|---:|---:|---:|---:|
| Previous sampler, empty | 2 | 9 | 0 | 23 |
| Auto-curated raw probes | 2 | 9 | 10 | 32 |
| Add saved pairs from budgeted campaigns | 3 | 9 | 12 | 36 |
| Add prior exhaustive census pairs | 4 | 12 | 16 | 48 |
| Budgeted campaigns plus shared mutation | 6 | 9 | 12 | 45 |
| Census included, shared mutation enabled | **7** | **12** | 16 | **57** |
| Restart from the learned corpus | **7** | **12** | **19** | **57** |

The middle columns count distinct behaviors across seeds. The final column counts each behavior once per seed. Raw curation improved repeatability even with the same aggregate coverage. The budgeted pairs preserved the comparison residual-interval case. The [previous census](../blind_vocab/census.json) supplied a common-factor comparison, two nested-modulus return sites and a narrow-residue DIV case. That earlier exhaustive work happened outside this budget. The new campaigns import only its saved contrasts.

## How the last three appeared

A parameter `p` came from a saved graph with signed 8-bit bounds [−128, 127]. The [mutation](shared.py) reuses that same UOp in both operands of `z = p - p`. The interval analysis treats the operands independently, giving a loose bound. The [integer evaluator](../integer.py) checks every assignment before admitting a flagged correlated graph, up to 4,096 assignments. An actual overflow, zero divisor or unsupported evaluation disqualifies it.

| Mechanism | Replacement | Decline | First pair in full run | After restart |
|---|---|---|---:|---:|
| Shifted threshold too high | `-128 + z < -1` | `-128 + z < 1` | 34 | 4 |
| Shifted threshold too low | `-1 + z < -128` | `1 + z < -128` | 45 | 2 |
| Negated minimum | `z * -1 < -127` | `z * -1 < -128` | 34 | 2 |

For the first pair, moving the constant to the right produces thresholds 127 and 129. Only 127 fits. The old range filter rejected this kind of graph before dispatch. The new mutation was motivated by the earlier manual investigation. It uses a different expression and no rule-specific callback checks.

In the full run, 576 graphs were replayed, 60 were explicit shared-parameter mutations and 1,668 came from the existing coverage-guided sampler. All three new contrasts first appeared as pairs of mutations. After the refresh, all 19 had replay-only witnesses. The ten-probe milestone is a prefix of the 128-probe run.

## What persists

The [importer](seed.py) considers 10,752 recorded probe observations. Of those, 10,166 passed the common initial filter. The curator selects 32 distinct UIR graphs for each target, 192 in total. Groups can share graphs. The file stores graphs and provenance. Current matcher decisions are recomputed.

* Preserve paired examples as units, deduplicate identical graphs and prefer short witnesses for distinct edit axes, shapes and signs. Keep representative decisions and wide parameter ranges when space remains.
* Refresh once after all seeds finish. Protect up to half the capacity for previous pairs whose two decisions still hold. The rest competes with new examples. Record changed decisions separately. Dispatch errors leave the prior snapshot intact.
* Write through a temporary file and atomically replace the destination. Reject a stale writer. The [starting census snapshot](frozen/census.json), [learned snapshot](frozen/learned.json) and [next refresh](frozen/continued.json) make that process inspectable.

## Verification and reproduction

Python 3.11.18 on CPU LLVM. The two UPat modes produced byte-identical probes, snapshots and scores. Across all seven policies, [independent evaluation](values.py) agreed for **6,044,432 assignments over 1,360 distinct successful rewrites**. See [per-rule totals](values.json). These are scalar root rewrites.

Run the comparison and restart as separate processes. The commands below also check the [frozen files](frozen/sha256.json).

```bash
set -eu
export PYTHONPATH=. DEV=CPU:LLVM PARALLEL=0 SCACHE=0 CCACHE=0 CACHELEVEL=0
export SPEC=1 CHECK_OOB=0 BEAM=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mod=extra.uop_spec_lab.investigate.corpus_study
study=extra/uop_spec_lab/investigate/corpus_study
tmp=$(mktemp -d)
for mode in 1 0; do
  export UPAT_COMPILE=$mode
  python3.11 -m "$mod.compare" "$tmp/$mode"
  python3.11 -m "$mod.compare" "$tmp/$mode" --restart
  python3.11 -m "$mod.audit" "$tmp/$mode"
  diff -qr "$study/frozen" "$tmp/$mode"
done
UPAT_COMPILE=1 python3.11 -m "$mod.values" "$tmp/1" > "$tmp/values.json"
cmp "$study/values.json" "$tmp/values.json"
python3.11 -m pytest -q extra/uop_spec_lab/tests/test_corpus.py "$study"
```
