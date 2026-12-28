# Which replays actually evaluated a guard?

**244 of 543** evaluated an eligibility condition during the selected rule's
ordered Viz dispatch. The [old view](VIZ.md) showed a named boolean return
in 50 replays. Only 46 of those were guarded. The four others returned
boolean data from `const_arg` in constant folding.

We sampled the first example of each observed ordered action in each
of the same 234 configurations, in saved seed and probe order. Each
replay counts once. The selected callback ran 355 times in 350 replays,
including five retries.

The [census](../guard_census.py) ran on the unchanged implementation. Its [digest and classification](../guard-census.json)
were [frozen on the fork](https://github.com/rbellamy/tinygrad/commit/d835f48b1601a33d120ede63d22c0681d32ccaaf)
before changing the observer. It verifies the five report hashes and
counts executed conditional instructions independently of the Viz output.

| What ran in the selected registration | Replays |
| --- | ---: |
| Eligibility checks in the callback | 236 |
| Eligibility checks in a delegated function | 8 |
| Branches that only choose an output | 4 |
| Unconditional callback, including conversion helpers | 94 |
| Cached delegation with no guard executed | 8 |
| Skipped | 181 |
| An earlier registration raised | 12 |
| Total | 543 |

The denominator concerns the ordered pass shown in Viz. The preceding
isolated and stock checks can warm caches. Rule 123 used the cached result
of `fold_divmod_general` on eight inputs. Its four uncached errors executed
a guard. Rule 107 delegated four decisions to `lt_folding`. Rules 31 and 66
only selected outputs. These classifications are specific to the audited
source tree and appear only in the evaluator. The observer has no list of
rules. The 244 guarded replays include 108 replacements,
119 declines, three identity returns and 14 errors after a condition ran.

## What the new observer sees

The [candidate](https://github.com/rbellamy/tinygrad/commit/b7449ba60cb5156e58c5932dcf1c311c26b44699)
adds 44 handwritten production lines to the [2,392-line control](https://github.com/rbellamy/tinygrad/commit/00a531c995491f7c350811f69e9ad0897c815b18).
The [existing count](CONSOLIDATION.md#size-and-design) gives 2,436 handwritten
lines and 2,805 physical lines in nine modules. Only the optional Viz adapter
changed in production. No compiler, JavaScript, corpus or generator changed.

The tracer observes the next instruction after each conditional jump to
determine which path ran. It labels the tested operand from Python source
positions and splits chained comparisons into individual links. It never
runs the expression to recover a value. When a jump lacks source metadata,
the label falls back to a bytecode offset. Existing trace and profile hooks
take priority. See the [MAX example](../../../../extra/uop_investigator/README.md#inline-example-with-an-operand-retry)
for two operand orders with different bindings.

The sample contained **479 condition outcomes across 248 replays**. Of
those outcomes, 445 came from inline checks, 26 from delegated functions
and eight from the four output selections. All 244 guarded replays had a
visible condition. The prior view had boolean evidence for 46 of them (18.9%).
The 98 named boolean returns in the original 50 replays were preserved.
The observer records conditions and helper results separately. The label
alone makes no claim that an arbitrary predicate caused a rewrite.
All 543 native graph and decision responses serialized. Control flow,
inputs, outputs and condition counts matched the original sample. Both
matcher modes gave identical labels and truth values. Every outcome matched
the direction of its recorded branch. All expressions had source labels.
A new rule could delegate to native code, another file or a deeper helper
and remain opaque.

## Frozen comparisons with Viz disabled

Both subjects ran with `VIZ=0` and without `--viz` on CPython 3.11.18,
CPU LLVM, `SPEC=1`, `CHECK_OOB=0` and `UPAT_COMPILE=1`. A separate
ordinary replay imported neither the optional adapter nor the Viz server.
The candidate passed 118 tests and 304 subtests in each matcher mode.
Ruff and mypy passed. [Measurements and hashes](../coverage-inline.json)
include the raw timings in execution order.

| Independent measure | 2,392 | 2,436 |
| --- | ---: | ---: |
| v1 probes | 58,124 | 58,124 |
| Distinct input graphs | 35,541 | 35,541 |
| Typed topologies | 11,951 | 11,951 |
| Configurations called | 234 | 234 |
| Replaced / declined | 206 / 123 | 206 / 123 |
| Independently equal | 204 | 204 |
| Checked unit boundaries | 33 | 33 |
| Equal / boundaries including ablations | 205 / 34 | 205 / 34 |
| v1 mutations detected | 16/16 | 16/16 |
| v2 probes | 58,136 | 58,136 |
| v2 mutations detected | 19/20 | 19/20 |

All five v1 reports matched after removing the revision field. The
independent scores matched after removing source metadata. All 32 first
witnesses were confirmed. The existing 117 ordered errors and 28 bottom-up
errors remain. Of 310 configurations, 72 were excluded or failed and four
remain unresolved.

Both subjects matched the [v2 control](../heldout/v2.json) on input hashes,
outcomes and first witnesses. Seed 401 detected 18 mutations and seed 809
detected 19. The same mutation survived, `select/unshifted-clamp`.

All 64 [factorial cells](ATTRIBUTION.md) and four full-budget cross-checks
reproduced the frozen input hashes and non-timing results across 1,190,440
probes. The 780 guard and vocabulary runs matched. Replaying the original
and current bitwise plans preserved all 995 distinct cases. Replay of
406,376 historical observations from the seven earlier versions recovered
all 122,954 configuration/input pairs. Those inputs are historical evidence
and do not count toward fresh discovery.

## Fresh-process timing

The timer includes imports. MAX runs the CLI for 5,632 probes on the two
current subjects. Common exercises 16 fixed configurations over 4,096
probes. All 64 processes ran sequentially after the coverage jobs finished.
Values are medians in seconds.

### Three trials per version and workload

| Version | MAX wall | MAX CPU | Common wall | Common CPU |
| --- | ---: | ---: | ---: | ---: |
| Values | 12.653 | 12.598 | 12.842 | 12.747 |
| Native | 13.655 | 13.604 | 10.936 | 10.908 |
| 2,599 | 7.827 | 7.735 | 8.117 | 8.106 |
| 2,441 | 7.953 | 7.900 | 6.036 | 6.032 |
| 2,329 | 7.491 | 7.395 | 6.276 | 6.239 |
| 2,299 | 6.903 | 6.860 | 5.937 | 5.931 |
| 2,392 | 7.263 | 7.196 | 5.090 | 5.074 |
| 2,436 | 7.732 | 7.657 | 5.971 | 5.958 |

### Four additional adjacent pairs per workload

The control ran first in pairs one and four. Change is the ratio of the medians minus one. Wins count faster candidate runs.

| Measure | 2,392 | 2,436 | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| MAX wall | 8.4080 | 9.6960 | +15.3% | 2/4 |
| MAX CPU | 8.3705 | 9.6560 | +15.4% | 2/4 |
| Common wall | 6.4780 | 6.1570 | -5.0% | 2/4 |
| Common CPU | 6.4535 | 6.1330 | -5.0% | 2/4 |

In the three-trial series, candidate wall medians rose 6.5% on MAX and
17.3% on Common. In the paired series, MAX rose 15.3% and Common fell
5.0%. The candidate was faster in two of four pairs on each workload.
Individual changes ranged from −23.4% to +29.2% on MAX and −18.1% to
+4.2% on Common.

In a separate untimed run of each workload, the repository modules in
`sys.modules` at completion matched by relative path and file hash across
subjects, 67 files for MAX and 66 for Common. The CLI entry point was
also unchanged. Neither workload imported the changed Viz adapter.
The timing samples do not establish a performance effect from tracing.

## Reproduction

Use the [previous comparison](VIZ.md#reproduce) with the 2,392-line control
and the frozen candidate above. Keep the original 2,329-line v2 anchor. For
the temporary copy of the factorial driver pin only `CANDIDATE` to
`12b7305fcf7e552cb478ba15158a9e8fd5f97021`. Append the 2,392-line capture
to the previous historical replay inputs. Use the unchanged
[timer](CONSOLIDATION.md#reproduction) and the orders in the measurement file.

To check the guard denominator, use the report checkout with the same
Python 3.11 environment, and set `capture` to either subject's v1 capture
directory. The following audit is separate from the timed runs.

```sh
pkg=test.testextra.uop_investigator
python -m "$pkg.guard_census" "$capture" | diff -u test/testextra/uop_investigator/guard-census.json -
```

To compare each view with that audit, run this on the candidate in the
same environment. Expect 244 and the decision digest in
[the measurements](../coverage-inline.json). Use `UPAT_COMPILE=0` to repeat
with the interpreted matcher.

```sh
python - "$capture" <<'PY'
from pathlib import Path
import sys
from tinygrad.helpers import ansistrip
from tinygrad.viz.serve import get_render
from extra.uop_investigator.viz import investigation
from test.testextra.uop_investigator.guard_census import audit, digest, sample

seen = []
for key, row in sample(Path(sys.argv[1])):
  kind, _, jumps, returns = audit(row)
  data = investigation([row])
  table = get_render(data, data.ctxs[0]["steps"][1]["query"])["rows"]
  tests = [ansistrip(v) for k,v in table if k.startswith("Condition")]
  calls = [ansistrip(v) for k,v in table if k.startswith("Bool return") and "→" in v]
  assert len(tests) == sum(jumps[k] for k in ("target","lt_folding","fold_divmod_general"))
  assert [v.endswith("True") for v in calls] == returns
  seen.append([key,kind,calls,tests])
print(sum(bool(t) and k in ("inline","delegated") for _,k,_,t in seen), digest(seen))
PY
```
