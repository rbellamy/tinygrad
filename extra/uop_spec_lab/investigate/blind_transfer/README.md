# Does a corpus of arithmetic and comparison graphs transfer to WHERE?

**The old corpus added no manual distinctions.** Cold search, fragment transfer and direct replay each reached 2 of 10 in the blind round. Adding direct WHERE examples accelerated the first contrast on the one rule the tool could exercise both ways. The largest improvement came from teaching the generator to share a condition or value across different slots.

**The same-family follow-up reached all 10 by probe 19 per target.** Every final contrast includes a replacement and a decline, with both possible branch values reachable in each graph. Both the old-corpus and no-old-corpus variants achieved this on all six seeds.

[Final corpus](balanced/related-corpus.json) · [Ten example pairs](balanced-examples.json) · [Branch feasibility](branches.json) · [Manual review](manual.md) · [Run the study](#reproduce)

## Blind comparison

We held out the nine [symbolic WHERE patterns](../../../../tinygrad/uop/symbolic.py#L276) with unconstrained result dtype and no Invalid sentinel. None of the previous [192 graphs](../corpus_study/frozen/learned.json) contained WHERE at any depth. The new [constructor](../rules.py) assigns a Boolean condition independently of the data branches. Each strategy uses the same scalar weak-integer result domain, ordinary arithmetic vocabulary, verifier, trace recorder and coverage-guided scheduler. The transfer strategies extend the domain with type-compatible subgraphs.

The [protocol](https://github.com/rbellamy/tinygrad/commit/aacf3ec60affbdc7c9ae1e8c4b1b6da9dde3b75e) preceded the [implementation freeze](https://github.com/rbellamy/tinygrad/commit/b1ab4a9a90a1d444a28dc7418d312cadae104244). Both the first encounters and same-family reruns were [sealed](https://github.com/rbellamy/tinygrad/commit/1ff9ca8787fe607f32903aec77e0848fcc437492) before reviewing the target callbacks. One investigator had seen the UPat structures and some surrounding tinygrad code previously. The [manual predictions](https://github.com/rbellamy/tinygrad/commit/88c80c5b192919535b73916eea35cdb3e0ff8f12) and [observations](https://github.com/rbellamy/tinygrad/commit/82d25ba9daae6f4cfa206197663031a1f07d2c6a) were committed before opening the automated results.

Each run charged 128 distinct verified input graphs per rule and seed, including transfers and replay. For seeds 19, 47 and 83 that is 3,456 probes per strategy. A separate seed 11 supplied 1,152 setup probes per direct corpus. All evaluation seeds read the same snapshot. Every probe includes isolated and ordered matcher dispatch, checked against stock tinygrad. Rejections and graph construction attempts are accounted for separately. These are probe counts, not timings.

| Starting evidence | Manual distinctions per seed | First ordered pair on 99, median | Both sides of 99 found by probe, worst seed | Graph structures |
|---|---:|---:|---:|---:|
| Cold | 2/10 | 11 | 41 | 1,463 |
| Imported fragments, independent surroundings | 2/10 | 34 | 62 | 1,151 |
| Imported fragments, shared surroundings | 2/10 | 30 | 50 | 953 |
| Direct WHERE corpus from cold training | 2/10 | 2 | 14 | 881 |
| Direct WHERE corpus from paired training | 2/10 | 2 | 14 | 735 |

[Blind scores](frozen-scores.json) · [Examples](frozen-examples.json) · [Inputs and observations](frozen/manifest.json)

The [transfer algorithm](../transfer.py) maps compatible donor subgraphs into typed slots and gives parameters separate namespaces across slots. It preserves aliases inside an expression. For each projected pair, the individual control changes the surrounding graph while the paired version keeps the same surroundings. The first 32 probes use these projections. There are 6,043 candidate placement attempts per transfer strategy across the original three seeds, with no free matcher calls. Exact direct replay uses up to 32 prior WHERE graphs instead. The old corpus did not predict a single additional guard, and both transfer methods took more probes to reach the first pair.

### What counted

Six rules were positive controls. All strategies reached all seven control examples on every seed, including both constant gate values. The remaining three rules supplied ten manually demonstrated distinctions. A successful contrast changes a single independent binding. The same rule must execute and return a replacement on one graph and decline on the other. An earlier rule winning earns no decline credit.

| Registration | What has to change | Blind | Final replay |
|---|---|---:|---:|
| 91 | The gate occurs inside the true branch, false branch or both | 0/3 | 3/3 |
| 99 | The fallback constant falls one below or one above the threshold | 2/2 | 2/2 |
| 100 | Direct threshold, direct fallback and negative, zero or positive offset | 0/5 | 5/5 |

The [domain tests](../../tests/test_transfer.py) explain why repeating the original search fell short. Neither old domain could place a reference to the condition inside a result branch for 91. On rule 100 there were only 24 shared values in the cold domain and 31 after transfer. Neither contained an explicit sum of the tested value and a constant in the fallback slot. The sampler was varying mostly independent pieces of a graph whose identity relationships matter.

## Adding coverage and rerunning WHERE

The manual review was known for the following experiments. The same [scorer](audit.py) and 128-probe budget stayed fixed. In addition to the original seeds we measured 113, 137 and 173. No handwritten example or callback decision entered the generator.

1. **Generate relations.** The [new generator](../relations.py) makes small groups of cases that reuse a gate inside result slots, tie compatible values, vary neighboring literals and build offsets from shared operands. This reached 10/10 by probe 23 on every seed, with or without the old corpus. Standard curation then lost distinctions on replay. The cold-domain replay scored 9, 8, 8 on the original seeds and 8, 8, 8 on the additional seeds. Expanded-domain replay scored 8/10 throughout. [Results](followup-scores.json)
2. **Preserve witnesses.** Several different offsets share the same topology. [Retain the graphs participating in actual one-slot contrasts](../corpus.py) before compacting by topology. We [reused the exact saved seed-11 observations](recall.py), with zero additional setup dispatches. Both reruns recovered all ten by probe 19 on every seed. [Results](retained-scores.json)
3. **Check branch choices.** A symbolic rule can fire when the gate is constant throughout its parameter bounds. A stricter check requires the outer gate to take both values on both members of the pair. Only five distinct contrasts passed across all seeds in each of those replay strategies. All ten manual examples met that standard.
4. **Prefer varying conditions before dispatch.** The final training procedure evaluates candidate conditions independently and prioritizes entire groups with feasible choices. It examines 8,672 candidate placements per training variant and still admits only 1,152 matcher probes per variant. The resulting [cold-domain](balanced/related-corpus.json) and [expanded-domain](balanced/expanded-corpus.json) corpora each hold 288 target-specific graphs. Both achieved 10/10 by probe 19 with the branch check on every seed. Every first witness came from replay. [Results](balanced-scores.json)

For example, the generated positive-offset case uses `x = v + v` for `v` between 0 and 15. The expressions below differ only in the offset of the fallback. Both conditions can select either arm.

```python
(x < 4).where(5, x + 1)  # rule 100 rewrites to max(x + 1, 5)
(x < 4).where(5, x - 1)  # rule 100 declines
```

The threshold and true value differ by one. Adding one to the tested value makes the maximum equivalent to the first choice. At `x = 4` the second expression yields 3, while the corresponding maximum would yield 5.

**Recommendation.** Use the relation generator on a new scalar family and keep complete contrasts for repeat testing. The results here give no reason to reserve a quarter of the first investigation for cross-family replay.

## Verification

Python 3.11.18, CPU LLVM, unmodified compiler at [2ea9b6d](https://github.com/rbellamy/tinygrad/commit/2ea9b6d6f5f599be89eb55461723cc9d26b8e6b4). Compiled and interpreted matcher runs were byte-identical. Every admitted graph round-trips through UIR and has at most 4,096 parameter assignments. For every distinct ordered win, [independent Python evaluation](values.py) checked each assignment against the replacement. No disagreement occurred. Totals are deduplicated within each row and overlap across rows.

| Phase | Distinct rule/graph wins | Assignments |
|---|---:|---:|
| [Blind](values.json) | 8,173 | 5,558,285 |
| [Additional constructions](followup-values.json) | 11,253 | 6,955,712 |
| [Re-curated](retained-values.json) | 4,683 | 2,721,891 |
| [Varying gates](balanced-values.json) | 6,868 | 5,327,828 |

## Reproduce

From the fork root. To use the final corpus directly, copy the two files matching `balanced/*-corpus.json` into an empty directory and run the balanced rerun command on that directory. The full procedure below generates the inputs too. The recall comparison deliberately uses the checked-in seed-11 training records.

```bash
set -eu
export PYTHONPATH=. DEV=CPU:LLVM PARALLEL=0 SCACHE=0 CCACHE=0 CACHELEVEL=0
export SPEC=1 CHECK_OOB=0 BEAM=0 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mod=extra.uop_spec_lab.investigate.blind_transfer
study=extra/uop_spec_lab/investigate/blind_transfer
tmp=$(mktemp -d)
for mode in 1 0; do
  export UPAT_COMPILE=$mode
  out="$tmp/$mode"
  for phase in first train rerun; do
    python3.11 -m "$mod.run" "$phase" "$out/frozen"
    python3.11 -m "$mod.repeat" "$phase" "$out/followup"
  done
  for phase in retain replay; do
    python3.11 -m "$mod.recall" "$phase" "$out/retained"
  done
  for phase in train rerun; do
    python3.11 -m "$mod.repeat" --balanced "$phase" "$out/balanced"
  done
  for name in frozen followup retained balanced; do
    diff -qr -x manifest.json "$study/$name" "$out/$name"
  done
done
export UPAT_COMPILE=1
python3.11 -m "$mod.manual" > "$tmp/manual.json"
cmp "$tmp/manual.json" "$study/manual.json"
python3.11 -m "$mod.audit"
python3.11 -m "$mod.branches"
for name in frozen followup retained balanced; do
  python3.11 -m "$mod.values" "$name" > "$tmp/$name.json"
  file="$study/$name-values.json"
  if [ "$name" = frozen ]; then file="$study/values.json"; fi
  cmp "$tmp/$name.json" "$file"
done
python3.11 -m pytest -q extra/uop_spec_lab/tests/test_transfer.py "$study"
```
