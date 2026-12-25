# Prospective comparison of corpus transfer and direct WHERE coverage

Start at [2ea9b6d](https://github.com/rbellamy/tinygrad/commit/2ea9b6d6f5f599be89eb55461723cc9d26b8e6b4), Python 3.11, CPU LLVM, full ordered symbolic matcher. Include every root-only WHERE registration with no explicit result dtype and no Invalid sentinel. The nine zero-based indices are 65, 66, 90, 91, 93, 94, 95, 99 and 100. Exercise scalar weak-integer results and Boolean conditions. The [old 192-graph corpus](../corpus_study/frozen/learned.json) has no WHERE node. Check that before generating any candidates.

One investigator knows the UPat structures, has prior tinygrad experience and has seen incidental symbolic code. Keep target callback review and all target outcomes out of search design. First add generator and verifier coverage for Boolean gates, nested selects, tied operands and arm values. Smoke tests use graph construction and UPat structure only. Freeze the procedure before measuring. Record both matcher modes without reading their results. Then make and test a separate manual reference using stock tinygrad. Commit its results and criteria before opening the automated reports.

## Independent runs

Every scored method gets 128 unique verified probes per target per seed (19, 47, 83). Each seed starts with an identical snapshot. Validate shape, UIR round-trip and pattern binding, reject unsafe arithmetic and cap the finite input domain at 4,096 assignments. Every admitted graph costs one probe including replay, preemption or a dispatch error. Count rejected candidates separately. No free callbacks on imported data. Compare these strategies.

1. Cold. Typed construction, ordinary vocabulary and coverage-guided search, no corpus.
2. Individual transfer. Import type-compatible fragments from the old corpus and project donor examples into new UPat slots with independent surrounding inputs.
3. Paired transfer. Same fragments and donor edits, holding surrounding inputs fixed across a pair. Never transfer source labels.
4. Direct coverage. In a separate seed-11 cold run, curate up to 32 WHERE graphs per target. Reload from disk and rerun the cold search on the three evaluation seeds with this prefix.
5. Combined. Repeat the separate seed-11 collection with paired transfer. Reload and use its WHERE prefix on the expanded domain.

Use up to a quarter of each budget for the transferred or replayed prefix, then the same feedback scheduler. The two coverage-building runs each cost 1,152 additional probes, reported separately. No scored seed supplies inputs to another. Hold the family and search fixed between rounds. Direct replay is a warm comparison, separate from first-encounter transfer.

## Scoring

A contrast changes one independent binding within one rule and seed. The target must actually replace one root and decline its partner in ordered dispatch. An earlier winner is a separate observable. Score reached replacements for unconditional controls separately. Report per-seed and union coverage of the manually demonstrated distinctions, acquisition cost, one-unit literal contrasts, structural diversity and costs of setup. Attribute first witnesses to prefix, mixed or subsequent search. Check ordered replacements by independent integer evaluation. Preserve any missed manual cases as separate follow-up evidence without revising the scores.
