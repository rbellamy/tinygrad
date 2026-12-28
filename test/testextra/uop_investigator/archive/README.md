# Historical Pass Reports (Archive)

These nine Markdown files are the **frozen append-only reports** written during the Dec 25–27, 2026 development of `extra/uop_investigator`. They are preserved unchanged for provenance and commit-level cross-checks.

For **current** documentation, read:

- [`extra/uop_investigator/README.md`](../../../../extra/uop_investigator/README.md) — usage and glossary
- [`extra/uop_investigator/DESIGN.md`](../../../../extra/uop_investigator/DESIGN.md) — current architecture and evaluator semantics
- [`extra/uop_investigator/FINDINGS.md`](../../../../extra/uop_investigator/FINDINGS.md) — verified compiler findings and tool lessons
- [`../BENCHMARKS.md`](../BENCHMARKS.md) — current baseline table and reproduction commands

## Chronological index

| File | Milestone | Key takeaway |
| --- | --- | --- |
| [`AUDIT.md`](AUDIT.md) | `rewrite-investigator` → `native-domains` (11 stacked passes) | Binding ambiguity audit (48/480), native structural derivation (176→234 targets), multi-solution charts, constraint synthesis |
| [`COVERAGE.md`](COVERAGE.md) | Frozen `v1` baseline | Independent scorer; exposed `weakint` difference (now aligned in `oracle.py:32`) and `bottom_up=True` loop |
| [`CONSOLIDATION.md`](CONSOLIDATION.md) | 3,032 → 2,599 handwritten lines | Shared binding paths and dispatch across 18 modules |
| [`REDUCTION.md`](REDUCTION.md) | 2,599 → 2,441 handwritten lines | 13 modules; identical cold v1 reports |
| [`UNIFICATION.md`](UNIFICATION.md) | 2,441 → 2,329 handwritten lines | 8 modules; 5-subject replay across 232k historical probes |
| [`ATTRIBUTION.md`](ATTRIBUTION.md) | 64-arm 2⁶ factorial + `v2` lock | Keep both correlation and guidance; `v1` saturated at 16/16 |
| [`SCHEDULING.md`](SCHEDULING.md) | 2,329 → 2,299 handwritten lines + first `v2` run | Unified scheduler; `v2` scored 19/20 (missed rule 100) |
| [`VIZ.md`](VIZ.md) | +93 lines → 2,392 | Added optional native tinygrad Viz replay (`--viz`) |
| [`INLINE.md`](INLINE.md) | +44 lines → 2,436 | Guard census: bytecode jump tracing raised visibility 18.9% → 100% |
