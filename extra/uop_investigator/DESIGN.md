# Architecture & Design

This document describes the **current** architecture of `extra/uop_investigator` (11 production modules on `tools/uop-investigator-docs`). Historical pass-by-pass notes live in [`test/testextra/uop_investigator/archive/`](../../test/testextra/uop_investigator/archive/README.md).

User guide: [README.md](README.md) · Findings: [FINDINGS.md](FINDINGS.md) · Baselines: [BENCHMARKS.md](../../test/testextra/uop_investigator/BENCHMARKS.md)

## Module map

| Module | Lines | Responsibility |
| --- | ---: | --- |
| `__init__.py` | 390 | UIR helpers (`read_uir`, `render`, `roundtrip`, `validated`, `canonical`), `watch_graph`, `harvest`, `investigate`, compiler workload tracing (`trace`, `example`). |
| `__main__.py` | 289 | Unified CLI parser and entry points for all 10 commands. |
| `domains.py` | 430 | Bounded union-find constraint solver (`Hole`, `Constraints`, `Decisions`), `assignments`, `witnesses`, `synthesize`, parallel `instantiate`, native scalar atom domains, host value pools. |
| `dispatch.py` | 86 | Cross-checked single-root matcher dispatch (`Trace`, `dispatch`, `action`, `Action`, `Record`, `BITWISE`). |
| `search.py` | 550 | Search-space charts (`Axis`, `Chart`, `Space`), contrast index (`contrasts`, `report`), adaptive sampler (`local`, `proposals`), unified scheduler (`search`, `campaign`, `studies`, `run`). |
| `rules.py` | 210 | Structural rule plans (`plan`, `score`, `metrics`), literal sweeps (`explore`), traversal replays (`traversals`), plus backwards-compatible re-exports from `dispatch` and `search`. |
| `vocabulary.py` | 395 | Versioned snapshot storage (`Corpus`), retention (`Curator`), pattern/trace fragment mining (`Miner`, `Vocabulary`), donor fragment transfer (`Fragments`), heuristic relation generator (`correlated`), projection admission (`propose`). |
| `campaign.py` | 140 | Campaign orchestration (`Target`, `targets`, `restore`, `run`, `statistics`, `replay`). |
| `oracle.py` | 136 | Independent bounded integer/Boolean evaluator (`evaluate`, `compare`, `evidence`), ambiguity check, hazard checks (`hazards`, `inadmissible`, `checked`, `certify`). |
| `fuzz.py` | 329 | Device property campaigns (`partition`, `comparisons`, `fill_gaps`), shrinking, `tinyspec.tex` comparison-recipe audit. |
| `viz.py` | 146 | Lazily imported tinygrad Viz adapter: single-root `TrackedPatternMatcher` capture, `Bool return` hook, bytecode conditional-jump tracer (`branches`, `observe`). |

## Data flow

```text
Live UPat + spec_tensor
        │
        ▼
domains.witnesses() / Constraints     ──►  Up to N structural Charts (tied axes)
        │                                          │
        ▼                                          ▼
vocabulary.Miner (out-of-family)      ──►  Axis value domains + correlated() / donor proposals
        │                                          │
        └──────────────────┬───────────────────────┘
                           ▼
             search.search()  [single budget]
             1. replay prior UIR (≤ ¼ budget)
             2. retained prefixes
             3. correlated / donor projections (≤ ¼ budget)
             4. constant-folding controls
             5. fresh adaptive or uniform search
                           │
                           ▼
             dispatch.Trace.dispatch()
             isolated + ordered, each cross-checked against stock pm.rewrite()
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
      oracle.evidence()        vocabulary.Curator
      (independent Python      (keeps contrast pairs,
       eval, ≤ oracle-limit)    atomic JSON snapshot)
              │
              ▼
      report.json  ──►  replay --viz  ──►  viz.py (native tinygrad Viz)
```

## Reserved parameter-slot namespaces

To prevent accidental binding collisions when combining generated parameters, relation probes, and transplanted donor subgraphs, integer `Ops.PARAM` slots are partitioned by range:

| Slot range | Owner | File |
| --- | --- | --- |
| `0..N` | Raw structural synthesis placeholders | `domains.py` (`param`) |
| `10000 + slot*100 + i` | Transplanted donor fragments | `vocabulary.py` (`rename`) |
| `20000 + j` | Correlated relation probes (e.g., wide signed params) | `vocabulary.py` (`correlated`) |
| `300000 + slot*64 + idx` | Fresh bounded interval parameters per chart axis | `domains.py` (`bounded_param`) |

`weakint` variables use distinct names (`v{i}`, `donor{slot}p{i}`, `d{slot}_{lo}_{hi}`) instead of numeric slots.

## Evaluator semantics

Three separate Python interpreters exist intentionally so evaluation stays independent of the tool under test and historical benchmarks stay frozen. They differ in three minor edge policies — recorded here to replace stale claims from older archived docs (notably the pre-consolidation `COVERAGE.md` note claiming `weakint` intermediates were unchecked):

| Policy | `extra/uop_investigator/oracle.py` | `test/.../bench/reference.py` (v1) | `test/.../heldout/verify.py` (v2) |
| --- | --- | --- | --- |
| Default assignment limit | `--oracle-limit` (`4096`) | `256` | `256` |
| `weakint` intermediate bounds | Checked (`dt.min <= v <= dt.max`) | Checked (`dt.min <= v <= dt.max`) | Checked (`dt.min <= v <= dt.max`) |
| Shift count range | `0 <= shift < min(64, bitsize)` | `0 <= shift < min(64, bitsize)` | `0 <= shift < min(64, bitsize)` |
| `MOD` / `TRUNCMOD` on `(smin, -1)` | Returns `0` | Returns `0` | Raises `ArithmeticError` (strict UB) |
| `DIV` / `TRUNCDIV` on `(smin, -1)` | Raises `OverflowError` | Raises `ValueError` | Raises `ArithmeticError` |
| `WHERE` branch evaluation | Short-circuits unselected arm | Short-circuits unselected arm | Evaluates all nodes eagerly (UB in dead arm → `undefined`) |
| Empty `STACK` operand | Raises `ValueError` | Raises `ValueError` | Raises `KeyError` |
| Truncated division helper | Integer `quot()` | Integer `trunc()` | `int(Fraction(a, b))` |
| Undefined assignment handling | Records reason, keeps scanning for mismatches | Marks `undefined`, keeps scanning for mismatches | Returns `undefined` immediately (strict grid) |
| Ambiguous binding check | Rejects as `ambiguous-binding` | Rejects as `ambiguous` | Rejects as `ambiguous` |

## Caching & context invariants

- `render`, `roundtrip`, `parameters`, `bounds`, `cardinality`, `varies`, `supported`, and `topology` use bounded `@lru_cache(4096)` (or `@cache` for dtype domains). Because `UOp` nodes are hash-consed and immutable, those caches are pure with respect to graph structure.
- `_validated()` explicitly keys on `CHECK_OOB.value` because `spec_tensor` bounds checks depend on it.
- Campaign-level `check` memos (`campaign.run`) are scoped to a single `run()` call and never leak examples or rewrite decisions between seeds or processes.

## Known tinygrad internal couplings

These couplings are isolated and cross-checked against uninstrumented execution, but will need updating if tinygrad refactors its internals:

- **`watch_graph()` (`__init__.py`):** Assumes `PatternMatcher.pdict` entries are mutable `[pattern, fn, early_reject]` lists aligned in order with `pm.patterns`.
- **`harvest()` (`__init__.py`):** Monkeypatches `graph_rewrite` on `tinygrad.codegen`, `tinygrad.codegen.compile`, `tinygrad.codegen.prepare`, and `tinygrad.codegen.rangeify` (plus `memory_coalescing`).
- **`viz.py`:** Subclasses `ops.TrackedPatternMatcher` and temporarily patches `ops.active_rewrites` / `ops.match_stats`. Bytecode condition tracing is **tested on CPython 3.11** (the pinned environment); guards for 3.12 (`f_trace_opcodes`) and 3.13 (`TO_BOOL`, hook order) are best-effort. When `VIZ=0` and `--viz` is omitted, `viz.py` is never imported.
- **`fuzz.py`:** `audit()` parses exact recipe lines from `spec/tinyspec.tex` and fails closed (`status="unavailable"`) if the LaTeX changes.

## Design honesty note

While structural construction in `domains.py` is genuinely driven by live `UPat` and `spec_tensor` clauses, **`vocabulary.correlated()` is still a handwritten heuristic library** (dyadic partitions, `EXTENT = 16`, identity/idempotent terms, nested `WHERE` arms, adjacent constant windows). That's why generic fuzzing still misses specialized multi-slot algebraic invariants such as rule 100 (`select/unshifted-clamp`; see [FINDINGS.md](FINDINGS.md)).
