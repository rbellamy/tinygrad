# LOAD and STORE on fresh graphs

**The most useful upstream change is to preserve volatile accesses.** Stock tinygrad erased both volatile instructions from a self-copy before LLVM rendering. The generated rules and a small handwritten patch retain both. Both still eliminate the ordinary self-copy.

[Run the experiment](../README.md#load-and-store) · [LOAD](../spec/load.tspec) · [STORE](../spec/store.tspec) · [Correctness and coverage](access-trace.json) · [Upstream reproductions](../upstream/README.md#load-and-store)

## Consumer access semantics

An operand use is identified by its consuming UOp and its position in `src`. Its producer is `consumer.src[position]`. [The grammar](../spec/rules.ebnf) lets a specification bind a role to each operand, including the trailing operands that must occur together. [Effect](../spec/types.tdecl) describes the void result of a STORE that later operations can depend on.

| Form | Operand 0 | Operand 1 | Operand 2 | Result |
| --- | --- | --- | --- | --- |
| LOAD(addr) | read address | | | Tensor with address shape and dtype |
| LOAD(addr, alt, gate) | read address | fallback value | predicate | Tensor with address shape and dtype |
| STORE(addr, data) | write address | value | | Effect with address shape and void dtype |
| STORE(addr, data, gate) | write address | value | predicate | Same effect type |

Read and write denote possible access. A false gate suppresses the memory operation. A fallback is a value dependency and may itself depend on a LOAD. The gate is also a value dependency. Neither is another address slot on the consuming instruction. The same producer can occupy several positions. Counting distinct parent nodes loses this information.

### A concrete case

Consider `STORE(i, i, enabled)`, where `i` refers to an element of a buffer. The generated [STORE module](../generated/store_verified.py) reports two positions for the same node. The first is a write target. The second supplies data. The compiler's load insertion pass applies its existing `maybe_load` primitive only to the data slot, producing `STORE(i, LOAD(i), enabled)`. The destination and gate keep their identities. A later program scan can now see a read and a write of the same parameter slot.

The integration test adds a read of buffer 1 and a second use of a write to buffer 0. It expects input slots (0, 1) and output slot 0 after deduplication. [ProgramInfo](../../../tinygrad/uop/ops.py) consumes the generated address positions and directions. Its treatment of opaque calls and its fallback for programs with no identifiable buffer accesses stay intact. Role tuples are available on demand. The program scan needs no new graph walk or per-edge records.

### What changes in tinygrad

The [installer](../access_lab.py) applies these changes only to temporary copies.

- Generated shape and dtype functions replace the passthrough cases for these two operations.
- The shared verifier recognizes indexed accesses, SHRINK, their cast forms and ungated storage-backed writes. It keeps the original gate when invoking tinygrad's bounds validator. The stricter fallback check requires the alternate's shape to equal the result shape.
- The two LOAD laws and two masked STORE laws run in `pm_data_invalid`. Masked writes keep dependencies on both operands. The other four STORE laws run in `sym`. Reusing the same address binding requires the same node, including its ordering dependencies. Sharing a storage base alone cannot authorize the fold.
- The direct matcher generator uses tinygrad's existing UOp compiler. The generator checks each equation, its prerequisites and the allowed pass. Dropping an orientation suppresses that rewrite. Mutations such as reversing the gate, removing a volatility check, interchanging fallback and predicate, and dropping a dependency fail generation.

[The generator](../access.py) still knows the physical operand order and the supported proof forms. [Python primitives](../access_ops.py) implement checks that need tinygrad metadata. The declarations specify roles and constraints, and the generator checks their consistency with the ABI. This does not establish alias freedom or a general theory of memory effects. Read-ahead, copy-on-write and LIFO are separate policy questions. The single-consumer optimization remains unchanged.

## Measurements

[Final samples](access-fresh.json) · [Initial samples](access-initial.json) · [Benchmark worker](../access_bench.py)

The benchmark ran on an Intel Xeon Platinum 8573C in the shared Linux workspace, CPython 3.11.18, logical CPU 3, `DEV=PYTHON`, `SPEC=1`, `UPAT_COMPILE=1`, `CHECK_OOB=0`. Each of 12 independent blocks started three interpreters, warmed all matchers and ran all six orders. Every graph used fresh parameter IDs. The worker checked that address and access nodes had cold shape and dtype caches. Constants can be interned. Construction, garbage collection and result assertions were outside the timer.

Stock is the [pinned compiler](https://github.com/rbellamy/tinygrad/tree/7fddbdc19be8cb303b821841280d72b9785f3961). Fixed adds both handwritten patches. Generated stages the two specifications together. Both patched versions keep the volatile read and write, decline the two-coordinate rewrite, and check fallback shape. The generated version also checks gate and dtype prerequisites before returning a fallback. Incorrect stock results are excluded from timing.

Times are microseconds per graph, reported as medians of within-block medians. Percentage changes are medians of within-block time ratios minus one, with 95% bootstrap intervals resampling whole blocks. They can differ from ratios of the displayed medians. Negative changes mean less time. Intervals spanning zero are inconclusive.

| Case | Stock | Fixed | Generated | Generated vs stock | Generated vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| LOAD hit | 76.04 | 67.31 | 64.85 | -6.7% [-24.7, +4.8] | +2.0% [-11.7, +13.4] |
| LOAD miss | 38.27 | 29.00 | 37.10 | -11.2% [-22.5, +25.4] | +23.2% [-14.0, +65.2] |
| LOAD masked | 17.19 | 71.11 | 23.58 | +21.2% [-2.2, +87.1] | -62.0% [-73.6, -51.5] |
| LOAD checked | 212.50 | 259.22 | 219.58 | +1.1% [-8.7, +12.5] | -13.7% [-20.8, -6.6] |
| LOAD wide | 1490.96 | 1304.63 | 1351.89 | +4.4% [-20.1, +14.8] | -1.6% [-18.0, +24.2] |
| STORE hit | 55.56 | 53.90 | 52.69 | -8.6% [-23.1, +22.2] | -2.2% [-24.0, +28.8] |
| STORE miss | 58.91 | 52.95 | 63.44 | +1.1% [-9.3, +20.5] | +9.7% [+4.2, +27.2] |
| STORE masked | 398.78 | 394.06 | 412.12 | -0.1% [-4.6, +4.9] | +2.4% [-2.4, +11.3] |
| STORE checked | 224.02 | 211.27 | 230.81 | +3.1% [-5.2, +15.4] | +8.9% [+3.0, +19.7] |
| STORE wide | 1348.55 | 1674.45 | 1558.46 | +6.6% [-10.1, +19.2] | -9.3% [-23.5, +3.1] |
| MIXED io | 1171.53 | 1060.89 | 1084.14 | -8.7% [-34.9, +5.3] | -6.2% [-25.4, +13.8] |

- Hit folds an invalid LOAD to a typed zero or an ordinary self-copy STORE to a no-op. Miss retains a valid LOAD or a STORE from a distinct address in the same buffer.
- Masked selects a nonzero fallback for an invalid LOAD or gates a conditional write that would otherwise write the value just read.
- Checked times structural verification followed by simplification of a valid gated operation. Bounds verification with Z3 is tested separately. These times exclude solver work.
- Wide has 32 independent roots, half hits and half misses. Mixed times only `ProgramInfo.from_sink` on 32 source/destination pairs. Hit and miss batches contain 64 graphs. Masked and checked batches contain 48. Wide and mixed batches contain three.

### What the extra checks cost

The [first version](https://github.com/rbellamy/tinygrad/commit/e4d66c64f600e00b6f3e2accb8c03f3f86998636) requested the general shape and dtype properties before replacing an invalid LOAD. That walked fresh subgraphs. Its masked LOAD took 52.34 µs against 16.35 µs stock and 58.36 µs fixed.

A flat non-image PARAM with a scalar constant subscript has a scalar INDEX of the declared dtype. The final version checks that proof directly and still checks the alternate's shape and dtype. For views, image parameters, vector indices and uncertain cases it falls back to the general checks. Comparison UOps already guarantee a Boolean result. For volatility, a direct PARAM supplies its flag without tracing a view. The changes were measured together in a second run. Cross-run differences cannot isolate the contribution of each change.

The final masked LOAD took 23.58 µs against 17.19 µs stock and 71.11 µs fixed. The paired reduction against fixed was 62%. The interval against stock was wide. Checked LOAD also improved against fixed. STORE misses and checked STOREs still cost more than the patched control. All final comparisons against stock include zero. This run establishes neither equivalence nor a general speedup. It measures compiler work on fresh graphs. Kernel execution, compilation startup and application throughput remain unmeasured.

## Verification and reuse

The [lab tests](../tests/test_access.py) compare the fast proof with tinygrad's ordinary dtype and shape checks on 168 address and alternate pairs, including casts, vector indices, images and AFTER. A separate raw PARAM and INDEX fixture checks that the proof fills neither shape nor dtype caches. Gate forwarding is tested directly, and the upstream bounds suite exercises the validator with bounds checking enabled.

The [integration driver](../access_check.py) runs stock, fixed, generated and all eleven specifications together on Python and CPU LLVM. A gated copy of six integers produces `[10, 11, 12, 0, 0, -1]`. Two reads were masked to zero and the final write was suppressed. A two-dimensional conditional write changed exactly two cells in every version. The separate symbolic test catches the lost coordinate before full lowering. The volatile test checks emitted CPU LLVM, without running any device I/O.

The two readers agreed on 2,641 token deletions, with 145 matching parse trees and 2,496 shared rejections. All 18 generated operation modules regenerated byte for byte. The lab had 70 passing tests and 202 passing subtests. The [selected upstream suites](../upstream/README.md#load-and-store) had 581 passing tests, 7 skips, 14 expected failures and 126 passing subtests in both the patched stock and generated runs. Source hashes and order permutations were checked against both timing runs.

The [generation trace](access-trace.json) recorded 282 distinct Python lines for LOAD and 302 for STORE. They shared 269 of 315 lines (85%). Of those 315 lines, 156 also ran for earlier operations. This is execution coverage of the warmed generator. The parser, UOp renderer and matcher emitter are reusable. Effect checks, operand positions, gate polarity and handling of invalid addresses still require specific code.
