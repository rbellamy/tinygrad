# How much of the lab does tinygrad already implement?

The verified path can use stock UPat for all 13 operations and all 26 oriented laws. It can also delegate 17 property computations. Keep the checks for cases that tinygrad treats differently, especially uncertain symbolic shapes, byte layout, memory effects and synchronization.

Compared with [the AFTER/BARRIER snapshot](https://github.com/rbellamy/tinygrad/commit/f3299e2f529f5a2a2b496767d75b6d066aff2990) on CPython 3.11.18. The experiment changes the lab under `extra/`. It installs generated code into disposable copies of the package. Stock `tinygrad/`, `spec/tinyspec.tex`, the 13 operation contracts, imports and grammars remain unchanged.

## What actually got smaller?

The strongest result is a smaller staged package. A maintainer still has to understand most of the generator.

| Physical Python lines | Before | After | Change |
|---|---:|---:|---:|
| Reader and vocabulary | 315 | 315 | 0 |
| Generator, proof logic and family emitters | 1,679 | 1,628 | −51 |
| Staging and integration code | 782 | 687 | −95 |
| Runtime helpers | 180 | 175 | −5 |
| Consumer experiments, three helper modules | 137 | 137 | 0 |
| **Handwritten implementation subtotal** | **3,093** | **2,942** | **−151** |
| Small equation experiment | 0 | 37 | +37 |
| Other experiment scripts and controls | 4,182 | 4,186 | +4 |
| Tests | 1,826 | 1,942 | +116 |
| **All handwritten Python** | **9,101** | **9,107** | **+6** |
| 13 verified modules | 1,539 | 1,003 | −536 |
| Seven comparison outputs and two generated parser tables | 761 | 761 | 0 |
| **All lab Python** | **11,401** | **10,871** | **−530** |

Counting all physical lines includes comments, blanks and Python templates in the generators. Counting nonblank lines excluding full-line comments yields 2,692 → 2,557 for the handwritten implementation and 1,158 → 745 for the verified modules. The 470 specification lines, saved diffs, results, upstream patches and documentation are separate. Removing old measurements would inflate the apparent reduction.

The implementation subtotal counts `grammar` and `vocabulary` for the frontend, `generate verification typed variadic conversions access ordering` for emission, `composition incremental reuse integrate` and six `*_lab` installers for staging, three `*_ops` helpers, and `consumer consumer_delta consumer_reuse`. The optional seed is measured separately.

### What an installed compiler pays

I staged the five movement ops with composition enabled, then installed lanes, casts, access and ordering together. The comparison counts Python source in this temporary package against the same stock checkout. The timing scripts and the generator stay outside it.

| Effect of staging | Before | After |
|---|---:|---:|
| Existing files edited | 7 | 6 |
| Added modules, including three helpers | 16 | 16 |
| Lines in those modules | 1,719 | 1,178 |
| Net line change inside existing files | −17 | −52 |
| **Net added lines above stock** | **1,702** | **1,126** |

That saves 576 lines, or 33.8% of the previous addition. The remaining 1,126 lines buy a mixture of checks, experiments and duplicated behavior. These counts establish neither a runtime speedup nor a net reduction in upstream maintenance.

## Delegation by operation

| Operations | Stock machinery used | Distinct work retained in the lab |
|---|---|---|
| RESHAPE, EXPAND | UPat, dtype passthrough, shape operands, native shape algebra | Three-valued obligations, proof identity and propagation, prefix composition |
| PERMUTE | UPat and native view representation | Constant axes, bijection proof, composed order |
| PAD, SHRINK | UPat and native shape operands | Rank, offsets, nonnegative extents, containment and independent value oracles |
| STACK, INDEX | Native shape and dtype, including image access and promotion | Safe rebuild, bounds, weak-lane promotion and avoiding unsafe folds |
| CAST, BITCAST | Native dtype and CAST shape | Committed intermediate rounding, legal intermediate widths and concrete BITCAST layout |
| LOAD, STORE | Native shape and dtype | Operand access roles, masks, fallback compatibility, volatile access and dependency preservation |
| AFTER, BARRIER | Native shape, dtype and ended ranges | Dependency boundaries, call results, workgroup rendezvous and system fences |

The generated modules lose 13 private predicate classes, 13 node helpers, 13 binding helpers and 39 lowering functions. The removed inference entry points are eight dtype functions, seven shape functions and two ended-range functions. Lab callers that previously used those helpers should inspect the UOp directly. A comparison of Python syntax trees found identical bodies for all 82 remaining top-level non-adapter functions, including the 26 rewrite callbacks. This checks the callbacks independently of the changed matching code. The tests exercise actual dispatch.

### One representative rewrite

[RESHAPE](../spec/reshape.tspec) still declares the validity of both views and their composition. The [generated matcher](../generated/reshape_transitive_verified.py) now amounts to the following pattern, shown with short local names.

```python
inner = UPat(Ops.RESHAPE, src=(UPat(name="v_x"), UPat()), name="inner1")
pattern_compose = UPat(Ops.RESHAPE, src=(inner, UPat(name="v_b")), name="root")
```

The callback still checks the proven chain and node identities before publishing facts. An unknown proof declines the rewrite. The matcher compiler handles arity, capture, early rejection, dispatch and code emission. The old direct UOp backend remains an explicit historical control for RESHAPE and EXPAND. Only that control needs the private matcher adapter. The verified package leaves [upat.py](../../../tinygrad/uop/upat.py) byte-identical to stock.

## How small can the bootstrap be?

**Native matcher.** Zero additional matcher bootstrap code. Tinygrad has a handwritten [UPat interpreter](../../../tinygrad/uop/ops.py). The [pattern compiler](../../../tinygrad/uop/upat.py) represents matching logic as UOps. Its processing and rendering matchers set `compiled=False`, so the interpreter can run them before the first generated matcher exists.

**Selected algebraic equations.** [seed.py](../seed.py) is 37 physical lines, 29 excluding blanks and full-line comments. It needs Python's expression parser and stock tinygrad. It admits only named operands and calls of the expected ALU arity. It never evaluates the source. The [test fixture](../tests/test_seed.py) isolates two existing decomposition rows in [tinyspec.tex](../../../spec/tinyspec.tex) and strips their presentation markup. The fixture and capability gates are outside the 37-line kernel.

```python
sub = selection(Ops.SUB, "Add(A, Neg(B))")
mac = selection(Ops.MULACC, "Add(Mul(A, B), C)")
```

The equation builds the recognition side through `UPat.alu`. Python supplies a small callback that builds the result through `UOp.alu`. A, B and C specify operand positions. Stock tinygrad supplies commutative matching. The caller must separately authorize the reverse direction, including the NEG plus SUB capability gate. A mathematical decomposition alone cannot authorize changes in rounding or exceptional behavior. The prototype tests structural selection, has no proof system and is independent of the verified backend. It is currently more code than the two handwritten rules.

**Complete verified generation.** The existing 29-line generated metaparser table is the sole pre-generated input. Stock Python still needs the 228-line reader and the 23-line metagrammar for self-hosting. The reader rebuilds the metaparser twice and checks stability. It then compiles the 57-line rules grammar. The full [cold build](../tests/test_reduction.py) used nine handwritten modules totaling 1,943 lines, 470 lines of grammar, declarations and contracts, that 29-line seed, and stock tinygrad. It needed no prior operation modules, generated rules parser, installer, benchmark, external parser package or site packages. It regenerated both tables and all 13 verified modules byte for byte. This is a demonstrated sufficient set. Further pruning is possible.

## What this establishes for development

For a new operation in an existing family, first determine which behavior follows from membership in a native group. The unary test covers TRUNC and RECIP without adding either name to a generator dispatch table. Returning `False` on wrong arity and `None` otherwise lets stock dtype checks continue. A change to an existing equation can change recognition without teaching the generator another operation. A genuinely new primitive still requires an enum entry and any missing semantics, gradient, lowering and target support.

I would retain a declarative rule where it removes repeated decisions or detects a plausible incorrect implementation. A useful next admission test is to replay a real primitive addition with the generator frozen, counting total authored edits and missed obligations on both paths. The current lab still hard-codes recognized contract families and duplicates some of the accepted equations in their emitters. A future family that needs parallel edits there has failed that test.

## Evidence and reproduction

The suite passed 85 tests and 260 subtests. The clean build and five joint workload groups ran with the original matcher compiler. The movement, lane, conversion, memory and ordering workers produced identical JSON with `UPAT_COMPILE=0` and `1` on the Python device. Seven integration checks passed on Python and CPU LLVM. Ordering also checks PTX and AMD LLVM rendering offline. No GPU was executed. The historical reader and the current reader agreed on 3,146 single-token deletions, including 180 accepted mutations. All 20 operation outputs reproduced. The equation test compares ten graphs, eight capability subsets and two dtypes in each matcher mode, including misses. This yields 160 comparisons per mode.

Run from the repository root with the existing Python 3.11 test environment, Git history and CPU LLVM.

```bash
export PYTHONPATH="$PWD" DEV=PYTHON SPEC=1 UPAT_COMPILE=1 PYTHONDONTWRITEBYTECODE=1 CHECK_OOB=0 OPENBLAS_NUM_THREADS=1
LAB=extra/uop_spec_lab
python3.11 -B -S "$LAB/grammar.py" --check
python3.11 -B -S "$LAB/compare_frontends.py"
python3.11 -m pytest -q -n12 "$LAB/tests"
python3.11 "$LAB/strategy_check.py" . --verification --cpu
for name in expand windows lanes casts access ordering
do
  python3.11 "$LAB/${name}_check.py" . --save "/tmp/${name}-reduced.json"
done
```
