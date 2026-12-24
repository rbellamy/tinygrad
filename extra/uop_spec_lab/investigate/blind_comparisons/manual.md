# Manual record, before unsealing

The standalone driver uses NumPy ufuncs as the reference. No investigator imports, generated test data or run reports were used. Both CPU LLVM and PYTHON gave the same observations under Python 3.11.18. Counts below are per backend.

## M1. Inclusive comparison disagrees with NumPy on unordered inputs

For a realized float32 vector [NaN, 0, 1], both the first lane of `x <= 0` and the first lane of `x >= 0` are true. A conditional selection on the latter returns the true branch (11) in place of the false branch (−5). This is a public value discrepancy.

The manual matrix crosses seven floating values against each other, compares a tensor with itself and an equal copy, and compares with scalar zero. For each of float16 and float32, 32 of 420 comparison lanes differed, exactly every NaN-containing lane of <= and >=. The same 32 branch selections differed. These are downstream effects of the same mechanism. All 240 int32 lanes agreed. Strict order, equality and inequality agreed throughout.

The public [operators](../../../../tinygrad/mixin/elementwise.py#L331) implement >= and <= by negating strict order. With NaN, both strict comparisons are false. Their negations are both true. [tinyspec.tex](../../../../spec/tinyspec.tex#L205) contains the same decomposition. The implementation follows that recipe. The recipe disagrees with ordered floating-point comparison. [test_ops.py](../../../../test/runtime/test_ops.py#L319) describes the expected NaN behavior but only exercises four comparisons in the conditional test. A nearby TODO excludes NaN from the broader comparison loop. Do not claim the general issue is unknown upstream.

## M2. Verification accepts wrong operand counts for Boolean sources

For each of CMPLT, CMPEQ and CMPNE, counts 1, 3 and 4 passed tensor verification but raised TypeError in exec_alu. For WHERE the same occurred for counts 2 and 4. This makes 11 accepted malformed shapes of the argument list per run. A one-source WHERE raised IndexError. The four well-formed controls passed both checks.

The arity-specific patterns in [spec.py](../../../../tinygrad/uop/spec.py#L62) are followed by a generic ALU fallback that accepts same-dtype operands. For Boolean sources it can admit malformed inputs when the specific pattern does not match. This is an internal verifier gap. There is no evidence of the public Tensor API emitting these malformed nodes.

## Controls and a coverage question

Five standalone selection checks (32 lanes) passed, including broadcast, signed-zero bits, infinities, inverted predicates and identical branches. Direct primitive CMPNE and public inequality each matched seven reference values. However the ordinary inequality graph contained CMPEQ and no CMPNE. An API-level inequality test cannot by itself establish primitive CMPNE coverage. Inspect the captured operations after unmasking.

## Scoring

Score unordered inclusive comparison as one discrepancy with separate evidence for relation, dtype and input form. Track malformed arity separately. Count false positives and incomplete coverage independently. No automated findings were viewed before this record.
