# Manual findings recorded before unsealing

The manual driver imports stock tinygrad and NumPy. It runs outside the investigator. The numerical comparison uses Python integer arithmetic on exactly representable source values. Two logical devices run on one host. The PYTHON and CPU LLVM results agreed. Gathering explicitly on the selected backend avoids an unavailable host Clang path during PYTHON array readback.

## M1. Collective narrowing changes public results

* The 30 ordinary tests per backend passed, including both axes of sharded inputs, nested and nonadjacent reductions, negative axes, empty and singleton dimensions. Integer max over an empty input uses the implementation's identity convention. Public behavior on empty maxima is already discussed in test/null/test_edgecases.py.
* Across the 21 targeted numerical comparisons on each backend, 8 sharded sum or product results differed from exact arithmetic at the default setting. The 21 unsharded results and the 21 sharded results with ALLREDUCE_CAST=0 were correct. Four failures had an explicit int32 result and four an explicit float32 result. Float32 inputs cast to int32 were a negative control. The cases are intentionally selected boundary values.
* Float16 [2048, 1] summed into int32 gives 2048 instead of 2049. Materializing the int32 conversion before summing restores 2049. The product of 41 and 51 gives 2092 instead of 2091. The sum of [2048, 1, -2048, 1] gives 1, while [2048, -2048, 1, 1] gives 2. These are small exact integer computations in int32.
* Two further float32-output tests on each backend produced NaN instead of zero for two positive and two negative 65504s, and 256 instead of 257 for bfloat16 [256, 1]. Both agree locally and with narrowing disabled.
* The captured pre/post graphs show multi_pm changing the payload of ALLREDUCE from int32 to float16 and casting back after the collective. The optimization in tinygrad/codegen/multi.py checks the input dtype of a CAST. It does not restrict the destination dtype. The storage optimization is deliberate, as test/null/test_allreduce.py checks copy dtypes. The public accumulation dtype contract in tinygrad/mixin/reduce.py and exact integer results make this a correctness issue worthy of review. Treat the numerical symptoms as one mechanism.

## M2. Tensor check accepts out-of-range axis counts

The tensor verifier accepts pop=-1 and pop=2 on a rank-one REDUCE. Both shape reads raise ValueError. Counts 0 and 1 work, and the unsupported SUB operator is rejected. This is a difference between structural and shape checks on malformed raw graphs. The public API does not expose pop directly.

## M3. Tensor check accepts a non-collective source

A raw ALLREDUCE with a tuple destination and a single-device source passes tensor verification. UOp.allreduce rejects that source and handle_allreduce declines it. A tuple-source control passes all three. This is an internal precondition question.

## M4. Duplicate-axis handling depends on extent

For sum, product and max on a rank-two tensor, both (0,0) and (-2,0) succeed for first extent 1 and raise a permutation error for first extent 3. UOp._rop drops size-one dimensions before constructing a permutation. This is an input validation inconsistency on duplicate axes with no claim of incorrect results for valid axes.

## Comparison rule

M1 is a public numerical failure. M2 and M3 are raw contract gaps. M4 concerns invalid argument handling. Report each separately. A correct control is useful evidence, but a verifier reference alone cannot discover these discrepancies. No investigator reports were inspected before this record.
