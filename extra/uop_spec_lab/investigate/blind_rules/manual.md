# Manual record before opening the generated results

[Source](../../../../tinygrad/uop/symbolic.py) and [42 independent probes](manual.py) using stock scalar UOps, the target alone, the full matcher and a scan for the first replacing registration. No generated input or recorded matcher result was used. [Raw observations](manual.json) preserve all predictions. The same investigator knows the structural templates and wrote the generator.

All 42 inputs pass the tensor verifier. Thirteen fail to bind, five bind without an isolated replacement, seven replace in isolation but lose priority, and 17 win. All 14 targets have both an ordered hit and an ordered miss. Of 42 predictions about the pair of outcomes, 41 are right. I predicted that 128 and 129 would fail the signed width check in all three two-stage rules. XOR combines them to 1, which fits. OR gives 129 and AND gives 128, which fail. These are verifier-accepted IR probes with out-of-range bare literals, without any claim about public Tensor reachability.

The manual distinctions to compare are

- Both shift directions, separate occurrences of one binding, Boolean literals, subtree changes, 32-bit half unpacking, Boolean absorption and complement.
- For a shift of three, mask −8 can only clear discarded bits. Mask −9 clears a retained bit. Mask 7 also fails. At shift zero a matching mask of −1 loses to the zero-shift rule.
- Earlier rules win on OR false, Boolean AND false, zero as the outer constant of all three chains, and identical AND operands. The earlier winner indices are 15, 24, 15/15/36 and 27 respectively.
- A broad Boolean AND can accept independent predicates without changing them. It can discard a duplicate, and a tighter bound can simplify a weaker bound on the same variable. Deduplication alone cannot establish coverage of that last behavior.
