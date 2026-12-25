# Independent manual findings before disclosure

The [stock driver](manual.py) used native scalar UOps and a first-winner scan. It imports no search code. All 49 predictions about the isolated target matched the [record](manual.json). I had read the callback source and knew the search vocabulary. The two generated campaigns remained closed.

There are 13 registration and opcode combinations, seven unconditional after binding and six with both outcomes. For each conditional combination the manual investigation demonstrated a pair in normal order. There are 21 pairs in all. The other seven inputs exercise unconditional controls. Rule 67 preempts 112 on the fixed extent because the quotient is already known to be zero. For 121 a decline still allows 122 to rewrite the graph.

| Target | Manual distinction |
|---|---|
| 102 DIV | Switch the sign of the second divisor. Independently keep the sign positive and cross the int8 product limit with 8 × 15 and 8 × 16. |
| 121 DIV | Switch the sign of the outer divisor with positive and negative inner divisors. Both inner signs work. |
| 122 DIV and MOD | With divisor 4, change offset from 3 to 4. With divisor −4, change offset from −3 to −4. |
| 123 DIV | Reach the nested modulus, exact division, congruence, factor, common divisor and remainder return sites. |
| 123 MOD | Reach constant quotient, nested modulus, congruence (two examples), factor, common divisor and remainder return sites. |

For the secondary comparison after disclosure, replay successful ordered 123 inputs and observe the outer return line on the pinned revision. Count a site as reached when the target replaces the root there, and separately count sites with a one-slot decline partner. There are six distinct sites for each opcode, twelve total. This deliberately coarser measure combines the two MOD examples at line 47. Every manual 123 decline went through line 87. Report any extra paths separately. A line reached is evidence of execution, not logical branch completeness.

The 121 comment says both divisors are positive. Its code only checks the outer sign, and the negative inner case rewrites too. This is a documentation question to investigate separately from guard discovery.
