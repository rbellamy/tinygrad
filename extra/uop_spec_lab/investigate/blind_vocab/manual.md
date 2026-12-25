# Manual record before opening the automated runs

All 16 predictions in the [independent stock examples](manual.py) were correct in isolation and in priority order. Each comparison bound the intended pattern. Rules 33 and 108 always return a replacement after binding. Rules 103, 104, 107 and 109 all admit an ordered pair. The [observations](manual.json) use no catalog or sampled inputs.

Count seven manual distinctions in the subsequent audit. Require the same changed slot criterion as the paired search. For 103 observe the upper and lower sides separately when the shifted constant no longer fits. For 104 require a divisor sign change. For 109 require a negated constant outside the signed range. For 107 attribute the actual decision to the presence of scaled terms, their common factor, and the residual interval. Count the following three contrasts separately.

- One scaled term versus no scaled term.
- Multiple scaled terms with a common factor versus multiple scaled terms without one.
- A common factor greater than one on both sides, with a nonempty residual term whose endpoint ceilings agree on just one side.

The source under review is [symbolic.py](../../../../tinygrad/uop/symbolic.py#L216). A contrast at the registration level can cross several conditions simultaneously. Do not equate such a contrast with clean coverage of each mechanism.

To exercise signed limits in ordinary dispatch, the manual cases use an int8 parameter a in [−80,80]. The expression a + a × (−1) is zero. Independent interval arithmetic gives it bounds [−160,160]. The imprecision keeps the earlier constant folder from winning. Neither the multiplication nor addition actually overflows. The examples move the comparison literal one unit across the int8 boundary. Check generated pairs separately for possible signed overflow. Tensor verification alone cannot establish that all concrete values are defined.
