# Can UPat generate examples that trigger a specific rewrite?

**All 236 predicted negatives avoided the target. Of 282 predicted positives, 172 triggered the target in normal root dispatch (61.0%).** The blind generator reached an ordered win and a same-opcode miss for 13 of 14 rules. It overlooked one guard boundary, masked right shift. A separate feedback search reached the last rule.

[Protocol](protocol.md) · [Generator and recorder](../rules.py) · [Predictions](frozen/plan.json) · [Compiled](frozen/mode1.json) · [Interpreted](frozen/mode0.json) · [Manual comparison](manual.md) · [Scoring tests](test_rule_evidence.py)

## What we measured

The family includes every registration in [sym](../../../../tinygrad/uop/symbolic.py) whose root set is wholly contained in AND, OR, XOR, SHL and SHR. All 138 registrations participate in the ordered test. Indices are zero-based on the [pinned fork](https://github.com/rbellamy/tinygrad/commit/7c9795785753af57f778c4aa66b2d4fd1a04f532).

One investigator saw the UPat structures, chose the input domain and knew prior compiler work. We [committed predictions](https://github.com/rbellamy/tinygrad/commit/37a1b2423aba26a48cd09229a12cd45cae55b08a) before measuring any targets. We [sealed both modes](https://github.com/rbellamy/tinygrad/commit/b0e4e421508b527fbd4a330bf9c37d5a864814f5) before the callback audit and [recorded the independent probes](https://github.com/rbellamy/tinygrad/commit/370a59f5d9b2e5b371d51cceb15861d8e2fc1439) before reading the generated results. This controls hindsight within one investigation. The search and graph traversals below came after disclosure.

Construction uses native pattern fields, shared names, selected operand permutations and small literal profiles. Negative mutations change one occurrence. Each graph passes the tensor verifier and round-trips through UIR by object identity. The generator uses no target matcher or callback as an oracle. It removed 322 repeated derivations within rules. There were no conflicting labels, inadmissible inputs, missing registrations or execution errors in this family. The 518 rule-input pairs represent 497 distinct graphs. Compiled and interpreted results are [byte-identical](frozen/manifest.json) under Python 3.11.18.

| Question about the target | Yes among 282 predicted hits | No among 282 predicted hits | Yes among 236 predicted misses | No among 236 predicted misses |
|---|---:|---:|---:|---:|
| Did UPat bind? | 282 | 0 | 0 | 236 |
| Did it replace the root in isolation? | 232 | 50 | 0 | 236 |
| Did it win ordered dispatch? | 172 | 110 | 0 | 236 |

The 110 missed predictions split into 50 isolated declines and 60 isolated successes preempted by earlier registrations. This partition checks isolation first. Of the 50 declines, 13 were also bypassed in normal order. The target callback ran on 209 inputs in order, winning 172 and declining 37. Alone, 299 possible bindings produced 283 callback calls on 282 inputs. A non-None return stops alternate bindings. Returning the original object allows the matcher to continue to the next rule. The recorder checks the stock replacement by identity in both settings.

Of 236 negatives, 203 kept the original opcode. They substituted a parameter for a required constant (86), inserted a cast (44), replaced a nested operator (40), changed a literal (22), broke a shared binding (10) or changed dtype (1). The other 33 changed the root opcode. A different rule won on 89 negatives. **The blind generator predicted zero guard declines intentionally.** Its clean negative score is specific to structural mutations.

## Per-rule evidence

“Binds” equals the number of predicted hits. “Miss” counts predicted negatives, including root controls. “Decline” counts no replacement in isolation after binding. “Earlier” counts only isolated successes that lost. “Wins” counts ordered replacements on the original input in one dispatch. The last column is a separate post-disclosure replay on the original node after processing children.

| Rule | Pattern | Binds | Miss | Decline | Earlier | Wins | Children first |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | Shift by zero | 12 | 19 | 0 | 0 | 12 | 12 |
| 21 | Repeated weak integer XOR | 4 | 5 | 0 | 0 | 4 | 2 |
| 24 | Boolean AND constant | 5 | 3 | 0 | 0 | 5 | 5 |
| 25 | Boolean OR constant | 5 | 3 | 0 | 2 | 3 | 3 |
| 35 | XOR self | 8 | 8 | 0 | 0 | 8 | 8 |
| 36 | AND zero | 16 | 24 | 0 | 4 | 12 | 12 |
| 37 | Mask then right shift | 47 | 26 | 47 | 0 | 0 | 0 |
| 47 | Combine XOR constants | 56 | 36 | 0 | 15 | 41 | 26 |
| 48 | Combine OR constants | 56 | 36 | 0 | 17 | 39 | 25 |
| 49 | Combine AND constants | 56 | 36 | 0 | 17 | 39 | 25 |
| 64 | Unpack high half | 4 | 18 | 0 | 0 | 4 | 2 |
| 80 | Boolean absorption | 4 | 11 | 0 | 2 | 2 | 2 |
| 81 | Boolean complement | 4 | 9 | 0 | 2 | 2 | 2 |
| 125 | Simplify Boolean AND | 5 | 2 | 3 | 1 | 1 | 1 |
| **Total** | | **282** | **236** | **50** | **60** | **172** | **125** |

## What each investigation found

The [manual audit](manual.json) reached both ordered outcomes for 14 rules with 42 cases. It predicted 41 pairs of isolated and ordered outcomes correctly. The miss was XOR on two out-of-range literals whose combined value fits in int8. The manual work distinguished a valid high-bit mask, signed width failures on OR and AND, and redundant inequality bounds. The blind tool missed each of those. It reached rule 125 through duplicate elimination alone.

The generator found priority interactions absent from the manual probes. For instance, constant wildcard substitutions let the earlier Boolean constant rules win over absorption and complement. In the XOR chain, cancellation rule 21 beat rule 47 three times. The tool also isolated 44 cast near misses. These observations diagnose coverage. They establish no compiler defect or runtime speedup.

## After disclosure

**Search for matching negatives.** The [feedback search](pairs.json) varies one bare data literal at a time around zero, powers of two and signed width boundaries. It keeps shift counts fixed and requires that ordered dispatch actually call the target on both sides. The budget was 64 attempts per rule. There were 364 attempts including 20 cached, with 128 structural misses, one skipped callback, 29 declines and 186 replacements among the new probes. Rules 37, 47 and 48 yielded opposite decisions on adjacent literals.

For int32 and a one-bit shift, the [mask guard](../../../../tinygrad/uop/symbolic.py#L151) accepts `(x & -2) >> 1` because the cleared bit is discarded. It declines `(x & -3) >> 1` because bit 1 survives the shift. At `x = 2`, the second expression gives 0 while `x >> 1` gives 1. This pair raises cumulative ordered wins to **14 of 14 rules**. The 47 and 48 pairs cross the signed int32 boundary using verifier-accepted bare constants. Public Tensor reachability is untested. The single-literal search missed rule 49's signed rejection. In the manual case, both operands carried a bit outside the positive int8 range.

**Replay through the graph.** The [fixed-point results](graphs.json) record case indices for the target at the original node and anywhere during rewriting. The private recorder's final UOp matched uninstrumented graph rewriting on every input in both orders. Counts below are cases with at least one firing.

| Traversal | Original node | Anywhere | Predicted root negatives with a later or nested hit |
|---|---:|---:|---:|
| Root first, bottom_up=True | 172 | 191 | 19 |
| Children first, bottom_up=False | 125 | 152 | 13 |

For rule 47, case 0, reducing `x ^ 0` first removes the chain in `(x ^ 0) ^ 1`. Conversely, rule 16, case 2, starts with a cast around the zero shift count. A later graph state exposes a bare zero and the target fires. A negative claim therefore needs a node and a point in the rewrite sequence.

## Reproduce

Run from the fork root. The default family is the one above. For a smaller run use `--rule 37` during planning, or select a matcher and root subset with `--stage simple --ops XOR AND`. For a native Python matcher, call `plan(pm, indices)` then `score(pm, inputs)`. Use pure context-free rewrites because the recorder replays them for parity. The builder supports a bounded scalar ALU and CAST subset. Alternatives, variadic sources and unsupported constructions are reported in generation counts. A missing example does not demonstrate unreachability.

```bash
export PYTHONPATH="$PWD" SPEC=1 CHECK_OOB=0 PYTHONHASHSEED=0 PARALLEL=0
study=extra/uop_spec_lab/investigate/blind_rules
runner=extra.uop_spec_lab.investigate.rules
tmp=$(mktemp -d)
python3.11 -m "$runner" --plan "$tmp/plan.json"
cmp "$tmp/plan.json" "$study/frozen/plan.json"
for mode in 0 1; do
  UPAT_COMPILE=$mode python3.11 -m "$runner" --replay "$tmp/plan.json" \
    --save "$tmp/mode$mode.json" --explore "$tmp/pairs.json" --graphs "$tmp/graphs.json"
  cmp "$tmp/mode$mode.json" "$study/frozen/mode$mode.json"
  cmp "$tmp/pairs.json" "$study/pairs.json"
  cmp "$tmp/graphs.json" "$study/graphs.json"
done
python3.11 -m pytest -q extra/uop_spec_lab/tests/test_rules.py "$study"
```

Join `inputs[rule].cases[n]` in the plan to `results[rule][n]` in a mode file. The two-element entries in `calls` record registration and return type. The graph lists use the same zero-based case indices. These are symbolic matcher experiments on small verified graphs. They do not cover every guard branch, prove semantic equivalence or measure production compiler performance.
