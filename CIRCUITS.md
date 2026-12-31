# Learning to compose reusable SOP Lang circuits in vsaLLM

[Română](CIRCUITS.ro.md) · Architecture proposal for review · 31 December 2026

**Recommendation. Use the same vsaLLM policy at each level.** Ask it which circuit can produce the requested result here, then where that circuit should obtain its arguments. A function is a SOP Lang circuit with an input signature and a result. The parent can select a previously defined function as a single unit. Its implementation remains available for inspection, verification and revision.

This is a design proposal. V6c has no such interface. Design review precedes implementation, experiments and training. The [cognitive loop](COGNITIVE-ARCHITECTURE.md) stays in place.

## 1. A worked conversation

> For me, a valuable customer has placed at least three orders and spent over €1,000. How many valuable customers do I have in Romania?

Assume the session already contains the following data. Missing evidence needs an explicit outcome.

| Customer | Country | Orders | Spending |
|---|---|---:|---:|
| Ana | Romania | 3 | €1,200 |
| Dan | Romania | 4 | €1,000 |
| Irina | France | 4 | €2,200 |
| Paul | Romania | 2 | €2,500 |
| Vera | Romania | 5 | €2,400 |

**Top down.** Decision selects a general counting circuit from knowledgeBase. It binds customers to the collection input. The second input requires a predicate over one customer. The model opens a local definition, selects conjunction and needs two predicates. One checks country equality. The other comes from the visitor's definition. The policy chooses the two comparisons, their operands and their different boundaries.

**Bottom up.** As each definition becomes complete and valid, the parent can use it through a typed reference. A user can also define a function before asking any question. The order of construction can alternate between goals and available definitions. A shared child makes the plan a graph.

The following is explanatory pseudocode. It does not introduce a second wire format or customer-specific operators.

```text
valuableRule(minimumOrders, threshold) =
    customer ↦ customer.orders >= minimumOrders AND customer.spending > threshold

selectionRule(country, minimumOrders, threshold) =
    customer ↦ customer.country = country AND valuableRule(minimumOrders, threshold)(customer)

report(customers, country, minimumOrders, threshold) =
    countWhere(customers, selectionRule(country, minimumOrders, threshold))
```

The interpreter validates dependencies, starts at the selected root and evaluates the needed expressions on demand. Values flow back to callers. Preserve lazy branches. The result is **two, Ana and Vera**. The same predicate applies to each element without a new neural decision per customer. Real execution cost still depends on the input.

| Follow-up from the original run | Expected change | Outcome |
|---|---|---|
| Try a €2,000 threshold. | Change one call argument. | Vera only. |
| What about a minimum of two orders? | Change the other numeric parameter. | Ana, Paul and Vera. |
| How much did they spend together? | Reuse the predicate and sum the selected amounts. | €3,600. |
| Why did you exclude Dan? | Read the original evidence and comparison. | €1,000 equals the excluded boundary. |
| From now on include the exact threshold. | Replace one comparison and explicitly save the revised definition in the session. | Dan joins. The earlier explanation survives. |
| I paid €12 for a taxi. How many valuable customers did I have in Romania? | Leave all parameters alone. | Two. |

In dialogue, “And yours?” after a question about names preserves the property and changes the participant. A direct session read is sufficient. “May I call you Robo?” is a proposal with participants. Its acceptance and any write are separate decisions.

## 2. How a previously unseen function becomes selectable

Keep the action vocabulary stable. A definition is a **candidate argument** of a generic action. Do not allocate one output class per function. A definition created during a conversation can become available immediately, while learning to choose definitions by meaning still requires training.

| Record | Contents | Lifetime |
|---|---|---|
| Definition | Scoped parameter identities, types, units, result, body, dependencies, sourced meaning and version | Local draft in workingMemory. Explicitly saved version in sessionState. Independently reviewed reusable definitions in knowledgeBase. |
| Call | Exact definition version and explicit parameter-to-argument edges | New invocation for different inputs. Distinct call sites can share one definition. |
| Run | Call, input snapshot or immutable input versions, result or diagnostic and supporting evidence | Immutable history. Retain enough evidence to explain a prior result after correction. |

Retrieval supplies a compact description of each candidate, including its rule, parameter roles, conditions and source. Include newly constructed functions in the current workingMemory. Expose the body on demand for inspection or repair. Two customer predicates can have identical input and output types and opposite meanings. Shuffle identities and order during training. Train against same-signature distractors and unseen definitions. A compact address alone cannot carry this information.

The binding for a named predicate and the values used by default must be distinguishable. In this example the visitor supplied 3 and €1,000. Both remain traceable in the original invocation. Storing a reusable parameterized definition must preserve that initial application when a later utterance refers to the original rule.

## 3. A small interface for arbitrary composition

These are proposed semantics. Wire names and schemas remain undecided.

| Action | Learned decision | Deterministic result |
|---|---|---|
| `use` | Choose a destination in the plan and an existing circuit. | A call site with separately addressable inputs for that signature. |
| `define` | Choose where a new function is needed and its requested output. | A scoped draft with a body to construct using the same actions. |
| ↳ `param` | Declare each formal parameter's type and role source, as part of definition. | A distinct formal reference scoped to this draft. Repeat as needed. |
| `bind` | Select a specific input and a source such as a formal parameter, value, result or function. | A validated edge or a localized diagnostic. |
| `run` | Select a completed invocation to evaluate. | Typed result, missing evidence or execution error. |

### Predict a call with its arguments

The first draft needed eleven steps just to specify part of this report if each edge was predicted separately. **The intended prediction unit is a call including its bindings.** The four actions describe semantics. A `use` or `define` can include explicit bindings, and `bind` can complete a deferred input later.

After choosing a circuit, reuse one learned binding function across its formal parameters. Condition each query on the selected definition, parameter description, current goal and accessible sources. Predict an explicit source reference or a request to construct a subgoal. Score independent parameter queries in parallel when possible. This keeps the number of learned output classes independent of a new definition's arity. Current tool domains alone cannot express this.

Use higher-order circuits as general building blocks. For example `compareBy` takes a field projection, a comparison and a reference value and returns a predicate on an object. `both` takes two predicates and returns their conjunction. These can be defined once as domain-independent circuits.

```text
A = compareBy(orders, >=, minimumOrders)
B = compareBy(spending, >, threshold)
V = both(A, B)
R = compareBy(country, =, requestedCountry)
C = both(V, R)
N = countWhere(customers, C)
```

Each line shows an expression. The model chooses the circuit and the binding for each role. It also chooses which values to parameterize, the original arguments 3 and €1,000, the link from V to the visitor's definition, and when to run. V here is the unary predicate inside the enclosing scope of the valuable rule. The six lines are not a measured decision count.

With an existing valuable definition, the first three expressions are replaced by a reference with the selected bindings. With “over the average for all customers”, the comparison operand becomes a new subgoal. Construct only the missing part. Link each comparison to its source span. To change “over” to “at least”, select that source and the replacement. Ambiguous targets require a decision.

A single visible candidate may be wrong because Retrieval missed an alternative. Never force selection or execution based on candidate count or plan completeness. The interpreter may follow a previously selected edge, check a signature or return a diagnostic. No hand-built clause compiler chooses a predicate, emits the plan or converts words to tool calls.

Report forward passes, circuit choices, argument choices and deterministic work separately. Bundling choices can reduce exposure to sequential errors while making each prediction harder.

`bind` passes the chosen reference itself, including a definition when its full signature matches. `use` always creates an invocation whose result fills the destination. Its result may itself be a function. `run` requests evaluation. Distinguish a declared formal parameter, a missing real-world value and an unfilled planning slot. Every argument edge names the exact parameter and source. Preserve order for same-type operands. Reusable definitions are closed over declared parameters, constants and explicitly referenced definitions. A returned function binds the exact versions of its arguments. No free references to a different call frame or automatic promotion of a captured value into a parameter. Enforce lexical scope and type and unit compatibility. Reject accidental dependency cycles. Explicit recursive calls require defined call semantics and resource accounting.

The collection operation passes the current customer to a unary predicate. In a second report, `selectionRule(France, 3, €2000)` returns a new predicate for the same general rule. Summing spending for qualifying customers gives €2,200. Its inputs do not reference the first report's stack.

A complete definition becomes a local candidate mechanically. Executing it still requires Decision to select a run. Once Decision selects a definition for inspection, Retrieval exposes its body in workingMemory. Revising a binding copies the affected path to the root. Replacing an operator requires explicit operands, even when the old operands would fit. Preserve prior runs. Saving a new definition through a session write, using the new version in a report and running that report are separate, policy-selected effects. A check is an execution with public examples and a typed comparison. Hidden inputs remain entirely outside Decision.

The four actions describe semantics, not a promise of four network passes. Support a compact call with explicit bindings selected together where possible. Longer signatures can use repeated parameter and source selections. A draft can declare its parameters incrementally. Count all predictions and forward passes. Reject the design if the policy has to replay the entire definition of a known function to use it.

## 4. Responsibilities in the cognitive loop

Reading preserves syntax and source links from soplang-nlu. Retrieval supplies evidence and candidate definitions. Deduction exposes applicable conditions, contradictions and missing information. False and unknown remain distinct. An eligible customer with unknown spending makes an exact total uncertain.

Decision owns the choice of goal, subgoal, circuit, arguments, execution, retry, clarification, rendering and STOP. At each level show the original request, relevant clause, parent expectation, accessible parameters, current bindings, alternatives, remaining gaps and most recent diagnostic. The runtime maintains the dependency links and restores the caller's state upon return. The policy can resume a sibling or revise its parent. No other planner selects the decomposition.

Execution can evaluate nested pure circuits and deterministic primitives. It has no implicit session writes, external I/O, native code execution or further discretionary tool selection. Each persistent effect needs an explicit policy-selected action naming its subject and content. Update records the authorized effects and preserves the history of invocations. Private definitions stay local. The shared library accepts only independently reviewed, sourced definitions.

## 5. What the current implementation supports

- `src/vsa/contract.mjs` and `src/vsa/calls.mjs` already let Decision point to typed wires. Tool argument slots and class masks are fixed when the menu is built. Represent variable signatures with explicit parameter references. Validate each binding against the chosen call or draft rather than trusting a broad slot mask.
- `src/vsa/encoder.mjs` and `src/vsa/words.mjs` currently encode addresses and structural features. The lexical path is specific to `vm.value`. Link sourced meaning and role evidence to the selectable reference and verify it reaches the candidate representation. A description stored only in a tool payload is invisible to Decision.
- `src/cognitive/loop.mjs` already appends outcomes between choices. Turn newly bound parameters and definitions into selectable outcomes and refresh the local selection context. Keep identities stable across focus changes, training replay and browser execution. The current missing-slot stop cannot serve as learned repair.
- The historic `exp/jsminibrain@a189800` worktree provides pure expression graphs, typed parameters, helper calls, collection operations, limited lexical capture, SOP Lang serialization and a direct interpreter. Reuse those semantics. General nested scopes, callable session definitions, historical versions and model-directed decomposition need explicit design. Keep the old editor, JavaScript export, native runner and separate weights outside inference.
- Review 22 identified remaining broad story writes after a single selected fact. Resolve them before allowing mixed persistent and hypothetical operations. A trial calculation must never establish a session fact.

## 6. One model or several?

1. **Start with the shared vsaLLM.** Use the same weights and decision vocabulary for parent goals and child definitions. Change the visible focus. The executor handles mechanical bookkeeping.
2. If the right definition is consistently selected but the wrong arguments are bound, condition the argument predictions on the selected definition and its formal parameters. Compare specialized outputs over a shared representation before splitting the policy.
3. Consider a learned constructor only if supplied correct subgoals, accessible evidence and a sufficient interface still leave a clear local construction failure. Conversely, success under supplied subgoals and failure on the full request point to decomposition. These interventions are diagnostic only.
4. A separate planner and constructor would duplicate responsibilities unless joint learning demonstrably harms both. Any additional policy requires explicit owner approval, separate attribution and its own evaluation. Keep deterministic execution independent of that choice.

## 7. What would establish generalization?

Introduce two unseen rules with identical signatures, change their names and order, request a third circuit that combines them, apply it to new inputs, revise a single rule and explain the old answer. Verify actual selected functions, bindings, reuse, historical evidence and absence of unauthorized effects. No example in this document counts as independent evidence.

Allow the immediate execution baseline to repeat a previous sequence with one parameter replaced. The more revealing question is whether Decision can take the definition it made for counting valuable customers and use it inside a different parent that compares the proportion of valuable customers across countries, without reconstructing the definition.

Train on checked circuits and conversations that require defining, retrieving, composing and revising them. Vary availability of a child definition, one argument, extraneous values, ambiguous alternatives and prior failures. Supervise local choices and full outcomes. Split by normalized circuit family and world before wording variations. Use independently authored conversations to assess generalization. Keep direct tool and eager collection baselines as described in [PLAN.md](PLAN.md).

**Design review comes first.** Walk through a new definition, same-signature candidates, nested invocation, local repair, and a plain dialogue turn. Identify any step where a hidden choice, a bespoke tool or reconstruction of a known body is required. Resolve those gaps before running experiments.
