# vsaLLM and procedural memory

[Română](CIRCUITS.ro.md) · Architecture proposal · 31 December 2026 · Not implemented in the demo

**Learn both a repertoire of procedures and the ability to recognize when each applies.** Extract reusable circuits from verified solutions. Learn from requests and conversations which procedure fits, how its arguments should be bound, and when to change strategy. The goal is to reduce the amount of new construction as the system gains experience.

A SOP Lang circuit can represent a function. A parent plan can use it as a unit. A new function becomes addressable through a memory reference. Decision must learn to select by meaning and applicability even when the function's name was absent from training.

## Where the first procedures come from

**Start with empty `proceduralMemory` before learning from data.** Build the discovery mechanism first and use it to create the initial collection. At inference vsaLLM can retrieve the methods already learned. It does not have to reinvent them in each conversation.

| Designed infrastructure | Learned from data |
|---|---|
| SOP Lang and a general interpreter for values, elementary operations, references, functions, conditions and iteration | Which operations form a useful method, what is reusable, and what its inputs and outputs should be |
| A mechanism for comparing solutions, extracting common structures and verifying them | A library of procedures, including higher-level methods built from earlier discoveries |
| A network that selects functions by reference and binds their arguments | When to use each method, how to combine intermediate results and how to adapt to new requests |

**Existing code is an offline resource.** Vary inputs, trace computations, distinguish competing decisions and compare behavior. Reserve separate reference implementations to investigate independent rediscovery. An algorithm used for learning cannot itself establish that the system discovered it independently.

### Learning a procedure

1. **Represent whole solutions.** Recover elementary circuits and data dependencies from training programs. Preserve consequential conditions, order and state changes. No shared procedures are available on the first pass.
2. **Find recurrent structure.** Match fragments across solutions even when authors drew different function boundaries. Infer useful procedure boundaries. Compatible differences may become parameters, including functions.
3. **Verify by substitution.** Reconstruct the parent solutions with candidate calls and check relevant behavior. Look for reuse in different compositions. Record a direct translation separately from a newly inferred abstraction. When only inputs and outputs are available, they can check hypotheses but do not uniquely identify the algorithm.
4. **Repeat at the next level.** A verified method becomes available as a unit inside other circuits. Reapply the discovery mechanism to rewritten solutions. Higher-level methods can emerge without a bespoke tool for each task family.
5. **Learn to use the library.** Reconstruct what was visible at each decision. Train retrieval, composition, reuse of earlier results and construction of missing parts.

**Two kinds of learning.** Comparing programs can induce shared structures stored explicitly in `proceduralMemory`. The neural weights encode how to select and compose them for a request. The central hypothesis is that discovered methods transfer to problems organized differently from their sources.

## Composing a solution from subproblems

**We propose training vsaLLM to build a dependency graph.** It represents what is already known, what still needs to be established and the invocations that connect the two. The graph can remain incomplete while work proceeds.

A **circuit** is a reusable method in `proceduralMemory`. A **call** applies it in a particular situation. A **wire** lets another call refer to a specific result. A fact or request fragment may contribute to many subproblems. A subproblem may depend on several request fragments, session state, knowledge and earlier results. Sentence boundaries do not determine problem decomposition.

### Relations the system must represent

| Situation | General mechanism |
|---|---|
| A result is needed downstream | Connect one call's output to another's input, even before its value is available. |
| Several computations use the same information | Allow many references to the same source. Keep distinct results. |
| Several results contribute together | Supply each result in its proper role. Preserve subject identity when combining collections. |
| Several methods solve one subproblem | Keep alternatives. Decision can select, compare or reconsider them. A replacement must satisfy the caller's requirements. |
| Conclusions depend on different assumptions or conflict | Keep sources and assumptions distinct. Compare scenarios without asserting that both are true simultaneously. |
| Work repeats | Select a function and how to apply it. Its circuit handles iteration, branching or recursion and state transfer. |
| A premise changes or a requirement arrives | Follow dependencies, retain supported results and reopen unsupported work. |

These relations can compose at every level. They are not message categories. The essential distinction is between **needing all of several results** and **having several ways of obtaining the same result**. Both fit the same graph. The former requires all necessary inputs. In the latter one justified path may suffice.

### Discovering the links

**From goals toward data.** Decision identifies a required result. Retrieve candidate producers from `proceduralMemory`. Unfilled inputs of a selected call become subproblems. Repeat at any level.

**From data toward goals.** A new result can supply multiple open inputs. Retrieve potential consumers that could transform it into something relevant to a goal. Compatibility does not trigger execution. Deduction checks conditions and exposes contradictions. Retrieval proposes possibilities. vsaLLM chooses whether and how to use them.

**Where they meet.** For each parameter expose what the caller requires and what each source supplies. Decision may select a fact, an output, a field of an output or a function. When sources are insufficient, it can build a further subcircuit. When a choice loses support, it can revise that part of the plan. System limitations and information only the visitor can provide require different responses.

**Consistent combinations.** Bindings can depend on one another. When two inputs must describe the same subject, selecting the first source restricts the valid sources of the second. Condition each dependent binding on previous choices. This allows incremental construction without enumerating every possible tuple. Preserve plausible alternatives separately until evidence resolves them.

**Between decisions.** Execution state holds the graph and its results. `workingMemory` shows the current goal, open inputs, relevant results and candidate methods. Each new result can refresh the search for unresolved work. The neural input need not contain the entire history or every processed item. `sessionState` holds ongoing goals and confirmed information. `history` records what happened. Intermediate values never become assertions about the world by default.

### What the network needs to learn

**Choosing methods and binding arguments are different problems.** Even perfect retrieval leaves the question of which result belongs where. Types eliminate some mistakes. Distinguish same-type values by role, subject, relevance to the goal, assumptions and strength of evidence.

Extract both reusable methods and relationships between calls from verified programs. Learn which method contributes, which inputs can reuse available results, what remains to be built and when a goal has been fulfilled. Code exposes computational dependencies. Interpreting requests and choosing those dependencies in unfamiliar situations remain learning problems.

A verified combination recurring across different solutions can itself become a circuit in `proceduralMemory`. Retain internal links, parameterize incoming dependencies and declare the outputs available to the rest of the plan. The next level can use the same selection mechanism for a primitive and a composite method.

**First architectural decision.** Make those relationships visible and selectable to the same vsaLLM. `proceduralVSA` names the method retrieval function. It can initially share the network. A separate retriever would address only a retrieval bottleneck.

**Current boundary.** A call's result wires can already be used by the next decision within a message part. Working memory is built at the start of the part. A shared graph of subproblems, tracking of unresolved inputs and result-driven retrieval are proposed extensions.

---

## Design details

### The cognitive architecture

| Memory | Question | Example |
|---|---|---|
| `knowledgeBase` | What do we know about the world? | The meaning of durations, dependencies and units. |
| **`proceduralMemory`** | How could we solve this? | Circuits for ordering work, checking a schedule and searching alternatives. |
| `sessionState` | What holds now and what is still due? | Two workers, B already started, delay still to be explained. |
| `history` | What actually happened? | Original request, computed plan, objection and correction. |
| `workingMemory` | What matters to this decision? | Current goal, premises, two candidate procedures and evidence against one. |

`proceduralMemory` is a distinct collection of SOP Lang circuits. `knowledgeBase` supplies sourced facts and concepts referenced by those circuits. They may share storage infrastructure. Record each procedure's input roles, promised output, applicability conditions, executable body, version, provenance, checks and known failure modes. Distinguish experience with an individual invocation from a reusable rule.

### How a request is resolved

1. **Reading** preserves relations and references through soplang-nlu.
2. **Retrieval** searches for relevant evidence and methods in parallel. `proceduralVSA` proposes procedures and describes their required inputs. vsaLLM chooses the source of each argument.
3. **Deduction** exposes supported consequences, contradictions and unknown preconditions. Keep unresolved conditions visible.
4. **Decision** belongs to vsaLLM. It can reuse a procedure, adapt bindings, combine procedures, ask for information or open a subgoal. Retrieve again for each subgoal. Prefer constructing just the missing part. Learn that preference without a hardwired sequence of actions.
5. **Execution** runs the selected circuit on the selected arguments, validates types and returns results, evidence and limitations.
6. **Update** records authorized effects and links each outcome to the goal it serves. The next decision sees completed work, results awaiting communication and outstanding requests.

### Boundary between language and procedures

Define elementary operations independently of the visitor's problem. Reuse jsMiniBrain semantics for functions, control flow and data flow. Never hide a complete algorithm inside an interpreter operation, a conclusion prepared by Deduction or a call to an external implementation. Publish and stabilize the language inventory before extraction. Every induced procedure must expand down to those operations.

Keep generators, checkers and reference implementations offline. Record which examples existing functions helped produce. Do not invent traces for input/output pairs. Distinguish data dependencies observed in an execution from general program behavior. A definition created in conversation stays local.

### Three outputs of a training batch

1. **Procedures.** Compare solution structures and automatically extract common fragments. Check each candidate across solutions. Additional wordings of a problem can yield training examples without duplicating the library.
2. **Retrieval examples.** Which procedures could contribute at this visible state? Which similar method violates a known condition? These are labels for `proceduralVSA`. A verified method omitted from the candidate list supplies a retrieval training example.
3. **Decision examples.** Given the actual retrieval output, which actions admit a verified continuation, which bindings are grounded and which outcome does the executor produce? Keep verified alternatives. Do not train vsaLLM to select an invisible reference. Rebuild those states after fixing their cause.

From the first iteration every shared procedure must result from the learning process. If extraction fails, record the gap. Never fill it manually.

### Retaining goals across interruptions

**Executive control** means retaining goals across interruptions, abandoning an unsuitable strategy and resuming the right task. Give vsaLLM explicit goal records in `sessionState.goals`. Keep this within session state and preserve one decision policy.

> “Tell me when we finish and why.”
>
> “How many workers are available?”
>
> “Before that, what does critical path mean?”
>
> “It is a longest chain of dependent tasks. Its duration sets a lower bound on project time.”
>
> “There are two of us.”

The last reply should fill the earlier planning request. The definition was an interruption. The request requires both a duration and a justification. A successful computation can leave the explanation pending. Similarly, remembering Max's name in “Hello! I am Max! Who are you?” leaves a question about the assistant unanswered.

[Resource scheduling example](#9-general-algorithms-for-extracting-and-learning-subcircuits) · [Training data from programs](#8-automatic-training-data-from-existing-programs)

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

Assume discovery has already produced the reusable methods used in this example. It describes how they could be used. These definitions never seed the initial library.

**Top down.** Decision selects a general counting circuit from proceduralMemory. It binds customers to the collection input. The second input requires a predicate over one customer. The model opens a local definition, selects conjunction and needs two predicates. One checks country equality. The other comes from the visitor's definition. The policy chooses the two comparisons, their operands and their different boundaries.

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
| Definition | Scoped parameter identities, types, units, result, body, dependencies, sourced meaning and version | Local draft in workingMemory. Explicitly saved version in sessionState. Independently reviewed reusable definitions in proceduralMemory. |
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

Use higher-order circuits as general building blocks. For example `compareBy` takes a field projection, a comparison and a reference value and returns a predicate on an object. `both` takes two predicates and returns their conjunction. These illustrate potential discoveries from multiple solutions.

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

### 4.1 When one circuit can consume another's result

- **Identity.** Preserve producer, inputs and subject. Results about one subject can share a reference. For separate collections, Decision selects the join key. Position and equal values alone cannot establish identity.
- **Meaning.** Declare preconditions and guarantees. Evidence may suffice for one subgoal and fall short for another. Preserve partial results, proven claims, unresolved conditions and stop reason. Internal algorithm selection must preserve the objective chosen by Decision.
- **Assumptions.** A simulation can hide or change one attribute without changing confirmed reality. Track scenario and supporting sources, including the version of a collection used as a whole. Corrections invalidate only affected support. Retracting a premise does not prove its opposite.
- **Execution.** An open input allows further planning. Reject missing mandatory bindings at execution even with one candidate. After Decision selects a run, only explicit dependencies inside the chosen pure circuit authorize automatic internal computation.
- **Delivery.** Decision identifies the goals each answer addresses. Distinguish computation from actual communication. A clause can express several requests. A call cannot claim every sentence in the part. Even complete clause linkage cannot prove every request was answered.

## 5. What the current implementation supports

- `src/vsa/contract.mjs` and `src/vsa/calls.mjs` already let Decision point to typed wires. Tool argument slots and class masks are fixed when the menu is built. Represent variable signatures with explicit parameter references. Validate each binding against the chosen call or draft rather than trusting a broad slot mask.
- `src/vsa/encoder.mjs` and `src/vsa/words.mjs` currently encode addresses and structural features. The lexical path is specific to `vm.value`. Link sourced meaning and role evidence to the selectable reference and verify it reaches the candidate representation. A description stored only in a tool payload is invisible to Decision.
- `src/cognitive/loop.mjs` already appends outcomes between choices. Turn newly bound parameters and definitions into selectable outcomes and refresh the local selection context. Keep identities stable across focus changes, training replay and browser execution. The current missing-slot stop cannot serve as learned repair.
- The historic `exp/jsminibrain@a189800` worktree provides pure expression graphs, typed parameters, helper calls, collection operations, limited lexical capture, SOP Lang serialization and a direct interpreter. Reuse those semantics. General nested scopes, callable session definitions, historical versions and model-directed decomposition need explicit design. Keep the old editor, JavaScript export, native runner and separate weights outside inference.
- Review 22 identified remaining broad story writes after a single selected fact. Resolve them before allowing mixed persistent and hypothetical operations. A trial calculation must never establish a session fact.

## 6. How to learn which procedure fits

**Two learned roles, one decision policy.** `proceduralVSA` ranks known methods for the current problem. vsaLLM decides what to do, which arguments to use, and when to stop. Start with shared representations and a retrieval output. A separately trained retriever is worth considering if it improves recall on unseen problems at reasonable cost. No independent problem-solving policy is proposed.

### 6.1 Retrieval and transfer

“Find the fastest schedule” resembles “Find a possible schedule”. Feasibility is insufficient for an optimality claim. Assigning workers to jobs and assigning machines to orders may have the same structure despite different language. In analogy studies, surface similarities aided retrieval while shared relational structure influenced judgments of transfer soundness. [Gentner, Rattermann and Forbus](https://pubmed.ncbi.nlm.nih.gov/8243045/)

- **Retrieve.** Encode each versioned procedure description once. Encode the current reading, any active goal, caller's expected result and visible references. The initial retrieval may have no goal yet. Never supply it from a reference solution. On a new subgoal or changed evidence refresh the candidates.
- **Assess fit.** Compare roles, relationships, units, assumptions, allowed effects and result guarantees. Surface alternatives, violated conditions and the possibility that none applies. Start with procedures and conditions, without prefilled bindings.
- **Choose.** vsaLLM selects the procedure and every source binding. It can request information, retrieve again for a subgoal or compose a solution. Direct dialogue and authorized session writes remain available. No mandatory calculation for a conversational turn.
- **Learn.** At each training state, reward retrieval of verified procedures that contribute to a solution. A similar method with a demonstrably violated precondition supplies a negative. Leave untried procedures unlabeled. Vary names, domains and situations where no available method fits.

### 6.2 Missing cognitive capabilities

Research distinguishes memory for facts and events from skills and habits. Our inspectable SOP Lang procedures are an engineering analogy, with no claim that human memory uses this representation. [Memory systems overview](https://pubmed.ncbi.nlm.nih.gov/23964880/)

**Executive control and goal resumption.** Working memory, inhibition and flexibility are core executive functions. Retrieving a pending goal can depend on cues after interruption. [Diamond](https://pubmed.ncbi.nlm.nih.gov/23020641/) · [Altmann and Trafton](https://doi.org/10.1207/S15516709COG2601_2)

Each model-selected goal in `sessionState.goals` links to its request span, promised result, parent, dependencies, pending input, evidence and delivered response. An open question about team size stays tied to its goal through interruptions. If two questions could take “two” as the answer, present both references. The policy can clarify. STOP ends the current decision sequence. A blocked goal can outlive the turn. Cancellation and explicit corrections must be distinguished from suspension. Preserve prior results that still have support.

A goal record can track only what the policy noticed. Also surface source fragments without links to an effect or answer. Train the distinction between an omitted question and background material. Never generate a hidden list of intended actions by parsing each clause.

**Monitoring results.** Confidence can diverge from task performance. [Fleming](https://pubmed.ncbi.nlm.nih.gov/37722748/)

The scheduling example below admits a feasible 13-hour plan and a better 10-hour one. Record applicability, execution outcome, constraint satisfaction and evidence for the requested claim separately. Exhausted search alone cannot establish optimality. A repeated failed attempt with unchanged inputs should be visible to Decision. vsaLLM chooses whether to switch strategy, seek information or communicate uncertainty.

**Source monitoring.** Using a remembered claim depends on attributing its origin correctly. [Johnson, Hashtroudi and Lindsay](https://pubmed.ncbi.nlm.nih.gov/8346328/)

“What if B has started?” is a simulation. “B has started” may update the session. “You wrongly assumed B had started” disputes a premise. Preserve source and status separately. Retract only conclusions that lose their last support. Use history for concrete episodes rather than adding a second log.

### 6.3 Boundary between deduction and selected procedures

Deduction may expose a supported connection between towns through a third town. Choosing to minimize travel time or price belongs to vsaLLM. Applicability checks and selected execution can share elementary operations. Arbitrary retrieved procedures cannot automatically run inside Deduction. A tool may never replace the selected objective.

The current implementation holds one general open question and multiple correction offers. It computes coverage after STOP. In some graph questions the current code can identify the objective and run the computation before Decision. Future reporting must distinguish conclusions prepared by Deduction from a method actually selected by vsaLLM. The proposed architecture removes such advance choices for learned computations. These are source observations. Their performance impact has not been measured here.

**End-to-end example.** In a fully specified network A–C costs 9, A–B costs 2 and B–C costs 3.

- Fewest links from A to C gives the direct route, one link.
- “And the cheapest?” preserves the endpoints, changes the objective and gives A–B–C at cost 5.
- “What if B–C has no known price?” leaves a direct route available but no proof it is cheapest. The trial does not delete a confirmed session price.

`proceduralVSA` should be capable of surfacing both methods. vsaLLM selects the method, endpoints and evidence. The mere presence of costs may never select the objective.

### 6.4 Accumulating experience

A session-specific solution may be saved locally through an explicit action. Extract reusable structure from authorized training data, check conditions and failure modes on other problems, then admit a reviewed version into shared proceduralMemory. Keep aggregate outcomes by problem type. Exclude private conversations, evaluation solutions and cached answers. Freeze procedure and model versions during evaluation.

### 6.5 Evaluation

Report separately whether a suitable procedure existed, was retrieved, was selected and correctly bound, produced sufficient evidence and led to an answer covering all goals without unrequested effects. Compare learned and nonlearned retrieval with the same library and decision policy. Include interruptions, hypothetical changes, corrections and familiar procedures whose conditions no longer hold. A library gap and an ignored visible procedure require different interventions.

Reserve independent families before mining. Keep close variants together. During training we can separately examine composition with the current task family excluded from the visible library's sources. Reusing a general method is desirable. Distinguish recognition of a familiar method from building a novel combination.

Permute candidate order while holding the set fixed and check whether Decision can reject a wrong first suggestion. Artificial insertion of a correct candidate serves diagnosis only. Interrupted search leaves solvability unknown.

## 7. What would establish generalization?

Introduce two unseen rules with identical signatures, change their names and order, request a third circuit that combines them, apply it to new inputs, revise a single rule and explain the old answer. Verify actual selected functions, bindings, reuse, historical evidence and absence of unauthorized effects. No example in this document counts as independent evidence.

Allow the immediate execution baseline to repeat a previous sequence with one parameter replaced. The more revealing question is whether Decision can take the definition it made for counting valuable customers and use it inside a different parent that compares the proportion of valuable customers across countries, without reconstructing the definition.

Train on checked circuits and conversations that require defining, retrieving, composing and revising them. Vary availability of a child definition, one argument, extraneous values, ambiguous alternatives and prior failures. Supervise local choices and full outcomes. Split by normalized circuit family and world before wording variations. Use independently authored conversations to assess generalization. Keep direct tool and eager collection baselines as described in [PLAN.md](PLAN.md).

**Design review comes first.** Walk through a new definition, same-signature candidates, nested invocation, local repair, and a plain dialogue turn. Identify any step where a hidden choice, a bespoke tool or reconstruction of a known body is required. Resolve those gaps before running experiments.

## 8. Automatic training data from existing programs

**The program supplies a candidate solution graph. Actual cognitive replay supplies the decision inputs.** Build both offline without an LLM. Never supply a program, reference-derived state or hidden outcome as extra context for a natural-language request. A program alone does not reveal how a person would think, what questions were asked or what the user consented to store.

### Example and evidence boundary

Suppose the first stage took two hours and the second 95 minutes. How many minutes longer was the first? The supplied implementation is `return hours * 60 - minutes`. An illustrative excerpt using the existing js-ir node representation, with the module, function, parameters and literal declared separately, is

```text
@node.1 js-ir.node fn=$fn.1 op=arith_mul family=compute out_type=num a=$var.1 b=$lit.1
@node.2 js-ir.node fn=$fn.1 op=arith_sub family=compute out_type=num a=$node.1 b=$var.2
```

The compiler recovers the data dependency and operand order. The source program supplies 60, but the model needs its own valid basis for the conversion. In the normal cognitive path, Reading must identify the durations and units. Retrieval and Deduction can supply the conversion ratio. A label may reference a still-valid conversion from an earlier selected call or construct it from available facts. If neither the conversion, an equivalent operation nor the necessary evidence is available, record the missing dependency. Never append a convenient constant from the private solution graph. Execute the selected reference operation and let the next choice refer to its actual result. Verify 120 minus 95 yields 25 minutes. Reuse a prior selected calculation only while its premises still hold. Do not precompute the requested difference inside Deduction. Do not teach a session write.

### Proposed offline pipeline

1. **Intake and split.** Preserve the original full statement, code, declared inputs, tests, language, task ID, source revision, solution index, license and split. Group near-duplicate statements, repository forks, translations, whole conversations and normalized graph families before generating any variants. Protect existing evaluation exclusions first. Only training records can contribute to library discovery.
2. **Compile.** Use the source language's syntax tree for code. Natural-language Reading remains exclusively soplang-nlu. Translate pure expressions and control flow into typed SOP Lang functions with explicit definitions, dependencies, inputs, captured values, return and error semantics. Preserve argument order, units, numeric behavior and branch evaluation. Detect unsupported semantics, I/O and uncontrolled external dependencies. Do not keep an opaque native-code escape hatch. Schema and circuit validation are necessary but insufficient.
3. **Verify behavior.** Prefer declared input/output checks independent of the compiler. Compare the composed circuit with the source on additional inputs when authorized and isolated. Never run arbitrary source in the data builder. Keep failed conversion, failed semantics, missing tests, unsupported operations and resource limits distinct. A matching sample alone cannot establish equivalence or confirm that a comment describes the program accurately.
4. **Recover reusable functions.** Start with real function boundaries. For repeated typed subgraphs, canonicalize local names and preserve parameter roles, order and data flow. Turn differing inputs into explicit parameters only when supported, then verify each reconstructed parent on fresh inputs. A recurring graph is an offline candidate for a reviewed, sourced function. A text-to-answer lookup or a full benchmark solution placed in either shared store is disallowed. Freeze each candidate library before evaluation.
5. **Build reference plans.** From a checked dependency graph derive a construction order, with existing reusable calls where available and local composition where needed. Keep multiple independently verified equivalent paths. A topological order is a training convention. The graph does not identify a unique human plan. If the task requests a function, the target can remain parameterized. A concrete result requires explicit inputs.
6. **Ground each decision.** Run the public request and actual prior exchanges through the same cognitive loop and menu as the page. The offline label adapter receives the private graph and a read-only view of the visible prefix. It emits a target action with exact argument references, supported alternatives or a missing-evidence reason. All sources must resolve to references visible before that action. Never substitute a nearby value, expand a missing action silently, or feed local names from the source code into Retrieval.
7. **Replay and record.** Capture features and target before execution. Execute through the real tool, append its actual outcome, apply Update and accept only validated labels. A rejected step cannot be a successful target. Preserve failed prefixes for diagnostics. For recovery from model mistakes, replay the actual resulting state. Separate reference replay from learned policy measurements. Hidden checks affect offline acceptance only.
8. **Check for leakage.** With the public inputs, library version and executed prefix fixed, changing the private reference program must leave the model-visible representation unchanged. Replacing its private tests must not change candidate retrieval. Measure how often the correct operation, function or argument was unavailable before a prediction. Keep tasks, distinct solution graphs, completed episodes and supervised decisions as separate denominators.

For an offline multi-turn example, use actual paired questions and programs over one database. Graph differences can identify a changed predicate or aggregation. Use the previous real calls and results as history. A database schema is explicit task context. Prior conversational facts still require authorized writes. Where no dialogue exists, a synthetic state or perturbation must be labeled as such. It cannot demonstrate natural dialogue, consent, clarification or self-correction.

### Reuse and limits of the previous system

The historic `exp/jsminibrain@a189800` branch contains `training/compile-public-datasets-to-sop.py`, `training/compile-js-ast-to-sop.mjs` and `training/verify-gate0-datasets.mjs`. Reuse the translation principles and pure interpreter. Do not copy the old prompt truncation, in-process execution of external Python in the MBPP extractor, or the 72-decision screening rule. In vsaLLM, `training/replay-and-pack.mjs` already builds workingMemory, binds labels and executes tools. An adapter for whole circuit calls needs strict pre-step references and no legacy call expansion. No integration exists yet.

Historical local inventory, from the compiler and verification reports plus the committed `jsminibrain-v2` training batch

| Source | Original train tasks considered | Structurally compiled | Retained after legacy verification and length checks |
|---|---:|---:|---:|
| MBPP | 300 | 223 | 175 |
| APPS introductory callable subset | 1,796 | 918 | 703 |

The canonical batch retained 877 originals after a duplicate exclusion. Its 2,619 construction episodes also include 1,308 rewordings, 405 synthetic constructions and 29 auxiliary tasks. On training and development combined, 1,076 programs survived the round trip, with 130 then excluded for length. Never move development examples into training. Revisit long training programs by factoring subcircuits. Do not extrapolate the old yield to other corpora. Source reports in that worktree are `runs/jsminibrain-compiled-datasets.json`, `runs/jsminibrain-gate0-report.json` and `runs/jsminibrain-verified-corpus.json`.

### Candidate sources for review only

No new source has been imported or approved for this pipeline. These are published counts at different levels, with possible overlaps. Only the relevant upstream training split could be considered, subject to source and license review, deduplication and compatibility checks. No LLM is needed to translate supported source programs or execute the training replay.

| Source and reported volume | Useful supervision and important limitation |
|---|---|
| [CodeSearchNet](https://github.com/github/CodeSearchNet) reports about two million documentation and function pairs. The [CodeXGLUE filtered subset](https://github.com/microsoft/CodeXGLUE/blob/main/Code-Text/code-to-text/README.md) lists 251,820 Python and 58,025 JavaScript training pairs. | Learn a relationship between descriptions and functions. These overlapping datasets are not independent verified problems. A comment can be incomplete and code can depend on an entire repository. |
| [Project CodeNet](https://github.com/IBM/Project_CodeNet/blob/main/README.md) reports 13,916,868 submissions across 4,053 problem entries including five empty entries. | Compare alternative implementations and failure modes. Most submissions repeat the same problems, and many were rejected. |
| [CodeContests](https://github.com/google-deepmind/code_contests) has about 13,000 training problems. | Problem statements, test cases and solutions. Input parsing, algorithmic complexity and unsupported language features reduce usable volume. |
| [WikiSQL](https://arxiv.org/abs/1709.00103) reports 80,654 annotated examples in the full dataset. | Translate explicit queries into collection filters, projections and aggregations. SQL nulls, ties, duplicates and order need faithful semantics. |
| [SParC](https://yale-lily.github.io/sparc) reports 4,298 question sequences. [CoSQL](https://yale-lily.github.io/cosql) reports around 3,000 dialogues and over 30,000 turns. | Direct supervision for context changes, follow-ups and executable queries. Keep shared databases and related questions together across sources. Do not assume every turn has a program. |

Prioritize the existing verified sources and the smallest faithful conversion interface. When considering additional sources, conversational SQL offers much stronger evidence for reference to a previous request than isolated function comments. Large comment corpora can support retrieval and subcircuit recognition when independently checked. No count here establishes how many end-to-end cognitive episodes will survive.

## 9. General algorithms for extracting and learning subcircuits

A statement and a program provide endpoints. The missing information is the alignment between each part of the statement, the evidence available to the policy and the chosen subcircuits. Recover data dependencies statically where possible. Learn ambiguous alignments over many tasks. Preserve unknowns where there is insufficient evidence. The following design incorporates reviews 23 and 24. None of these proposed algorithms has been evaluated as a combined system.

### 9.1 A counterexample for the whole architecture

Two identical workers must minimize completion time. Jobs cannot be interrupted. A takes two hours and one worker. B takes five hours and one worker. C needs both workers for three hours after A. D needs one worker for five hours after C. All jobs are available from time zero subject to precedence and capacity. Starting A and B together finishes at hour 13. Starting A alone, then C and finally B and D together finishes at hour 10. The critical chain A–C–D is a lower bound of ten, proving optimality for this instance. A compiler that only produces maximally occupied schedules loses a legal and necessary choice.

Now the visitor says B is already running with five hours left. C must wait for B, then D waits for C. The optimum becomes 13. A hypothetical question changes a run binding. A correction of a session fact requires a separate selected write. Search states inside the solver remain local to one run.

For a reference algorithm that explores feasible start sets, a state can contain time, completed jobs and remaining durations of running jobs. At a completion event consider every feasible subset of ready jobs, including leaving workers idle. Allow an empty start set when a job is running. Advance to the next event, finish all jobs at that time, and recurse. A nonterminal branch with nothing running and no start cannot advance. Preserve the best schedule and required ties. Positive durations, no release times, constant resource capacity and no extra calendar restrictions matter. Search may be expensive. An incumbent schedule after budget exhaustion is not a proof of optimality.

This is one possible reference algorithm. A compiler cannot assume it when presented with an arbitrary solver implementation. An opaque external optimizer is unsupported unless its operations have an explicit verified interpretation.

### 9.2 From arbitrary control flow to typed functions

1. Build a control-flow graph from the code AST. Resolve definitions and uses, control dependencies and effects. Slice backwards from the observable outputs, retaining potentially relevant exceptions and mutations. Convert repeated assignments into immutable versions with explicit block parameters at merges. Use the [MLIR block argument model](https://mlir.llvm.org/docs/LangRef/) as a design reference.
2. Compute live values at control-flow boundaries. A lazy branch returns the live updates of the selected branch. A loop carries all values that cross its back edge, including early exits and return state. A reducible loop may become a fold or while circuit. More general control flow can dispatch on an explicit block and state, if supported. See [structured control flow and loop-carried values](https://mlir.llvm.org/docs/Dialects/SCFDialect/).
3. Preserve object identity. A uniquely owned update may produce a new value. Two aliases require an explicit local store and references, or an unsupported verdict. A store update is visible through both aliases. The store cannot write to sessionState. Preserve default values, equal-key ordering, short-circuit evaluation and the source language's numeric semantics.
4. Bind each function to declared arguments and explicit dependencies. Compile the loop body once. A recursive invocation supplies a new local state. No neural choice is needed for each iteration of a selected circuit.
5. Validate typed structure, execution, independently supplied checks and differential behavior. Check intermediate invariants when the final answer fails to distinguish alternatives. External effects and unsupported semantics stay recorded as such.

For example, finishing a job can decrement predecessor counts and append newly ready jobs in the same loop. Liveness analysis identifies both loop-carried outputs. The following is a functional lowering, independent of the domain name.

```text
step((remaining, ready), job) =
    n = get(remaining, job) - 1
    r = set(remaining, job, n)
    q = if n == 0 then append(ready, job) else ready
    return (r, q)

(remaining2, ready2) = fold(successors, (remaining, ready), step)
```

Returning only the ready list can strand a job after its second prerequisite finishes. The same transformation handles any loop with several correlated updates.

### 9.3 From repeated structure to a library

Group normalized fragments by operator, type, arity, control structure and dependency fingerprints. Avoid an all-pairs scan. Rename locals consistently and keep shared references, operand order, evaluation order and effect dependencies. Only apply algebraic identities with appropriate evidence for types, precision, error behavior and units.

For a pair of candidates, keep matching structure, recursively compare children, and replace differing compatible subexpressions with parameters. Reuse a parameter when the same pair of expressions recurs under the same scope. A difference in a computation can become a function parameter. An escaping dependency becomes an explicit formal or the extraction fails. This is typed anti-unification. [Corpus-guided library synthesis](https://dspace.mit.edu/entities/publication/06f180cd-a015-4102-b5bc-27bbe13d3823) offers another way to enumerate reusable abstractions.

A possible result is `minimize(initial, goal, choices, transition, cost)` with explicit applicability conditions. The scheduling-specific definition of feasibility comes from a separate circuit. No compiler rule recognizes scheduling and substitutes a handwritten solver.

Replace candidate fragments by calls, account for the total cost of the definition, calls and bindings, then check reconstructed parents. Report reuse across independent families, behavioral checks and learned selection separately. Compression need not improve selection. A library extracted from train is reviewed and frozen. For a stricter check, derive training targets with the target family left out of library discovery.

### 9.4 From dependency graphs to actions at real cognitive states

Cover a private graph from its outputs toward inputs, reusing verified fragments. Use dynamic programming for tree-shaped covers. For shared graphs, preserve shared dependencies and use a bounded search with memoized frontier states. Avoid charging a reused child twice. Keep alternative covers when justified. Never expose the teacher's decomposition as a runtime candidate by default.

In parallel, run the real public prefix. Build a compatibility graph from formal roles to visible sources. Filter only proven incompatibilities in type, unit, scope and identity. Team size two, duration two hours and demand two workers may share a numeral. Even after unit filtering, team capacity and demand remain different roles. Vary one in a structured input and inspect the enabled transitions, since the optimum can remain unchanged. If the public input cannot be varied consistently, use the variation for program checks only.

Learn from certain bindings first. Leave uncertain span alignments latent and use shared constraints across the program. [Structured latent alignments](https://arxiv.org/abs/1909.04165) are a research reference. No lookup from a word to a solved circuit is installed at inference.

```text
for each visible state s on a training prefix:
    enumerate grounded calls from compatible covers and visible references
    for each candidate a:
        execute a on an isolated copy of s
        reject a proven type, effect or task violation
        search for a checked continuation that uses a's contribution
        if a verified witness exists, retain a and its witness
        if search remains inconclusive, mark unknown
    save s and supervised alternatives separately
    advance using a real executed outcome
```

An action that can be undone later is not necessarily useful. Require a contribution to a solution or a warranted repair, with no unauthorized side effect. Check graph dependencies and novel inputs. A failed candidate continuation alone does not refute every completion of its first action.

Where the acceptable set is known, minimize the negative log of the summed probability of correct **whole calls**. Never mix arguments from incompatible correct calls. When the search is partial, compare verified positives only against proven negatives or mask the uncertain target. A budget miss is not evidence for asking the visitor. Teach a clarification only for an actual missing input. A missing library function permits a verified construction from visible primitives. A sourced fact that exists but was not exposed is a retrieval failure.

For scale, cache verified graph decompositions offline by normalized shape and library version. Reground references per actual state. Use costly search selectively on ambiguous boundaries and states visited by the learned policy after a first fit. Keep errors and repair supervision distinct. No private cache is available to the deployed model.

**Counterfactual checks.** Swap reference implementations while holding public inputs and executed prefixes fixed. Visible features must match. Differences between supported label sets need investigation, since bounded search may be incomplete. Then hold the numbers fixed and change the meaning of the request, for instance from allowing B to wait to requiring B to continue. Compare on paraphrases, swapped names, previously unseen compositions and independent inputs. The scheduled duration, feasibility, explanation and persistent effects are separate checks.
