# vsaLLM and procedural memory

[Română](CIRCUITS.ro.md) · Architecture proposal · 31 December 2026 · Not implemented in the demo

## Who uses working memory

**`workingMemory` is a temporary selection of information for the next prediction.** The three models need different views. Shared information retains its identity across them.

| Model | Selection starts from | Learned decision |
|---|---|---|
| `deductionVSA` | Changed information, linked entities and facts, premises and applicable deduction procedures | Which implications to compute through `derive`, even before a question exists |
| `vsaLLM` | Current message, relevant conversation, outstanding goals, available facts and conclusions | What the visitor means and requests, whether to use `solve`, what to confirm, remember or communicate, and when to stop |
| `proceduralVSA` | The goal delegated through `solve`, constraints, relevant data and methods, partial results | Which solution procedures to apply, how to bind arguments and combine results |

**How do we select evidence before knowing the method?** Start from available signals such as a changed statement or explicit goal. Follow subject, relation, premise and source references. Retrieve potential methods by their input or output roles. Refresh the affected view after a derivation, correction or request for more evidence. Missing from a view does not mean absent from the session. Record visibility and truncation per model and check retrieval parity between training and inference.

**Current code versus the proposal.** In WebMeet the optional grounding step builds one view per message part and state. It collects active observations, history and knowledge before tool choice. A compatible textVSA configuration can receive up to six summary wires in addition to the drawing and other state inputs. Tools can use richer evidence. In V6c, session wires and current input coexist with summaries and selectable working-memory references. Candidate and told facts have priority. Eight such facts can leave no external fact in the selectable fact list even though earlier deduction could use external evidence. Eight is not the model's entire context size. These rules are implementation details, not the proposed selection strategy.

**What can a circuit see?** Pass selected arguments and, where necessary, read-only access to an identified relation or collection. It may traverse data larger than the model input. Never implicitly pass the entire working view. Retain supporting premises and distinguish derived claims from confirmed assertions in session state. Recompute only affected results. Repeated derivation never promotes a hypothesis to reality.

**What can we learn from conversations?** Later use of a supported implication supplies a possible training signal for `deductionVSA`. Its input contains only information available at the time. Non-use in one conversation does not prove irrelevance. For `proceduralVSA` a goal is already available and we can track actual contribution to the solution. Both collections in `proceduralMemory` can reuse learned subcircuits.

## First prototype and the three training sets

The [implementation plan and calibration](PLAN.md) distinguish discovering a reusable procedure from choosing it during a conversation. Keep [versioned training batches](https://github.com/ml-circuits-research/sop-llm-dataset/tree/main/datasets/common/simulation/batches/vsaLLM) separate by policy. V6c is strictly a comparison. Never initialize from its weights or use its predictions, choices or answers as supervision.

**Low-cost supervision.** Each solved problem can supply multiple verified choices. Recover data dependencies from the program and premise dependencies from proofs. Try existing procedures first. Compare remaining fragments across different problems, parameterize admissible differences, expand the new calls and check the original computation. Vary inputs, operand order and conditions. Verify results independently where additional evidence exists. Keep related variants together. Track only compressed canonical examples in Git. Rebuild candidates, combinations and execution histories locally.

**Scope of the pilot.** The APPS to MBPP training probe sees reference solutions and detects some compiler artifacts. Next require a method and its arguments without the reference solution. Measure deduction from given facts separately from computation with a given goal. In the conversation experiment vsaLLM must infer the request from natural language. Use the unchanged 605 demo conversations for comparison to Qwen3 1.7B.

**Evidence changes.** Treat new clauses as provisional before vsaLLM decides their status. A quote or hypothesis cannot change confirmed facts. After an authorized update, recheck affected consequences. Retain a conclusion only with at least one complete justification rooted in valid premises. Self-supporting cycles are insufficient.

**Missing evidence.** Expose truncation and let the model request a wider view. When an implication was never computed, vsaLLM may request a focused derivation of a missing relation. Within a solution proceduralVSA returns outstanding inputs and a continuation. Equivalent claims from both paths retain distinct versioned justifications. Check that different future continuations of the same dialogue prefix leave current inputs and candidate sets unchanged.

**User definitions.** Building or revising a function can itself be the goal delegated through `solve`. proceduralVSA returns the definition as a pure value. vsaLLM decides separately whether to save it and whether to apply it now.

## Current priority

**The system should learn and compose new methods without changing its code for each problem family.** First build the full process through which multiple solutions yield a reusable procedure. That procedure can become part of another one learned through the same process.

**We can teach a method we already know.** Authorship determines provenance. How a procedure enters memory determines what the system learned.

- **Learning from purpose-built examples.** Use our own code to generate problems, intermediate values, decisions and outcomes. Vary conditions that change the method independently from details that should leave it unchanged. A parameterized procedure inferred from those examples and independently executable and composable by the system counts as learned.
- **Discovery from programs.** Our programs can also be training data. The system infers which fragments to keep, which relationships stay fixed and which parts become arguments. Rediscovering a known method is as useful as finding a new one.
- **Excluded paths.** Never install the intended procedure directly, through mechanical translation to wires, inside a primitive or deduction rule, in runtime inputs or by invoking its original implementation. Translating a program is valid data preparation. It cannot by itself admit the program to shared memory.

**Preserve generality.** For a new problem family it should be possible to supply examples and repeat learning with the same machinery. Needing a family recognizer or a rule that supplies its solution exposes an architectural gap. Record it and address the missing general representation or operation. Do not add an exception.

**The first technical challenge is discovering function boundaries.** An overly specific method reproduces one solution. An overly general one leaves nearly all the work to its caller. Seek structure that preserves essential relationships, exposes useful variation and reduces the work of composing a solution. Preserve shared dependencies across branches.

A SOP Lang circuit can represent a function. A parent plan can use it as a unit. A new function becomes addressable through a memory reference. Decision must learn to select by meaning and applicability even when the function's name was absent from training.

## Where the first procedures come from

**Start with empty `proceduralMemory` before learning from data.** Build the discovery mechanism first and use it to create the initial collection. At inference vsaLLM can retrieve the methods already learned. It does not have to reinvent them in each conversation.

| Designed infrastructure | Learned from data |
|---|---|
| SOP Lang and a general interpreter for values, elementary operations, references, functions, conditions and iteration | Which operations form a useful method, what is reusable, and what its inputs and outputs should be |
| A mechanism for comparing solutions, extracting common structures and verifying them | A library of procedures, including higher-level methods built from earlier discoveries |
| A network that selects functions by reference and binds their arguments | When to use each method, how to combine intermediate results and how to adapt to new requests |

**Compare with known methods.** Compare the behavior and structure of induced circuits with our implementations. Report learning from examples generated by those implementations as guided learning. Different solutions can be equally correct.

### Recovering current vsaLLM capabilities comes first

Start from the tasks V6c can solve. Aim to recover these capabilities through induced procedures. Keep known errors in legacy behavior separate. Its answers are fallible.

**Data preparation per capability**

1. **Recover the situation.** Preserve request, actual history, session state, knowledge sources and intended effect. Distinguish supervision for a method from presentation of a precomputed conclusion.
2. **Expose the solution.** Offline, trace the computation producing that conclusion, including work currently hidden in tools or deduction. Preserve reads, dependencies, branch conditions and outputs consumed downstream. Separate request interpretation from pure computation. When a method cannot be recovered, retain outcome evidence without inventing intermediate actions.
3. **Vary what distinguishes decisions.** Hold relationships constant while changing domain, data and phrasing. Then retain similar wording while changing one condition that demands a different method or binding. Include direct reads and insufficient information. Check results with independent implementations, invariants or counterexamples. Label unconfirmed evidence.
4. **Learn methods and their use.** Extract shared methods and train the three roles on their own decisions. Record the evidence visible to each model, its choice and the resulting effect.
5. **Reconstruct the conversation.** Each step sees outcomes actually produced by the new system, including after interruptions, corrections and errors. Never fill a missing conclusion from the old solver.

**How does `proceduralVSA` recognize an unnamed procedure?** Derive a representation from the circuit structure, dependencies between inputs and outputs, preconditions and observed changes when varying arguments. Learn how relationships in the request and current state correspond to those properties. Keep proven invariants distinct from sampled regularities. Preserve valid alternative methods.

**What counts as recovery?** Compare with V6c on matched task families and initial states. Trace requested outcomes, actual session changes and the correctness of follow-ups. Separate missing learned procedures, retrieval misses and faulty composition. Comparable performance remains to be demonstrated.

### Preparing the existing code

**Memory starts empty only once.** For each new program first attempt reconstruction with the procedures learned so far. Successful reuse provides fresh examples of how to use a method without requiring a new definition.

Our code can help **discover function boundaries**. Trace what a fragment reads, which decisions depend on those inputs and which intermediate results are consumed together. Vary data and conditions independently to expose invariants, useful parameters and where apparently equivalent methods diverge. Source names and file boundaries are hints for offline analysis only.

Seek new structure both in uncovered fragments and in **recurring combinations of known calls**. The latter supports higher-level learning even when every step already has a method. Keep internal structure available. Reopen earlier groupings when they obscure better shared abstractions. Initial program order must not permanently fix the library.

### Learning a procedure

1. **Represent whole solutions.** Recover elementary circuits and data dependencies from training programs. Preserve consequential conditions, order and state changes. No shared procedures are available on the first pass.
2. **Try reuse before seeking new structure.** Match previously learned methods first. Compare fragments across solutions even when authors drew different function boundaries. Infer useful procedure boundaries. Compatible differences may become parameters, including functions.
3. **Verify by substitution.** Reconstruct the parent solutions with candidate calls and check relevant behavior. Look for reuse in different compositions. Record a direct translation separately from a newly inferred abstraction. When only inputs and outputs are available, they can check hypotheses but do not uniquely identify the algorithm.
4. **Repeat at the next level.** A verified method becomes available as a unit inside other circuits. Reapply the discovery mechanism to rewritten solutions. Higher-level methods can emerge without a bespoke tool for each task family.
5. **Learn to use the library.** Reconstruct what was visible at each decision. Train retrieval, composition, reuse of earlier results and construction of missing parts.

**Two kinds of learning.** Comparing programs can induce shared structures stored explicitly in `proceduralMemory`. The neural weights encode how to select and compose them for a request. The central hypothesis is that discovered methods transfer to problems organized differently from their sources.

## Composing a solution from subproblems

**A composite plan is a dependency graph.** vsaLLM can delegate a goal without first formulating subproblems. Within `solve`, `proceduralVSA` chooses methods and connections. It represents what is already known, what still needs to be established and the invocations that connect the two. The graph can remain incomplete while work proceeds.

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

These relations compose at every level through references to results and their supporting premises. Identify an invocation, output, field and version. Check premise compatibility at joins. Preserve independent supports for the same conclusion separately so losing one does not retract the other. The essential distinction is between **needing all of several results** and **having several ways of obtaining the same result**. Both fit the same graph. The former requires all necessary inputs. In the latter one justified path may suffice.

### Discovering the links

**From goals toward data.** Within `solve`, `proceduralVSA` identifies a required result. Retrieve candidate producers from `proceduralMemory`. Unfilled inputs of a selected call become subproblems. Repeat at any level.

**From data toward goals.** A new result can supply multiple open inputs. Retrieve potential consumers that could transform it into something relevant to a goal. Compatibility does not trigger execution. Deduction checks conditions and exposes contradictions. Retrieval proposes possibilities. For a delegated goal `proceduralVSA` chooses whether and how to use them.

**Where they meet.** For each parameter expose what the caller requires and what each source supplies. The responsible specialist may select a fact, an output, a field of an output or a function. When sources are insufficient, it can build a further subcircuit. When a choice loses support, it can revise that part of the plan. System limitations and information only the visitor can provide require different responses.

**Consistent combinations.** Bindings can depend on one another. When two inputs must describe the same subject, selecting the first source restricts the valid sources of the second. Condition each dependent binding on previous choices. This allows incremental construction without enumerating every possible tuple. Preserve plausible alternatives separately until evidence resolves them.

**Beyond the first choice.** Within `solve`, `proceduralVSA` may open a subgoal by identifying a missing result, subject and role even without an available producer. It can select multiple isolated pure trials. Execution checks only the selected branches and returns evidence or errors. proceduralVSA chooses internal retries. vsaLLM decides whether to delegate again or end the turn. No trial may commit session effects. Resource exhaustion does not prove impossibility.

**Between decisions.** Execution state holds the graph and its results. `workingMemory` shows the current goal, open inputs, relevant results and candidate methods. Each new result can refresh the search for unresolved work. The neural input need not contain the entire history or every processed item. `sessionState` holds ongoing goals and confirmed information. `history` records what happened. Intermediate values never become assertions about the world by default.

### What the network needs to learn

**Choosing methods and binding arguments are different problems.** Even perfect retrieval leaves the question of which result belongs where. Types eliminate some mistakes. Distinguish same-type values by role, subject, relevance to the goal, assumptions and strength of evidence.

Extract both reusable methods and relationships between calls from verified programs. Learn which method contributes, which inputs can reuse available results, what remains to be built and when a goal has been fulfilled. Code exposes computational dependencies. Interpreting requests and choosing those dependencies in unfamiliar situations remain learning problems.

A verified combination recurring across different solutions can itself become a circuit in `proceduralMemory`. Retain internal links, parameterize incoming dependencies and declare the outputs available to the rest of the plan. The next level can use the same selection mechanism for a primitive and a composite method.

**Responsibility for a calculation** belongs to the model that chose it. Separate implications derived from incoming evidence from solutions to explicit goals.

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
2. **Retrieval** selects evidence and candidate procedures for the current prediction.
3. **Deduction** uses `deductionVSA` to select implications and bind premises. Repeat on new consequences without repeating the same work on unchanged inputs.
4. **Decision** belongs to vsaLLM. Answer from available evidence, clarify, delegate an explicit goal or choose an authorized action.
5. **Execution** executes the chosen action. Inside `solve`, `proceduralVSA` chooses procedures and arguments. The executor evaluates the selected circuits and returns results, evidence and limitations.
6. **Update** records authorized effects and links each outcome to the goal it serves. The next decision sees completed work, results awaiting communication and outstanding requests.

### Learning from examples without the source program

For input/output pairs, search offline for compositions of elementary operations and previously induced procedures. Work backward from the required result to possible producers and forward from inputs to reusable intermediate computations. Execution traces can constrain the search when available. Retain alternatives consistent with observations. When hypotheses disagree on new inputs, our reference code can supply outputs specifically for those inputs.

Search can grow very expensive. Whole programs complement this method by exposing dependencies directly. If observations cannot distinguish hypotheses, preserve uncertainty. Never supply the desired algorithm manually.

### Boundary between language and procedures

Define elementary operations independently of the visitor's problem. Reuse jsMiniBrain semantics for functions, control flow and data flow. Never hide a complete algorithm inside an interpreter operation, a conclusion prepared by Deduction or a call to an external implementation. Publish and stabilize the language inventory before extraction. Every induced procedure must expand down to those operations. When a legacy operator includes an algorithm, treat its implementation as training material. Never reinstall it through custom lowering of its name.

Keep generators, checkers and reference implementations offline. Record which examples existing functions helped produce. Do not invent traces for input/output pairs. Distinguish data dependencies observed in an execution from general program behavior. A definition created in conversation stays local.

### How a circuit accesses the cognitive system

**A method can take an information source as an argument.** A computation may need a value known at invocation or a relation to query for objects discovered during execution. The latter is essential for general algorithms.

Use a common interface through SOP Lang references. The following roles describe proposed semantics. The exact schema remains open.

| Input | Capability |
|---|---|
| Identified value or collection | Consume knowledgeBase facts, confirmed sessionState, a history episode or an intermediate result visible in workingMemory. |
| Read-only access to a particular relation | Compute lookup keys during execution. Fix the relation, authorized scope and data version at invocation. Preserve references, sources, assumptions and missing evidence in results. |
| Another learned procedure | Apply a function selected by the responsible model or explicitly linked in the verified definition. The same method can use different transformations or criteria. |
| A supported Deduction conclusion | Consume the claim with its premises and limitations. Unproven implications stay open. |

**Outside the circuit.** vsaLLM sets goals and authorized scope. Each specialist chooses procedures and sources for its operation. Reading an already bound relation is part of execution. If a new source, deduction or unselected method is needed, return partial results and an outstanding input. Preserve the continuation. Retrieval and Deduction can prepare new possibilities. Resume the appropriate model. Goal changes require vsaLLM. No unrestricted access to text, other tools or session writes.

**From code to learning.** Separate data reads from computations on their results. Parameterize the source when it can vary independently of the method. Record both source selection and actual reads, including reads driven by intermediate values. Check reuse across different providers of the same relation. Arbitrary external code remains an unsupported dependency.

**Current basis.** jsMiniBrain has references between operations, functions, conditions, stateful iteration and execution traces. Its program-building policy can query a catalogue. The interpreter lacks this general interface. Reuse computational semantics and value links. Do not inherit the entire operation menu as elementary vocabulary.

### Three outputs of a training batch

1. **Procedures.** Compare solution structures and automatically extract common fragments. Check each candidate across solutions. Additional wordings of a problem can yield training examples without duplicating the library.
2. **Deduction and solution examples.** Separate premises for `derive` from goals for `solve`. Record visible methods, justified bindings and actual results. A useful method omitted during selection indicates a visibility problem.
3. **Conversation examples.** Train vsaLLM to use present evidence, identify goals requiring solution, delegate them and communicate results. Never expose future outcomes as facts.

From the first iteration every shared procedure must result from the learning process. If extraction fails, record the gap. Never fill it manually.

### Retaining goals across interruptions

**Executive control** means retaining goals across interruptions, abandoning an unsuitable strategy and resuming the right task. Give vsaLLM explicit goal records in `sessionState.goals`. Specialists cannot close conversation goals independently.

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

**Top down.** After delegation, `proceduralVSA` selects a general counting circuit from proceduralMemory. It binds customers to the collection input. The second input requires a predicate over one customer. The model opens a local definition, selects conjunction and needs two predicates. One checks country equality. The other comes from the visitor's definition. The policy chooses the two comparisons, their operands and their different boundaries.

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

A complete definition becomes a local candidate mechanically. Execution still requires an explicit selection by the responsible specialist. Once the specialist selects a definition for inspection, Retrieval exposes its body in workingMemory. Revising a binding copies the affected path to the root. Replacing an operator requires explicit operands, even when the old operands would fit. Preserve prior runs. Saving a new definition through a session write, using the new version in a report and running that report are separate, policy-selected effects. A check is an execution with public examples and a typed comparison. Hidden inputs remain entirely outside Decision.

The four actions describe semantics, not a promise of four network passes. Support a compact call with explicit bindings selected together where possible. Longer signatures can use repeated parameter and source selections. A draft can declare its parameters incrementally. Count all predictions and forward passes. Reject the design if the policy has to replay the entire definition of a known function to use it.

## 4. Responsibilities in the cognitive loop

Reading preserves syntax and source links from soplang-nlu. Retrieval supplies evidence and candidate definitions. Deduction exposes applicable conditions, contradictions and missing information. False and unknown remain distinct. An eligible customer with unknown spending makes an exact total uncertain.

vsaLLM sets the goal, asks for clarification, authorizes side effects, responds and stops the conversation turn. Within `solve`, `proceduralVSA` selects calls, argument references and computational retries. Within `derive`, `deductionVSA` selects deductions and their premises. Preserve the resulting dependencies and return evidence to the conversational model.

Execution can evaluate nested pure circuits and deterministic primitives. It has no implicit session writes, external I/O, native code execution or further discretionary tool selection. Each persistent effect needs an explicit policy-selected action naming its subject and content. Update records the authorized effects and preserves the history of invocations. Private definitions stay local. The shared library accepts only independently reviewed, sourced definitions.

### 4.1 When one circuit can consume another's result

- **Identity.** Preserve producer, inputs and subject. Results about one subject can share a reference. For separate collections, the responsible specialist selects the join key. Position and equal values alone cannot establish identity.
- **Meaning.** Declare preconditions and guarantees. Evidence may suffice for one subgoal and fall short for another. Preserve partial results, proven claims, unresolved conditions and stop reason. An unknown value can carry bounds only when its premises justify them. Internal algorithm selection must preserve the objective chosen by Decision.
- **Assumptions.** A simulation can hide or change one attribute without changing confirmed reality. Track scenario and supporting sources, including the version of a collection used as a whole. Corrections invalidate only affected support. Retracting a premise does not prove its opposite.
- **Execution.** An open input allows further planning. Reject missing mandatory bindings at execution even with one candidate. After the responsible specialist selects a run, only explicit dependencies inside the chosen pure circuit authorize automatic internal computation.
- **Delivery.** Decision identifies the goals each answer addresses. Distinguish computation from actual communication. A clause can express several requests. A call cannot claim every sentence in the part. Even complete clause linkage cannot prove every request was answered.

## 5. What the current implementation supports

- `src/vsa/contract.mjs` and `src/vsa/calls.mjs` already let Decision point to typed wires. Tool argument slots and class masks are fixed when the menu is built. Represent variable signatures with explicit parameter references. Validate each binding against the chosen call or draft rather than trusting a broad slot mask.
- `src/vsa/encoder.mjs` and `src/vsa/words.mjs` currently encode addresses and structural features. The lexical path is specific to `vm.value`. Link sourced meaning and role evidence to the selectable reference and verify it reaches the candidate representation. A description stored only in a tool payload is invisible to Decision.
- `src/cognitive/loop.mjs` already appends outcomes between choices. Turn newly bound parameters and definitions into selectable outcomes and refresh the local selection context. Keep identities stable across focus changes, training replay and browser execution. The current missing-slot stop cannot serve as learned repair.
- The historic `exp/jsminibrain@a189800` worktree provides pure expression graphs, typed parameters, helper calls, collection operations, limited lexical capture, SOP Lang serialization and a direct interpreter. Reuse those semantics. General nested scopes, callable session definitions, historical versions and model-directed decomposition need explicit design. Keep the old editor, JavaScript export, native runner and separate weights outside inference.
- Review 22 identified remaining broad story writes after a single selected fact. Resolve them before allowing mixed persistent and hypothetical operations. A trial calculation must never establish a session fact.

## 6. How to learn which procedure fits

**Three distinct decisions.** `deductionVSA` starts from evidence, `proceduralVSA` starts from a delegated goal and vsaLLM controls the conversation. Each receives a view appropriate to its prediction.

### 6.1 Retrieval and transfer

“Find the fastest schedule” resembles “Find a possible schedule”. Feasibility is insufficient for an optimality claim. Assigning workers to jobs and assigning machines to orders may have the same structure despite different language. In analogy studies, surface similarities aided retrieval while shared relational structure influenced judgments of transfer soundness. [Gentner, Rattermann and Forbus](https://pubmed.ncbi.nlm.nih.gov/8243045/)

- **Retrieve.** Encode each versioned procedure description once. Encode the current reading, any active goal, caller's expected result and visible references. The initial retrieval may have no goal yet. Never supply it from a reference solution. On a new subgoal or changed evidence refresh the candidates.
- **Assess fit.** Compare roles, relationships, units, assumptions, allowed effects and result guarantees. Surface alternatives, violated conditions and the possibility that none applies. Start with procedures and conditions, without prefilled bindings.
- **Choose.** The specialist selects methods and binds their inputs. vsaLLM chooses what to ask or communicate and which effects to authorize.
- **Learn.** At each training state, reward retrieval of verified procedures that contribute to a solution. A similar method with a demonstrably violated precondition supplies a negative. Leave untried procedures unlabeled. Vary names, domains and situations where no available method fits.

### 6.2 Missing cognitive capabilities

Research distinguishes memory for facts and events from skills and habits. Our inspectable SOP Lang procedures are an engineering analogy, with no claim that human memory uses this representation. [Memory systems overview](https://pubmed.ncbi.nlm.nih.gov/23964880/)

**Executive control and goal resumption.** Working memory, inhibition and flexibility are core executive functions. Retrieving a pending goal can depend on cues after interruption. [Diamond](https://pubmed.ncbi.nlm.nih.gov/23020641/) · [Altmann and Trafton](https://doi.org/10.1207/S15516709COG2601_2)

Each model-selected goal in `sessionState.goals` links to its request span, promised result, parent, dependencies, pending input, evidence and delivered response. An open question about team size stays tied to its goal through interruptions. If two questions could take “two” as the answer, present both references. The policy can clarify. STOP ends the current decision sequence. A blocked goal can outlive the turn. Cancellation and explicit corrections must be distinguished from suspension. Preserve prior results that still have support.

A goal record can track only what the policy noticed. Also surface source fragments without links to an effect or answer. Train the distinction between an omitted question and background material. Never generate a hidden list of intended actions by parsing each clause.

**Monitoring results.** Confidence can diverge from task performance. [Fleming](https://pubmed.ncbi.nlm.nih.gov/37722748/)

The scheduling example below admits a feasible 13-hour plan and a better 10-hour one. Record applicability, execution outcome, constraint satisfaction and evidence for the requested claim separately. Exhausted search alone cannot establish optimality. A repeated failed attempt with unchanged inputs should be visible to Decision. proceduralVSA can change methods within the same goal. vsaLLM chooses whether to seek information or communicate uncertainty.

**Source monitoring.** Using a remembered claim depends on attributing its origin correctly. [Johnson, Hashtroudi and Lindsay](https://pubmed.ncbi.nlm.nih.gov/8346328/)

“What if B has started?” is a simulation. “B has started” may update the session. “You wrongly assumed B had started” disputes a premise. Preserve source and status separately. Retract only conclusions that lose their last support. Use history for concrete episodes rather than adding a second log.

### 6.3 Boundary between deduction and selected procedures

Deduction may expose a supported connection between towns through a third town. Choosing to minimize travel time or price belongs to vsaLLM. Applicability checks and selected execution can share elementary operations. Arbitrary retrieved procedures cannot automatically run inside Deduction. A tool may never replace the selected objective.

The current implementation holds one general open question and multiple correction offers. It computes coverage after STOP. In some graph questions the current code can identify the objective and run the computation before Decision. Future reporting must distinguish conclusions prepared by Deduction from a method actually selected by vsaLLM. The proposed architecture removes such advance choices for learned computations. These are source observations. Their performance impact has not been measured here.

**End-to-end example.** In a fully specified network A–C costs 9, A–B costs 2 and B–C costs 3.

- Fewest links from A to C gives the direct route, one link.
- “And the cheapest?” preserves the endpoints, changes the objective and gives A–B–C at cost 5.
- “What if B–C has no known price?” leaves a direct route available but no proof it is cheapest. The trial does not delete a confirmed session price.

vsaLLM sets the objective and endpoints. `proceduralVSA` selects a method that respects them. Available prices must never change the chosen objective.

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
4. **Recover reusable functions.** Use source boundaries as candidates alongside shared fragments across boundaries. Preserve the original graph and alternative checked decompositions even where candidates overlap. Infer remaining preconditions along each active branch and retain unresolved requirements explicitly. For repeated typed subgraphs, canonicalize local names and preserve parameter roles, order and data flow. Turn differing inputs into explicit parameters only when supported, then verify each reconstructed parent on fresh inputs. A recurring graph is an offline candidate for a reviewed, sourced function. A text-to-answer lookup or a full benchmark solution placed in either shared store is disallowed. Freeze each candidate library before evaluation.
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

First match and verify earlier learned definitions. Compare uncovered fragments and recurring combinations of calls. Check whether boundaries are useful for subproblems expressed in requests. Frequency alone is insufficient. Group normalized fragments by operator, type, arity, control structure and dependency fingerprints. Avoid an all-pairs scan. Rename locals consistently and keep shared references, operand order, evaluation order and effect dependencies. Only apply algebraic identities with appropriate evidence for types, precision, error behavior and units.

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
