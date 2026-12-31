# Cognitive Architecture of `vsaLLM`

## Approved architecture for the next version

The [delegation rules](AGENTS.md#1-model-integrity-rule-zero-bypasses) define three learned responsibilities. These changes are planned. The current browser model still uses the path described below.

| Prediction | Input from `workingMemory` | Learned decision |
|---|---|---|
| `deductionVSA` | New or revised information, linked subjects, supported premises and applicable deduction procedures | Which implications to derive and which premises support them, including before a question exists |
| `vsaLLM` | Current reading, conversational state, relevant evidence, doubts, outstanding questions and results | Intent, whether an existing result suffices, whether to request a solution, authorized updates, reply and stop |
| `proceduralVSA` | The delegated goal and constraints, relevant facts, available methods, intermediate results and incomplete inputs | Which solution procedures to apply, with which references and in which combination |

A shared logical `proceduralMemory` contains two collections of learned methods. Both can reuse the same lower-level circuits. Their choices are attributed separately. `derive` runs on new evidence. `solve` requires a goal from vsaLLM. Neither operation grants permission to commit or reply.

### Selecting a working view

Start from a change or goal and follow explicit subject, relation, premise, scope and version links. New information can matter before any question arrives. Track unresolved alternatives and whether retrieval was incomplete. Refresh the selection on a relevant change, new result or request for more evidence. An omitted item is not evidence of absence. The selection mechanism must be reproducible at training and inference and must never receive target actions or future answers.

Use shared references rather than three independent copies of truth. Record premise dependencies in session state so a later correction can invalidate a result even when it is outside the current view. Do not count equivalent derivations repeatedly. Stop incremental work when there is no new supported change or report interrupted work. A selected circuit receives only bound values, functions and scoped read-only relations. A pure calculation may traverse a large collection without putting every element into neural input.

## Current implementation and comparison baseline

The following describes the existing single-policy implementation, including limitations. It is not a specification for the three-model path.

## 1. Four Kinds of Information

| Component | Question Answered | Contents & Lifetime in `vsaLLM` |
|---|---|---|
| **`knowledgeBase`** | What is known about the world? | Sourced public facts, taxonomy, places, commonsense triples, units, and closed-class grammar. Shared across sessions; never mutated by visitor claims. |
| **`sessionState`** | How do things stand now? | Current confirmed conversation-local facts (visitor, assistant, third parties, events, trips, quantities/durations with units), active `focus`, and any `openQuestion` or `pendingOffer` awaiting confirmation. Zero drawing scene, zero personality trait scores. |
| **`history`** | What happened, and in what order? | Ordered sequence of exchanges: visitor message & reading, assistant reply, offered options/propositions, tool calls & typed outcomes (including `miss` and `rejected`), and prior values before corrections. |
| **`workingMemory`** | What is needed for this part of the message? | Per-part referents (`@wm.r*`), retrieved session/public facts (`@wm.f*`), derived conclusions with premises and unit-converted comparisons (`@wm.c*`), active pending offers (`@wm.offer*`), explicit ambiguities (`@wm.d*`), and nothing-found items (`@wm.n*`). Rebuilt per message part whenever `sessionState` changes. |

### Conversation-Local Boundary
Claims spoken in a conversation — such as *"My train leaves at seven"* or *"I spent two nights in Riga and five in Oslo"* — belong strictly to `sessionState` and `history` (`origin: "told"`). They never enter `knowledgeBase` and never produce personality scores.

## 2. The Six-Step Path Per Message Part

1. **Reading (`syntacticChunker`)**
   Converts the visitor message into `syntactic-chunk` wires and partitions multi-clause turns into semantically independent message parts (for example splitting `"Yes. So which was longer?"` into Part 1 `"Yes."` and Part 2 `"So which was longer?"` so Part 1's state update is visible to Part 2).
2. **Retrieval (`retrieveFromSession` + `retrieveFacts`)**
   Finds candidate referents, open questions/offers from `history`, relevant `sessionState` facts/quantities, and sourced `knowledgeBase` records. Keeps competing matches visible rather than guessing.
3. **Deduction (`deriveConclusions`)**
   After initial retrieval, runs up to three rounds of deduction, stopping early when nothing is added. Performs unit conversion (`1 week = 7 days`, `hours ↔ minutes`, `km ↔ m`), comparative ranking with exact differences (`"Riga, by three nights"`), tie detection, non-universal quantifier guarding (`"Some A are B"` → `unknown`), and multi-hop taxonomic/commonsense deduction. Some current graph questions have an objective inferred and a result computed in advance. Record this separately and exclude that implicit choice from the new path.
4. **Decision (`vsaLLM`)**
   Receives current lexical/value spans, active open question/offer from `history`, relevant conversational register wires, and compact `workingMemory` wires with selectable `@wm.*` IDs. Predicts one VSA call vector unbound into `(tool, slot_1, ..., slot_k)` or `STOP`, recording `vsaPerplexity`, `resonanceMargin`, `cleanupEntropy`, `explanatoryCoverage`, and `stepMdl`.
5. **Execution (`src/tools/executor.mjs`)**
   Executes the single model-selected tool against `workingMemory` and `sessionState`, returning a distinguishable typed outcome (`found` with count/items, `miss`, `contradiction`, `ambiguous`, `pending`, or `rejected` with reason) appended to the circuit before the next Decision step.
6. **Update (`src/cognitive/loop.mjs`)**
   Commits confirmed facts and confirmed corrections to `sessionState`, updates `openQuestion` / `pendingOffer` (closing an open question **only** when answered or cancelled), and appends the complete exchange trace to `history`.
