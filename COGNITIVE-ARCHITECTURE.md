# Cognitive Architecture of `vsaLLM`

Based on the project-wide Cognitive Architecture (29 December 2026), specialized for `vsaLLM` as a single standalone `smallBrain` with zero diagram or personality-profiling state.

This document describes the existing four stores. The [proposed revision](CIRCUITS.md) adds `proceduralMemory`, a distinct collection of versioned methods, and a record of unfinished goals in `sessionState`. The proposed collection starts empty before learning. Its methods come from automatically discovered structure in training solutions. Existing solvers can support data production and independent comparison offline. A proposed `proceduralVSA` retrieval function ranks methods. Only vsaLLM selects calls and STOP. These additions have not shipped.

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
   Alternates with Retrieval up to a fixed point (`MAX_ROUNDS = 3`). Performs unit conversion (`1 week = 7 days`, `hours ↔ minutes`, `km ↔ m`), comparative ranking with exact differences (`"Riga, by three nights"`), tie detection, non-universal quantifier guarding (`"Some A are B"` → `unknown`), and multi-hop taxonomic/commonsense deduction. Never selects a tool or emits a reply.
4. **Decision (`vsaLLM`)**
   Receives current lexical/value spans, active open question/offer from `history`, relevant conversational register wires, and compact `workingMemory` wires with selectable `@wm.*` IDs. Predicts one VSA call vector unbound into `(tool, slot_1, ..., slot_k)` or `STOP`, recording `vsaPerplexity`, `resonanceMargin`, `cleanupEntropy`, `explanatoryCoverage`, and `stepMdl`.
5. **Execution (`src/tools/executor.mjs`)**
   Executes the single model-selected tool against `workingMemory` and `sessionState`, returning a distinguishable typed outcome (`found` with count/items, `miss`, `contradiction`, `ambiguous`, `pending`, or `rejected` with reason) appended to the circuit before the next Decision step.
6. **Update (`src/cognitive/loop.mjs`)**
   Commits confirmed facts and confirmed corrections to `sessionState`, updates `openQuestion` / `pendingOffer` (closing an open question **only** when answered or cancelled), and appends the complete exchange trace to `history`.
