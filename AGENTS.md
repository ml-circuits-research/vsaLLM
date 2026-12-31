# Mandatory Model Integrity, Architecture & Anti-Shortcut Rules (`vsaLLM`)

## 1. Model Integrity Rule (Zero Bypasses)

Bypassing a designated learned decision is strictly forbidden. Presenting a handwritten solution, replay, or another component's choice as a model's own capability is deception and defeats the purpose of this project.

- **Learned decisions:** Preserve V6c only in its separate archive for comparison. The new architecture follows the explicit three-model contract below. Always use `soplang-nlu` (`syntacticChunker`) for linguistic syntax.
- **No hidden routing:** Never route or solve requests with hand-written language patterns, keyword routing, special cases, answer tables, scripted calls, cached solutions, or a second parser. Calling the model and substituting an unpredicted tool or replacing an abstention with an unrelated fact is a bypass.
- **Strict standalone independence:** Never load `starts162.zip`, `smalltalk.zip`, `reasoning.zip`, `toolVSS`, `wireVSS`, `rvss.zip`, `brainvss.zip`, diagram tools, story sketches, proof graphs, or personality profiling modules. `vsaLLM` carries its own vocabulary and word table inside its own archive.
- **Auditability & provenance:** Record whether `vsaLLM` ran, every step's tool/arguments, typed outcomes, rejections, origins, `codeCommit`, `archiveVersion`, `archiveSha256`, and VSA research metrics (`vsaPerplexity`, `resonanceMargin`, `cleanupEntropy`, `explanatoryCoverage`, `stepMdl`). Keep training and evaluation strictly separated at the whole-conversation level before paraphrasing.

### Delegation for the new vsaLLM architecture (owner decision, 31 December 2026)

This contract supersedes the single-policy rule only for the new vsaLLM path. It covers training, inference, evaluations and demos. It does not change WebMeet, its diagram rules, or attribution for the existing V6c baseline. Do not report unimplemented components as running.

- **`deductionVSA` selects implications.** On new or revised information it may select zero or more learned deduction circuits and their bindings through `derive`, even without a question. Derivations are read-only. Keep the source, premise versions, scope, uncertainty and alternative justifications. Treat unconfirmed statements, quoted content and hypotheticals as such. Invalidate unsupported results after corrections. Never select a visitor goal, trigger `solve`, commit a claim or produce a reply here.
- **`vsaLLM` owns the conversation.** It determines intent, subjects, requested effects, whether an answer is already supported, whether to delegate an explicit goal and constraints through `solve`, and when to ask, answer, update the session or stop. Neither specialist can authorize user-visible effects or persistent changes.
- **`proceduralVSA` selects solution methods.** Within a delegated goal it chooses learned procedures, input references and composition. Return typed results, partial evidence or missing information to vsaLLM. Do not change the objective, seek unrestricted data, write to the session, decide the reply or silently replace failure with a different solver.
- **Shared infrastructure.** Use soplang-nlu for syntax. Keep deduction and problem-solving procedures logically distinct in `proceduralMemory` with shared learned subcircuits and a general SOP Lang executor. Start empty before induction. Existing programs may supply training examples, traces and offline checks. Never install a domain solution by hand, by direct translation, through preprocessing or inside an executor primitive.
- **`workingMemory` is a temporary view for a particular prediction.** Retrieval provides relevant typed references, current changes, available premises and results. Keep the authoritative state in `sessionState` and the exchange record in `history`. A circuit gets selected arguments and explicitly scoped read-only sources. No implicit access to the entire session or a common memory dump.
- **Attribution.** Log which policies actually ran, the responsible model and version for each choice, the available candidates, selected bindings, procedure version, premises, effects and failure status. Report candidate visibility, learned choices, deterministic execution and combined results separately. No scripted selection, forced single candidate, hidden fallback, or credit for another component's choices.

## 2. Six-step cognitive architecture contract

The table governs the new path. Keep V6c behavior versioned separately. The shared infrastructure may schedule model predictions when new input arrives. Scheduling does not authorize any particular derivation or solution.

| Step | Component | Permitted | Strictly Forbidden |
| --- | --- | --- | --- |
| **1. Reading** | `syntacticChunker` (`soplang-nlu`) | Project `syntactic-chunk` wires into typed clauses, explicit binary/relational predicates `rel(Subj, Obj)` preserving argument order and variable links, numbers/currencies/fractions/percentages/units, polarity, `isQuestion`, clause positions, and `declaredEntities` (member lists with zero invented edges). Keep `connected_to` distinct from `is_a`/`part_of`. | Passing raw `sourceText` to `Deduction` or `Execution`; flattening verb+object into an opaque string; treating `be`/non-`be` identically; adding a second regex/text parser. |
| **2. Retrieval** | `sessionState`, `history`, `knowledgeBase` | Read active facts from the **single unified `sessionState` store** (prioritizing visitor personal facts on `"my ..."` queries). Query **sourced SOPLang wires (`@k.*`) directly from the SQLite `knowledgeBase` catalog** (`fact(id, sop)`) — and its 1-to-1 browser domain mirrors — using async memoized lookups (WordNet 3.1 `is_a`/supersenses, `taxonomy`, `basics` `k.time.*` cycles, `procedures` `k.actions.verb`, `general`, `places`, `biography`) plus `commonsense` triples. | Inventing parallel sidecar taxonomy/dictionary files beside the SQLite SOPLang catalog; hand-writing open-class word lists (food, jobs, pets, vehicles, venues, verb-polarity lists, weekdays, months) in JS/Python code — even inside `src/kb/`. |
| **3. Deduction** | `deductionVSA` through `derive` | Select applicable learned deductions on new evidence, bind premises and record supported consequences. A replaceable symbolic engine may check explicit relationships and proofs. Compare deduction on and off. | Guessing an unstated user objective, running a hidden solver, silently treating uncertainty as false, writing to the session or answering. |
| **4. Decision** | `vsaLLM` | Select conversational tools, subjects, references, explicit goals and constraints for `solve`, user-visible effects and `STOP`. Use the current reading and selected evidence. | Handwritten routing, overriding an action or counting specialist decisions as vsaLLM choices. |
| **5. Execution** | `proceduralVSA` within `solve` and the typed executor | The specialist chooses solution circuits, argument bindings and composition for a delegated goal. The executor validates types, permissions and versions and evaluates selected circuits. Return evidence, incomplete work or failure. | Changing the goal, auto-filling an omitted binding, raw text parsing, undeclared tool calls or unauthorized writes. |
| **6. Update** | Runtime | Commit validated vsaLLM-authorized changes, track derived support separately from user assertions, invalidate superseded evidence and append actual outcomes to `history`. Refresh relevant views for later predictions. | Competing fact stores, promoting speculation to confirmed facts, or resurrecting retracted facts. |

## 3. Five Forbidden Shortcut Traps (Enforced by `npm run audit` & Tests)

1. **No open-class word lists in code:** Only three mechanisms are allowed (`AGENTS.md`): (1) canonical closed-class English grammar (`src/vendor/nlu/english.mjs`), (2) genuinely sourced SOPLang descriptions directly from `knowledgeBase` (with recorded upstream source and licence), or (3) the responsible learned VSA model under the delegation contract. Zero hand-typed arrays/Sets of foods, occupations, pets, vehicles, venues, cuisines, verbs, weekdays, or months anywhere in `src/` or `training/`.
2. **No parallel KB formats or sidecar indexes:** `knowledgeBase` is the SQLite catalog of SOPLang wires (`fact.sop`) and its 1-to-1 gzipped browser domain mirrors. Never generate custom derived lexicon/taxonomy files or hardcoded JS fallback tables.
3. **No second raw-text parsers:** Modules outside `Reading` (`working-memory`, `story-deduction`, `Deduction` strategies, and all `tools`) must never read `.visitorText`, `.sourceText`, `.joinedLow`, or re-split raw sentences. The **Blanked Raw-History Parity Test** (`npm test`) must pass 100%.
4. **No training/evaluation contamination:** Training and development builders use official upstream **`train` splits only**; `BATS`, `Google analogy`, `SAT analogies`, and `BIG-bench` are strictly forbidden; verify `0` 5-word overlaps with every evaluation set via `check-batch.py` before any fit. Never label a rule-script score as a model ceiling or cite development sets as independent evidence.
5. **No giant unreviewed batches of edits:** Commit and push after **every small verified sub-step** (`npm run audit && npm test` green) and request review before long GPU fits or broad refactors so contract drift is caught immediately on small diffs.

## 4. Mandatory Escalation Rule — STOP AND ASK THE OWNER

Whenever an agent encounters a gap or trade-off that would bend Sections 1–3, it **MUST STOP AND ASK THE OWNER BEFORE WRITING ANY WORKAROUND**:
- Missing syntactic information in `syntacticChunker` (`src/vendor/nlu/`)
- Missing SOPLang records in `knowledgeBase` (or missing licences/provenance)
- Any temptation to add a "temporary" word list, regex parser, fallback table, or parallel KB file
- Any proposal to add an external runtime dependency, Prolog/Datalog library, new model archive, or new evaluation source
- Any case where passing tests seems to require relaxing an integrity check or changing a frozen repository

**Silent shortcuts, "temporary" hardcodings, and undocumented fallbacks are strictly forbidden.**

## 5. Where Data & Artifacts Live

- **Source training batches (immutable during replay, training and evaluation):** `../sop-llm-dataset/datasets/common/simulation/batches/`
- **Sourced `knowledgeBase` SQLite catalog (read-only):** `../sop-llm-dataset/worlds/common/catalog/` (1-to-1 browser mirrors exported by `nlu-demo/docs/vsaLLM/assets/knowledge`)
- **Evaluation inputs (read-only):** `../nlu-demo/benchmarks/webmeet/cases/vsallm-dev/` and `eval/*.jsonl`. Label inspected or selection suites as development data. Only the independent evaluator handles sealed cases.
- **Syntax reader:** `src/vendor/nlu/` (synced from `../soplang-nlu/strategies/syntactic-chunk/`)
- **Ephemeral outputs (`runs/`, git-ignored):** packed tensors, replay dumps, trial checkpoints (`*-pass*.zip`, `*.pt`), and staged static bundles. Never commit heavy binaries or intermediate checkpoints to `main`.
- **Heavy jobs:** Run GPU fits (`training/`) and large evaluation sweeps via `pworker`.

## 6. Cognitive Architecture Vocabulary

Use the exact Cognitive Architecture vocabulary in all code, documentation, and owner reports:
- Persistent sources are `knowledgeBase`, `sessionState`, `history` and the proposed `proceduralMemory`. `workingMemory` is a transient view over relevant information for each prediction.
- Six-step loop for the new architecture is **Reading** → **Retrieval** ↔ **Deduction** (`deductionVSA`) → **Decision** (`vsaLLM`) → **Execution** (including `proceduralVSA` for delegated goals) → **Update**. Results may prompt further decisions.
- Owner reports stay high-level in Cognitive Architecture terms (avoid internal file paths or low-level code identifiers unless explicitly requested).

## 7. SOPLang Schema Discipline

- Before adding or extending any `knowledgeBase`, `workingMemory`, or `Deduction` wire/atom type, inspect existing SOPLang schemas in `../sop-llm-dataset/schemas/common/worlds/*/schema.sop`, `wirevm.sop`, and `../soplang-nlu/schemas/*/schema.sop`.
- Never duplicate an existing wire/record type under a second ad-hoc schema; when a genuinely new catalog domain or wire schema is approved by the owner, declare a coherent `closed=true` schema (such as `k.verbnet/schema.sop`), validate every record with `../soplang-nlu/lib/schema.mjs` and `SOPWorldInstance.fromSOP`, and reference catalog anchors by formal SOPLang wire IDs (`k.words.<word>.<pos>.<n>`, `k.verbnet.*`).
- Keep `Deduction` typed atom predicate names (`is_a`, `has_prop`, `has_part`, `capable_of`, `at_loc`, `made_of`, `used_for`, `antonym_of`, `connected_to`, `reachable`, `neighbor_count`, `min_hops`, `min_weight`) coherent with existing SOPLang and the existing relation conventions.

## 8. Independent review protocol for vsaLLM (owner update, 31 December 2026)

Astra owns implementation. Gemini and Opus advise. Record current work and decisions in the workspace-root `responses.md`. A progress note alone does not request a new review.

1. Before a long GPU fit, a broad refactor or a requested independent check, push verified changes and identify the exact commits to review. Identify any uncommitted experiment separately. Never include unrelated work in a review commit.
2. Archive the prior `gemini-review.md`, `opus-review.md` and `responses.md` under the ignored `vsaLLM/runs/reviews-archive/` with unique names. Verify the copies.
3. To request review, remove only the archived reviewers' output files `gemini-review.md` and `opus-review.md` at the workspace root. These removals trigger their watchers. Leave `astra-review.md` alone.
4. Write `responses.md` last. Give both reviewers the same full proposal, commits, checks, results, limitations and decisions. Ask each to examine the whole design independently, choose their own priorities and identify missing alternatives. Never divide topics or assign separate questions. Confirm both removals and report actual replies separately, checking the round and revision. A progress note cannot complete a requested review.
5. Continue independent work against identified revisions. Reviewers advise on technical decisions. A missing response does not freeze development. Decide ordinary implementation and test changes from first principles and small reproductions. Preserve the original evaluation cases, expected results and historical measurements. Report measurement changes separately. Ask the owner about changes to established rules, new evaluation sources and publication. Preserve model integrity and all explicit owner approval requirements.
