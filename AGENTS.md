# Mandatory Model Integrity, Architecture & Anti-Shortcut Rules (`vsaLLM`)

## 1. Model Integrity Rule (Zero Bypasses)

Bypassing `vsaLLM` to solve a user request is strictly forbidden. Presenting a handwritten solution, a replay, or another model's work as a capability of `vsaLLM` is deception and defeats the purpose of this research repository.

- **Single learned policy:** `vsaLLM` alone decides the kind of message, which tools to call, their subjects and argument references, their order, and when to `STOP`. Use `soplang-nlu` (`syntacticChunker`) for all linguistic syntax.
- **No hidden routing:** Never route or solve requests with hand-written language patterns, keyword routing, special cases, answer tables, scripted calls, cached solutions, or a second parser. Calling the model and substituting an unpredicted tool or replacing an abstention with an unrelated fact is a bypass.
- **Strict standalone independence:** Never load `starts162.zip`, `smalltalk.zip`, `reasoning.zip`, `toolVSS`, `wireVSS`, `rvss.zip`, `brainvss.zip`, diagram tools, story sketches, proof graphs, or personality profiling modules. `vsaLLM` carries its own vocabulary and word table inside its own archive.
- **Auditability & provenance:** Record whether `vsaLLM` ran, every step's tool/arguments, typed outcomes, rejections, origins, `codeCommit`, `archiveVersion`, `archiveSha256`, and VSA research metrics (`vsaPerplexity`, `resonanceMargin`, `cleanupEntropy`, `explanatoryCoverage`, `stepMdl`). Keep training and evaluation strictly separated at the whole-conversation level before paraphrasing.

## 2. Six-Step Cognitive Architecture Contract (Permitted vs Strictly Forbidden)

| Step | Component | Permitted | Strictly Forbidden |
| --- | --- | --- | --- |
| **1. Reading** | `syntacticChunker` (`soplang-nlu`) | Project `syntactic-chunk` wires into typed clauses, explicit binary/relational predicates `rel(Subj, Obj)` preserving argument order and variable links, numbers/currencies/fractions/percentages/units, polarity, `isQuestion`, clause positions, and `declaredEntities` (member lists with zero invented edges). Keep `connected_to` distinct from `is_a`/`part_of`. | Passing raw `sourceText` to `Deduction` or `Execution`; flattening verb+object into an opaque string; treating `be`/non-`be` identically; adding a second regex/text parser. |
| **2. Retrieval** | `sessionState`, `history`, `knowledgeBase` | Read active facts from the **single unified `sessionState` store** (prioritizing visitor personal facts on `"my ..."` queries). Query **sourced SOPLang wires (`@k.*`) directly from the SQLite `knowledgeBase` catalog** (`fact(id, sop)`) — and its 1-to-1 browser domain mirrors — using async memoized lookups (WordNet 3.1 `is_a`/supersenses, `taxonomy`, `basics` `k.time.*` cycles, `procedures` `k.actions.verb`, `general`, `places`, `biography`) plus `commonsense` triples. | Inventing parallel sidecar taxonomy/dictionary files beside the SQLite SOPLang catalog; hand-writing open-class word lists (food, jobs, pets, vehicles, venues, verb-polarity lists, weekdays, months) in JS/Python code — even inside `src/kb/`. |
| **3. Deduction** | Pluggable `Deduction` Strategy (`buildWorkingMemory`) | Execute an **abstract, replaceable inference-engine strategy** (starting with our compact zero-dependency Datalog strategy, swappable with Prolog/SMT/other engines without changing `Reading`, `Decision`, or `Execution`) over active typed facts and `knowledgeBase` relation properties (symmetric vs transitive). Keep open-world `unknown` distinct from derived `false`, preserve full provenance (`said` vs `derived`, exact `premises`), and keep competing readings visible as doubts. Report evaluations both with Deduction ON and Deduction OFF. | Re-reading raw `history[].visitorText` or `sourceText`; hard-wiring inference rules to a single engine API; silently picking one reading when ambiguous; letting `Deduction` select a tool or emit a call; computing recency after hash permutation. |
| **4. Decision** | `vsaLLM` (single learned VSA policy) | Select tools, `@wm.*` / `@v*` / `@b*` / `@verdict.*` handles over de-lexicalized structural roles and inter-wire `ref` pointers, order of calls, and `STOP`. Read-only descriptive metadata atoms (such as `hasOffer`, `hasPreparedFacts`, `hasRelationalClause`) are allowed when they choose nothing. | Keyword routing, scripted calls, rule-based tool selection, hidden fallback solvers, or post-decision overrides/substitutions. |
| **5. Execution** | Selected tool | Validate typed arguments against `workingMemory` and the unified `sessionState` store; guard `session-remember` and `reason-assert` against storing interrogative clauses; abstain honestly (`wm.doubt`) when quantitative problem spans remain unused or incompatible. | Raw-text regexes over `joinedLow` or forwarded raw request words; auto-picking conclusion `#1`; treating prefix-matching IDs as invented isolated graph nodes; invoking an extra unpredicted tool. |
| **6. Update** | Runtime (`loop`) | Commit validated outcomes into the **single unified `sessionState` told-fact store** (tagged `personal` / `story` / `rule` / `entities`), deactivating superseded facts (`active = false`) on correction, updating conversational `focus`, and appending the exchange to `history`. | Maintaining two competing mutable fact stores (`session` vs `reason`) that shadow each other; resurrecting retracted facts during later turns. |

## 3. Five Forbidden Shortcut Traps (Enforced by `npm run audit` & Tests)

1. **No open-class word lists in code:** Only three mechanisms are allowed (`AGENTS.md`): (1) canonical closed-class English grammar (`src/kb/grammar.mjs`), (2) genuinely sourced SOPLang descriptions directly from `knowledgeBase` (with recorded upstream source and licence), or (3) the learned `vsaLLM` VSA head. Zero hand-typed arrays/Sets of foods, occupations, pets, vehicles, venues, cuisines, verbs, weekdays, or months anywhere in `src/` or `training/`.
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
- **Sourced `knowledgeBase` SQLite catalog (read-only):** `../sop-llm-dataset/worlds/common/catalog/` (1-to-1 browser mirrors exported by `scripts/export-kb-shards.mjs`)
- **Evaluation inputs (read-only):** `../nlu-demo/benchmarks/webmeet/cases/vsallm-dev/` and `eval/*.jsonl`. Label inspected or selection suites as development data. Only the independent evaluator handles sealed cases.
- **Syntax reader:** `src/vendor/nlu/` (synced from `../soplang-nlu/strategies/syntactic-chunk/`)
- **Ephemeral outputs (`runs/`, git-ignored):** packed tensors, replay dumps, trial checkpoints (`*-pass*.zip`, `*.pt`), and staged static bundles. Never commit heavy binaries or intermediate checkpoints to `main`.
- **Heavy jobs:** Run GPU fits (`training/fit_vsallm.py`) and large evaluation sweeps via `pworker`.

## 6. Cognitive Architecture Vocabulary

Use the exact Cognitive Architecture vocabulary in all code, documentation, and owner reports:
- Information stores: `knowledgeBase`, `sessionState`, `history`, `workingMemory`
- Six-step loop: **1. Reading** → **2. Retrieval** ↔ **3. Deduction** → **4. Decision** (`vsaLLM`) → **5. Execution** → **6. Update**
- Owner reports stay high-level in Cognitive Architecture terms (avoid internal file paths or low-level code identifiers unless explicitly requested).

## 7. SOPLang Schema Discipline

- Before adding or extending any `knowledgeBase`, `workingMemory`, or `Deduction` wire/atom type, inspect existing SOPLang schemas in `../sop-llm-dataset/schemas/common/worlds/*/schema.sop`, `wirevm.sop`, and `../soplang-nlu/schemas/*/schema.sop`.
- Never duplicate an existing wire/record type under a second ad-hoc schema; when a genuinely new catalog domain or wire schema is approved by the owner, declare a coherent `closed=true` schema (such as `k.verbnet/schema.sop`), validate every record with `../soplang-nlu/lib/schema.mjs` and `SOPWorldInstance.fromSOP`, and reference catalog anchors by formal SOPLang wire IDs (`k.words.<word>.<pos>.<n>`, `k.verbnet.*`).
- Keep `Deduction` typed atom predicate names (`is_a`, `has_prop`, `has_part`, `capable_of`, `at_loc`, `made_of`, `used_for`, `antonym_of`, `connected_to`, `reachable`, `neighbor_count`, `min_hops`, `min_weight`) coherent with existing SOPLang and `menu.mjs` relation conventions.

## 8. Independent review protocol for vsaLLM (owner update, 31 December 2026)

Astra owns implementation. Gemini and Opus advise. Record current work and decisions in the workspace-root `responses.md`. A progress note alone does not request a new review.

1. Before a long GPU fit, a broad refactor or a requested independent check, push verified changes and identify the exact commits to review. Identify any uncommitted experiment separately. Never include unrelated work in a review commit.
2. Archive the prior `gemini-review.md`, `opus-review.md` and `responses.md` under the ignored `vsaLLM/runs/reviews-archive/` with unique names. Verify the copies.
3. To request review, remove only the archived reviewers' output files `gemini-review.md` and `opus-review.md` at the workspace root. These removals trigger their watchers. Leave `astra-review.md` alone.
4. Write `responses.md` last with commits, checks, results, known limitations, decisions and focused questions. Confirm the signals and tell the owner. A review may arrive immediately.
5. Continue independent work against identified revisions. Reviewers advise on technical decisions. A missing response does not freeze development. Decide ordinary implementation and test changes from first principles and small reproductions. Preserve the original evaluation cases, expected results and historical measurements. Report measurement changes separately. Ask the owner about changes to established rules, new evaluation sources and publication. Preserve model integrity and all explicit owner approval requirements.
