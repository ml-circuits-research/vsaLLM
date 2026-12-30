# `vsaLLM` V5 Status, Roadmap & Review #16 Evening/Overnight Plan

## 1. Current Stage-2 Architecture Status (CPU Pre-V5 Verification)

- **Sourced `knowledgeBase` Completion (`sop-llm-dataset@62819f58`):**
  - `language-1.sqlite.gz` (`+75,648` `k.words.sense` WordNet 3.1 wires; `116,461` total across `language-0 + language-1` with `0` broken `is_a` links; `language.json.gz = 4.466 MB`).
  - `procedures-1.sqlite.gz` (`+7,347` `closed=true` `k.verbnet.class` + `k.verbnet.member` VerbNet 3.4 wires covering `4,580` verb lemmas; `procedures.json.gz = 0.312 MB`).
- **Review #15 Fixes (`Commit 1.5A` + `Commit 1.5B`):**
  - Removed `STOP` auto-commit bypass; restricted `session-remember` replacement to visitor-owned facts or explicit correction acts (preventing ownerless remarks from overwriting stored visitor facts); directional spatial retraction with stable assertion IDs (`{ rel, args, direction, polarity, author, turn }`) and projected `reasonState.premises`; multi-sentence `"No"` negation preservation; negated action-event location protection; `connected_to` and `binary_rel` preservation; `"towns Kessel"` framing strip; possession-query antonym block; removal of implicit color mutual exclusion and unstated `1.5` overtime multiplier; retryable `'unavailable'` browser shard state.
  - Eliminated 100% of downstream token-window re-parsing (`sourceOrder`, `.words`, `lowWords`, `readingWords`, `qLow`, `qCoreLow`, `extractBookingFrameCandidates`, downstream `parseSpatialComplement`), removed `graphQuery`/`graphObjective` decision logic from `Reading`, replaced the `> 16` string-array heuristic with a **size-independent catalog-backed lexical audit** against `52,491` WordNet 3.1 open-class lemmas + per-constant `grammar.mjs` allowlist, and added the **Placeholder-Token Parity Test** + **Swapped-Label Proof Isomorphism Test**.
- **Pure Typed-Atom Replaceable `Deduction` Strategy + Datalog Engine (`Commit 2A`, `Commit 2B`, `Commit 2C`):**
  - Implemented `deriveConclusions({ facts, rules, declaredEntities, query, needs, options }) -> { conclusions, doubts, unknown, needs, trace }` (`src/cognitive/deduction-strategy.mjs`) with runtime enforcement banning `kb` and `partProjection` handles inside `Deduction`, plus `needs`-driven iterative `Retrieval ↔ Deduction` fixed-point lookup.
  - Implemented compact zero-dependency browser-safe `src/cognitive/datalog-strategy.mjs` (`<= 450` lines): universal & binary relational Horn clauses (`chases`/`sees`), symmetric disjointness & Modus Tollens contrapositives (`No X is a Y`), symmetric non-transitive `connected_to` vs transitive `reachable` (`min_hops` vs `min_weight` separation, `neighbor_count` over explicit `declaredEntities`), `two_readings` (`"Not directly; through Dorsk, yes."`), and multi-holder KB ambiguity surfacing.
  - **Shared `Deduction ON` vs `Deduction OFF` contract:** Both automatic Step-3 `workingMemory` Deduction (`buildWorkingMemory`) and Step-5 policy-selected `tool.reason-query` invoke the same `DeductionEngine`. Setting `enableDeduction: false` (`Deduction OFF`) disables automatic Step-3 `workingMemory` conclusion derivation (`wm.conclusions = []`) while keeping Step-5 policy-selected `tool.reason-query` active on the same engine.
  - Added multi-clause sequential calculation chains (`12 + 7 - 5 = 14`, `4 × 8 - 3 = 29`, `30 - 0.5 × 30 = 15`, unit-converting `40m + 1h = 100 minutes`, spoken clock + duration `"starts at seven and lasts three hours"` -> `10:00`), mandatory `unused_quantity` `wm.doubt` abstention, conversational focus anaphora (`sessionState.knowledgeFocus`: `"Plovdiv -> Bulgaria -> that country -> Sofia"`), `kb.nextInCycle`, chunk-role homograph guarding (`40/40` on `fact-reading-40.jsonl`, `"Okay great."` extra candidate cleared), KB-grounded `kb.questionMatchesKbField` relation guard (`0` word lists), unambiguous `"I don't know — ..."` abstention phrasing, and coordinated-adjective / negated-complement conditional rule projection (`"Smart, cold people are red."`, `"If something is white and not young then it is round."`).

### Stage-2C `V4` Zero-Retrain `vsallm-dev` Measurement (`weights/vsallm-runA.zip`, SHA-256 `83835a12…`)

| Configuration | Right | Wrong | No Answer | Empty | Warm Turn Median | Final Turn Median | Conv Total Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `R1 · Run A` (`728619f4…`) — Deduction ON / OFF | 7.6% (`46/605`) | — | — | — | — | — | — |
| Pre-Purge `V4` (`83835a12…`, Review #14) — ON / OFF | 28.3% (`171`) / 19.8% (`120`) | — | — | — | — | — | — |
| Stage 1 (`4375344`) — Deduction ON | 26.6% (`161/605`) | 46.3% (`280/605`) | 27.1% (`164/605`) | 0.0% | 39.16 ms | 41.03 ms | 166.28 ms |
| Stage 1 (`4375344`) — Deduction OFF | 19.0% (`115/605`) | 52.2% (`316/605`) | 28.8% (`174/605`) | 0.0% | 35.57 ms | 36.97 ms | 156.33 ms |
| **Stage 2C (Datalog + Review #15 fixes) — Deduction ON** | **26.1% (`158/605`)** | **16.4% (`99/605`)** | **57.5% (`348/605`)** | **0.0%** | **36.61 ms** | **39.19 ms** | **161.49 ms** |
| **Stage 2C (Datalog + Review #15 fixes) — Deduction OFF** | **20.2% (`122/605`)** | **18.8% (`114/605`)** | **61.0% (`369/605`)** | **0.0%** | **37.66 ms** | **40.10 ms** | **155.60 ms** |

- **Notable zero-retrain slice movements (`Stage 1 → Stage 2C`, `Deduction ON`):**
  - **`wrong%` dropped `-29.9` pp (`46.3%` → `16.4%`, `280 → 99`)** while `Deduction OFF` `right%` rose **`+1.2` pp (`19.0%` → `20.2%`, `115 → 122`)** and `warmTurnMedianMs` improved to **`36.61 ms`**.
  - `told_facts_persona`: `47.3%` (`26/55`) → **`60.0%` (`33/55`, `wrong = 9.1%`)** (`+12.7` pp from ownerless-remark overwrite fix + WordNet 3.1 + VerbNet 3.4).
  - `time_and_comparisons`: `21.8%` (`12/55`) → **`29.1%` (`16/55`, `wrong = 27.3%`)** (`+7.3` pp from spoken clock + duration & multi-clause unit chaining).
  - `rules_deduction`: `10.9%` (`6/55`, `wrong = 47.3%`) → **`12.7%` (`7/55`, `wrong = 7.3%`)** (`+1.8` pp right, `-40.0` pp wrong from Datalog contrapositives, coordinated-adjective universals & open-world `unknown` abstention).
  - `public_after_told_facts`: `wrong` cut from `36.4%` (`20/55`) → **`3.6%` (`2/55`)** via KB-grounded `kb.questionMatchesKbField`.
  - The `-0.5` pp (`-3` cases) net difference on `Deduction ON` `right%` (`161 → 158`) reflects deleting the `commitPartReadingEntitiesAndStory` `STOP` auto-commit bypass (`Astra §6`, exposing `172` `setup_explicit_stop_before_call` chains where un-retrained `V4` predicted `STOP` on story/spatial setup turns) and `two_readings` honestly rendering `"Not directly; through <Node>, yes."` on `2` unqualified indirect connectivity dev cases labeled bare `"Yes"`.

---

## 2. Queued Architectural Enhancements (Post-Review-#16 / Pre-`V5` Packing)

### 2.1 Dynamic Per-Model / Per-Session `knowledgeBase` Source Configuration & Unified Cross-Domain Lookup
- Add dynamically configurable `enabledDomains` / `activeSources` per model archive and per session so each configuration declares which `knowledgeBase` catalog domains are active without code changes.
- Add unified cross-domain lookup across all enabled domains ranked by SQLite `term` index `priority` and exact-match specificity, preserving full upstream provenance citations on every returned record.
- **Compatibility guard:** Keep existing `find(query, source)` and `src/tools/menu.mjs` fixed role IDs 100% unchanged during `V4` zero-retrain benchmarks so `V4` weights (`83835a12…`) remain bit-compatible; wire unified lookup cleanly right after Review #16 before `V5` packing.

### 2.2 Optional Small Contextual VSA Sense-Disambiguation (WSD) Head
- Owner roadmap note (`AGENTS.md` mechanism #3): if POS + syntactic chunk role + VerbNet thematic frames + `wordfreq` sense rank leave residual polysemy errors on open-class nouns/verbs/adjectives, add a small learned contextual VSA sense-disambiguation head that selects among candidate `knowledgeBase` (`k.words.sense` / `k.verbnet.member`) senses directly from the `Reading` context vector — zero hand-written disambiguation rules.

---

## 3. Three-Phase Evening & Overnight Plan (For Review #16)

- **Phase 1 (now, CPU → Review #16):**
  - `knowledgeBase` WordNet 3.1 + VerbNet 3.4 SOPLang completion + Review #15 fixes (`1.5A`, `1.5B` with size-independent lexical audit & placeholder-token parity) + pure typed-atom replaceable `Deduction` strategy (Datalog + `two_readings` + multi-clause calculation chains & `unused_quantity` abstention) + zero-retrain `V4` evaluation on `vsallm-dev` (`ON` & `OFF`).
- **Phase 2 (evening, after Review #16 → Review #17):**
  - Apply Review #16 feedback + dynamic per-model `knowledgeBase` source config & unified cross-domain lookup → build & push clean public-`train` batch (fixing Astra's 2D coordinate spatial generator bug with independent coordinate-delta oracle and balanced direction/verdict post-pack audit, PersonaChat setup turns + negative ownerless remarks, 8-phrasing GraphQA/NLGraph graphs including `two_readings` & `min_hops` vs `min_weight`, negated ProofWriter/ProntoQA syllogisms, and varied 2–5 turn GSM8K/MAWPS calculation chains) → `V5` GPU fit (~30 min via `pworker`) + PyTorch/JS/WASM parity & browser verification → open **Review #17** (sealed measurement).
- **Phase 3 (overnight → `V6` only on clear winners):**
  - Run only the highest-leverage items endorsed by Opus & Astra in Review #16/#17; stop early with a clean morning report if gains plateau.

---

## 4. Five Strategic Questions for Review #16 (Opus & Astra)

1. **`successive` argument conditioning vs parallel unbinding:** Now that `workingMemory` is de-lexicalized and multi-clause `@v1 → @v2 → @v3` + asymmetric binary relations are active, should `V5` enable `--arg-conditioning successive` directly or compare A/B against `none`?
2. **Dynamic per-model `knowledgeBase` sources & iterative `Retrieval ↔ Deduction`:** Is it worth wiring unified cross-domain lookup (`term` priority across dynamically enabled sources) + `needs`-driven iterative lookup before `V5` packing tonight, or keep `V5` on explicit domain selection and wire unified lookup for `V6`?
3. **Contextual VSA sense-disambiguation (WSD) head:** Is a small learned contextual VSA head choosing among top WordNet/VerbNet senses from `Reading` context high-leverage tonight, or do POS + syntactic chunk role + VerbNet frames already resolve the main polysemy errors?
4. **VSA geometric perplexity / resonance margin & Explanatory Coverage:** What is the highest-leverage use next — calibrated selective abstention to drive `wrong%` under `10%`, or automated denoising / metamorphic self-training on unlabeled `train` sentences?
5. **`jsMiniBrain` readiness threshold:** Once `V5` passes the pure typed-atom `Deduction` + single `sessionState` + VerbNet/WordNet `knowledgeBase` contracts, should we start the first isolated `jsMiniBrain` component checks (`jsMiniBrain.md` §1) in parallel overnight or keep 100% focus on `vsaLLM`?
