# TODO-next — Deferred Ideas & Roadmap (Zero-LLM Focus Phase)

Active rule (2026-12-31): Focus strictly on **zero-LLM deterministic data scaling, execution-verified public `train` corpora, and `pworker` GPU training/evaluation**. Everything below is intentionally deferred until quota resets or current `V5` / `jsMiniBrain-v2` experiments finish.

See [HANDOFF-STATE-2026-12-31.md](HANDOFF-STATE-2026-12-31.md) for current SHAs, scores, and resume commands.

---

## 1. Deferred LLM-Assisted Data Expansion (Quota-Gated)
- [ ] **Colloquial paraphrasing of *World as a System* `train-700.jsonl`:**
  - Use parallel `Gemini Hydrogen (High)` writers or offline local `Qwen4-35B-A3B` (via `pworker` when GPU is idle) to rewrite `external-data/scriptahub-world-as-a-system/splits/train-700.jsonl` into natural multi-turn everyday English (never show answers, tools, or `dev-150.jsonl` / `sealed-150.jsonl`).
  - Keep **only** paraphrases where deterministic `Reading → Deduction` (or SOPLang wire execution) reproduces the book's exact gold answer (handling tied optimal routes cleanly).
- [ ] **Import the other 2 ScriptaHub books** (once owner shares links/titles from desktop): parse deterministically, apply stratified `70/15/15` split per family, keep `sealed` untouched.
- [ ] **Third-hand natural-wording expansion on weak `vsallm-dev` families** (especially arithmetic `GSM8K`, `ProofWriter`, `ProntoQA`, `MultiWOZ`/`SGD` slot updates, comparative chains): strictly execution-verified against upstream gold answers, `0` 5-word overlap with any benchmark.

---

## 2. `jsMiniBrain` Next-Stage Synthesis & World-Modeling Upgrades
- [ ] **Subproblem decomposition with intermediate testable examples + per-subproblem local repair (owner direction, 2026-12-31):**
  - Instead of generating a 35–40-node program blind before running the final test, split each task into 3–4 small helper functions (5–8 steps each), attach intermediate input→output examples in `workingMemory`, verify and locally repair each helper on the spot (operating in the **`87%–90%`** local-repair regime where execution feedback works), and freeze verified helpers in `sessionState` before moving to the next subproblem.
- [ ] **Best-of-`K` (`K=4..8`) / beam rollouts + multi-round self-repair during construction:**
  - Current `jsMiniBrain-v2` (`step-10000`) achieves **`87.1%` (61/70)** auto-repair and **`88.2%` (60/68)** runnable programs, vs **`2.9%` (2/68)** greedy single-shot synthesis because errors compound across ~27 steps.
  - Score `K` sampled candidate SOPLang circuits strictly against the visitor's visible `tool.js-check` I/O tests and run 1–3 rounds of execution-feedback repair before `tool.js-submit`.
- [ ] **Compile the owner's *World as a System* JavaScript solution experiments:**
  - Once the owner shares the repo/folder path, compile real JS solutions inversely via `training/compile-js-ast-to-sop.mjs` into schema-checked `js-ir` circuits (`0` errors) and verify exact answers against the book.
- [ ] **`vsaLLM → jsMiniBrain` delegation bridge** for the ~30 algorithmic families from *World as a System* that exceed simple Datalog (voting/quorum `C3`, apportionment `C4`, knapsack budgets `C6`, max-flow/bottleneck `G9`, articulation points `G4`, bipartite matching/scheduling `N24`, fair allocation `N20`, Pareto dominance `N25`).
- [ ] **Richer `k-js` structural skeleton retrieval wires in `workingMemory`** (mapping problem shapes to candidate loop/accumulator/filter/reduce circuit templates without hardcoding answers).
- [ ] **Cover remaining `29 / 74` `feature_not_implemented` `mbpp-dev` constructs** in `decompose.mjs` / `js-ir` (nested comprehensions, dict mutations, custom sort comparators).
- [ ] **Standardized independent evaluation:** run `jsMiniBrain-v2` (and best-of-`K` `v3`) on sealed `MBPP test 11–510` and `MultiPL-E` / `HumanEval-JS` (eval-only, never trained on) alongside `Qwen3-1.7B` (`llama.cpp` via `pworker`).
- [ ] **Publish `/nlu-demo/jsMiniBrain/`** live once headless Chromium check passes (preserving frozen `WebMeet`).

---

## 3. `vsaLLM` VSA & Cognitive Architecture Research Backlog
- [ ] **Action-conditioned `Q(state, call)` critic head** (replacing the saturated state-only `V(state)` head that saw 100% `y = 1.0` targets in `Run C`), trained with explicit `chosen = 1.0` vs `rejected / unrecoverable = 0.0` labels so the model can rerank candidate calls and self-correct mid-turn.
- [ ] **Small learned contextual VSA word-sense disambiguation (WSD) head** (`AGENTS.md` mechanism #3): choose among top WordNet 3.1 / VerbNet 3.4 senses from the `Reading` context vector when POS + syntactic role + VerbNet frames leave residual polysemy errors.
- [ ] **VSA perplexity / resonance-margin calibration & selective abstention:** use `op_margin`, `role_margin`, and `vsa_ppl` to drive `wrong%` under `10%` and automatically flag/de-noise suspicious training rows.
- [ ] **Dynamic per-model / per-session `knowledgeBase` domain configuration** (so new lazy-indexed SOPLang shards can be toggled per model archive or session without code changes) + grow encyclopedic YAGO/Wikidata5M coverage beyond the initial `180,118` entities where objective `siteLinks` connectivity warrants it.
- [ ] **Pluggable constraint / interval / Prolog / SMT `Deduction` strategies** behind the replaceable `deduction-strategy.mjs` interface (without leaking engine coupling into `Reading`, `Decision`, or `Execution`).
- [ ] **Zero-LLM diagnostic expansion of public `train` yields** (inspect why `GSM8K`, `ProntoQA`, `ProofWriter`, `MultiWOZ`, and `SGD` rejected candidates in `vsallm-public-train-v7` — e.g., `gold_scorer_no_answer` / `gold_scorer_wrong` / fixed-template 5-gram boilerplate — and fix generic `Reading` / `story-deduction` / `workingMemory` gaps instead of hand-writing templates).
- [ ] **Verify `public_after_told_facts-008, 038` on merged `73bcdb0`** and check how many `questionMatchesKbField` guard blocks unlock once `V5` calls `knowledge-find`/`knowledge-get` over the 180k catalog.
- [ ] **Transfer proven `vsaLLM` gains back to `WebMeet` `smallBrains`** (`reasoning` / `smallTalk` / `textVSA`) once `V5` / `Run C2` beat `V4` cleanly on both `vsallm-dev` and sealed review.
