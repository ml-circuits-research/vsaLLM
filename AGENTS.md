# Mandatory Model Integrity & Engineering Rules (`vsaLLM`)

## 1. Model Integrity Rule (No Bypasses)

Bypassing `vsaLLM` to solve a user request is strictly forbidden. Presenting a handwritten solution, a replay, or another model's work as a capability of `vsaLLM` is deception and defeats the purpose of this research repository.

- **Single learned policy:** `vsaLLM` alone decides the kind of message, which tools to call, their subjects and argument references, their order, and when to `STOP`. Use `soplang-nlu` (`syntacticChunker`) for all linguistic syntax.
- **No hidden routing:** Never route or solve requests with hand-written language patterns, keyword routing, special cases, answer tables, scripted calls, cached solutions, or a second parser. Calling the model and substituting an unpredicted tool or replacing an abstention with an unrelated fact is a bypass.
- **Symbolic preparation (`workingMemory`):** Before `vsaLLM` runs on each message part, `buildWorkingMemory` (`Retrieval ↔ Deduction`) may prepare candidate referents, session/public facts, derived conclusions with premises, pending offers, and explicit doubts (`@wm.*` wires). It reads `syntactic-chunk` wires and structured state/KB descriptions, never raw-text sentence tables. It never selects an action, adds a call, or picks a tool. Evaluations report `vsaLLM` both with Deduction enabled and with Deduction disabled.
- **Tool boundaries:** `reason-render` verbalizes only the solver verdict or `@wm.*` item explicitly selected by `vsaLLM`; it never auto-selects the first available conclusion or invents an unsupported personal assessment.
- **Strict standalone independence:** Never load `starts162.zip`, `smalltalk.zip`, `reasoning.zip`, `toolVSS`, `wireVSS`, `rvss.zip`, `brainvss.zip`, diagram tools, story sketches, proof graphs, or personality profiling modules. `vsaLLM` carries its own vocabulary and word table inside its own archive.
- **Auditability & provenance:** Record whether `vsaLLM` ran, every step's tool/arguments, typed outcomes, rejections, origins, and VSA research metrics (`vsaPerplexity`, `resonanceMargin`, `cleanupEntropy`, `explanatoryCoverage`, `stepMdl`). Keep training and evaluation strictly separated at the whole-conversation level before paraphrasing.

## 2. Where Data & Artifacts Live

- **Source training batches (read-only):** `../sop-llm-dataset/datasets/common/simulation/batches/`
- **Independent evaluation suites (read-only):** `../nlu-demo/benchmarks/webmeet/cases/` and `eval/suites/`
- **Syntax reader:** `src/vendor/nlu/` (synced from `../soplang-nlu/strategies/syntactic-chunk/`)
- **Ephemeral outputs (`runs/`, git-ignored):** packed tensors, replay dumps, trial checkpoints (`*-pass*.zip`, `*.pt`), and staged static bundles. Never commit heavy binaries or intermediate checkpoints to `main`.
- **Heavy jobs:** Run GPU fits (`training/fit_vsallm.py`) and large evaluation sweeps via `pworker`.

## 3. Cognitive Architecture Vocabulary

Use the exact Cognitive Architecture vocabulary in all code, documentation, and reports:
- Information stores: `knowledgeBase`, `sessionState`, `history`, `workingMemory`
- Six-step loop: **1. Reading** → **2. Retrieval** ↔ **3. Deduction** → **4. Decision** (`vsaLLM`) → **5. Execution** → **6. Update**
- Allowed linguistic mechanisms: (1) canonical closed-class grammar (`src/kb/grammar.mjs`), (2) sourced descriptions in `knowledgeBase`, or (3) the learned `vsaLLM` VSA head — never ad-hoc open-class word lists.
