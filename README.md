# vsaLLM

**One independent Vector Symbolic Architecture (`textVSA`) model for dialogue, session memory, knowledge retrieval, and symbolic reasoning.**

`vsaLLM` investigates how well a single small learned neural-symbolic policy can conduct a multi-turn conversation when paired with structured session memory, sourced public knowledge (`knowledgeBase`), a symbolic deduction solver, and content-verbalizing tools — with **zero** reliance on generative LLMs, external routers, or WebMeet's drawing/profiling policies.

See [PROPOSAL.md](PROPOSAL.md) for the research specification and [COGNITIVE-ARCHITECTURE.md](COGNITIVE-ARCHITECTURE.md) for the six-step cognitive loop.

## Independence Boundary

- **Single trainable policy:** `vsaLLM` owns every conversational, memory, knowledge, and reasoning decision in a turn, loading its **own vocabulary and quantized word table** (`said` + `vocab.json`) from its own archive.
- **Zero WebMeet policy dependencies:** `starts162.zip`, `smalltalk.zip`, `reasoning.zip`, `toolVSS`, `wireVSS`, `rvss.zip`, `brainvss.zip`, diagram scene/tools, story sketches, proof graphs, personality trait estimation, interviews, and questionnaires are completely absent.
- **Shared syntax reader:** `syntacticChunker` from `soplang-nlu` performs **Step 1 · Reading** and part splitting identically across training, evaluation, and the browser Web Worker, and is accounted separately in byte size and latency measurements.
- **Scope note:** In this first architecture, `vsaLLM` learns **decision and content selection** over typed wires and selectable `workingMemory` references (`@wm.*`); deterministic typed tools turn the selected content into English sentences. Free word-by-word generation is a separate research question.

## Six-Step Cognitive Loop (Per Message Part)

```text
message part
  → 1. Reading                 syntacticChunker (soplang-nlu)
  → 2. Retrieval ↔ 3. Deduction workingMemory (@wm.c*, @wm.f*, @wm.d*, @wm.n*, @wm.offer*)
  → 4. Decision                vsaLLM (tool, subject, relation, argument refs, STOP)
  → 5. Execution               one selected tool → typed outcome (found/miss/contradiction/ambiguous/pending/rejected)
       ↳ outcome wire → Decision again until STOP
  → 6. Update                  sessionState and ordered history (open questions & confirmed corrections)
```

## Research Instrumentation

Every prediction step computes and exposes five parameter-free geometric and structural diagnostics (`src/vsa/metrics.mjs`):
1. **Geometric VSA Perplexity (`vsaPerplexity`)** — spherical Boltzmann perplexity ($\beta = \sqrt{D}$) over referent-grouped candidate clusters.
2. **Cosine Resonance Margin (`resonanceMargin`)** — `top1 - top2` cosine margin per unbound tool and argument role head.
3. **Cleanup Entropy (`cleanupEntropy`)** — normalized Shannon entropy $H(p)/\ln K \in [0, 1]$ of VSA cleanup.
4. **Explanatory Coverage (`explanatoryCoverage`)** — fraction of nominal content chunks and active focus covered by bound arguments.
5. **Step MDL (`stepMdl`)** — code length in bits of the selected tool and argument references under the VSA cleanup distribution.

## Repository Layout

- `src/vsa/` — Standalone `textVSA` transformer, bipolar HRR/MAP wire encoder, own word table, archive pack/unpack, browser kernels, and VSA research metrics.
- `src/kb/` — `knowledgeBase` semantic API, unit/comparative scale algebra, commonsense graph index, closed-class grammar, and Node/browser catalog adapters.
- `src/cognitive/` — `Reading`, `sessionState` & `history`, fixed-point `workingMemory` (`Retrieval ↔ Deduction` with selectable `@wm.*` IDs), and the 6-step turn/part loop.
- `src/tools/` — The 5 minimal tool families (`session-facts.mjs`, `knowledge.mjs`, `reasoning.mjs`, `render.mjs`, `converse.mjs`) and unified menu contract.
- `training/` — Read-only dataset inventory (`inventory-batches.mjs` for Runs A & B), 6-step episode replayer & leak checker (`replay-and-pack.mjs`), and PyTorch trainer (`fit_vsallm.py` supporting supervised Runs A/B and pairwise preference margin Run C).
- `eval/` — Standalone evaluation & small-LLM comparison harness (`harness.mjs`) sharing the browser worker entry point, plus `eval/independent-everyday-val.jsonl` (`150` multi-turn conversations — cross-hand development validation set independent of all `gen-vsallm-*` training generators, documented in `eval/README.md`).
- `web/` — Minimal single-column local Web Worker chat UI (`/nlu-demo/vsaLLM/`) with optional `"How did you get that?"` evidence & VSA diagnostics drawer.
- `tests/` — Automated independence audit, Riga/Oslo 5-turn pipeline smoke test, VSA geometry/metrics tests, tool tests, and replay/eval tests.

## Commands

```bash
npm test            # Run all unit, independence, and architectural pipeline tests
npm run audit       # Verify standalone boundaries, zero WebMeet archives, and zero binary bloat
npm run inventory   # Inventory sop-llm-dataset batches for Run A (Core) and Run B (Dialogue)
npm run stage-web   # Stage self-contained browser chat bundle
```

 Legacy pre-reset token-benchmarking files are preserved on `origin/archive/legacy-experiment` (`411eb953`).
