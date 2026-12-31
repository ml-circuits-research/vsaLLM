# vsaLLM

**One independent Vector Symbolic Architecture (`textVSA`) model for dialogue, session memory, knowledge retrieval, and symbolic reasoning.**

`vsaLLM` investigates how well a single small learned neural-symbolic policy can conduct a multi-turn conversation when paired with structured session memory, sourced public knowledge (`knowledgeBase`), a symbolic deduction solver, and content-verbalizing tools — with **zero** reliance on generative LLMs, external routers, or WebMeet's drawing/profiling policies.

The current release runs a single learned policy. The [next architecture](COGNITIVE-ARCHITECTURE.md#approved-architecture-for-the-next-version) assigns learned deductions to `deductionVSA`, conversational decisions to `vsaLLM` and delegated solution methods to `proceduralVSA`. It has not shipped.

Read the proposed [architecture for procedural memory and goal management](CIRCUITS.md) ([română](CIRCUITS.ro.md)), the [research plan](PLAN.md), the [original specification](PROPOSAL.md) and the [current six-step cognitive loop](COGNITIVE-ARCHITECTURE.md).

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

## Active Tracked Policy Archive & Variant Provenance (`AGENTS.md` Single-Archive Hygiene)

As of 31 December 2026 the browser archive is **V6c-pref** at `weights/vsallm-runA.zip`. Its SHA-256 is `ffc8390900f4adbe831d7a301ce39fac7314a83d79e68d1b6ed312771e70ab31`. The reviewed local Pages tree points to source commit `884da0e`. Later source changes require a new evaluation and release. The tracked Run B archive is a historical comparison. The following table describes earlier experiments.

| Variant |GPU Job / Checkpoint | Schema & Settings | Batches (`sop-llm-dataset`) | Bytes | SHA-256 | `vsallm-dev` (ON / OFF) |
| --- | --- | --- | --- | ---: | --- | --- |
| **`R1 · Run A`** *(historical)* | `gpu-0aad71a78f2c` (`soup` ep 5–7, `28,630` steps) | `189` roles · `argConditioning=none` | `vsallm-core-v1` + core reasoning (`51,780` convs) | `6,146,118` | `728619f41da113b7887bc095d176cafa9223d8cd10f33e9c2ebafa58b5477e91` | `7.6%` / `7.6%` |
| **`R1 · Run B`** *(tracked dialogue ref)* | `gpu-decbcdb4ff7c` (`soup` ep 5–7, `30,828` steps) | `189` roles · `argConditioning=none` | Run A + `smalltalk181` (`58,258` convs) | `6,120,736` | `2adab2b5acb28188a2ea03fbf0e9f850a48d140c340df79db9f7351d790d7a2b` | — |
| **`V1`** *(R2 baseline)* | `gpu-039178d2e274` (`step-32000`) | `191` roles · `argConditioning=none` · `margin=0.0` | `+ vsallm-everyday-v2`, `vsallm-compositional-v3` | `6,120,381` | `10d6a68e00e2af8ea2b6ddccf990f2da3cba1a21e5592334b50071b28fe77105` | `9.3%` / `9.3%` |
| **`V2`** *(R2 successive args)* | `gpu-3a7df3c08e9e` (`step-32000`) | `191` roles · `argConditioning=successive` · `margin=0.15` | `+ vsallm-everyday-v2`, `vsallm-compositional-v3` | `6,463,166` | `6c3f41133edf7aa98e3e5d0fc8dd76f0be73e26de37b4101db14b5e3fd629f00` | `8.4%` / `8.3%` |
| **`V3`** *(R3 de-lexicalized templates)* | `gpu-7b17265239c2` (`step-24000`, `32,000` steps) | `197` roles (`57` classes, `212` constants) · de-lexicalized `@wm.*`/`@v*` · `argConditioning=none` | `+ vsallm-structural-v4` (`60,612` convs, `323,668` decs) | `6,134,544` | `4fdf9cad8d60c987c8d04cde49ac8033f95cce8099a55f76ec3d67bd2fa51bfe` | `13.6%` / `13.2%` (`19.2%` / `18.2%` on V4 tools) |
| **`V4`** *(historical reference)* | `gpu-44727c34951b` (`step-24000`, `32,000` steps) | `197` roles (`57` classes, `212` constants) · de-lexicalized `@wm.*`/`@v*` + 5 R4 capabilities · `argConditioning=none` | `+ vsallm-capabilities-v5` (`64,120` convs, `349,101` decs) | `6,128,003` | `83835a1229f034dc25948efd01f685a281f6172511d00634e2c5d68ad21cb14d` | **`28.3%` / `19.8%`** |

## Commands

```bash
npm test            # Run all unit, independence, and architectural pipeline tests
npm run audit       # Verify standalone boundaries, zero WebMeet archives, and zero binary bloat
npm run inventory   # Inventory sop-llm-dataset batches for Run A (Core) and Run B (Dialogue)
npm run stage-web   # Stage self-contained browser chat bundle
```

## Reproduce a check

Use this section for the current model. Dated handoffs and older WebMeet recipes describe their original revisions. The `starts162` workflows in WebMeet do not select, fit or release vsaLLM.

- Run commands from this repository with its sibling repositories present. Record their commits, modified files, archive SHA-256, dataset hash, suite, scorer, reader, catalog and Deduction setting. Treat `audit` as a static check with known blind spots.
- For a saved training pack run `node scripts/inspect-training-plans.mjs --pack runs/pack-r6c`. Counts refer to supervised message parts. Inspect excluded conversations and validation drops before interpreting accuracy. A replay proves the labeled tools can run. The policy can still choose a different plan.
- Check every training batch against evaluation cases with `check-batch.py`. Keep preference source rows in the dataset repository. A pack or an ignored local file alone cannot establish reproducibility. The previous preference source is still local.
- Use pworker for suites and GPU jobs. The supervised command template is `training/jobs/vsallm-fit.md`. Read the current required settings there. On main, step refresh is disabled. Set preference weight to zero for a supervised control. Positive weight requires actual preference pairs. Compare like-for-like settings and seeds.
- `eval/harness.mjs` is a library. The command below evaluates the 120 public development cases with Deduction enabled and disabled. Set a fresh output filename per run. The 605-case selection suite uses `scripts/select-on-vsallm-dev.mjs`. Both sets have been inspected. Neither can provide independent confirmation.

```bash
export PWORKER_HOME="$(cd .. && pwd)/.pworker-home"
node ../external/Ploinky-Worker/bin/pworker.mjs job run --purpose vsallm/public-val --name vsallm-public -- npm run eval -- --archives active=weights/vsallm-runA.zip --out runs/public-$(git rev-parse --short HEAD)-$(date +%s).json < /dev/null
```

Verify a local bundle with `npm run stage-web -- --verify`. Check the existing Pages tree read-only with `npm run stage-web -- --verify --into-nlu-demo`. This compares the installed file inventory, hashes and model contract. It cannot establish that the site is deployed or matches the latest source. The WebMeet root digest excludes this app. Only after evaluation and owner approval, stage with `npm run stage-web -- --into-nlu-demo`, repeat both repository checks, and review the diff scoped to `nlu-demo/docs/vsaLLM` before release.

Legacy pre-reset token-benchmarking files are preserved on `origin/archive/legacy-experiment` (`411eb953`).
