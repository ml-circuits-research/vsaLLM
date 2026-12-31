# Handoff State & Resume Runbook — 2026-12-31

Created to preserve complete context across subscription reset (owner directive, 2026-12-31).
**Quota policy:** Do NOT spawn heavy `Carbon` subagents during supervision. All heavy architecture and code work is complete and tested; remaining work is dataset archiving, packing, `pworker` GPU training, evaluation, staging, and monitoring (use direct shell/`pworker` commands or `Gemini Helium (Medium)` only).

---

## 1. Exact Repository & Worktree Map

| Repo / Worktree | Branch | HEAD SHA | Push Status | State / Notes |
| --- | --- | --- | --- | --- |
| `/home/salboaie/work/sopworlds/vsaLLM` | `main` | `d0c56d0` | `=== origin/main` | Stage 1 + Stage 2A..2E-3 (`e35eb10`) + Track 4 lazy-indexed 180k KB (`73bcdb0`) + `v6`/`v7` generators (`9a27823`) + packer `partCalls`/farewell/`--max-social-share` (`1e74d99`, `5552e60`) + `TODO-next.md` (`1cb59aa`) + single-KB `verify-py-js-parity.mjs` (`d0c56d0`, **`13,931/13,931 = 100.00%`**). |
| `/home/salboaie/work/sopworlds/sop-llm-dataset` | `main` | `3c34a3f1` | `=== origin/main` | WordNet 3.1 (`language-1`), VerbNet 3.4 (`procedures-1`), `k.encyclopedia` (`180,118` records, `85af492f`), `vsallm-generic-v6` (`8,000/800`) + `vsallm-public-train-v7` (`3,774/257`, `b9d91ec4`), and compressed `jsminibrain-v2` (`1.10 MiB`, `7,093` episodes / `84,592` decisions, `3c34a3f1`). All `check-batch.py` = `ok` (`0` leaks). |
| `/home/salboaie/work/sopworlds/nlu-demo` | `main` | `6745a3d8` | `=== origin/main` | Stage 2E staged in `docs/vsaLLM/` (`23fc29c`) + **`jsMiniBrain-v2` (`step-10000.zip`) staged in `docs/jsMiniBrain/`** + `benchmarks/webmeet/cases/jsminibrain-dev/` + `results/jsminibrain-dev/` (`6745a3d8`). **NEVER touch** pre-existing modified `tests/comparison-browser.mjs`, untracked reviewer files, or frozen `WebMeet` root (`432` files, digest `69afdab5136844ea`). |
| `/home/salboaie/work/sopworlds/wireVM-webmeet` | `main` | `9b163c85` | **FROZEN** | **DO NOT TOUCH.** |
| `.worktrees/vsallm-agentic-runc` | `exp/agentic-wm-runc` | `756c7b6` | local only | `Run C2` ready on top of `73bcdb0`: **`112/112` tests PASS**, `npm run audit` PASS. Intra-turn `@wm.delta.*` refresh + `1:1` balanced declarative-setup (`rejected: STOP` & `rejected: dialog-say`) vs genuine-social contrasts + `--enable-value-head false`. |
| `.worktrees/vsallm-jsminibrain` | `exp/jsminibrain` | `454e487` | local only | `jsMiniBrain-v2` trained (`gpu-f47707a4cb26`, `28m09s`) & evaluated (`runs/jsminibrain-v2-eval-report.json`), **`111/111` tests PASS**, direct SOPLang `preview.mjs` primary + clean human-readable JS exporter + `/nlu-demo/jsMiniBrain/` workspace (`web-jsminibrain/`). Dataset export to `sop-llm-dataset/.../batches/jsminibrain-v2/authored/train.jsonl.gz` in progress via `7ef58472`. |
| `.worktrees/vsallm-v5-data` | `exp/v5-generic-v6` | `d4a8762f` (+ `v7` scripts) | local only | `runs/batches/vsallm-generic-v6/` (`8,000` train / `800` val, `0` leaks, `5,988/6,297` metamorphic pass) + `vsallm-public-train-v7` wrapping up via `0298bb1d`. |
| `.worktrees/vsallm-world-v8` | `exp/world-system-v8` | `73bcdb0` | local only | Empty worktree ready for future *World as a System* `train-700` paraphrasing (subagent `3642eefb` stopped cleanly to save quota). |
| `external-data/scriptahub-world-as-a-system/` | local data | parsed | local only | Owner-authorized (`Outfinity SRL, Iasi`, `bk-23ae7f73b3284615`, 2026-12-31). All `1,000/1,000` problems (`50` families × `20`, `0` missing fields) stratified into `splits/{train-700,dev-150,sealed-150}.jsonl`. |

*(Archived / already merged branches: `exp/kb-encyclopedia` @ `85af492f`, `exp/lazy-indexed-kb` @ `f0a46db`.)*

---

## 2. Measured Benchmark Results

### A. `vsaLLM` Zero-Retrain Trajectory (`V4` frozen weights `83835a12…`, `vsallm-dev`, `N = 605`)

| Stage / Commit | Deduction ON (`R / W / NA`) | ON `right%` | Deduction OFF (`R / W / NA`) | Median `ms/turn` | Notes |
| --- | :---: | ---: | :---: | ---: | --- |
| Stage 1 (`4375344`) | `161 / 280 / 164` | `26.6%` | `115 / 316 / 174` (`19.0%`) | `41.0 ms` | Before Datalog & Review #15 fixes |
| Stage 2C | `158 / 99 / 348` | `26.1%` | `122 / 114 / 369` (`20.2%`) | `39.2 ms` | `-181` wrong; `STOP` auto-commit bypass removed |
| Stage 2D-3 (`32c5560`) | `167 / 83 / 355` | `27.6%` | `131 / 96 / 378` (`21.7%`) | `40.5–42.4 ms` | **Opus sealed set: `46 / 8 / 46`** (`+2%` vs 2C `44%`) |
| **Stage 2E (`53706dc`)** | **`171 / 71 / 363`** | **`28.3%`** | **`138 / 86 / 381` (`22.8%`)** | `70.4 ms` (contended) | **`0` `right→wrong`**, `+4 R / -12 W` vs 2D-3; KB guard precision **`96.7%` (`59/61`)** |
| Stage 2E-3 (`e35eb10` + `85af492f`) | `171 / 73 / 361` | `28.3%` | `138 / 88 / 379` (`22.8%`) | **`41–47 ms`** (idle) | `+2 W` on `008,038` from raw `k.encyclopedia` before Track 4 schema-driven `kb.other` (`73bcdb0`) |

### B. Track 4 — Lazy-Indexed Encyclopedic SOPLang `knowledgeBase` (`73bcdb0` + `85af492f`)
- **`180,118` new records** (118 PubChem elements Public Domain + 60k `biography` + 60k `places` + 60k `general` YAGO 4.6 CC-BY-4.0), **`0` `checkSchema` / `checkCircuit` errors** across all 180,118 records.
- **v2 bucket-indexed lazy browser shards** (`73.69 MB` total gz vs `315.37 MB` unpacked): **`0 bytes` cold start**, **`0` bucket fetches on misses** (FNV-1a presence index), **`~115–473 KB` single-bucket fetch on hit**.
- **100% Node SQLite ↔ Browser v2 parity** (`8/8` `stage4-lazy-kb-parity.test.mjs` PASS, transient failure retry verified, elliptical `schemaSlot` inheritance `gold -> 79, silver -> 47` verified).
- **Task #63** unified cross-domain priority routing + schema-driven `kb.other` slot matching: **`0` regressions on all 605 `vsallm-dev` cases** (`167/83/355` ON, `131/95/379` OFF, `44.4 ms` median on `v4_runA`).

### C. Track 2 — `Run C` (`gpu-12b80aed6a89`, `72fa424`, `256d/4L`, `18k` steps = `3.17` epochs)
- Parity: **`100.00%` (`12,291 / 12,291`)** Float32 ↔ JS ↔ WASM ↔ `value_head`.
- `soup` `[6k,12k,18k]` on `vsallm-dev` (uncontended): **`143 / 124 / 338` (`23.6%`)** ON, `111 / 137 / 357` (`18.3%`) OFF, `71.06 ms` final / `66.69 ms` warm.
- **3 Validated Findings:**
  1. **`rules_deduction` TRIPLED:** `7/55 (12.7%)` → **`21/55 (38.2%)`** (`+25.5pp`). **`86/151` (`57.0%`)** of `V4`'s `setup_explicit_stop_before_call` drops cleared.
  2. **`--enable-step-wm-refresh true` (`@wm.delta.*`) strictly helps:** `+1 right`, **`-6 wrong` ON**, **`-10 wrong` OFF**, `-0.5pp` empty turns (`+5.5 ms` warm).
  3. **Exact cause of overall drop (FIXED in `Run C2` @ `756c7b6`):** `Run C` penalized `(chosen: state/reason, rejected: STOP)` WITHOUT penalizing `(chosen: state/reason, rejected: tool.dialog-say)`, diverting **`57/151`** declarative setup sentences into `tool.dialog-say` (`43 → 150`). Also `value_head` (`V(s_t)`) received 100% `y = 1.0` targets and saturated to `1.0` (disabled in `Run C2`).

### D. Track 3 — `jsMiniBrain v1 → v2` (`gpu-f47707a4cb26`, `28m09s`, `7.1 MB`, `84,592` train decisions)

| Metric (`jsminibrain-dev`) | `v1` (`best`, `3.9 MB`) | `v2` (`soup`, `7.1 MB`) | `v2` (`step-10000`, winner) |
| --- | ---: | ---: | ---: |
| Holdout `op_acc / arg_acc / full_step_acc` | `95.2% / 85.6% / 65.5%` | **`96.4% / 89.2% / 71.6%`** | — |
| Implemented dev tasks (`MBPP+APPS`) | `57 / 97` (`34` MBPP, `23` APPS) | `68 / 97` (`45` MBPP, `23` APPS) | **`68 / 97`** |
| Held-out auto-repair | `84.5%` (`49/58`) | `85.7%` (`60/70`) | **`87.1%` (`61/70`)** |
| Runs test check first on buggy code | `98.3%` (`57/58`) | `100.0%` (`70/70`) | **`100.0%` (`70/70`)** |
| Valid runnable programs from scratch | `70.2%` (`40/57`) | **`88.2%` (`60/68`)** | **`88.2%` (`60/68`)** |
| Complete from-scratch passing synthesis | `0.0%` (`0/57`) | `0.0%` (`0/68`) | **`2.9%` (`2/68`: `mbpp-658`, `apps-2958`)** |
| Clean human-readable JS disagreements | — | **`0` (`100.0%`)** | **`0` (`100.0%`)** |
| Preview SOPLang vs instrumented JS disagreements | `0` | **`0`** | `1` |
| Latency (`decision` / `task` median CPU) | `17.4 ms` / `234 ms` | `~60 ms` / `~1.7 s` (contended/6-worker) | — |

---

## 3. Observed Problems & Root Causes (Backlog After `V5`)

1. **Problem A — `vsaLLM` natural-phrasing `STOP` / `dialog-say` bias (`Opus Review #17`):**
   - `v1..v6` (`~30k` convs) used synthetic template phrasing while legacy `smalltalk*` (`~31.8k` convs) supplied all natural human English (labeled `STOP` / `dialog-say`). Result: natural rephrasings look like smalltalk to `Decision`, causing `151` premature `STOP` + `38` social drops on `vsallm-dev`.
   - **Fixes ready:** (1) `vsallm-public-train-v7` verbatim permissive public `train` splits; (2) cap pure-social `smalltalk*` `["tool.dialog-say"]`-only turns to `<= 20%` in `pack-r5` + exclude `971` noisy multi-clause `act.farewell` rows; (3) `Run C2` (`756c7b6`) `1:1` balanced declarative-setup (`rejected: STOP` & `rejected: dialog-say`) vs genuine-social contrasts.
2. **Problem B — `jsMiniBrain` greedy open-loop synthesis compounding (`2.9%` vs `87.1%` auto-repair):**
   - A 27-step greedy rollout compounds step errors (`0.716^20 < 0.2%`, `wrong_operation: 63` starting around step 3), even though the model repairs **`87.1%`** when given a draft + `tool.js-check` feedback.
   - **Next highest-leverage upgrades:** (1) best-of-`K` (`K=4..8`) / beam rollouts scored strictly on the visitor's visible `tool.js-check` I/O tests + multi-round self-repair during construction; (2) richer `k-js` skeleton retrieval wires in `workingMemory`; (3) compile the owner's *World as a System* JavaScript solution experiments (when shared) via `training/compile-js-ast-to-sop.mjs` to bridge `vsaLLM → jsMiniBrain` across all 50 families.
3. **Problem C — `29/74` `feature_not_implemented` MBPP dev patterns:**
   - Nested comprehensions, dict mutations, and custom sort comparators remain outside `js-ir` v2's current operator set.
4. **Problem D — `vsaLLM` GPU-free follow-up check on `73bcdb0`:**
   - Confirm `public_after_told_facts-008, 038` return to clean abstention/right on merged `73bcdb0` (with Track 4 schema-driven `kb.other`), and check how many of the `76` relation-guard blocks open up once `V5` emits proper `knowledge-find`/`get` calls over the 180k catalog.

---

## 4. Completed `V5` A/B Fits (`runs/pack-r5`: `112,156` episodes, `316,493` decisions, `13,931` holdout, `dialog-say = 4.9%`)

- **Winner promoted to `weights/vsallm-runA.zip` & staged live to `nlu-demo/docs/vsaLLM/`:** **`v5-succ-soup.zip`** (`6,440,437` B, `sha256: e823c0dc9fbb71144a05e022fe583f945f3c0736e0d970972dfddb16ea4ef1e6`, `13,931/13,931 = 100.00%` Float32 & WASM parity, headless Chromium `0` errors / `0` 404s / `0` forbidden archive requests!).
- **`fit-v5-none` (`gpu-1de41c5f4901`, `34,622` steps, `exit 0`):** holdout `88.60%` op / `87.19%` arg / `81.54%` full-step (`vsa_ppl: 1.0327`); `vsallm-dev` `soup` = **`174 / 91 / 340` (`28.8%` ON, `110 / 96 / 399` `18.2%` OFF, `5.4%` empty turns, `38.08 ms`)**.
- **`fit-v5-successive` (`gpu-55550c08dec5`, `34,622` steps, `exit 0`, WINNER):** holdout `88.22%` op / **`89.73%` arg** / `80.36%` full-step (`loss: 3.7279`); `vsallm-dev` `soup` = **`180 / 87 / 338` (`29.8%` ON, `115 / 96 / 394` `19.0%` OFF, `4.2%` empty turns, `43.37 ms`)**, **`slot_corrections: 3 → 16` (`5.3×`)**, **`story_arithmetic: 1 → 12` (`12×`)**, **`rules_deduction: 8 → 12`**, **`public_after_told_facts: 1 → 3`**, **`guardStats: 0` blocked gold answers (`100.0%` precision!)**, **`setup_explicit_stop_before_call: 171 → 47` (`3.6×` drop!)**.
- **Top diagnostic for `V6` / `Run C2`:** `setup_not_stored_social_only` rose `40 → 163` as `STOP` drops moved into `tool.dialog-say`. Running `Run C2` (`756c7b6`, `gen-vsallm-runc-prefs.mjs` balanced `rejected: STOP` & `rejected: dialog-say` pairs on declarative setup turns — fix `manifest.json` ordering before `check-batch.py`) is the exact next high-leverage experiment!
- **Real-browser polish note:** `language.index.json.gz` fetched ~45 of 64 buckets during word-classification queries (`places`/`general` fetched only 2 each); keep `language` monolithic v1 or coarser 8 buckets next round.

### Reproducible `V5` Pack & Fit Commands (Reference)
   ```bash
   export PWORKER_HOME=/home/salboaie/work/sopworlds/.pworker-home
   # Arm 1: V5-none (~26-28 min)
   node /home/salboaie/work/sopworlds/external/Ploinky-Worker/bin/pworker.mjs gpu-job submit \
     --kinds /home/salboaie/work/sopworlds/vsaLLM/training/jobs --kind vsallm-fit --name fit-v5-none \
     --param shards=runs/pack-r5 --param out=runs/fits/v5-none-last.zip \
     --param best=runs/fits/v5-none-best.zip --param soup=runs/fits/v5-none-soup.zip \
     --param dump_preds=runs/fits/v5-none-val-preds.json \
     --param epochs=7 --param batch=64 --param lr=0.0015 --param layers=4 --param width=192 \
     --param ff=768 --param seed=731 --param max_steps=0 --param arg_conditioning=none \
     --param contrastive_margin=0.0 --param save_every=6000 --param save_dir=runs/fits/v5-none-ckpts < /dev/null

   # Arm 2: V5-successive (~26-28 min)
   node /home/salboaie/work/sopworlds/external/Ploinky-Worker/bin/pworker.mjs gpu-job submit \
     --kinds /home/salboaie/work/sopworlds/vsaLLM/training/jobs --kind vsallm-fit --name fit-v5-successive \
     --param shards=runs/pack-r5 --param out=runs/fits/v5-succ-last.zip \
     --param best=runs/fits/v5-succ-best.zip --param soup=runs/fits/v5-succ-soup.zip \
     --param dump_preds=runs/fits/v5-succ-val-preds.json \
     --param epochs=7 --param batch=64 --param lr=0.0015 --param layers=4 --param width=192 \
     --param ff=768 --param seed=731 --param max_steps=0 --param arg_conditioning=successive \
     --param contrastive_margin=0.15 --param save_every=6000 --param save_dir=runs/fits/v5-succ-ckpts < /dev/null

   # Arm 3: Run C2 (from .worktrees/vsallm-agentic-runc @ 756c7b6)
   # First build balanced prefs on pack-r5 (~5-8s):
   # node training/gen-vsallm-runc-prefs.mjs --out-dir runs/runc2-data --pack-dir /home/salboaie/work/sopworlds/vsaLLM/runs/pack-r5 --pack-prefs-out runs/runc2-data/prefs
   # Then submit vsallm-runc-fit with --enable-step-wm-refresh true --enable-value-head false (7 epochs).
   ```
4. **Evaluate Uncontended, Stage Demo Pages & Open Review #18:**
   - Run `scripts/select-on-vsallm-dev.mjs` (Deduction ON & OFF, GPU idle) across all checkpoints; stage winner + v2 lazy encyclopedic KB shards to `nlu-demo/docs/vsaLLM/` (`node scripts/stage-web.mjs --verify`).
   - Stage `jsMiniBrain-v2` (`step-10000` or `soup`) to `nlu-demo/docs/jsMiniBrain/` (`scripts/stage-web-jsminibrain.mjs`), keeping frozen `WebMeet b6037059d6701cd8` and pre-existing dirty/untracked reviewer files untouched.
   - Headless Chromium check via `pworker`, commit & SSH-push all repos, then execute the **6-Step Independent Review Trigger Protocol** (archive old reviews → **DELETE** `opus-review.md` & `astra-review.md` → write `responses.md` last → verify & notify owner → keep `main` frozen).
