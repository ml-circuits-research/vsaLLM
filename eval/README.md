# `vsaLLM` Evaluation Suites (`eval/`)

## `independent-everyday-val.jsonl` — Cross-Hand Development Validation Set

- **Status & Provenance Disclosure (`AGENTS.md` & Opus Review 13 §2):** Cross-hand **development validation set** (`150` multi-turn everyday English conversations), authored independently of all `training/gen-vsallm-*` training generators for checkpoint selection and generalisation checks outside generator sentence plans. It is **not** a sealed final test set and **not** training data: zero conversations or 5-grams from this file may appear in any training batch.
- **Generator & Programmatic Verifier:** `scripts/build-independent-everyday-val.mjs` (derives expected final `sessionState` facts, intermediate statement facts/premises, verdicts, entities, values, units, and accepted/forbidden answer substrings programmatically from each scenario specification).
- **Slice Breakdown (`150` Multi-Turn Conversations):**
  1. `natural_told_facts` (`30` conversations): multi-word events/classes, possessor + apposition relatives queried by both kinship handle and given name, children's ages, departure times, durations, monthly rents, parking levels, and possessions.
  2. `implicit_corrections` (`25` conversations): two-turn implicit corrections (`"Actually..."`, `"Sorry, I meant..."`, `"No, it's..."`, `"Make that..."`) updating days, places, clock times, ages, occupations, rents, and names across turns.
  3. `story_arithmetic_and_time` (`25` conversations): everyday story-verb arithmetic (`bought/ate`, `had/spent/paid`, `picked/gave away`, `baked/served`, grouping/sharing) and clock-time departure `HH:MM` + duration -> arrival time.
  4. `chained_inverse_comparatives` (`25` conversations): 1–3 hop transitive & inverse comparatives across `older/younger`, `taller/shorter`, `heavier/lighter`, `earlier/later`, `before/after`, `longer/shorter`, and `cheaper/pricier`.
  5. `word_graphs` (`25` conversations): word-described connectivity graphs (`connected to`, `leads to`, `links to`, `flies to`, coordinated endpoints `"A connects to B and C"`) with 2–3 hop reachability `yes` / `no` / `unknown` questions.
  6. `syllogisms_quantifiers_abstentions` (`20` conversations): multi-hop `all` / `some` / `no` syllogisms, interleaved public `knowledgeBase` questions after told quantities, and unanswerable personal details expecting honest abstention.
- **Leak Hygiene:** Verified **`0`** sliding 5-gram overlaps against `opus-review.md`, `astra-review.md`, `PROPOSAL.md`, `nlu-demo/benchmarks/webmeet/cases/**`, `vsallm-core-v1`, and `vsallm-everyday-v2`.
