# Learned deduction, conversation and problem solving in vsaLLM

**Current design under review** · [Procedural memory](CIRCUITS.md) · [Propunerea în română](CIRCUITS.ro.md). Implementation starts with offline induction and two small specialist fits. Integrate their decisions into the new conversation policy before comparing complete conversations. The published V6c stays unchanged.

Owner direction, 31 December 2026. This is a research plan. The published V6c has no program construction tools. Separate jsMiniBrain model development ends here. The old branch and published artifacts remain historical controls. JavaScript export is outside the critical path.

## Implementation order and cost control

**Comparison.** Reuse the existing 605 conversations and scorer in [vsallm-dev](https://github.com/ml-circuits-research/nlu-demo/tree/main/benchmarks/webmeet/cases/vsallm-dev). The [saved reports](https://github.com/ml-circuits-research/nlu-demo/tree/main/benchmarks/webmeet/results/vsallm-dev) record 357 right, 230 wrong and 18 empty for Qwen3 1.7B with thinking, and 202 right, 89 wrong and 314 unanswered for V6c with deduction. These are seen development comparisons. Use the same turns, initial conditions and scorer. Report all eleven groups, wrong, absent and empty responses, timings and unauthorized writes separately. Record any limitations of the historical timing comparison. No separate specialist result counts as a conversation success.

**Source of truth.** [sop-llm-dataset · vsaLLM](https://github.com/ml-circuits-research/sop-llm-dataset/tree/main/datasets/common/simulation/batches/vsaLLM) contains one directory per learned policy. Each canonical batch has `fit/train.jsonl.gz`, a manifest and a README. Pin sources and generator, retain one copy of each irreducible example, and rebuild tensors, traces and trial models under ignored `runs/`. Never overwrite old batches. Split the source problem, world and all its variants as one group before induction. Check IDs and five-word overlap using the full source text. Rebuild the library strictly from the fitting partition.

1. **Measure supply before scale.** Section 5 below shows why raw repetition is misleading. Start from verified programs, formal expressions and typed premises plus outcomes already in training data. Reuse source solutions with their original tests. Additional solutions for the same prompt provide alternative decompositions, not additional problems. Preserve an explicit reason for every unsupported input.
2. **Learn reusable procedures.** Recover dependencies, factor constants and free variables, compare recurring connected fragments, and try an existing method first. For formal expressions preserve operand order and sharing. For implications preserve the premise roles, variable equalities, polarity, scope and support. Verify replacements by expansion and execution. Track compiler artifacts and single-source shortcuts. Keep training targets separate from inference candidates.
3. **Fit two specialists from scratch.** Start small on CPU through pworker. Learn which deduction procedures and premise bindings to select from changed facts without a future question. Separately learn to select a computational procedure and its arguments given a goal. Use alternative bindings, missing information and competing procedures as controls. Measure correct candidate availability, choice, argument binding and actual executed outcome on held-out training groups. State when the goal or premises are supplied. A method absent from the library is an induction failure. An omitted method is a retrieval failure. Swapping the operands of the right method is a binding failure.
4. **Connect to conversation.** Train a new vsaLLM on conversation prefixes, selected effects and procedure outcomes. Train with recorded mistakes, interruptions, corrections and outcomes from the specialists. It chooses whether to ask, answer, save or delegate. No fixed language routing. Only an integrated rollout on real history can be compared with the 605. Do not ship a model on isolated scores.
5. **Scale only useful supervision.** Benchmark grouping, induction, verification, fit time and bytes per distinct accepted parent. Use one small fixed group of source families first, then larger nested groups with the same untouched comparison partition. Compare unseen parents, unseen compositions and changed values separately. Spend further work on the first failing stage. A new domain supplies data, not a new routing branch. No LLM writer is needed for the first passes.

## Learn the procedures from the first iteration

**Start with empty proceduralMemory before induction.** The first deliverable is an automatic path from training solutions to reusable procedures and data for composing them. A hand-filled library could demonstrate selection while leaving the main research question unanswered. Existing solvers may help produce data or serve as separate references offline. No existing solver becomes a callable primitive, a precomputed answer or a hidden fallback for the new policy.

**Our code may teach the system.** Purpose-built examples, intermediate execution traces and whole training programs from our own implementations are legitimate supervision. If the general learning process infers a method from them, the method counts as learned. Compare its behavior and dependency structure with our prior work. Report guided learning separately from independent rediscovery. Never promote a translated body merely because it passes the examples.

**First capability target.** Match or exceed small-model performance on the existing demo evaluation through learned procedures. Treat V6c as a frozen reference only, never a teacher, initializer, answer source or fallback. Use the [guided data preparation plan](CIRCUITS.md#recovering-current-vsallm-capabilities-comes-first). Match task families, initial state, results, side effects and follow-ups. Retain the old runtime as an external comparison only.

The saved pack inventory (`runs/r21-plan-counts.json` for `runs/pack-r6c`, reproduced by `node scripts/inspect-training-plans.mjs --pack runs/pack-r6c`) records 4,049 `reason-render → STOP` plans among 112,115 supervised message parts. This is a label inventory, not a model score. A render target alone cannot supervise how the conclusion was computed. For each source, distinguish direct calls, internally executed computations, precomputed conclusions and answers with insufficient evidence. Reuse the situations in the supervised batches and independent checks such as `training/v6-catalog-and-oracles.mjs` where applicable. Validate each recovered program independently of the code producing the examples. Preserve existing training, validation and evaluation boundaries.

**Primary engineering question.** How can the same process infer useful function boundaries, preserve shared dependencies, parameterize variations and compose higher-level procedures across different families? A new family should require new data, without family-specific runtime changes.

1. **Define the reusable substrate.** Record the elementary SOP Lang operations, types, control flow, function calls and effect boundaries. Every induced procedure must expand to that inventory. Keep the knowledgeBase authoritative for sourced concepts and facts. Preserve normal dialogue, authorized storage and session controls independently of computational methods.
2. **Recover data dependencies.** Compile whole training solutions into circuits. Preserve shared values, variable scope, assumptions, conditions and state transitions. Existing code can generate variations and traces. Keep independent implementations separate for later comparison. An observed run alone cannot establish the algorithm. Track what is translated directly and what is inferred across programs.
3. **Try reuse before new discovery.** First reconstruct each solution with the current learned library. Search both uncovered fragments and repeated combinations of existing calls. Reopen earlier groupings if useful. Infer function boundaries and parameterize differences, including functions and varying data sources. Check substitution in parent programs against additional inputs. Reapply the process to rewritten graphs so learned circuits can become parts of other learned circuits. Record unresolved cases without supplying a handwritten missing method.
4. **Make cognitive inputs explicit.** Separate data access from pure computation. Identify selected values, immutable scoped relations, functions and supported conclusions by typed references. A computation may determine new keys inside a preselected relation. Suspend for a missing source or new decision. Never install a generic solver or implicit tool invocation in a read. Keep reference identity and alternative premise sets across calls.
5. **Learn composition.** Use the dependency graph to supervise candidate retrieval and choices of producers, consumers and individual bindings. Match new evidence to open inputs in both directions. Condition dependent bindings on earlier choices. Preserve joint requirements, alternatives and incompatible assumptions separately. Keep interrupted goals and distinguish execution, evidence and delivery.
6. **Train the three roles.** Train `deductionVSA` to select useful supported implications on changes, `vsaLLM` to understand requests and delegate explicit goals only when needed, and `proceduralVSA` to select and compose solution procedures. Keep future turns out of current inputs even when later use supplies supervision. Log visible references, omissions and choices separately. Remove hidden objective selection and automatic argument completion from the new path. Preserve the unchanged V6c comparison separately.

## What should transfer

A follow-up can preserve an operation and change one argument, preserve arguments and change the operation, or change a persistent fact. “And yours?” after a question about a name changes the subject. “And at 12?” after a calculation changes a parameter. “Remember 12 as my new limit” requires a separate, intentional session write. Train on these distinctions across domains. Measure whether joint training improves both directions over matched single-domain controls.

Keep the [six-step loop](COGNITIVE-ARCHITECTURE.md) and the [approved division of decisions](AGENTS.md). Use soplang-nlu for Reading. Refresh `workingMemory` for each prediction from relevant state, history, knowledge, learned procedures and actual results. Circuits receive explicit bindings and scoped read-only sources. A missed retrieval must be distinguishable from a wrong choice. No hidden planner, automatic repair, keyword routing, answer lookup or hidden-test feedback.

## 1. Can the policy see the distinction?

Write each family as initial state, request, required effects, forbidden effects and a follow-up that reveals the resulting state. Record selected references, original hints, actual outcomes and response evidence. Compare the tensors **seen by Decision** in training replay and the page path, including candidate order and truncation. Check both differing meanings with similar words and equivalent meanings with different wording.

| Family | Controlled change | Expected effect |
| --- | --- | --- |
| Participant binding | Reverse who names whom, keep the value. Vary whether that value also occurs as a place. | Only the selected subject's relevant field changes. A session alias coexists with the assistant's product identity. |
| Force of the utterance | Report, ask, compare, quote, propose, accept or decline the same content. | Reads never write. Proposals bind participants and content. Acceptance refers to the right offer. |
| Negation and revision | Move negation between two claims, vary the prior value and alternate proofs. | Invalidate only the contested fact and conclusions that lose their last support. |
| Multiple goals | Vary message boundaries, clause order and irrelevant material. | Each selected effect has its own provenance. Report omissions, duplicate writes and unrelated actions separately. |
| Follow-up and repair | Reuse the same short utterance after different prior questions, including a failed answer. | Preserve relevant arguments and replace the changed one. Reopen an unanswered request or ask for a missing argument when needed. |
| Computation | Change one operand, order, quantifier, grouping key, comparison, or aggregation. | Bind the new value at the correct position. A trial run alone cannot change a saved preference. |

The old coding input could merge (10,4)→6 and (11,3)→8 with (2,4)→6 and (3,5)→8 under an identical prompt. Preserve each public example's identity, ordered typed inputs, output and source. Test sensitivity to swapping only arguments and to varying only an output. Hide evaluation answers, hidden examples and labels entirely. A few examples can fit multiple rules. Include disambiguating instructions and genuinely ambiguous cases.

## 2. Can the available tools express the intended effect?

- Verify `session-remember`, `session-recall`, `session-offer-correction`, `session-apply-correction`, `dialog-say` and `reason-render` by replaying reference actions outside model scoring. Check read-only equality and the subject of a pending offer first. Extend a contract only when an effect is missing. A single selected assertion cannot authorize other clauses.
- Test explicit source references and action outcomes before adding prediction heads. `src/cognitive/loop.mjs` constructs workingMemory per part. The existing loop appends emitted result wires within a part. Extend this to refresh candidate procedures and open inputs as evidence changes. Keep stable references to claims, participants, open issues and versions of results. A failed action must remain distinguishable from a fulfilled goal. Do not calculate an intention checklist from text in the runtime.
- If calibrated data still leaves omissions, compare the current decoder with learned source selection and auxiliary prediction of remaining effects from the executed prefix. Allow repeated selection of a fragment, links across fragments and spans with no action. Only training gets reference coverage. Measure early STOP separately from wrong references and exhausted limits.
- Use `exp/jsminibrain@a189800` for offline typed graph recovery and reference replay only. Lower compound operations to elementary wires before learning. Keep unsupported constructs visible. Do not import the legacy menu or install an algorithm as a primitive. In `solve` the learned `proceduralVSA` chooses solution procedures within the goal set by vsaLLM. Audit sourced concepts before reuse in the existing knowledgeBase. No second runtime catalog, source execution, native runner, JavaScript compiler or legacy weights on the inference path.

The [circuit design](CIRCUITS.md#3-a-small-interface-for-arbitrary-composition) supersedes the earlier node editor proposal. Track definitions, invocations and runs separately. Preserve parameter identity, turn each capture into an explicit bound argument, and make intermediate definitions selectable at the next decision.

Version `src/tools/menu.mjs` and verify the archive contract in `src/vsa/network.mjs`. Repack and refit affected models when their contracts change. Preserve the exact V6c comparison path.

## 3. Does a reusable program actually help?

The following secondary comparisons concern execution and reuse after induction. Use only data-derived methods on the new path. Arm D is a separate historical comparison. It cannot supply calls or answers to the other arms.

For a list of charges and threshold t, sum the individual excesses. With [8,12,15] and t=10 the answer is 7. At t=12 it is 3. Counting qualifying charges at 10 gives 2. Summing the qualifying charges gives 27. Vary list length independently of expression complexity. Include grouping, operation order, graph traversal with cycles and shared descendants, and follow-ups that alternate reads and writes.

| Arm | Neural choices | Deterministic work |
| --- | --- | --- |
| A | Scalar operations per item | Execute one selected operation |
| B | General collection operators and operands | Apply each selected operator immediately and return values |
| C | The same operators on parameter references, then run | Evaluate the composed expression on bound values and allow later reuse |
| D | Existing reasoning tools, including direct calculations | Execute their current contracts on supported problems |

A versus B changes both the available operations and the number of decisions. Compare matched decision counts where possible and report curves over input length separately. B and C must share the same operators, including higher-order operations. Give B a reference to its past call sequence as a unit with explicit argument replacement. Distinguish reuse of an earlier call from selection of a new function as a child of an unrelated parent. Match follow-up budgets, example access, candidate sources, model capacity, splits and seeds. Report supervision volume, training compute and sensitivity to budget. Avoid forcing A to fail at the default eight calls. Compare where all reference solutions fit, then report actual resource curves, unsupported cases and truncations.

Include changes to a nonfinal parameter, operation changes, distracting values, hypothetical versus persistent updates and turns requiring no calculation. Keep every worked example here and in the design document in development only. Report visible-example successes that fail on fresh inputs separately.

Compare first answers, fresh inputs, longer lists, unseen compositions and changed goals separately. Count neural decisions, interpreter steps, elapsed time and memory. Check behavior on independent inputs, allowing equivalent programs. If B explains the gain, prefer B for one-shot questions. If C helps only on reuse, limit the claim accordingly. If neither helps, inspect the earliest divergence before generating more data.

## 4. Evidence and training order

See [automatic training data from existing programs](CIRCUITS.md#8-automatic-training-data-from-existing-programs) for the proposed offline compiler, separation between labels and visible inputs, source inventory and unresolved limits.

From this repository, with the old worktree at `a189800`, run

```sh
node scripts/inspect-program-transfer.mjs ../.worktrees/vsallm-jsminibrain
```

This checks the manifest and raw train file in `sop-llm-dataset/datasets/common/simulation/batches/jsminibrain-v2`. The 7,093 rows include 2,619 constructions, 3,017 draft-and-repair episodes, 1,445 repairs and 12 clarifications. Constructions contain 941 distinct ordered node-operator sequences. These are syntactic counts. Of the recorded constructions, 2,292 use more than eight calls including verification and submission. This is a mismatch with direct single-part replay under the current default, not a lower bound on solution size.

The script also round-trips one authored program through SOP Lang and checks six inputs. The same expression handles an empty list and a thousand items. No policy runs. This establishes interpreter behavior only.

1. Audit every retained source episode through the target executor. Separate fresh construction, repair and clarification. Preserve failures. Check additional inputs independently of the supplied outputs to catch constant-answer programs. Track counts after conversion, filtering and packing.
2. Split entire conversations, worlds and normalized solution families before paraphrasing. Hold out both unfamiliar wording and novel operator compositions separately. Use state and intended effect to commission natural requests. Verify resulting labels by execution and independently check wording against intent. Use actual policy states for recovery episodes. Keep reference traces out of inference.
3. Compare existing data to contrastive data with fixed representation. Then change one representation choice under fixed data. Run data checks before fits and use pworker for heavy jobs. Evaluate supervised replay, actual choices and final outcomes separately. Keep the browser path identical.
4. Compare dialogue alone, computation alone as an experimental control, and joint training of the same architecture. Include mixed turns, subsequent corrections and ordinary conversation where no program should run. Keep separate attribution for each specialist and vsaLLM. Report answers, persistent state, omissions, forbidden actions, unresolved questions, resource failures and losses by family. No aggregate substitute for those measures.

## 5. First calibration on existing training programs

Run from this repository with the clean archived worktree at `a189800`. The command only reads `jsminibrain-v2/authored/train.jsonl.gz` in the dataset repository. It checks the batch manifest and does not read evaluation sets, fit a model or change a dataset.

```sh
node scripts/inspect-circuit-reuse.mjs ../.worktrees/vsallm-jsminibrain
```

**What this checks.** Can a fragment derived from multiple training programs replace part of a different known solution, with the new arguments and the original wiring intact? This is a structural calibration with the entire reference program visible. It cannot measure whether a model can find the right procedure from a request. Both sources below use their training partitions and are seen development material for this calibration.

- From 2,619 construction episodes, use the 703 original APPS and 174 original MBPP IDs. Leave out 1,337 rephrasings and 405 synthetic constructions. Replay the recorded edits with the archived graph implementation. All 877 reproduced their 1,732 visible examples. These examples were provided with the source solutions.
- Exclude expressions that only build constants. This removes 3,236 of 11,192 APPS non-return nodes and 523 of 2,973 MBPP nodes. Search within a function over arithmetic, comparisons, logic, conditionals, indexing, field access and length. Grow rooted fragments one dependency layer at a time. Keep fan-out across consumers and captures as explicit boundary inputs. Normalize IDs by first reference and retain operand order, repeated references, declared types and dependency on data. This has no coverage claim for entire loops or recursive algorithms.
- Discover only on APPS. Require recurrence across distinct parent operation sequences, grouped per function after removing constant-only work. Freeze the resulting dictionary. Of 174 MBPP programs, 19 share an APPS parent sequence and remain outside the transfer tally. This coarse grouping can merge distinct programs and cannot establish independence of algorithm families.
- Match structural candidates before looking at the probe execution. Prefer larger non-overlapping fragments. Expand the APPS definitions with MBPP bindings, assert exact graph equality and replay the supplied examples. A witnessed match requires all its operations in one recorded call frame. The archived interpreter records a bounded prefix of frames. A missed observation does not establish that a branch is unreachable.

| Dictionary from APPS | Fragments | MBPP programs with a structural match / 155 | With a witnessed match / 155 | With multiple witnessed matches / 155 |
| --- | ---: | ---: | ---: | ---: |
| Repeated structure | 189 | 95 | 78 | 43 |
| Also witnessed in distinct APPS parent shapes | 158 | 81 | 80 | 42 |
| Same, excluding logic and conditional operations | 82 | 25 | 25 | 2 |

The last two controls were added after inspecting initial matches. Greedy replacement can obscure a smaller executed match behind a larger unexecuted one. That explains why a smaller dictionary can score more witnessed matches. The compiler emits conditionals for overloaded addition and loop control. Removing them also removes genuine logic. The difference is **not** a count of compiler artifacts. The last control found 24 two-node occurrences and three three-node occurrences. None of the fragments are installed in proceduralMemory or accepted as training labels.

**Next check.** Recover the graph before editor expansion and record the origin of compiler-generated nodes. Compare the same original problem IDs. Count useful substitutions only after varying inputs, checking outputs against independent evidence and testing an unseen parent composition. Keep semantic selection and conversational transfer as separate questions. Do not scale by duplicating these traces.

## 6. First three-policy rollout, 31 December 2026

The first fit is integrated at `3badf66`, with training data at `sop-llm-dataset@7234a6d7`. V6c was neither invoked nor used to initialize the policies. The program library began empty. The first two training runs used `441d9c7` and `a950c1e8`. Training and rollout use the same local syntacticChunker weights and WASM kernels. The demo remains V6c.

| Measurement | Result | Interpretation |
|---|---|---|
| proceduralVSA on internal arithmetic holdout | 253/272 correct, 17 wrong, 2 missing. Only 5/16 correct on nested operations. | 11 learned procedures. A large share of the result is simple single-operation transfer. |
| deductionVSA on **given premises** | 233/260 requested positives were derivable and all 233 returned. None of 185 negative or unknown queries was emitted. | 45 learned procedures. All 280 other outputs are unjudged. This does not establish a selection gain over structural unification. |
| New policy on internal holdouts | 445/445 relation answers, 314/383 recall, 253/272 arithmetic, 220/234 arithmetic split into turns. | Same generators. Whole and segmented arithmetic share parents. Keep them separate. |
| New system on the demo | 120 right, 399 wrong, 86 empty out of 605. Median final-turn latency 2.6 ms. All 2,509 turns ran. | Same 605 conversations and unchanged official final-answer scorer. No publication. |
| Same weights with deduction disabled | 120 right, 399 wrong, 86 empty, median 2.2 ms. Two final responses changed. | Only 7 conversations had any selected derivation with deduction on. |
| Saved references | V6c 202/605. Qwen3 1.7B Q8 native thinking 357/605. | Development comparisons. Different execution engines, decoding and resources. Latencies cannot be used as a hardware-normalized speed comparison. |

The source and rollouts are traceable from the [summary and per-turn files](https://github.com/ml-circuits-research/nlu-demo/tree/1d2c4a62/benchmarks/webmeet/results/vsallm-dev). They contain the archive hashes, predictions, decisions and timings. The integrated model uses a single learned action and terminal response per turn, direct typed relation assertions, a learned history span and delegated numeric computation. It does not yet support general composition, public retrieval, proper revision of typed assertions, or multi-goal plans. A missing support signal can still lead to a confident wrong reply. Treat this as an intermediate experiment only.

**Why the internal results flatter the system.** The 1,456 recall training dialogues are all distinct. The final question has 916 surface forms and 276 after replacing repeated references. A single masked form accounts for 388 rows. The same generators supply internal evaluation. The training slot subset had been filtered for legacy replay success. The multi-turn math variants and group assignments are deterministic. The demo conversations are already development data. The complete raw results stay available even if this version loses.

**Next causal tests.** The first system produced 326 connection statements in 55 graph conversations. No conversation contained a directed two-edge chain with distinct endpoints under exact string identity. Ignoring case alone would make such a chain possible in 45 conversations. That is a diagnostic on model-produced mentions only. Train identity pointers from co-referring annotations and compare aligned premises, supported implications and the actual answers with and without deduction. Never insert missing edges. Generalize from bare facts to reuse of role bindings across all relations.

All 55 arithmetic requests reached the history-based calculation tool, but just 17 were correct. The additional `compositions-v1` source at `305c4ac2` contains 1,829 train rows across 643 ordered expression shapes and 459 internal holdouts. The earlier 11 procedures cover only 34/459 root shapes by occurrence. Inducing from both training partitions would cover 324/459 using 270 procedures. This measures visibility only. Compare selection of whole programs against learned composition with explicit references to partial results. Avoid running the complete library as an oracle at inference time. Measure an unchanged run before attributing a gain to the change.

Reproduction through pworker from vsaLLM. Run each fit with `--trial` first. The internal results live under each named run in `results.json`. Inputs and hashes are committed. Intermediate weights remain outside Git.

```sh
node training/fit-procedural.mjs r28-procedural-1
node training/fit-deduction.mjs r28-deduction-1
node training/fit-dialogue.mjs r28-conversation-1
node scripts/eval-circuit-dialogue.mjs --runtime scripts/circuit-runtime.mjs --run runs/r28-conversation-1 --out runs/r28-eval-1.json
node scripts/eval-circuit-dialogue.mjs --runtime scripts/circuit-runtime.mjs --run runs/r28-conversation-1 --out runs/r28-without-deduction.json --without-deduction
```

The evaluation switch was recorded in `b24a9e6`. The first three pworker fits were `job-6e9537ac3782`, `job-b7a895c14683`, `job-1315672e3367`. The two complete rollouts were `job-255a62ce8df9` and `job-1e4b7165df44`.

## 7. Reading and execution, 31 December 2026

The published policy remains V6c. None of the following candidates qualifies for publication. Read the [stored conversation reports](https://github.com/ml-circuits-research/nlu-demo/tree/main/benchmarks/webmeet/results/vsallm-dev) and [diversity audit](https://github.com/ml-circuits-research/sop-llm-dataset/blob/main/datasets/common/simulation/batches/vsaLLM/DIVERSITY.md) together. All 605 conversations are known development material. The same fixed scorer checks the last reply after each full session. The Qwen3 and V6c numbers are previous runs with their recorded settings, not simultaneous timing comparisons.

| Policy and change | Correct | Wrong | Declined | Empty |
|---|---:|---:|---:|---:|
| R28 first complete rollout | 120 | 399 | 0 | 86 |
| R29 trained mention links | 117 | 399 | 0 | 89 |
| R29 composed arithmetic with the expanded source | 119 | 397 | 0 | 89 |
| R30 calibrated evidence and knowledge lookup | 106 | 193 | 246 | 60 |
| R31 versioned task values | 110 | 227 | 218 | 50 |
| R32 learned continuations and collection circuits | 100 | 210 | 247 | 48 |
| Published V6c | 202 | 89 | 314 | 0 |
| Qwen3 1.7B Q8 with thinking | 357 | 230 | 0 | 18 |

- R29 recovered deductions on 45 of 55 development graph conversations. Removing deduction still improved the total from 117 to 120. More intermediate facts alone did not help. Adding 1,829 multistep calculations increased exact numerical results on the internal GSM8K split from 8 to 26 of 459. It recovered zero exact programs on 110 unseen shapes. The actor's arithmetic inputs are still trained on the original source.
- R30 fitted the response choice against actual offers on separate actor-training parents. Specialists may have seen these parents. The policy withheld 18 potentially correct and 13 incorrect answers on 31 declined slot corrections. Direct lookup requires a unique sourced field. The policy lacks many required action and field labels.
- R31 trained the update arguments separately. Given annotated turns, roles and spans agreed on 4,283 of 6,607 labels. With action selection on, the aligned internal conversations recovered 79 of 122 roles and spans and 24 of 32 replacement links. The 340 unlabelled committed values across the internal tasks are ungraded. On the demo suite, 22 of the 315 distinct versions were cited. The recall candidate set still contains every historical span and allows a prediction without a field reference.
- R32 induced five SOP programs by enumerating typed expressions over training outcomes. The primitives include set operations, a scan to a fixed point and indexing. The offline expression search cost was nine. Execution does not bound path length by training path length. Only one input relation was available during fitting. A trained conversation decision can now select another action or STOP after a write. Only 106 mixed-turn actor examples reached the fit.

### What the apparently high graph scores hide

On graphs-v1, the specialist got 161 of 161 named problems with typed inputs, compared with 111 for a constant chosen per task. Only five held graph and ordered question structures were new. The full system got 209 of 213 message layouts. It got **13 of 55** graph conversations on vsallm-dev. It chose a direct query on 34 and a delegated goal on 21. Only 12 delegated calls returned a result. The older relation source labels reachability as a direct query, the newer source as a delegated goal. Disconnected graphs have different assumptions across sources. Audit the semantics before adding more examples.

[Controlled structural transfer](https://github.com/ml-circuits-research/nlu-demo/blob/main/benchmarks/webmeet/results/vsallm-dev/vsallm-r32-structural-transfer.json) used no contrast training rows. The diagnostic has 180 problems on 30 different held topologies. Its language donors are from an earlier training partition. All 180 typed problems worked. Full text gave 180 correct with one statement at a time, 178 with statements grouped and the question separate, 180 in reverse statement order, and 127 when everything shared one message. Only 82 of the last 180 had exact supporting facts. Across layouts, 317 of 360 pairs had both answers correct. The final questions have only five coarse forms. These measurements do not establish transfer to free wording.

### Next decisions

1. Separate linguistic scope, action selection and reference binding. The actor can currently choose different methods for the same predicate based on source presentation. Test whether the choice follows the available evidence. Measure statement and question roles independently and preserve original spans.
2. Audit number representation and provenance. Today articles can be consumed as 1, and equal-valued occurrences share a usage flag. Preserve occurrence identity and natural tokens. Do not replace missing predictions with an answer.
3. Require a causal comparison before scaling. Hold the source and budget fixed when changing the representation. Compare the same representation on matched contrasts separately. Keep the full development suite and typed-only controls separate. Stop repeating an intervention without a measurable change in the predicted failure mechanism.

### Reproduction

Use pworker in vsaLLM, unique output names, and a --trial first on each fit. Inputs are committed in sop-llm-dataset under datasets/common/simulation/batches/vsaLLM. Earlier runs must use their original revisions. Intermediate weights and raw logs are local under runs. Recorded profiles and predictions live in the corresponding vsallm-rNN.json and compressed files linked above. Earlier runs tracked the runtime entry file and fit commits but did not record the entire evaluator checkout.

```sh
# R29, actor at 51ee8be and composition at 33f7de7
node training/fit-dialogue.mjs r29-links-1 --link-references
node training/fit-composition.mjs r29-compose-base
node training/fit-composition.mjs r29-compose-expanded --extended
# R30 at 59c5c72
node training/fit-dialogue.mjs r30-evidence-1 --solve=r29-compose-expanded
# R31 update fit at 69ee744 and actor at a11369e
node training/fit-update-head.mjs r31-updates-1
node training/fit-dialogue.mjs r31-state-1 --solve=r29-compose-expanded --updates=r31-updates-1
# R32 typed fit at 1333b7b and actor at 34ee78c
node training/fit-collections.mjs r32-collection-1
node training/fit-dialogue.mjs r32-dialogue-1 --solve=r29-compose-expanded --updates=r31-updates-1 --collections=r32-collection-1
node scripts/eval-circuit-dialogue.mjs --runtime scripts/circuit-runtime.mjs --run runs/r32-dialogue-1 --out runs/r32-eval-1.json
node scripts/inspect-circuit-state.mjs R32=runs/r32-eval-1.json
node scripts/inspect-collection-transfer.mjs --run runs/r32-dialogue-1
```

## 8. R33 paired reading experiment, 31 December 2026

Both reviewers independently identified reading and scope as the next experiment. The only intervention here was to pass the complete source slices from soplang-nlu to the same trained R32 session in order. Each slice went through the entire policy without an assigned role. All nonempty replies were retained and joined, including incompatible ones. The official benchmark still scored one final reply per conversation. The 2,509 input turns generated 3,771 policy inputs. This diagnostic changes the granularity of history and the number of decisions as well as what each decision sees.

| Known development results | R32 | R33 |
|---|---:|---:|
| Correct / wrong / declined / empty | 100 / 210 / 247 / 48 | 111 / 201 / 244 / 49 |
| Correct among answers graded right or wrong | 32.3% | 35.6% |
| Correct single outputs other than a decline | 84 | 91 |
| Correct graph conversations | 13 / 55 | 23 / 55 |
| Correct graph conversations with a single output | 13 / 55 | 19 / 55 |
| Exact supporting facts and correct final reply on the combined graph contrast layout | 82 / 180 | 180 / 180 |

Across all categories, 25 previously missed conversations became right and 14 previously right conversations regressed. R33 produced several replies on the final turn of 22 conversations. Four received credit, all on graphs. Both runs received credit for 16 justified declines. See [the reply audit](https://github.com/ml-circuits-research/nlu-demo/blob/main/benchmarks/webmeet/results/vsallm-dev/vsallm-r33-replies.json). The [paired diagnostic](https://github.com/ml-circuits-research/nlu-demo/blob/main/benchmarks/webmeet/results/vsallm-dev/vsallm-r33-structural-transfer.json) reached all 180 problems in all four layouts with exact facts. Identical wording across layouts makes it possible for split input to become the same sequence. This tests reading boundaries on familiar language. It gives no independent estimate of language generalization. No public model changed.

Reproduce with scripts at 341da2c and the saved R32 profiles. The adapter was checked against the same reader revision. Use pworker for both rollouts. The final report script is at efa28b4.

```sh
export SOPWORLDS_ROOT="$(dirname "$PWD")"
mkdir runs/r32-control-snapshot
git archive 34ee78c src scripts/circuit-runtime.mjs scripts/workspace-root.mjs | tar -C runs/r32-control-snapshot -xf -
node scripts/eval-circuit-dialogue.mjs --run runs/r32-dialogue-1 --runtime runs/r32-control-snapshot/scripts/circuit-runtime.mjs --by-segment --out runs/r33-segments.json
node scripts/inspect-collection-transfer.mjs --run runs/r32-dialogue-1 --runtime runs/r32-control-snapshot/scripts/circuit-runtime.mjs --by-segment
node scripts/inspect-circuit-replies.mjs runs/r32-eval-1.json runs/r33-segments.json
```

Two changes deliberately excluded from this comparison need fresh measurement. 42de0b3 projects sourced fields before legacy answer rendering can hide conflicts. 5f9ab0c keeps article tokens for intent and marks their quantity readings as implicit candidates in arithmetic. Across 2,887 arithmetic training rows, 1,105 contained an article candidate and none required it as the sole mention of one. Distinct occurrences of equal explicit quantities still have shared usage flags. Earlier fits and later representations must be distinguished.

The next decision is how to keep the scope of a statement separate from the scope of the reply. A visitor turn may contain many statements or goals. Preserve the original turn, its source positions and all offered results. Learn which requests need answers before rendering. Do not discard inconvenient replies or silently prioritize the final clause. Test this on the prior data before further scaling. Then extend typed reference binding to previously absent entity-valued goals and make the evidence available to all three policies.
