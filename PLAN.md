# Learned deduction, conversation and problem solving in vsaLLM

**Current design under review** · [Procedural memory](CIRCUITS.md) · [Propunerea în română](CIRCUITS.ro.md). The design below is a research agenda. Implementation, experiments and fitting are on hold while the circuit interface is being settled.

Owner direction, 31 December 2026. This is a research plan. The published V6c has no program construction tools. Separate jsMiniBrain model development ends here. The old branch and published artifacts remain historical controls. JavaScript export is outside the critical path.

## Learn the procedures from the first iteration

**Start with empty proceduralMemory before induction.** The first deliverable is an automatic path from training solutions to reusable procedures and data for composing them. A hand-filled library could demonstrate selection while leaving the main research question unanswered. Existing solvers may help produce data or serve as separate references offline. No existing solver becomes a callable primitive, a precomputed answer or a hidden fallback for the new policy.

**Our code may teach the system.** Purpose-built examples, intermediate execution traces and whole training programs from our own implementations are legitimate supervision. If the general learning process infers a method from them, the method counts as learned. Compare its behavior and dependency structure with our prior work. Report guided learning separately from independent rediscovery. Never promote a translated body merely because it passes the examples.

**First capability target.** Recover the behavior V6c gets right through learned procedures. Use the [guided data preparation plan](CIRCUITS.md#recovering-current-vsallm-capabilities-comes-first). Match task families, initial state, results, side effects and follow-ups. Retain the old runtime as an external comparison only.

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
- For programs, reuse the pure graph semantics in `exp/jsminibrain@a189800` under `src/jsminibrain/{ir.mjs,preview.mjs,schemas/js-ir/}`. Keep the legacy decomposition script offline. In `solve` the learned `proceduralVSA` chooses solution procedures within the goal set by vsaLLM. Audit sourced concepts before reuse in the existing knowledgeBase. No second runtime catalog, source execution, native runner, JavaScript compiler or legacy weights on the inference path.

The [circuit design](CIRCUITS.md#3-a-small-interface-for-arbitrary-composition) supersedes the earlier node editor proposal. Track definitions, invocations and runs separately. Preserve parameter identity and lexical capture, and make intermediate definitions selectable at the next decision.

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
