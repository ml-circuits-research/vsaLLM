# Procedural memory and a single decision policy for vsaLLM

**Current design under review** · [Procedural memory](CIRCUITS.md) · [Propunerea în română](CIRCUITS.ro.md). The design below is a research agenda. Implementation, experiments and fitting are on hold while the circuit interface is being settled.

Owner direction, 31 December 2026. This is a research plan. The published V6c has no program construction tools. Separate jsMiniBrain model development ends here. The old branch and published artifacts remain historical controls. JavaScript export is outside the critical path.

## What should transfer

A follow-up can preserve an operation and change one argument, preserve arguments and change the operation, or change a persistent fact. “And yours?” after a question about a name changes the subject. “And at 12?” after a calculation changes a parameter. “Remember 12 as my new limit” requires a separate, intentional session write. Train on these distinctions across domains. Measure whether joint training improves both directions over matched single-domain controls.

Keep the [six-step loop](COGNITIVE-ARCHITECTURE.md). Reading uses soplang-nlu. Retrieval and Deduction expose grounded candidates from sessionState, history, knowledgeBase and the proposed proceduralMemory. The single vsaLLM Decision policy selects every call, reference, retry, clarification, response and STOP. Execution returns typed outcomes. Update commits authorized effects. No keyword routing, hidden subplanner, automatic repair, independent coding policy, answer lookup or hidden-test feedback.

## Work order after design review

1. Inventory existing typed computations, separate their contracts from request interpretation and version them as predefined procedures. Keep the SOP Lang knowledgeBase authoritative for sourced facts. A shared storage engine is compatible with separate logical stores.
2. Trace competing procedures over the same inputs. In particular, `src/cognitive/working-memory.mjs` can compute a graph objective before Decision, and `src/tools/reasoning.mjs` may resolve it again. Separate the useful algorithms in `src/cognitive/datalog-strategy.mjs` from objective selection. Require attribution before counting learned decisions.
3. Preserve interrupted goals and distinguish an executed operation, a verified result and a delivered answer. Track source spans without selected actions as potential omissions. Keep irrelevant context in the comparison. Neither STOP nor a high score establishes goal completion.
4. Train retrieval and choice on a frozen predefined library first. Compare a structural retrieval baseline with the proposed `proceduralVSA` ranking component using the same library, visible evidence, candidate budget and decision policy. Credit candidate recall to the retriever and choices to the policy. No fallback on a retrieval miss.
5. Extract reusable candidate circuits from training sources, verify them across families and refresh the two kinds of supervision separately. Compare library versions with a fixed retriever and policy before measuring retraining. Hold out entire program families and include examples requiring no procedure.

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
- Test explicit source references and action outcomes before adding prediction heads. `src/cognitive/loop.mjs` constructs workingMemory per part. Expose newly created typed results to later choices in that same part. Keep stable references to claims, participants, open issues and versions of results. A failed action must remain distinguishable from a fulfilled goal. Do not calculate an intention checklist from text in the runtime.
- If calibrated data still leaves omissions, compare the current decoder with learned source selection and auxiliary prediction of remaining effects from the executed prefix. Allow repeated selection of a fragment, links across fragments and spans with no action. Only training gets reference coverage. Measure early STOP separately from wrong references and exhausted limits.
- For programs, reuse the pure graph semantics in `exp/jsminibrain@a189800` under `src/jsminibrain/{ir.mjs,preview.mjs,schemas/js-ir/}`. Keep the legacy decomposition script offline. At runtime the same vsaLLM selects its own decomposition. Audit sourced concepts before reuse in the existing knowledgeBase. No second runtime catalog, source execution, native runner, JavaScript compiler or legacy weights on the inference path.

The [circuit design](CIRCUITS.md#3-a-small-interface-for-arbitrary-composition) supersedes the earlier node editor proposal. Track definitions, invocations and runs separately. Preserve parameter identity and lexical capture, and make intermediate definitions selectable at the next decision.

Version `src/tools/menu.mjs` and verify the archive contract in `src/vsa/network.mjs`. Repack and refit the one policy for a changed menu. Preserve the exact V6c comparison path.

## 3. Does a reusable program actually help?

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
4. Compare dialogue alone, computation alone as an experimental control, and joint training of the same architecture. Include mixed turns, subsequent corrections and ordinary conversation where no program should run. Only one learned policy is considered for deployment. Report answers, persistent state, omissions, forbidden actions, unresolved questions, resource failures and losses by family. No aggregate substitute for those measures.
