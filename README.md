# vsaLLM

Three learned policies work on typed evidence. The runtime starts with the procedures induced during training. A primitive has a type and a deterministic meaning. A procedure composes primitives. Only a policy chooses what to run and what to say.

| Where | Responsibility |
| --- | --- |
| [Reading](src/reading) and [soplang-nlu](src/vendor/nlu) | Mandatory syntacticChunker, token references and explicit quantities |
| [Wire definitions](src/wires) | Slot encoding and the legal tool call vocabulary |
| [Executable primitives](src/execution) | Validate and execute typed arithmetic, collection expressions and premise bindings |
| [Knowledge](src/kb) | Read matching, sourced catalog entries, including conflicts |
| [vsaLLM](src/models/vsaLLM) | Select conversational actions, arguments, writes, goals and final replies |
| [deductionVSA](src/models/deductionVSA) | Select supported implications of new statements |
| [proceduralVSA](src/models/proceduralVSA) | Select programs and compose computations for an explicit goal |
| [Data construction](training/data) | Offline extraction, generation and verification of labels |
| [Procedure discovery](training/induction) | Build reusable circuits from training examples |
| [Quality checks](training/quality) | Data separation, diversity, timing and coverage |
| [Conversation training](training/vsaLLM), [deduction training](training/deductionVSA), [problem solving training](training/proceduralVSA) | Train the choices made by each model |
| [Verification](tests) and [evaluation](scripts) | Inspect effects and actual answers using the frozen demo scorer |

## Contracts

The primitive vocabulary in this root contains four binary arithmetic operations, typed implication matching, and eleven collection operators. The latter are singleton, transpose, merge, union, image, scan, map, last, first_true, member and count. Their implementations and all other runtime dependencies are pinned in [runtime-lock.json](scripts/runtime-lock.json). A comparison or training run must pass `npm run audit` and `npm test`. Review each implementation change before accepting a diff from `node scripts/audit.mjs --print`. A lock detects a change. It cannot prove that the change is sound.

Training examples live in the sibling `sop-llm-dataset/datasets/common/simulation/batches/vsaLLM`. Each version has a manifest and provenance. The fit produces learned procedures in the library of its local `runs/<run>/pilot.json.gz` archive. Never import training code or load example answers during inference. A newly available primitive does not become a learned program until induction finds it in the verified training evidence.

The active prototype has limits. Stored value versions and accumulated relation facts still have different support rules. Procedures cannot yet pass arbitrary typed results across the three execution families. Resolving those restrictions requires training labels and measurements. Do not present the prototype as the public model.

## Reproduction boundary

The previous project was preserved at `d92b5f4507964d705f68b024409a7bece87f5329` before the new root. Its independent Git backup also contains the jsMiniBrain branch. Reproduce old generators and historical runs only in an isolated checkout of their recorded revisions. For an archived policy use its original `node scripts/select-on-vsallm-dev.mjs --candidates reference=PATH --out-dir runs/reference` through pworker. Keep the old code outside this runtime. Raw references and the unchanged 605-case development suite live in `nlu-demo/benchmarks/webmeet/{results,cases}/vsallm-dev`. The public page stays on V6c pending separate release review.

## Incremental fits

Use `node training/build.mjs dialogue` as a monitored pworker job. This prepares the four dependencies (derive, solve, collections, updates) before fitting the conversation policy. Each target also works on its own. A miss runs a 30-step trial first. Append `--inspect` to report availability without fitting. Evaluate the resulting directory with `npm run eval -- --run runs/<name> --out runs/<report>.json`, also through pworker. The optional `--by-segment` diagnostic retains every response from every segment.

Every fit records exact input and archive digests, JavaScript dependencies, options and Node version. Reuse requires complete verified artifacts. A changed executable invalidates the dependent training stage and all consumers of its new outputs. This is conservative at the module level. A new arithmetic operation can invalidate the whole arithmetic library while leaving the independent deduction and collection fits reusable. Never assume that an expanded search vocabulary preserves the old method choice.

Keep authored examples and irreversible inputs in their source repository. Reproducible generated experiments may stay in ignored working folders. Freeze the exact training snapshot before publishing a score or model. The release record must link matching data, code and demo tags and the archive hashes. Use a new immutable batch to supersede bad labels, with source group IDs, reasons and replacement provenance. Keep old batches for replay. No silent row filtering and no reuse across mismatched hashes.
