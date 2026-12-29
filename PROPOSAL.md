# vsaLLM · One independent model for dialogue and reasoning

[English](#english) · [Română](#română)

## English

**Architecture proposal for a separate experiment in nlu-demo.** Keep WebMeet intact. Train one new, independent `smallBrain` using the `textVSA` architecture. Give it the conversational and reasoning tools and the relevant training conversations. Its first application is a browser chat at `/nlu-demo/vsaLLM/`.

**The question to answer** is how well one small learned model can conduct a conversation when it can retrieve evidence, use a symbolic solver, remember corrections and explain its answers. We want to know how much the model learns, how much the tools contribute and how much conversational training still helps.

### 1. What “independent” means

| Reuse | Leave out |
|---|---|
| The textVSA network design, word encoding code, typed wire representation, argument selection, training code and browser kernels | The trained drawing policy, its word table, its tool menu and its training examples |
| Reviewed training conversations and reusable tools from `reasoning` and `smallTalk` | Both existing model archives, their predictions, routing between models and any dependence on a teacher at inference time |
| `syntacticChunker` from `soplang-nlu`, the common executor, `knowledgeBase`, session memory and the symbolic solver | Diagram tools, automatic story sketches, proof graphs, drawing state, profile scores, trait estimation, interviews and questionnaires |
| A new vocabulary and word table trained with the new policy, stored in its own archive | Loading `starts162.zip` to obtain shared word weights, even when drawing predictions are disabled |

One trainable decision model owns the entire turn. The existing `syntacticChunker` remains the project's required syntax reader. Count it separately in size and latency measurements. There is no other conversational model, router, neural judge or remote LLM behind the chat.

A clean installation must work with the three old policy archives absent. Verify the browser's downloaded files and the origin of each call. An empty diagram hidden by CSS would still be a dependency.

### 2. Who produces the answer

```text
message
  → Reading                           syntacticChunker
  → Retrieval ↔ Deduction              workingMemory, with evidence
  → Decision                           vsaLLM
  → Execution                          one selected tool
       ↳ typed result or rejection → Decision again
  → STOP                              vsaLLM
  → Update                             sessionState and history
```

Follow the [cognitive architecture](cognitive-architecture.md). Repeat the relevant steps for each part of a message. An earlier part may change the facts needed to interpret a later one.

- **Reading** produces the syntax of the request. Use the same reader and partitioning for training, benchmarks and Chat.
- **Retrieval** finds relevant information from `sessionState`, `history` and `knowledgeBase`. “My train leaves at seven” belongs to this conversation. It never becomes public knowledge or a personality score.
- **Deduction** prepares supported conclusions, their premises, competing interpretations and missing information. This computation is symbolic. It runs independently of the former `reasoning` model. It cannot decide to reply, save a claim or invoke a tool.
- **Decision** gives the new model the current syntax, active question, relevant earlier exchanges and compact `workingMemory` wires. Each candidate must have a reference the model can select. The model chooses a tool, subject, relation, argument references and eventually STOP. It may use a prepared conclusion or request a fresh calculation or deduction.
- **Execution** returns the actual result before the next prediction. A search miss, a contradiction, an ambiguous reference and an unavailable result must remain distinguishable. Keep the original hints, outcome and sources. A tool cannot supply an unrequested operation.
- **Update** stores confirmed session facts and corrections, then records the actual exchange in order. Preserve the visitor's and assistant's syntax, the displayed answer, tool outcomes and any open question. A clarification closes only when the corresponding question is answered or cancelled.

**Two meanings of reasoning matter here.** The old `reasoning` smallBrain learned to formulate tool calls. The solver computes what follows from premises. The new model learns the former job and keeps the latter as a tool. No call to the old network is needed.

### 3. The smallest useful tool menu

| Capability | Proposed use |
|---|---|
| Remember and correct | Reuse the session fact tools for explicit statements, corrections and recall. Extract the general parts that currently live under profiling. Never infer a visitor's traits. |
| Find a public fact | Reuse `knowledge-find` and `knowledge-get` with the requested subject, relation and source. Expose a genuine miss or mark the result pending. |
| Reason | Reuse `reason-assert`, `reason-scope`, `reason-kb`, `reason-query` and `reason-calc` as needed. Keep hypothetical premises separate from facts about the visitor. |
| Answer | Let `reason-render` verbalize a selected result or proof. Extend it to reference a typed conclusion already in `workingMemory`. Disable graph output. Preserve negation, uncertainty, units and attribution. |
| Converse | Retain a minimal `dialog-say` for greetings, empathy, clarification, follow-up, acknowledging a correction and ending the conversation. The model points to the relevant event or ambiguity. |

A factual reply needs a result selected by the model. The renderer must be able to explain which result it used. It cannot take the first available conclusion, replace an abstention with an unrelated fact or choose a new subject. A purely social reply does not need a fabricated proof.

The first version learns the **decision and content selection**. Its tools turn the selected content into language. This is a real limitation when comparing spontaneous writing with a generative LLM. Record it prominently. Free word-by-word generation is a separate research question.

### 4. A conversation that reveals whether it works

Illustrative behavior, excluded from training and independent evaluation.

| Visitor | A possible reply | What has to happen |
|---|---|---|
| “I spent two nights in Riga and five in Oslo.” | “How did the two trips compare?” | Retain both durations, cities and units. A social response can invite a story. |
| “Which one did I stay in longer?” | “Oslo. Five nights there, compared with two in Riga.” | Resolve “one”, compare the right quantities and select the conclusion. |
| “Sorry, I got them backwards.” | “Do you mean five nights in Riga and two in Oslo?” | Offer the interpretation as a question and retain the pending correction. |
| “Yes. So which was longer?” | “Riga, by three nights.” | Apply the confirmed correction before processing the question. |
| “And where was I happier?” | “You told me how long you stayed, but not which trip you enjoyed more.” | Recognize that duration does not establish happiness. Avoid inventing a personal assessment. |

A useful paired case keeps the same final sentence but changes the previous assistant question. “Yes” must confirm the proposition actually offered. A model that only sees the current visitor message cannot solve that distinction.

### 5. How much smallTalk do we need?

Treat `smallTalk` as a source of training material, useful response tools and candidate preferences. Its most valuable contribution may be deciding **how** to react, when to ask for clarification, when to stop and when an apparently friendly response would be inappropriate.

Run the following comparisons on the same architecture and the same sealed conversations. Each run produces one standalone model.

| Run | What changes | What it tells us |
|---|---|---|
| A · Core | Session memory, knowledge, reasoning and minimal dialogue acts | Can the system answer, correct itself, clarify and abstain? |
| B · Dialogue | Add reviewed social turns and multi-turn conversations from smallTalk | Does it sound more natural and follow the conversation better? Does it interrupt or repeat itself less? |
| C · Preferences | Train on pairs of possible replies or plans for the same state, with a recorded preference and reason | Do users prefer the result without losing factual correctness or candour? |

Keep hard safety rules identical across runs. A guardrail may reject a forbidden action and record why. It cannot secretly answer instead. Keep tone, brevity and tact as learnable preferences. For example, a response can acknowledge frustration without claiming to know the visitor's personality.

Start with supervised tool calls. Pairwise preference training can follow once the model produces plausible alternatives. This alone is not reinforcement learning. Consider reinforcement learning only if a reward based on later turns captures something the pairs miss, such as resolving an ambiguity without repeatedly asking the same question. Keep human preference, factual correctness and safety outcomes separate.

### 6. Training and data

1. **Inventory the existing batches.** Start with the training portions of `reasoning185`, `reasoning-v9-188`, `smalltalk181`, `smalltalk-coherence186`, `smalltalk-plausible187` and `smalltalk-v9-188`. Count usable conversations, turns, tool combinations and unsupported examples after filtering. Preserve the originals and the exclusion reasons.
2. **Split whole conversations before paraphrasing.** Keep related scenarios, entity substitutions and variations in the same split. Exclude drawing, story sketches, profiling labels and any turn whose interpretation requires those capabilities. Preserve ordinary stories with no drawing dependency. Treat inspected evaluation cases as development material.
3. **Build the new contract.** Map the surviving labels to the reduced tool menu. A record with only a dialogue act is supervision for a decision, not a reference sentence. Where a real reply is missing, execute the selected tools and record the reply they actually produce, with its origin.
4. **Replay the entire exchange.** Start from the recorded initial state. Rebuild `workingMemory` after relevant changes. Store the input before each decision, actual result, next state, reply, sources and STOP. Do not supply any future turns, expected answers or corrected state to the model. Keep model mistakes in separate recovery conversations so the next turn starts from what actually happened.
5. **Train one new policy.** Initialize independently. Train tool selection, argument references, response choices and stopping on the same sequence. Share a single word table across these decisions. Use the same encoding of `workingMemory` and history at training time and in the browser. Verify agreement at every step, including after a miss and before STOP.
6. **Validate the data and release.** Check which legal operations and key combinations remain uncovered, whether identical inputs have contradictory targets and whether evaluation wording has leaked into training. Run the existing batch checks before fitting. Keep a manifest of source revisions, hashes, exclusions and settings. Use `pworker` for training, external model calls and heavy evaluations.

### 7. A dedicated GitHub Pages chat

Publish the proposed page at `/nlu-demo/vsaLLM/` alongside the current WebMeet interface.

- A small title, one conversation column, a text box, Send and New chat. Empty state with a short invitation to talk. English first, on mobile and desktop.
- No diagram, profile, example buttons, model selector or debug text in the transcript. Optional “How did you get that?” details expose the selected evidence and calls, separate from the reply.
- One local browser worker. Download the new model, its vocabulary, the syntax reader and the knowledge assets needed for the conversation. Keep inference local. New chat resets facts, open questions, history and per-session caches.
- Use the same entry point in the page and evaluation harness. Keep the current WebMeet URL, weights, settings and session storage independent.

### 8. What counts as a fair comparison

Start comparisons **after the browser page runs the independent model**. Freeze the candidate, prompts, settings and grading method before opening a new evaluation set.

| Comparison | Method |
|---|---|
| What a visitor gets | Give vsaLLM, GPT-2 and named small modern dialogue models identical visitor turns and initial facts. Each receives its own earlier replies. Disclose external knowledge, tools, pretraining and dialogue tuning for each system. |
| What the architecture contributes | Use the same evidence and tool permissions where adapters allow it. Separately compare vsaLLM with automatic Deduction enabled and disabled. Report unsupported configurations. |
| What dialogue training contributes | Compare A, B and C using the same data split and a matched training budget. Keep an untuned GPT-2 result separate from one adapted on the same conversations. |

Start with the existing dialogue and reasoning suites as diagnostics. Filter out cases requiring a diagram or profile using declared criteria before running. Keep the original suites and historical results intact. Add unseen conversations written independently of the training generators. Include short replies, distractions, corrections, ambiguous names, unknown answers and follow-ups that depend on the assistant's own words.

Use fixed transcripts for comparable factual questions. For interactive conversation, give the visitor a goal and facts so the visitor can respond to what each assistant actually asked. Blind the reviewers to the system name and randomize presentation order. A data author cannot judge the same material.

Track each outcome separately so that a fluent answer cannot hide a factual error.

- Factual accuracy, unsupported claims, appropriate abstentions and unnecessary refusals.
- Correct referents, retention after topic changes, corrections, complete conversations resolved and recovery after a mistake.
- Naturalness, relevance, repetition, unnecessary questions and preference wins, losses and ties.
- Tool decisions, solver contributions, blocked actions and failures, including cases where the output sounded right for the wrong reason.
- Downloaded bytes, model parameters, vocabulary, reader and knowledge storage, peak memory, cold start and response latency on named hardware.

Publish raw anonymized traces and counts with denominators, uncertainty and the status of each set. Do not collapse these into one score. If the complete system wins with extra knowledge, credit the complete system. A claim about the neural architecture requires a controlled comparison.

### 9. Implementation boundaries and acceptance

| Repository | Proposed work |
|---|---|
| `wireVM-webmeet` | Add `models/vsaLLM/` for the smallBrain and reduced menu. Reuse the common network. Extract dialogue-independent reasoning execution currently inside `models/textVSA/smalltalk.mjs` into the existing reasoning tools. Share the solver, memory and history code. Keep the existing policies loadable without changing their contracts. |
| `sop-llm-dataset` | Version the approved conversation selections and replayed episodes under `datasets/common/simulation/batches/`. Keep dialogue labels, preference pairs, origins and split membership explicit. |
| `nlu-demo` | Add the dedicated page, worker and staging step. Reuse `benchmarks/webmeet/cases/` and `results/` for dialogue and reasoning. Record the exact browser assets used. |
| `soplang-nlu` | Reuse the syntax reader unchanged initially. Document missing attachments or lost references here if they prevent the model from expressing a decision. |

The current delegated evaluator is a useful reference only. It still borrows textVSA assets and permits story sketches on earlier turns. A clean implementation must load independently, make every conversational decision with the new model, preserve actual history, expose each answer's origin and reproduce the browser behavior in evaluation.

First deliver a complete exchange with a correction, a follow-up and a justified “I don't know” through the standalone page. Then compare the independently trained variants and the external models. This proposal does not change the existing release.

---

## Română

**Propun un singur model neuronal nou, antrenat de la zero pe arhitectura textVSA.** Îl numim `vsaLLM`. Preluăm datele utile și toolurile de dialog și reasoning. În browser nu încărcăm modelele existente `textVSA`, `smallTalk` sau `reasoning`, nici măcar pentru tabela de cuvinte. Rămâne `syntacticChunker` pentru analiza sintactică. Îi raportăm separat dimensiunea și costul.

### Cine răspunde

1. **Reading.** `syntacticChunker` produce firele sintactice ale mesajului.
2. **Retrieval.** Sistemul caută informațiile relevante în `sessionState`, `history` și `knowledgeBase`.
3. **Deduction.** Solverul poate deduce un răspuns și păstrează premisele. Dacă informația lipsește sau există mai multe interpretări, păstrează și această incertitudine în `workingMemory`.
4. **Decision.** Singurul `smallBrain`, vsaLLM, alege ce face cu aceste informații. Poate folosi o concluzie deja pregătită, cere un calcul, întreba ce a vrut să spună utilizatorul sau continua discuția. Alege toolurile, argumentele, ordinea și oprirea.
5. **Execution.** Toolurile de reasoning dau conținutul răspunsului. Toolul de formulare exprimă în cuvinte rezultatul ales, cu negațiile, unitățile și incertitudinile păstrate. După fiecare apel, modelul vede ce s-a întâmplat efectiv.
6. **Update.** Actualizăm starea conversației și păstrăm în ordine replicile reale ale ambilor interlocutori, întrebările rămase deschise, corecțiile și rezultatele toolurilor.

De exemplu, dacă spun că am stat două nopți la Riga și cinci la Oslo, apoi întreb unde am stat mai mult, răspunsul este Oslo. Dacă spun „le-am inversat”, asistentul poate confirma că am stat cinci nopți la Riga. După „da, și cu cât mai mult?”, răspunsul trebuie să fie „La Riga, cu trei nopți mai mult”. Dacă întreb unde am fost mai fericit, durata șederii nu justifică o concluzie.

Aici se vede de ce avem nevoie și de istoricul întrebărilor asistentului. Fără el nu știm ce anume confirmă acel „da”. Reținerea unui fapt pentru conversația curentă nu presupune construirea unui profil. Eliminăm complet scorurile, interviul, desenarea automată și explicită, inclusiv desenele care explicau deducții.

### Ce merită păstrat din smallTalk

Aș compara trei antrenări ale aceleiași arhitecturi. Fiecare versiune funcționează singură.

| Varianta | Ce învață | Ce vrem să aflăm |
|---|---|---|
| A | Memorie, cunoștințe, reasoning și dialog minimal | Poate să răspundă, să ceară lămuriri și să recunoască lipsa informației? |
| B | Adăugăm conversațiile utile din smallTalk | Devine mai natural, continuă ideea și se repetă mai rar? |
| C | Adăugăm preferințe între răspunsuri posibile la aceeași replică | Oamenii preferă răspunsurile fără să scadă corectitudinea? |

Preferințele țin de ton, tact, concizie și alegerea momentului în care merită pusă o întrebare. Limitele obligatorii rămân aceleași în toate variantele. Un mecanism de siguranță poate bloca o acțiune și trebuie să spună de ce. Nu poate răspunde pe ascuns în locul modelului.

Învățarea din preferințe poate începe cu perechi de răspunsuri. Aș încerca reinforcement learning dacă vedem că trebuie să învățăm din efectul unei decizii peste mai multe replici. De exemplu, o întrebare bună poate lămuri situația și evita alte trei întrebări inutile.

În prima versiune, modelul învață ce să spună și ce rezultat să folosească. Toolurile formulează fraza. Trebuie să declarăm această limită când comparăm naturalețea cu un LLM care generează liber text.

### Cum antrenăm și cum demonstrăm

Păstrăm conversații întregi. Le împărțim înainte de reformulare. Refacem fiecare schimb cu toolurile reale și aceleași fire ca în browser, inclusiv rezumatul `workingMemory`. Nu îi dăm modelului răspunsuri din viitor. Păstrăm separat situațiile în care trebuie să se corecteze după o greșeală. Inventariem ce am putut reutiliza, ce lipsește și ce am exclus.

În GitHub Pages adăugăm pagina `/nlu-demo/vsaLLM/`. Va avea un chat simplu, cu mesajele, câmpul de scriere, trimitere și conversație nouă. La cerere, utilizatorul poate vedea cum s-a ajuns la răspuns. Totul rulează în browser. WebMeet rămâne separat.

După ce funcționează pagina, comparăm cu GPT-2 și modele moderne mici. Dăm tuturor aceleași situații, apoi lăsăm conversația să evolueze în funcție de întrebările fiecărui sistem. Folosim evaluatori care nu cunosc numele modelului. Separăm comparația între sisteme complete de experimentul în care modelele au aceleași dovezi și aceleași tooluri.

Raportăm separat corectitudinea, invențiile, memoria, clarificările, naturalețea, preferințele oamenilor, latența și memoria ocupată. Măsurăm cât ajută `Deduction` și ce câștigăm din datele smallTalk. Dacă avantajul vine din solver sau din `knowledgeBase`, îl atribuim acolo. Abia așa putem spune ce aduce arhitectura neuronală.
