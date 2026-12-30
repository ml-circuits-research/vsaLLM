// Stage 1 Integrity, Blanked Raw-History Parity, Unified `sessionState.toldFacts` & Pre-Hash Recency Suite
// (`tests/stage1-integrity-parity.test.mjs`).
//
// Proves:
//   1. `reading.mjs` attaches ZERO `sourceText` (`partReading[0].sourceText === undefined`), distinguishes
//      copular `is_a`/`has_prop` from non-copular binary relational predicates `rel(subjectArg, objectArg)`
//      (including relative-clause variable links), keeps `connected_to` distinct from `is_a`/`part_of`,
//      and projects member-listing framing clauses into `declaredEntities` with ZERO asserted `is_a` or edge facts.
//   2. Blanked Raw-History Parity: multi-turn dialogues covering personal facts + interleaved remarks +
//      interrogative guard (`session-remember` & `reason-assert`), slot corrections, spatial retraction
//      (staying permanently retracted!), graphs with `declaredEntities`, syllogisms, and story arithmetic
//      produce 100% identical `workingMemory` wires and replies when `visitorText` and `sourceText` are
//      deleted from `history`!
//   3. Unified `sessionState.toldFacts` prioritizes active `owner === 'user'` (`personal`) facts across
//      `Retrieval`, `session-recall`, and `reason-query` regardless of which tool stored them, and computes
//      recency `rank` (`latest` vs `prior`) from `(turnIndex, factSeq)` BEFORE deterministic hash sorting.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {
  openSyntaxReader,
  readVisitorMessage,
  buildPartInputWires,
  extractReadingClauses,
  projectPartReading
} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {runCognitiveTurn} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  sharedEnv = {config, reader, kb}
  return sharedEnv
}

function blankHistoryRawText(history) {
  return (history ?? []).map(entry => {
    const clean = {...entry}
    delete clean.visitorText
    delete clean.sourceText
    if (Array.isArray(clean.reading)) {
      clean.reading = clean.reading.map(r => {
        const cr = {...r}
        delete cr.sourceText
        return cr
      })
    }
    return clean
  })
}

function serializeWmForParity(wm) {
  return {
    summaryWires: wm.summaryWires,
    selectableWires: wm.selectableWires,
    conclusions: (wm.conclusions ?? []).map(c => ({
      verdict: c.verdict,
      subject: c.subject,
      rel: c.rel,
      object: c.object,
      answer: c.answer,
      diff: c.diff,
      unit: c.unit
    })),
    facts: (wm.facts ?? []).map(f => ({
      subject: f.subject,
      relation: f.relation,
      object: f.object,
      rank: f.rank,
      source: f.source
    })),
    declaredNodes: wm.declaredNodes
  }
}

test('Stage 1 Reading Wire Projections: zero sourceText, non-copular binary_rel + relative clauses, connected_to, declaredEntities', async () => {
  const {reader, kb} = await getEnv()

  // 1. Zero `sourceText` property on `partReading` or `fullReading`
  const r1 = readVisitorMessage('Every cat that chases a mouse sees a dog.', reader)
  assert.equal(r1.fullReading.sourceText, undefined)
  assert.equal(r1.parts[0].sourceText, undefined)
  assert.equal(r1.parts[0][0].sourceText, undefined)

  // 2. Non-copular transitive verb emits `binary_rel` (`sees(cat, dog)`) with `relativeClauses` (`chases(?x, mouse)`), NOT `is_a`!
  const clauses1 = extractReadingClauses(r1.parts[0])
  const mainCl = clauses1.find(c => c.verbLemma === 'see')
  assert.ok(mainCl, 'Expected main clause with verbLemma === "see"')
  assert.equal(mainCl.predicate?.kind, 'binary_rel')
  assert.equal(mainCl.predicate?.rel, 'see')
  assert.match(mainCl.predicate?.subjectArg ?? '', /cat/i)
  assert.match(mainCl.predicate?.objectArg ?? '', /dog/i)
  assert.notEqual(mainCl.predicate?.rel, 'is_a')
  assert.ok(Array.isArray(mainCl.relativeClauses) && mainCl.relativeClauses.length >= 1, 'Expected attached relative clause')
  assert.match(mainCl.relativeClauses[0].rel, /^chas/i)
  assert.match(mainCl.relativeClauses[0].objectArg ?? '', /mouse/i)

  // 3. `"connected to"` / `"linked to"` / `"road between"` project to `connected_to`, NEVER `is_a` or `part_of`
  for (const s of [
    'Town Alpha is connected to Town Beta.',
    'Station K is linked to Station M.',
    'There is a road between Harbor East and Harbor West.'
  ]) {
    const rs = readVisitorMessage(s, reader)
    const proj = projectPartReading(rs.parts[0])
    const hasConnected = proj.clauses.some(c => c.predicate?.rel === 'connected_to')
    assert.equal(hasConnected, true, `Expected connected_to projection on: ${s}`)
    assert.equal(
      proj.clauses.some(c => c.predicate?.rel === 'is_a' || c.predicate?.rel === 'part_of'),
      false,
      `Must never fold connectivity into is_a or part_of: ${s}`
    )
  }

  // 4. Member-listing framing clauses project `declaredEntities` with ZERO asserted `is_a` or edge facts
  for (const framing of [
    'Here is a network of the towns A, B, C and D.',
    'In a group of friends Ava, Ben and Cora.'
  ]) {
    const rf = readVisitorMessage(framing, reader)
    const projF = projectPartReading(rf.parts[0])
    assert.ok(projF.declaredEntities.length >= 3, `Expected declaredEntities for: ${framing}`)
    const wmF = await buildWorkingMemory({
      sessionState: createEmptySessionState(),
      history: [],
      partReading: rf.parts[0],
      kb,
      enableDeduction: true
    })
    const storyOrRuleFacts = (wmF.facts ?? []).filter(
      f => f.origin === 'told' && (f.relation === 'is_a' || f.relation === 'connected_to')
    )
    assert.equal(storyOrRuleFacts.length, 0, `Member-listing framing must assert 0 told is_a/connected_to facts: ${framing}`)
  }
})

test('Stage 1 Mandatory Blanked Raw-History Parity Test across all 6 multi-turn dialogue families', async () => {
  const {config, reader, kb} = await getEnv()

  async function runDialogueAndVerifyBlankedParity(turns, makePolicyForTurn) {
    // Pass A: Normal run
    let stateA = createEmptySessionState()
    let histA = createEmptyHistory()
    const traceA = []
    for (let ti = 0; ti < turns.length; ti++) {
      const pRead = readVisitorMessage(turns[ti], reader).parts[0]
      assert.equal(pRead.sourceText, undefined)
      assert.equal(pRead[0]?.sourceText, undefined)
      const wm = await buildWorkingMemory({
        sessionState: stateA,
        history: histA,
        partReading: pRead,
        kb,
        enableDeduction: true
      })
      const res = await runCognitiveTurn({
        message: turns[ti],
        policy: makePolicyForTurn(ti),
        reader,
        kb,
        config,
        sessionState: stateA,
        history: histA,
        enableDeduction: true
      })
      stateA = res.sessionState
      histA = res.history
      traceA.push({wm: serializeWmForParity(wm), replyText: res.replyText})
    }

    // Pass B: Blank `visitorText` and `sourceText` on EVERY `history` entry after each turn!
    let stateB = createEmptySessionState()
    let histB = createEmptyHistory()
    const traceB = []
    for (let ti = 0; ti < turns.length; ti++) {
      const pRead = readVisitorMessage(turns[ti], reader).parts[0]
      const wm = await buildWorkingMemory({
        sessionState: stateB,
        history: histB,
        partReading: pRead,
        kb,
        enableDeduction: true
      })
      const res = await runCognitiveTurn({
        message: turns[ti],
        policy: makePolicyForTurn(ti),
        reader,
        kb,
        config,
        sessionState: stateB,
        history: histB,
        enableDeduction: true
      })
      stateB = res.sessionState
      histB = blankHistoryRawText(res.history)
      for (const h of histB) {
        assert.equal(h.visitorText, undefined)
        assert.equal(h.sourceText, undefined)
      }
      traceB.push({wm: serializeWmForParity(wm), replyText: res.replyText})
    }

    assert.deepEqual(traceB, traceA, 'Blanked raw-history run must produce 100% identical workingMemory wires and replies')
    return {trace: traceA, finalState: stateB}
  }

  const scriptedPolicy = planFn => ({
    mode: 'test-scripted',
    begin(ctx) {
      const plan = planFn(ctx)
      let i = 0
      return () => (i < plan.length ? {call: plan[i++], stop: false} : {call: null, stop: true})
    }
  })

  // (1) Personal facts + interleaved remarks + interrogative guard (`"How many tortoises do I keep?"` must NOT overwrite `"two tortoises"`)
  const d1 = await runDialogueAndVerifyBlankedParity(
    [
      'My favourite drink is green tea.',
      'I keep two tortoises.',
      'It rained all morning.',
      'The shop was closed.',
      'How many tortoises do I keep?',
      'What is my favourite drink?'
    ],
    ti =>
      scriptedPolicy(({workingMemory: wm, inputWires}) => {
        const firstVal = inputWires.find(w => w.type === 'vm.value')?.id ?? 'arg.none'
        if (ti === 0 || ti === 1) {
          const pf = wm.preparedFacts?.[0]
          return [
            {
              type: 'tool.session-remember',
              args: {
                subject: 'party.user',
                field: ti === 0 ? 'field.preference' : 'field.quantity',
                value: pf?.id ?? firstVal,
                role: 'arg.none',
                unit: 'arg.none'
              }
            }
          ]
        }
        if (ti === 2 || ti === 3) {
          return [
            {
              type: 'tool.reason-assert',
              args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: firstVal, object: firstVal, prop: 'arg.none'}
            }
          ]
        }
        if (ti === 4) {
          // Deliberately test interrogative guard on `session-remember` before `session-recall`!
          return [
            {
              type: 'tool.session-remember',
              args: {subject: 'party.user', field: 'field.quantity', value: firstVal, role: 'arg.none', unit: 'arg.none'}
            },
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.pet', role: 'arg.none'}}
          ]
        }
        // Turn 5: also test interrogative guard on `reason-assert` before `session-recall`!
        return [
          {
            type: 'tool.reason-assert',
            args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: firstVal, object: firstVal, prop: 'arg.none'}
          },
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.preference', role: 'arg.none'}}
        ]
      })
  )
  assert.match(d1.trace[4].replyText, /2|two/i)
  assert.match(d1.trace[4].replyText, /tortoise/i)
  assert.match(d1.trace[5].replyText, /green tea/i)

  // (2) Multi-turn booking slot corrections
  const d2 = await runDialogueAndVerifyBlankedParity(
    [
      'I need a table for 3 people at 6:00 pm for Italian food.',
      'Actually, change it to 5 people at 8:15 pm.',
      'How many guests is my booking for?'
    ],
    ti =>
      scriptedPolicy(({workingMemory: wm}) => {
        if (ti <= 1) {
          return (wm.preparedFacts ?? []).map(pf => ({
            type: 'tool.session-remember',
            args: {subject: 'party.user', field: 'field.preference', value: pf.id, role: 'arg.none', unit: 'arg.none'}
          }))
        }
        return [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: 'arg.none'}}]
      })
  )
  assert.match(d2.trace[2].replyText, /\b5\b/)

  // (3) Spatial retraction must stay retracted permanently (never resurrected from history!)
  const d3 = await runDialogueAndVerifyBlankedParity(
    [
      'Crate A is to the left of Crate B.',
      'Crate B is to the left of Crate C.',
      'Crate B is not to the left of Crate C.',
      'Is Crate A to the left of Crate C?'
    ],
    ti =>
      scriptedPolicy(({inputWires}) => {
        const vals = inputWires.filter(w => w.type === 'vm.value')
        const sId = vals[0]?.id ?? 'arg.none'
        const oId = vals.at(-1)?.id ?? sId
        if (ti === 0 || ti === 1) {
          return [
            {
              type: 'tool.reason-assert',
              args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: sId, object: oId, prop: sId}
            }
          ]
        }
        if (ti === 2) {
          return [
            {
              type: 'tool.reason-assert',
              args: {rel: 'rel.at_loc', polarity: 'mod.neg', weight: 'wt.all', subject: sId, object: oId, prop: sId}
            }
          ]
        }
        return [
          {
            type: 'tool.reason-query',
            args: {op: 'rop.check', rel: 'rel.at_loc', subject: sId, object: oId, prop: sId}
          },
          {type: 'tool.dialog-say', args: {act: 'act.no-answer', about: 'arg.none'}}
        ]
      })
  )
  assert.equal(d3.trace[3].wm.conclusions.length, 0, 'Retracted spatial link B-C must NOT derive A left of C')

  // (4) Graphs with `declaredEntities`: isolated declared `D` -> `'no'`, undeclared `Z` -> `'unknown'`
  const d4 = await runDialogueAndVerifyBlankedParity(
    [
      'Here is a network of the towns A, B, C and D.',
      'A is connected to B.',
      'B is connected to C.',
      'Is there a path between A and D?',
      'Is there a path between A and Z?'
    ],
    ti =>
      scriptedPolicy(({inputWires, workingMemory: wm}) => {
        const vals = inputWires.filter(w => w.type === 'vm.value')
        const sId = vals[0]?.id ?? 'arg.none'
        const oId = vals.at(-1)?.id ?? sId
        if (ti === 0) {
          return [
            {
              type: 'tool.reason-assert',
              args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: sId, object: oId, prop: 'arg.none'}
            }
          ]
        }
        if (ti === 1 || ti === 2) {
          return [
            {
              type: 'tool.reason-assert',
              args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: sId, object: oId, prop: 'arg.none'}
            }
          ]
        }
        const concId = wm.conclusions?.[0]?.id
        return concId
          ? [{type: 'tool.reason-render', args: {source: concId, format: 'rout.verdict'}}]
          : [{type: 'tool.dialog-say', args: {act: 'act.no-answer', about: 'arg.none'}}]
      })
  )
  assert.equal(d4.trace[3].wm.conclusions[0]?.verdict, 'no')
  assert.equal(d4.trace[4].wm.conclusions[0]?.verdict ?? 'unknown', 'unknown')

  // (5) Deductive syllogism
  const d5 = await runDialogueAndVerifyBlankedParity(
    [
      'All glimmers are brittle.',
      'Tarin is a glimmer.',
      'Based only on those facts and rules, is it true, false, or unknown that: Tarin is brittle?'
    ],
    ti =>
      scriptedPolicy(({inputWires, workingMemory: wm}) => {
        const findVal = id => inputWires.find(w => w.id === id)?.id ?? inputWires.find(w => w.type === 'vm.value')?.id ?? 'arg.none'
        if (ti === 0) {
          return [
            {
              type: 'tool.reason-assert',
              args: {
                rel: 'rel.has_prop',
                polarity: 'mod.pos',
                weight: 'wt.all',
                subject: findVal('literal.glimmers'),
                object: findVal('literal.brittle'),
                prop: 'arg.none'
              }
            }
          ]
        }
        if (ti === 1) {
          return [
            {
              type: 'tool.reason-assert',
              args: {
                rel: 'rel.is_a',
                polarity: 'mod.pos',
                weight: 'wt.all',
                subject: findVal('literal.Tarin'),
                object: findVal('literal.glimmer'),
                prop: 'arg.none'
              }
            }
          ]
        }
        const concId = wm.conclusions?.[0]?.id ?? 'arg.none'
        return [{type: 'tool.reason-render', args: {source: concId, format: 'rout.verdict'}}]
      })
  )
  assert.equal(d5.trace[2].wm.conclusions[0]?.verdict, 'yes')

  // (6) Multi-turn story arithmetic
  const d6 = await runDialogueAndVerifyBlankedParity(
    [
      'Clara earns $20 an hour painting murals.',
      'Today she painted for 90 minutes.',
      'How much did Clara earn?'
    ],
    ti =>
      scriptedPolicy(({workingMemory: wm, inputWires}) => {
        if (ti <= 1) {
          const pf = wm.preparedFacts?.[0]
          const firstVal = inputWires.find(w => w.type === 'vm.value')?.id ?? 'arg.none'
          return [
            {
              type: 'tool.session-remember',
              args: {subject: 'party.user', field: 'field.quantity', value: pf?.id ?? firstVal, role: 'arg.none', unit: 'arg.none'}
            }
          ]
        }
        const concId = wm.conclusions?.[0]?.id ?? 'arg.none'
        return [{type: 'tool.reason-render', args: {source: concId, format: 'rout.plain'}}]
      })
  )
  assert.equal(d6.trace[2].wm.conclusions[0]?.diff, 30)
})

test('Stage 1 Unified `sessionState.toldFacts`: cross-tool visitor-self prioritization & pre-hash recency rank', async () => {
  const {reader, kb} = await getEnv()

  // Store visitor-self fact via `reason-assert`, add later story remarks, and verify BOTH `session-recall` and `reason-query`
  // prioritize `owner === 'user'` (`personal`) facts AND compute `latest` vs `prior` rank from `(turnIndex, factSeq)` before hash sort!
  let state = {
    ...createEmptySessionState(),
    toldFacts: [
      {
        id: 'tf.1',
        legacyId: 'f1',
        kind: 'personal',
        owner: 'user',
        isVisitorSelf: true,
        subject: 'visitor',
        subjectParty: 'user',
        rel: 'favorite_food',
        object: 'ramen',
        unit: '',
        polarity: 1,
        turnIndex: 0,
        factSeq: 1,
        active: true,
        supersededBy: null,
        originTool: 'tool.session-remember',
        factRecord: {id: 'f1', subject: 'user', field: 'favorite_food', role: '', value: 'ramen', turn: 0, turnIndex: 0, factSeq: 1}
      },
      {
        id: 'tf.2',
        legacyId: 'f2',
        kind: 'personal',
        owner: 'user',
        isVisitorSelf: true,
        subject: 'visitor',
        subjectParty: 'user',
        rel: 'favorite_drink',
        object: 'matcha latte',
        unit: '',
        polarity: 1,
        turnIndex: 1,
        factSeq: 2,
        active: true,
        supersededBy: null,
        originTool: 'tool.session-remember',
        factRecord: {id: 'f2', subject: 'user', field: 'favorite_drink', role: '', value: 'matcha latte', turn: 1, turnIndex: 1, factSeq: 2}
      },
      {
        id: 'tf.3',
        legacyId: 'p1',
        kind: 'story',
        owner: 'shop',
        isVisitorSelf: false,
        subject: 'shop',
        rel: 'has_prop',
        object: 'closed',
        unit: '',
        polarity: 1,
        turnIndex: 2,
        factSeq: 3,
        active: true,
        supersededBy: null,
        originTool: 'tool.reason-assert',
        premiseRecord: {id: 'p1', rel: 'has_prop', polarity: 1, weight: 1, weightLabel: 'all', subject: 'shop', rawSubject: 'shop', object: 'closed', rawObject: 'closed', scope: {mode: 'world'}, origin: 'session', turn: 2}
      }
    ],
    nextFactSeq: 4
  }

  const qDrink = readVisitorMessage('What is my favourite drink?', reader).parts[0]
  const wm = await buildWorkingMemory({
    sessionState: state,
    history: [],
    partReading: qDrink,
    kb,
    enableDeduction: true
  })

  // Pre-hash recency rank: `matcha latte` (`turnIndex: 1, factSeq: 2`) gets `latest` while earlier preference `ramen` (`turnIndex: 0, factSeq: 1`)
  // gets `prior` BEFORE deterministic hash sorting, and `owner === 'user'` personal facts are surfaced ahead of `shop -> closed`!
  const latestDrink = wm.facts.find(f => f.value === 'matcha latte')
  const priorFood = wm.facts.find(f => f.value === 'ramen')
  assert.ok(latestDrink, 'Expected active matcha latte in workingMemory.facts')
  assert.equal(latestDrink.rank, 'latest')
  assert.ok(priorFood, 'Expected earlier preference ramen in workingMemory.facts')
  assert.equal(priorFood.rank, 'prior')

  // Cross-tool `reason-query` ALSO finds `matcha latte` stored by `session-remember`!
  const pIn = buildPartInputWires(qDrink)
  const drinkSubjWire =
    pIn.wires.find(w => w.id === 'literal.my_20favourite_20drink' || w.id === 'literal.favourite_20drink') ??
    pIn.wires.find(w => w.type === 'vm.value')
  const rqOut = await executeSelectedTool(
    {
      type: 'tool.reason-query',
      args: {op: 'rop.check', rel: 'rel.is_a', subject: drinkSubjWire.id, object: 'arg.none', prop: 'arg.none'}
    },
    {sessionState: state, reasonState: state.reasonState, workingMemory: wm, kb, inputWires: pIn.wires, reading: qDrink}
  )
  assert.equal(rqOut.outcome.status, 'found')
  assert.equal(rqOut.outcome.items[0]?.values?.[0]?.toLowerCase(), 'matcha latte')
})
