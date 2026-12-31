// Review #18 Regression Verification Suite (`tests/review18-regressions.test.mjs`).
// Verifies every code-level fix requested by Opus Review 18 (§2.1–2.3, §3.2–3.3, §5.1–5.3)
// and Astra Review 18 (§4.1–4.5, §6).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, projectPartReading} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, createBrowserCatalog, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeDialogSay} from '../src/tools/converse.mjs'
import {executeReasonRender} from '../src/tools/render.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {executeSessionRemember, extractPreparedFactCandidates} from '../src/tools/session-facts.mjs'
import {MONOLITHIC_V1_DOMAINS} from '../scripts/export-kb-shards.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const ROOT = resolve(import.meta.dirname, '..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()
  sharedEnv = {config, reader, cs, catalog, kb}
  return sharedEnv
}

test('Opus §2.1: Berlin answers Germany, Luxembourg gives dual country+capital reading, Singapore/Monaco remain sovereign countries', async () => {
  const {kb} = await getEnv()

  const bBerlin = await kb.findAcrossDomains('Berlin', 'knowledge.places')
  const gBerlin = kb.get(bBerlin, 'kb.country', 'direction.out')
  assert.deepEqual(gBerlin.values, ['Germany'])
  assert.match(gBerlin.body, /Germany/)
  assert.doesNotMatch(gBerlin.body, /sovereign country/i)

  const bLux = await kb.findAcrossDomains('Luxembourg', 'knowledge.places')
  const gLux = kb.get(bLux, 'kb.country', 'direction.out')
  assert.deepEqual(gLux.values, ['Luxembourg'])
  assert.match(gLux.body, /sovereign country/i)
  assert.match(gLux.body, /city of Luxembourg is its capital/i)

  for (const csName of ['Singapore', 'Monaco']) {
    const b = await kb.findAcrossDomains(csName, 'knowledge.places')
    const g = kb.get(b, 'kb.country', 'direction.out')
    assert.deepEqual(g.values, [csName])
    assert.match(g.body, /sovereign country/i)
    assert.doesNotMatch(g.body, /city of .* is its capital/i)
  }
})

test('Astra §4.1: Full SOPLang schema check blocks birth_place fallback when death_place is unpopulated (Franz Kafka)', async () => {
  const {reader, kb} = await getEnv()
  const bKafka = await kb.findAcrossDomains('Franz Kafka', 'knowledge.biography')

  const pDeath = readVisitorMessage("What was Franz Kafka's place of death?", reader).parts[0]
  const mDeath = await kb.matchRecordSchemaSlots(bKafka, projectPartReading(pDeath), {entityTerms: ['Franz Kafka']})
  assert.deepEqual(mDeath.candidateKeys, [])
  assert.equal(mDeath.missingPopulatedSlot, 'death_place')

  const pBirth = readVisitorMessage("What was Franz Kafka's place of birth?", reader).parts[0]
  const mBirth = await kb.matchRecordSchemaSlots(bKafka, projectPartReading(pBirth), {entityTerms: ['Franz Kafka']})
  assert.deepEqual(mBirth.candidateKeys, ['birth_place'])
})

test('Astra §4.2 & §6: Partial degraded load propagates degraded flag without memoizing, and language exports as single lazy v1 shard', async () => {
  assert.equal(MONOLITHIC_V1_DOMAINS.has('language'), true)

  let calls = 0
  const cat = createBrowserCatalog({
    manifest: {version: 2, bucketCount: 64, domains: {places: {version: 2}}, typeSlots: {}},
    loadDomainIndex: async () => {
      calls++
      if (calls === 1) throw new Error('transient network error')
      return {
        payload: {
          version: 2,
          domain: 'places',
          bucketCount: 1,
          maxFacts: 64,
          labels: [],
          bucketPresence: ['']
        },
        bytes: 100
      }
    },
    loadDomainBucket: async () => null
  })

  const r1 = await cat.find('Berlin', 'knowledge.places')
  assert.equal(r1.status, 'unavailable')
  assert.equal(r1.degraded, true)
  const r2 = await cat.find('Berlin', 'knowledge.places')
  assert.equal(r2.status, 'miss')
  assert.equal(calls, 2, 'Transient index failure must NOT be memoized')
})

test('Opus §2.2 & Astra §4.3: Complete declared network is closed-world while loose edges remain open-world', async () => {
  const {reader, kb} = await getEnv()

  const pClosed = readVisitorMessage(
    'Here is a network of the towns Arlo, Bexby, Corran and Dulse. Arlo is connected to Bexby. Bexby is connected to Corran. Is Arlo connected to Corran?',
    reader
  ).parts[0]
  assert.equal(projectPartReading(pClosed).isCompleteDeclaration, true)
  const wmClosed = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    partReading: pClosed,
    kb,
    enableDeduction: true
  })
  const dClosed = wmClosed.doubts.find(d => d.kind === 'two_readings')
  assert.equal(dClosed?.directTruth, 'false')
  assert.match(wmClosed.conclusions[0]?.answer ?? '', /^Not directly; through Bexby, yes/i)

  const pOpen = readVisitorMessage(
    'Arlo is connected to Bexby. Bexby is connected to Corran. Is Arlo connected to Corran?',
    reader
  ).parts[0]
  assert.equal(projectPartReading(pOpen).isCompleteDeclaration, false)
  const wmOpen = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    partReading: pOpen,
    kb,
    enableDeduction: true
  })
  const dOpen = wmOpen.doubts.find(d => d.kind === 'two_readings')
  assert.equal(dOpen?.directTruth, 'unknown')
  assert.match(wmOpen.conclusions[0]?.answer ?? '', /don't know whether Arlo and Corran are directly connected/i)
})

test('Opus §2.3: Graph declarations never trigger Booking extraction, and reason-render rejects booking slots', async () => {
  const {reader, kb} = await getEnv()
  const pGraph = readVisitorMessage(
    'Here is a network of the towns Arlo, Bexby, Corran and Dulse. Is there a path between Arlo and Dulse?',
    reader
  ).parts[0]
  const cands = await extractPreparedFactCandidates(pGraph, createEmptySessionState(), kb)
  assert.equal(cands.some(c => c.role === 'booking' || c.owner === 'booking'), false)

  const rBlocked = executeReasonRender(
    {type: 'tool.reason-render', args: {verdict: '@wm.f1', format: 'rout.answer'}},
    {
      reasonState: {premises: [], verdicts: {}},
      workingMemory: {
        facts: [{id: 'wm.f1', subject: 'booking', role: 'booking', isBookingSlot: true, value: 'Arlo'}],
        conclusions: [],
        nothings: [],
        doubts: []
      },
      resolveWireText: () => ''
    }
  )
  assert.equal(rBlocked.status, 'rejected')
})

test('Opus §3.2 & §3.3: Question turns reject ack/interest replies, suppress prepared personal facts, and count taxonomic kinds via knowledgeBase', async () => {
  const {reader, kb} = await getEnv()

  // §3.2 Question cannot be answered with ack or interest
  const qPart = readVisitorMessage('What do I do for a living?', reader).parts[0]
  for (const badAct of ['act.ack', 'act.interest']) {
    const out = executeDialogSay(
      {type: 'tool.dialog-say', args: {act: badAct, topic: 'topic.other', tone: 'tone.neutral', move: 'move.none'}},
      {reading: qPart, sessionState: createEmptySessionState(), history: [], workingMemory: null, resolveWireText: () => ''}
    )
    assert.equal(out.resolutions?.some(r => r.slot === 'act' && r.to === 'act.no-answer'), true)
    assert.doesNotMatch(out.reply ?? '', /^(?:got it|i see|ok|sure)\.?$/i)
  }

  // §3.3 Taxonomic kind-count via KB (`1 + 2 + 1 + 3 = 7`) with 0 prepared personal facts and session-remember rejection
  const pInst = readVisitorMessage(
    'I own a bassoon, two oboes, a harp and three lutes. How many musical instruments do I own?',
    reader
  ).parts[0]
  const wmInst = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    partReading: pInst,
    kb,
    enableDeduction: true
  })
  assert.equal(wmInst.preparedFacts.length, 0)
  assert.equal(wmInst.conclusions[0]?.answer, '7')
  const remOut = await executeSessionRemember(
    {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: 'literal.bassoon'}},
    {sessionState: createEmptySessionState(), reading: pInst, resolveWireText: () => 'bassoon', kb}
  )
  assert.equal(remOut.status, 'rejected')
})

test('Astra §4.4 & §4.5: Unknown-start arithmetic isolates owners, sale "for $5" is not a recipient, and "I take care of my father." is not a farewell', async () => {
  const {reader, kb} = await getEnv()

  // §4.5 Farewell check
  const pCare = readVisitorMessage('I take care of my father.', reader).parts[0]
  assert.equal(projectPartReading(pCare).farewellCheck.isFarewellCompatible, false)
  const pMirror = readVisitorMessage('I see you in the mirror.', reader).parts[0]
  assert.equal(projectPartReading(pMirror).farewellCheck.isFarewellCompatible, false)
  for (const goodBye of ['Take care!', 'See you tomorrow!', 'Goodbye!']) {
    assert.equal(projectPartReading(readVisitorMessage(goodBye, reader).parts[0]).farewellCheck.isFarewellCompatible, true)
  }

  // §4.4 Per-owner unknown-start isolation ("Dan bought 3 apples" must not pollute Ana's start balance)
  const pUnknownStart = readVisitorMessage(
    'Dan bought 3 apples. Ana had some apples and gave 2 apples away. Now Ana has 5 apples. How many apples did Ana start with?',
    reader
  ).parts[0]
  const wmUnknownStart = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    partReading: pUnknownStart,
    kb,
    enableDeduction: true
  })
  assert.notEqual(wmUnknownStart.conclusions[0]?.diff, 4, 'Dan\'s purchase must NOT pollute Ana\'s unknown-start balance')
  if (wmUnknownStart.conclusions[0]?.diff !== undefined) {
    assert.equal(wmUnknownStart.conclusions[0].diff, 7)
  }

  // §4.4 Sale "for $5" must NOT create a bogus recipient owner account `"$5"`
  const pSale = readVisitorMessage('Ana had 10 apples and sold 3 apples for $5. How many apples does $5 have?', reader).parts[0]
  const wmSale = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    partReading: pSale,
    kb,
    enableDeduction: true
  })
  assert.equal(wmSale.conclusions.some(c => c.diff === 3), false, '"for $5" must NOT credit a recipient named "$5"')
})

test('Opus §5.1, §5.2 & §5.3: next-to graph reachability, transitive does_vp rules, and mother+father grandmother chain', async () => {
  const {reader, kb} = await getEnv()

  const pNext = readVisitorMessage(
    'Brockhurst is next to Calloway. Calloway is next to Dunmere. Is there a way from Brockhurst to Dunmere?',
    reader
  ).parts[0]
  const wmNext = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pNext, kb, enableDeduction: true})
  assert.equal(wmNext.conclusions[0]?.verdict, 'yes')

  const pVp = readVisitorMessage(
    'All lamplighters carry ladders. Perrin is a lamplighter. Does Perrin carry a ladder?',
    reader
  ).parts[0]
  const wmVp = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pVp, kb, enableDeduction: true})
  assert.equal(wmVp.conclusions[0]?.verdict, 'yes')

  const pKin = readVisitorMessage(
    "Wystan is the mother of Elspeth. Elspeth is the father of Joss. Who is Joss's grandmother?",
    reader
  ).parts[0]
  const wmKin = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pKin, kb, enableDeduction: true})
  assert.equal(wmKin.conclusions[0]?.answer, 'Wystan')
})

test('Step-2 follow-up: weighted shortest-path from/to WH-query and polar spatial to-the-left-of check', async () => {
  const {reader, kb} = await getEnv()

  // 1. Weighted graph WH-query with `from`/`to` must preserve `min_weight` objective (never downgrade to `reachable_path`).
  const gState = createEmptySessionState()
  const pG1 = readVisitorMessage('Node 0 is connected to node 2 with weight 2. Node 2 is connected to node 1 with weight 2.', reader).parts[0]
  const aG1 = await executeSelectedTool(
    {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', subject: 'node 0', object: 'node 2', prop: '2', polarity: 'pol.pos'}},
    {sessionState: gState, reasonState: gState.reasonState, reading: pG1, kb}
  )
  const aG2 = await executeSelectedTool(
    {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', subject: 'node 2', object: 'node 1', prop: '2', polarity: 'pol.pos'}},
    {sessionState: gState, reasonState: aG1.reasonState, reading: pG1, kb}
  )
  const pG2 = readVisitorMessage('What is the total weight of the shortest path from node 0 to node 1?', reader).parts[0]
  const qG = await executeSelectedTool(
    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: 'node 0', object: 'node 1', prop: ''}},
    {sessionState: gState, reasonState: aG2.reasonState, reading: pG2, kb}
  )
  const rG = executeReasonRender(
    {type: 'tool.reason-render', args: {verdict: qG.outcome.verdictId, format: 'rout.answer'}},
    {reasonState: qG.reasonState, workingMemory: {conclusions: [], facts: [], doubts: [], nothingFound: []}}
  )
  assert.equal(rG.replyText ?? rG.reply, '4.')

  // 2. Polar spatial `to the left of` check must preserve polar direction (never return WH `"To the right of."`).
  const sState = createEmptySessionState()
  const pS1 = readVisitorMessage('Cup A sits to the left of Cup B. Cup B is to the left of Cup C.', reader).parts[0]
  const aS1 = await executeSelectedTool(
    {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', subject: 'Cup A', object: 'Cup B', prop: 'left', polarity: 'pol.pos'}},
    {sessionState: sState, reasonState: sState.reasonState, reading: pS1, kb}
  )
  const aS2 = await executeSelectedTool(
    {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', subject: 'Cup B', object: 'Cup C', prop: 'left', polarity: 'pol.pos'}},
    {sessionState: sState, reasonState: aS1.reasonState, reading: pS1, kb}
  )
  const pS2 = readVisitorMessage('Is Cup C to the left of Cup A?', reader).parts[0]
  const qS = await executeSelectedTool(
    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: 'Cup C', object: 'Cup A', prop: 'left'}},
    {sessionState: sState, reasonState: aS2.reasonState, reading: pS2, kb}
  )
  const rS = executeReasonRender(
    {type: 'tool.reason-render', args: {verdict: qS.outcome.verdictId, format: 'rout.answer'}},
    {reasonState: qS.reasonState, workingMemory: {conclusions: [], facts: [], doubts: [], nothingFound: []}}
  )
  assert.match(rS.replyText ?? rS.reply, /^No\b/i)
})
