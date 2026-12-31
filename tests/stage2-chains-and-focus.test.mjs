// Stage 2 (Commit 2B) Test Suite: Multi-Clause Calculation Chains, Mandatory `unused_quantity` Abstention,
// Spoken Clock + Duration, Conversational Focus Anaphora, `kb.nextInCycle`, Homograph Guard & Parity
// (`tests/stage2-chains-and-focus.test.mjs` — `Opus §3.4, §3.5`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {executeReasonRender} from '../src/tools/render.mjs'
import {emptyReasonState} from '../src/tools/reasoning.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {scoreFactReadingCases} from '../scripts/check-fact-reading.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const ROOT = resolve(import.meta.dirname, '..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const FACT_READING_40 = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/fact-reading-40.jsonl')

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

test('Commit 2B (1): Multi-clause arithmetic chains (`12 + 7 - 5 = 14`, `4 * 8 - 3 = 29`, `30 - half = 15`) & `@v1 -> @v2` chaining', async () => {
  const {reader, kb} = await getEnv()

  // 1. Lorenka: 12 + 7 - 5 = 14 pebbles (and "12 pebbles" must NOT be classified as `pet`!)
  const pLor = readVisitorMessage(
    'Lorenka had 12 pebbles. She found 7 more and then gave 5 to her cousin. How many pebbles does Lorenka have now?',
    reader
  ).parts[0]
  const wmLor = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pLor, kb, enableDeduction: true})
  assert.equal(wmLor.conclusions[0]?.diff, 14)
  assert.match(wmLor.conclusions[0]?.answer ?? '', /^14\b/)
  assert.equal(wmLor.preparedFacts.some(f => f.field === 'pet'), false, 'Pebbles must never be classified as pet')

  // 2. Odalys (`Opus §3.5`): 4 boxes of 8 crayons - 3 crayons = 29 crayons
  const pOda = readVisitorMessage(
    'Odalys bought 4 boxes of 8 crayons. She lost 3 crayons. How many crayons does Odalys have?',
    reader
  ).parts[0]
  const wmOda = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pOda, kb, enableDeduction: true})
  assert.equal(wmOda.conclusions[0]?.diff, 29)
  assert.match(wmOda.conclusions[0]?.answer ?? '', /^29\b/)

  // 3. Ottar (`Opus §3.5`): 30 stickers - half of them = 15 stickers
  const pOtt = readVisitorMessage(
    'Ottar had 30 stickers and gave half of them away. How many stickers does Ottar have left?',
    reader
  ).parts[0]
  const wmOtt = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pOtt, kb, enableDeduction: true})
  assert.equal(wmOtt.conclusions[0]?.diff, 15)
  assert.match(wmOtt.conclusions[0]?.answer ?? '', /^15\b/)

  // 4. Explicit `@v1 -> @v2` multi-step `tool.reason-calc` circuit
  const inLor = buildPartInputWires(pLor)
  let rs = emptyReasonState()
  const c1 = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '12 pebbles', b: '7'}},
    {stepNumber: 1, reasonState: rs, inputWires: inLor.wires, reading: pLor, kb}
  )
  assert.equal(c1.outcome.status, 'found')
  rs = c1.reasonState
  const c2 = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: '@v1', b: '5'}},
    {stepNumber: 2, reasonState: rs, inputWires: [...inLor.wires, ...c1.wires], reading: pLor, kb}
  )
  assert.equal(c2.outcome.status, 'found')
  assert.equal(c2.reasonState.values.v2.amount, 14)
})

test('Commit 2B (2): Unit-converting duration totals (`40m + 1h = 100 minutes`) & spoken clock + duration (`starts at seven + three hours = 10:00`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. Duration total: "I paddled for 40 minutes on Monday and for 1 hour on Tuesday. How many minutes did I paddle in total?" -> 100 minutes (never `stay`!)
  const pPad = readVisitorMessage(
    'I paddled for 40 minutes on Monday and for 1 hour on Tuesday. How many minutes did I paddle in total?',
    reader
  ).parts[0]
  const wmPad = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pPad, kb, enableDeduction: true})
  assert.equal(wmPad.conclusions[0]?.answer, '100 minutes')
  assert.equal(wmPad.preparedFacts.some(f => f.field === 'stay'), false, '"paddled for 40 minutes" must never route to stay')

  // 2. Spoken clock + duration: "The lecture starts at seven and lasts three hours. When does it end?" -> 10:00
  const pClk = readVisitorMessage('The lecture starts at seven and lasts three hours. When does it end?', reader).parts[0]
  const wmClk = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pClk, kb, enableDeduction: true})
  assert.equal(wmClk.conclusions[0]?.kind, 'time-calc')
  assert.equal(wmClk.conclusions[0]?.answer, '10:00')

  const inClk = buildPartInputWires(pClk)
  const calcClk = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.time_add', a: 'seven', b: 'three hours'}},
    {stepNumber: 1, reasonState: emptyReasonState(), inputWires: inClk.wires, reading: pClk, kb}
  )
  assert.equal(calcClk.outcome.status, 'found')
  assert.match(calcClk.outcome.reply, /^10:00\.?$/)
})

test('Commit 2B (3): Mandatory `unused_quantity` `wm.doubt` abstention on incompatible dimensions or dangling problem numbers (`Opus §3.4, §3.5`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. Incompatible physical dimensions without a connecting rate (`40 minutes` + `15 kilograms`)
  const pIncompat = readVisitorMessage(
    'I paddled for 40 minutes and lifted 15 kilograms. How many minutes and kilograms did I do in total?',
    reader
  ).parts[0]
  const wmIncompat = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pIncompat, kb, enableDeduction: true})
  assert.equal(wmIncompat.conclusions.length, 0, 'Must NOT return a partial wrong number on incompatible units')
  const dIncompat = wmIncompat.doubts.find(d => d.kind === 'unused_quantity')
  assert.ok(dIncompat, 'Must emit wm.doubt with kind: unused_quantity')
  const rIncompat = executeReasonRender(
    {args: {verdict: `@${dIncompat.id}`, format: 'rout.answer', focus: 'arg.none'}},
    {reasonState: emptyReasonState(), workingMemory: wmIncompat, resolveWireText: () => ''}
  )
  assert.equal(rIncompat.status, 'miss')
  assert.match(rIncompat.reply, /incompatible|can't safely/i)

  // 2. Unused problem number span on the queried entity/unit (`4 boxes of 8 crayons` + dangling unlinked `5 packs`)
  const pUnused = readVisitorMessage(
    'Odalys bought 4 boxes of 8 crayons. A label showed 5 packs. How many crayons does Odalys have?',
    reader
  ).parts[0]
  const wmUnused = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pUnused, kb, enableDeduction: true})
  assert.equal(wmUnused.conclusions.length, 0, 'Must abstain when an unlinked group count remains unused')
  assert.equal(wmUnused.doubts.some(d => d.kind === 'unused_quantity'), true)
})

test('Commit 2B (4): Conversational focus anaphora (`Plovdiv -> Bulgaria -> that country -> Sofia`) & `kb.nextInCycle` (`Saturday`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. Focus anaphora across Turn 1 -> Turn 2 (`Opus §3.4`)
  let state = createEmptySessionState()
  const t1Read = readVisitorMessage('Plovdiv is in which country?', reader).parts[0]
  const t1In = buildPartInputWires(t1Read)
  const batchStore1 = new Map()
  const f1 = await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'Plovdiv', source: 'knowledge.places'}},
    {stepNumber: 1, sessionState: state, reasonState: state.reasonState, inputWires: t1In.wires, reading: t1Read, batchStore: batchStore1, kb}
  )
  const g1 = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.country', direction: 'direction.out'}},
    {stepNumber: 2, sessionState: state, reasonState: state.reasonState, inputWires: [...t1In.wires, ...f1.wires], reading: t1Read, batchStore: batchStore1, kb}
  )
  assert.equal(g1.outcome.reply, 'Plovdiv is in Bulgaria.')
  state = applyPartUpdatesToSessionState(state, {
    partCalls: [
      {type: 'tool.knowledge-find', args: {query: 'Plovdiv', source: 'knowledge.places'}},
      {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.country', direction: 'direction.out'}}
    ],
    partOutcomes: [f1.outcome, g1.outcome],
    reasonState: g1.reasonState,
    turnIndex: 0
  }).nextState
  assert.equal(state.knowledgeFocus?.entity, 'Bulgaria')
  assert.equal(state.knowledgeFocus?.kind, 'country')

  // Turn 2: "And what is the capital of that country?" -> resolves `"that country"` to `"Bulgaria"` -> `"Sofia"`!
  const t2Read = readVisitorMessage('And what is the capital of that country?', reader).parts[0]
  const wm2 = await buildWorkingMemory({sessionState: state, partReading: t2Read, kb, enableDeduction: true})
  assert.equal(wm2.referents.some(r => r.kind === 'focus.entity' && r.label === 'Bulgaria'), true)
  assert.equal(wm2.conclusions[0]?.answer, 'Sofia')

  const t2In = buildPartInputWires(t2Read)
  const batchStore2 = new Map()
  const f2 = await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'that country', source: 'knowledge.places'}},
    {stepNumber: 1, sessionState: state, reasonState: state.reasonState, inputWires: t2In.wires, reading: t2Read, batchStore: batchStore2, kb}
  )
  assert.equal(f2.outcome.query, 'Bulgaria')
  const g2 = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.capital', direction: 'direction.out'}},
    {stepNumber: 2, sessionState: state, reasonState: state.reasonState, inputWires: [...t2In.wires, ...f2.wires], reading: t2Read, batchStore: batchStore2, kb}
  )
  assert.equal(g2.outcome.reply, 'The capital of Bulgaria is Sofia.')

  // 2. Ordered cycle continuation (`Opus §3.4`): "Which day comes after Wednesday, Thursday, Friday?" -> "Saturday"
  const pCyc = readVisitorMessage('Which day comes after Wednesday, Thursday, Friday?', reader).parts[0]
  const wmCyc = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pCyc, kb, enableDeduction: true})
  assert.equal(wmCyc.conclusions[0]?.answer, 'Saturday')
})

test('Commit 2B (5): Homograph guard (`fact-reading-40.jsonl` 40/40 & 0 extra on `"Okay great."`), Blanked/Placeholder Parity & Roadmap/AGENTS docs', async () => {
  const {reader, kb} = await getEnv()

  // 1. `fact-reading-40.jsonl`: 40/40 exact AND `vsallm-dev-fact-027` ("Okay great. Please make a reservation for a party of six.") has 0 extra candidates!
  if (existsSync(FACT_READING_40)) {
    const cases = readFileSync(FACT_READING_40, 'utf8').trim().split('\n').filter(Boolean).map(l => JSON.parse(l))
    const rep = await scoreFactReadingCases(cases, {reader, kb})
    assert.equal(rep.counts.exact, 40)
    assert.equal(rep.totalSentences, 40)
    const diag027 = (rep.extraCandidateRows ?? []).find(d => d.id === 'vsallm-dev-fact-027')
    assert.equal(diag027, undefined, 'vsallm-dev-fact-027 ("Okay great...") must have 0 extra candidates')
  }

  // 2. Placeholder-token parity below Reading + Blanked Raw-History Parity on Stage-2 probes
  for (const probe of [
    'Odalys bought 4 boxes of 8 crayons. She lost 3 crayons. How many crayons does Odalys have?',
    'Ottar had 30 stickers and gave half of them away. How many stickers does Ottar have left?',
    'The lecture starts at seven and lasts three hours. When does it end?',
    'Kessel is connected to Dorsk. Dorsk is connected to Ostrow. Is Kessel connected to Ostrow?'
  ]) {
    const cleanRead = readVisitorMessage(probe, reader).parts[0]
    const scrubbedRead = readVisitorMessage(probe, reader).parts[0]
    for (const row of scrubbedRead) {
      for (let i = 0; i < (row.sourceOrder?.length ?? 0); i++) {
        row.sourceOrder[i] = {...row.sourceOrder[i], value: `__PH_${i}__`}
      }
    }
    const wmClean = await buildWorkingMemory({
      sessionState: createEmptySessionState(),
      history: [{turn: 0, visitorText: '', reply: ''}],
      partReading: cleanRead,
      kb,
      enableDeduction: true
    })
    const wmScrub = await buildWorkingMemory({
      sessionState: createEmptySessionState(),
      history: [{turn: 0, visitorText: 'RAW_TEXT_MUST_BE_IGNORED', reply: 'IGNORED'}],
      partReading: scrubbedRead,
      kb,
      enableDeduction: true
    })
    assert.deepEqual(
      wmScrub.conclusions.map(c => ({verdict: c.verdict, answer: c.answer, shortAnswer: c.shortAnswer})),
      wmClean.conclusions.map(c => ({verdict: c.verdict, answer: c.answer, shortAnswer: c.shortAnswer}))
    )
    assert.deepEqual(
      wmScrub.doubts.map(d => ({kind: d.kind, reply: d.reply})),
      wmClean.doubts.map(d => ({kind: d.kind, reply: d.reply}))
    )
  }

  // 3. Documentation sections in `AGENTS.md` and `STATUS-AND-ROADMAP.md`
  const agentsMd = readFileSync(resolve(ROOT, 'AGENTS.md'), 'utf8')
  assert.match(agentsMd, /SOPLang Schema Discipline/)
  for (const path of ['gemini-review.md', 'opus-review.md', 'responses.md']) {
    assert.ok(agentsMd.includes(path), 'Missing review handoff path ' + path)
  }

  const roadmapMd = readFileSync(resolve(ROOT, 'STATUS-AND-ROADMAP.md'), 'utf8')
  assert.match(roadmapMd, /Contextual VSA Sense-Disambiguation \(WSD\) Head/)
  assert.match(roadmapMd, /Dynamic Per-Model \/ Per-Session `knowledgeBase` Source Configuration/)
  assert.match(roadmapMd, /Three-Phase Evening & Overnight Plan/)
  assert.match(roadmapMd, /Five Strategic Questions for Review #16/)
})
