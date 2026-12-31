// Stage 2 (Commit 2C) Regression Suite: KB-Grounded `questionMatchesKbField` Guard (`+32` wrong fix),
// Unambiguous `"I don't know — ..."` Abstention Phrasing, & Conditional / Coordinated-Adjective Horn Rules
// (`tests/stage2c-kb-guard-and-rules.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires, extractConjunctiveRulesFromReading} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createCognitiveSession, applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {executeReasonRender} from '../src/tools/render.mjs'
import {emptyReasonState, solveReasonQuery} from '../src/tools/reasoning.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const ROOT = resolve(import.meta.dirname, '..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const V4_ARCHIVE = resolve(ROOT, 'weights/vsallm-runA.zip')

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const config = await compileVsaLlmMenu()
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBuf})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  let v4Model = null
  if (existsSync(V4_ARCHIVE)) {
    const buf = readFileSync(V4_ARCHIVE)
    v4Model = await createVsaModel({
      archiveBytes: buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
      wasmBytes: wasmBuf,
      config
    })
  }
  sharedEnv = {config, reader, kb, v4Model}
  return sharedEnv
}

test('Commit 2C (1): KB-grounded `questionMatchesKbField` blocks unrelated `currency`/`habitat` leaks while allowing genuine KB fields', async () => {
  const {reader, kb} = await getEnv()

  // 1. "When was Puerto Rico added to the USA?" + `kb.currency` -> blocked with `NO_RELATION_ABSTENTION`
  const qPr = readVisitorMessage('When was Puerto Rico added to the USA?', reader).parts[0]
  const inPr = buildPartInputWires(qPr)
  const bsPr = new Map()
  const fPr = await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'Puerto Rico', source: 'knowledge.places'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), inputWires: inPr.wires, reading: qPr, batchStore: bsPr, kb}
  )
  const gPr = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.currency', direction: 'direction.out'}},
    {stepNumber: 2, sessionState: createEmptySessionState(), inputWires: [...inPr.wires, ...fPr.wires], reading: qPr, batchStore: bsPr, kb}
  )
  assert.equal(gPr.outcome.status, 'miss')
  assert.equal(gPr.outcome.reason, 'no-matching-kb-relation')
  assert.equal(gPr.outcome.reply, "I don't know — I don't have information about that.")

  // 2. "What is the opposite of a rod?" + `kb.habitat` -> blocked (never "A rod lives in engine and hardware store.")
  const qRod = readVisitorMessage('What is the opposite of a rod?', reader).parts[0]
  const inRod = buildPartInputWires(qRod)
  const bsRod = new Map()
  await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'rod', source: 'knowledge.general'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), inputWires: inRod.wires, reading: qRod, batchStore: bsRod, kb}
  )
  const gRod = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.habitat', direction: 'direction.out'}},
    {stepNumber: 2, sessionState: createEmptySessionState(), inputWires: inRod.wires, reading: qRod, batchStore: bsRod, kb}
  )
  assert.equal(gRod.outcome.status, 'miss')
  assert.equal(gRod.outcome.reply, "I don't know — I don't have information about that.")

  // 3. Genuine field queries pass cleanly via `knowledgeBase`
  const qCur = readVisitorMessage('What currency does Japan use?', reader).parts[0]
  const inCur = buildPartInputWires(qCur)
  const bsCur = new Map()
  await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'Japan', source: 'knowledge.places'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), inputWires: inCur.wires, reading: qCur, batchStore: bsCur, kb}
  )
  const gCur = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.currency', direction: 'direction.out'}},
    {stepNumber: 2, sessionState: createEmptySessionState(), inputWires: inCur.wires, reading: qCur, batchStore: bsCur, kb}
  )
  assert.equal(gCur.outcome.status, 'found')
  assert.match(gCur.outcome.reply, /yen/i)
})

test('Commit 2C (2): Unambiguous `"I don\'t know — ..."` abstention phrasing across render, session-recall, and knowledge', async () => {
  const {reader, kb} = await getEnv()

  // 1. Open-world unknown solver verdict preserves `"not enough evidence"` / `"don't have enough evidence"` AND starts with `"I don't know — "`
  const unk = solveReasonQuery(emptyReasonState(), {op: 'rop.check', rel: 'rel.has_prop', subject: 'Bob', object: 'cold'})
  const rUnk = executeReasonRender(
    {args: {verdict: '@verdict.1', format: 'rout.answer', focus: 'arg.none'}},
    {reasonState: {...emptyReasonState(), verdicts: {'verdict.1': unk}}, workingMemory: null, resolveWireText: () => ''}
  )
  assert.match(rUnk.reply, /^I don't know — I don't have enough evidence/)

  // 2. Untold `session-recall` starts with `"I don't know — "` while preserving `"You haven't told me ... yet."`
  const rJob = readVisitorMessage('What is my job?', reader).parts[0]
  const sMiss = await executeSelectedTool(
    {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: 'arg.none'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), kb, reading: rJob}
  )
  assert.match(sMiss.outcome.reply, /^I don't know — You haven't told me your work yet\.$/)
})

test('Commit 2C (3): Coordinated-adjective & conditional universal rule projection (`Smart, cold people`, `Green, rough things`, `white and not young`)', async () => {
  const {config, reader, kb, v4Model} = await getEnv()

  // 1. Syntactic-chunk coordinated attributive adjectives without leading `All`/`Every`
  const rSmart = extractConjunctiveRulesFromReading(readVisitorMessage('Smart, cold people are red.', reader).parts[0])
  assert.equal(rSmart.length, 1)
  assert.deepEqual(rSmart[0].antecedents, ['smart', 'cold'])
  assert.equal(rSmart[0].consequent, 'red')

  const rGreen = extractConjunctiveRulesFromReading(readVisitorMessage('Green, rough things are blue.', reader).parts[0])
  assert.equal(rGreen.length, 1)
  assert.deepEqual(rGreen[0].antecedents, ['green', 'rough'])
  assert.equal(rGreen[0].consequent, 'blue')

  // 2. Per-complement negation scope on conditional (`"white and not young"` -> `['white', '!not:young']`, NEVER `['!not:white', '!not:young']`!)
  const rNeg = extractConjunctiveRulesFromReading(
    readVisitorMessage('If something is white and not young then it is round.', reader).parts[0]
  )
  assert.equal(rNeg.length, 1)
  assert.deepEqual(rNeg[0].antecedents, ['white', '!not:young'])
  assert.equal(rNeg[0].consequent, 'round')

  // 3. Deterministic 3-hop coordinated-adjective & conditional Horn rule projection (`Owen is round` -> `cold` -> `smart` -> `red`)
  let stOwen = createEmptySessionState()
  const execOwen = async (call, text, ti) => {
    const pr = readVisitorMessage(text, reader).parts[0]
    const wm = await buildWorkingMemory({sessionState: stOwen, history: [], partReading: pr, kb, enableDeduction: true})
    const wires = [
      ...wm.selectableWires,
      ...Object.entries(call.args ?? {})
        .filter(([, v]) => typeof v === 'string' && v.startsWith('literal.'))
        .map(([, v]) => ({id: v, type: 'vm.value', slots: [['text', 'str', v.slice(8)]]}))
    ]
    const er = await executeSelectedTool(call, {
      stepNumber: 1,
      turnIndex: ti,
      sessionState: stOwen,
      reasonState: stOwen.reasonState,
      workingMemory: wm,
      kb,
      inputWires: wires,
      reading: pr
    })
    stOwen = applyPartUpdatesToSessionState(stOwen, {
      partCalls: [call],
      partOutcomes: [er.outcome],
      reasonState: er.reasonState,
      turnIndex: ti
    }).nextState
    return er
  }
  await execOwen({type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Owen', object: 'literal.round'}}, 'Owen is round.', 0)
  await execOwen({type: 'tool.reason-assert', args: {rel: 'rel.implies', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.round', object: 'literal.cold'}}, 'If someone is round then they are cold.', 1)
  await execOwen({type: 'tool.reason-assert', args: {rel: 'rel.implies', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.round', object: 'literal.smart'}}, 'Round, cold people are smart.', 2)
  await execOwen({type: 'tool.reason-assert', args: {rel: 'rel.implies', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.smart', object: 'literal.red'}}, 'Smart, cold people are red.', 3)
  const qOwen = await execOwen({type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: 'literal.Owen', object: 'literal.red'}}, 'Based only on those facts and rules, is it true, false, or unknown that: Owen is red.', 4)
  assert.equal(qOwen.outcome.verdict, 'yes')
  const rOwen = executeReasonRender({args: {verdict: '@verdict.1', format: 'rout.answer', focus: 'arg.none'}}, {reasonState: stOwen.reasonState, workingMemory: null, resolveWireText: () => ''})
  assert.match(rOwen.reply, /^Yes\b/i)

  // 4. Live end-to-end `weights/vsallm-runA.zip` execution on fresh non-benchmark names (`Leo`)
  if (v4Model) {
    const sessLeo = createCognitiveSession({policy: v4Model, reader, kb, config, enableDeduction: true})
    let outLeo = null
    for (const t of [
      'Leo is not big. Leo is white.',
      'Leo is not young. If something is white and not young then it is round.',
      'Based only on those facts and rules, is it true, false, or unknown that: Leo is not round.'
    ]) {
      outLeo = await sessLeo.send(t)
    }
    assert.match(outLeo.replyText, /^No\b/i)
  }
})

// Development cases previously used as live regressions. Retain the real model
// and its own state after each turn. Keep these separate from the Owen tool test.
for (const [suffix, expected] of [['008', /^Yes\b/i], ['019', /^No\b/i]]) {
  test('Live tracked policy on the original rules_deduction-' + suffix, async () => {
    const {config, reader, kb, v4Model: policy} = await getEnv()
    assert.ok(policy, 'The tracked archive is required for this model regression')
    const path = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl')
    const row = readFileSync(path, 'utf8').trim().split('\n').map(line => JSON.parse(line))
      .find(record => record.id === 'vsallm-dev-rules_deduction-' + suffix)
    assert.ok(row)
    const session = createCognitiveSession({policy, reader, kb, config, enableDeduction: true})
    let last
    for (const message of row.turns) last = await session.send(message)
    assert.match(last.replyText, expected)
  })
}
