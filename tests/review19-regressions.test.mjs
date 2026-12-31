// Regression suite for Review #19 (`opus-review.md` & `astra-review.md`):
//   1. Closed-world declared isolated nodes + `"between X and Y"` graph reachability + no self-loop edges (`Opus §3.1`)
//   2. Multi-sentence & possessive copular kinship chains (`father` + `mother` -> `grandfather`) (`Opus §3.2`)
//   3. Verb-phrased jobs & catalog-derived agentive role nouns + livelihood modifier (`Opus §2.1`)
//   4. Neutral remark sympathy suppression via `knowledgeBase` distress check (`Opus §3.3`)
//   5. Taxonomic kind-counting without regex, cross-turn & owner-isolated (`Ana` vs `Dan`, `collect` vs `have`) (`Opus §2.3`, `Astra §3`)
//   6. Overtime duration/rate in question turn + per-clause quantity binding (`Ana received 3 and gave 2`) (`Astra §3`)

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {resolveDefaultCatalogDir} from '../scripts/export-kb-shards.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../wireVM-webmeet')) ? resolve(ROOT, '..') : resolve(ROOT, '../..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')

let cachedCtx = null
async function getCtx() {
  if (cachedCtx) return cachedCtx
  const wasm = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(resolveDefaultCatalogDir())
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()
  cachedCtx = {reader, kb}
  return cachedCtx
}

async function execStep(state, call, text, kb, reader, turnIndex = 0) {
  const partReading = readVisitorMessage(text, reader).parts[0]
  const wm = await buildWorkingMemory({sessionState: state, history: [], partReading, kb, enableDeduction: true})
  const wires = [
    ...wm.selectableWires,
    ...Object.entries(call.args ?? {})
      .filter(([, v]) => typeof v === 'string' && v.startsWith('literal.'))
      .map(([, v]) => ({
        id: v,
        type: 'vm.value',
        slots: [['text', 'str', decodeURIComponent(v.slice(8).replace(/_/g, '%'))]]
      }))
  ]
  const execRes = await executeSelectedTool(call, {
    stepNumber: 1,
    turnIndex,
    sessionState: state,
    reasonState: state.reasonState,
    workingMemory: wm,
    kb,
    inputWires: wires,
    reading: partReading
  })
  const upd = applyPartUpdatesToSessionState(state, {
    partCalls: [call],
    partOutcomes: [execRes.outcome],
    reasonState: execRes.reasonState,
    turnIndex,
    declaredEntities: wm.declaredNodes?.length >= 2 ? wm.declaredNodes : null,
    completeDeclaredNetwork: Boolean(wm.completeDeclaredNetwork)
  })
  return {state: upd.nextState, outcome: execRes.outcome, wm}
}

test('Review19 1: closed-world declared isolated node + between X and Y + self-loop rejection', async () => {
  const {reader, kb} = await getCtx()
  let st = createEmptySessionState()
  let r = await execStep(
    st,
    {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Tolm', object: 'literal.village'}},
    'Here is a network of the villages Tolm, Ursk, Vay and Wenlo.',
    kb,
    reader,
    0
  )
  st = r.state
  r = await execStep(
    st,
    {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Tolm', object: 'literal.Ursk'}},
    'Tolm is connected to Ursk.',
    kb,
    reader,
    1
  )
  st = r.state
  r = await execStep(
    st,
    {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Ursk', object: 'literal.Vay'}},
    'Ursk is connected to Vay.',
    kb,
    reader,
    2
  )
  st = r.state
  const selfLoop = await execStep(
    st,
    {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Ursk', object: 'literal.Ursk'}},
    'Ursk is connected to Ursk.',
    kb,
    reader,
    2
  )
  assert.equal(selfLoop.outcome.status, 'rejected')
  assert.equal(selfLoop.outcome.reason, 'ungrounded-self-loop-edge')

  const q = await execStep(
    st,
    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: 'literal.path', object: 'literal.Wenlo'}},
    'Is there a path between Tolm and Wenlo?',
    kb,
    reader,
    3
  )
  assert.equal(q.outcome.verdict, 'no')
})

test('Review19 2: 2-turn & possessive copular kinship chains derive grandfather Ingram', async () => {
  const {reader, kb} = await getCtx()
  for (const setup of [
    'Ingram is the father of Lavinia. Lavinia is the mother of Peregrine.',
    "Ingram is Lavinia's father. Lavinia is Peregrine's mother."
  ]) {
    // Both assertions use the same message and turn. Each supplies one parent relation.
    const father = await execStep(
      createEmptySessionState(),
      {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Ingram', object: 'literal.Lavinia', prop: 'literal.father'}},
      setup,
      kb,
      reader,
      0
    )
    const mother = await execStep(
      father.state,
      {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Lavinia', object: 'literal.Peregrine', prop: 'literal.mother'}},
      setup,
      kb,
      reader,
      0
    )
    const qRead = readVisitorMessage("Who is Peregrine's grandfather?", reader).parts[0]
    const wm = await buildWorkingMemory({sessionState: mother.state, history: [], partReading: qRead, kb, enableDeduction: true})
    assert.equal(wm.conclusions[0]?.answer, 'Ingram', `Expected Ingram for setup: ${setup}`)
  }
})

test('Review19 3: verb-phrased jobs derive agentive role nouns and livelihood modifier overrides vehicle', async () => {
  const {reader, kb} = await getCtx()
  assert.equal(await kb.hasLivelihoodModifier('for a living'), true)
  assert.equal(await kb.isKindOf('chemistry', 'occupation'), false)

  const cases = [
    ['I drive trams for a living.', 'literal.trams', 'tram driver', ''],
    ['I teach chemistry.', 'literal.chemistry', 'chemistry teacher', ''],
    ['My uncle builds boats for a living.', 'literal.boats', 'boat builder', 'uncle']
  ]
  for (const [text, valHint, expectedVal, expectedRole] of cases) {
    const r = await execStep(
      createEmptySessionState(),
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: valHint, role: 'arg.none', unit: 'arg.none'}},
      text,
      kb,
      reader,
      0
    )
    assert.equal(r.outcome.committedFact?.field, 'work', text)
    assert.equal(r.outcome.committedFact?.value, expectedVal, text)
    assert.equal(r.outcome.committedFact?.role || '', expectedRole, text)
  }
})

test('Review19 4: neutral remark sympathy downgraded while distress keeps sympathy', async () => {
  const {reader, kb} = await getCtx()
  const neutral = await execStep(
    createEmptySessionState(),
    {type: 'tool.dialog-say', args: {act: 'act.sympathy', topic: 'topic.home', tone: 'tone.low', move: 'move.comment', kind: 'kind.thing', about: 'literal.The_20gutters'}},
    'The gutters were cleaned yesterday.',
    kb,
    reader,
    0
  )
  assert.equal(neutral.outcome.reply, 'Got it.')
  assert.ok(!/sorry to hear/i.test(neutral.outcome.reply))

  const sadRead = readVisitorMessage('My dog died yesterday.', reader).parts[0]
  assert.equal(await kb.hasDistressOrNegativeAffect(sadRead), true)
  const sad = await execStep(
    createEmptySessionState(),
    {type: 'tool.dialog-say', args: {act: 'act.sympathy', topic: 'topic.other', tone: 'tone.low', move: 'move.none', kind: 'kind.none', about: 'arg.none'}},
    'My dog died yesterday.',
    kb,
    reader,
    0
  )
  assert.ok(/sorry/i.test(sad.outcome.reply))
})

test('Review19 5: taxonomic kind-counting works 1-turn, 2-turn, collect<->have, and isolates Ana vs Dan', async () => {
  const {reader, kb} = await getCtx()
  const r1 = readVisitorMessage('I collect a ukulele, two banjos, a mandolin and four sitars. How many musical instruments do I have?', reader).parts[0]
  const wm1 = await buildWorkingMemory({sessionState: createEmptySessionState(), history: [], partReading: r1, kb, enableDeduction: true})
  assert.equal(wm1.conclusions[0]?.answer, '8')

  const rAD = readVisitorMessage('Ana collects two banjos and three lutes. Dan collects four harps. How many musical instruments does Ana have?', reader).parts[0]
  const wmAD = await buildWorkingMemory({sessionState: createEmptySessionState(), history: [], partReading: rAD, kb, enableDeduction: true})
  assert.equal(wmAD.conclusions[0]?.answer, '5')

  const st0 = await execStep(
    createEmptySessionState(),
    {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: 'literal.ukulele', role: 'arg.none', unit: 'arg.none'}},
    'I collect a ukulele, two banjos, a mandolin and four sitars.',
    kb,
    reader,
    0
  )
  const q2 = readVisitorMessage('How many musical instruments do I have?', reader).parts[0]
  const wm2 = await buildWorkingMemory({sessionState: st0.state, history: [], partReading: q2, kb, enableDeduction: true})
  assert.equal(wm2.conclusions[0]?.answer, '8')
})

test('Review19 6: overtime in question turn and per-clause receive/give binding', async () => {
  const {reader, kb} = await getCtx()
  const rOT = readVisitorMessage(
    'Maya earns $20 an hour and gets 1.5 times her rate for overtime of more than 8 hours a day. If she works 10 hours a day for 5 days, how much does she earn?',
    reader
  ).parts[0]
  const wmOT = await buildWorkingMemory({sessionState: createEmptySessionState(), history: [], partReading: rOT, kb, enableDeduction: true})
  assert.equal(wmOT.conclusions[0]?.answer, '$1100')

  const rApples = readVisitorMessage(
    'Ana had some apples. Ana received 3 apples and gave 2 apples. Now Ana has 6 apples. How many apples did Ana have at first?',
    reader
  ).parts[0]
  const wmApples = await buildWorkingMemory({sessionState: createEmptySessionState(), history: [], partReading: rApples, kb, enableDeduction: true})
  assert.equal(wmApples.conclusions[0]?.answer, '5')
})

test('Review19 7: end-to-end V5 policy stores and recalls chemistry teacher', async () => {
  const weightsPath = resolve(ROOT, 'weights/vsallm-runA.zip')
  if (!existsSync(weightsPath)) return
  const {reader, kb} = await getCtx()
  const config = await compileVsaLlmMenu()
  const raw = readFileSync(weightsPath)
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const policy = await createVsaModel({
    archiveBytes: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
    wasmBytes,
    config
  })
  const sess = createCognitiveSession({policy, reader, kb, config, enableDeduction: true})
  const t0 = await sess.send('I teach chemistry.')
  assert.match(t0.replyText, /chemistry teacher/i)
  const t1 = await sess.send('Do you know where I work?')
  assert.match(t1.replyText, /chemistry teacher/i)
})
