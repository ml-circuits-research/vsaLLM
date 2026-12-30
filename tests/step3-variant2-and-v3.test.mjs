// Step 3 Verification Suite (`tests/step3-variant2-and-v3.test.mjs`).
// Verifies:
//   1. `corr.retract` offer & confirmation retracting told facts cleanly;
//   2. 4-hop kinship chain composition, 2nd-order epistemic belief (`ToMi`), graph shortest-path hop distance,
//      and `"What is the relation of X to Y?"` inverse 2D spatial Deduction;
//   3. Variant 2 (`--arg-conditioning successive --contrastive-margin 0.15`) Float32 PyTorch ↔ JS ↔ WASM 100% parity!

import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {emptyReasonState, applyReasonAssert, applyReasonScope, solveReasonQuery} from '../src/tools/reasoning.mjs'
import {activeSessionFacts} from '../src/tools/session-facts.mjs'
import {replayConversation, packConversationsToBinaryShards} from '../training/replay-and-pack.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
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
  sharedEnv = {config, reader, kb, wasmBytes}
  return sharedEnv
}

test('Step 3: corr.retract offer and confirmation remove retracted fact while preserving sibling facts', async () => {
  const {config, reader, kb} = await getEnv()
  const conv = {
    id: 'test-corr-retract',
    turns: [
      {
        say: 'My fencing drill is on Tuesday, and my origami studio is on Friday.',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: 'wm.fact@fencing drill|Tuesday'}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: 'wm.fact@origami studio|Friday'}}
        ]
      },
      {
        say: 'Should we remove the fencing drill from my schedule?',
        calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.retract', field: 'field.day', role: 'fencing drill'}}]
      },
      {
        say: 'Yes, remove the fencing drill.',
        calls: [{type: 'tool.session-apply-correction', args: {decision: 'confirm.accept', offer: 'wm.offer1'}}]
      },
      {
        say: 'Which day is my fencing drill on?',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.day', role: 'fencing drill'}}]
      }
    ]
  }
  const rep = await replayConversation(conv, {config, reader, kb})
  assert.equal(rep.ok, true, `corr.retract replay failed: ${JSON.stringify(rep.droppedReasons)}`)
  const active = activeSessionFacts(rep.finalState)
  assert.equal(active.has('user|day|fencing drill'), false)
  assert.equal(active.get('user|day|origami studio')?.value, 'Friday')
  assert(rep.steps.at(-1).outcomes[0].reply.includes("haven't told me"))
})

test('Step 3: 4-hop kinship, 2nd-order ToMi belief, shortest-path hop count, and "What is the relation of X to Y?" spatial Deduction', async () => {
  const {reader, kb} = await getEnv()

  // 1. 4-hop kinship closure
  let kinRs = emptyReasonState()
  kinRs = applyReasonAssert(kinRs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Marek', object: 'Pavel', prop: 'son'}).reason
  kinRs = applyReasonAssert(kinRs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Pavel', object: 'Ilona', prop: 'brother'}).reason
  kinRs = applyReasonAssert(kinRs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Ilona', object: 'Stefan', prop: 'sister'}).reason
  kinRs = applyReasonAssert(kinRs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Stefan', object: 'Adela', prop: 'father'}).reason
  const kinQ = solveReasonQuery(kinRs, {op: 'rop.check', rel: 'rel.has_prop', subject: 'Marek', object: 'Adela'}, {isWhQuestion: true})
  assert.equal(kinQ.verdict, 'yes')
  assert.deepEqual(kinQ.values, ['cousin'])

  // 2. 2nd-order belief (Sally leaves room -> Anne moves key to basket -> Anne knows Sally still thinks key is in drawer!)
  let belRs = emptyReasonState()
  belRs = applyReasonAssert(belRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Clara', object: 'study'}, {turn: 0, cs: kb.commonsense}).reason
  belRs = applyReasonAssert(belRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Henrik', object: 'study'}, {turn: 0, cs: kb.commonsense}).reason
  belRs = applyReasonAssert(belRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'key', object: 'drawer'}, {turn: 1, cs: kb.commonsense}).reason
  belRs = applyReasonAssert(belRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Clara', object: 'courtyard'}, {turn: 2, cs: kb.commonsense}).reason
  belRs = applyReasonAssert(belRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'key', object: 'basket'}, {turn: 3, cs: kb.commonsense}).reason
  const bel2 = solveReasonQuery(
    applyReasonScope(belRs, {mode: 'scope.believe', agent: 'Henrik', anchor: 'Clara'}),
    {op: 'rop.belief', rel: 'rel.at_loc', subject: 'key'},
    {cs: kb.commonsense}
  )
  assert.equal(bel2.believedLocation, 'drawer')
  assert.equal(bel2.worldLocation, 'basket')

  // 3. Shortest-path hop distance
  let grRs = emptyReasonState()
  grRs = applyReasonAssert(grRs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Beacon', object: 'Cairn'}).reason
  grRs = applyReasonAssert(grRs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Cairn', object: 'Dune'}).reason
  grRs = applyReasonAssert(grRs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Dune', object: 'Fjord'}).reason
  const hopQ = solveReasonQuery(
    grRs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Beacon', object: 'Fjord'},
    {isWhQuestion: true, graphObjective: 'min_hops', explicitStepsUnit: true}
  )
  assert.equal(hopQ.openQuery, true)
  assert.equal(hopQ.values[0], '3 steps')

  // 4. "What is the relation of X to Y?" spatial Deduction
  let spRs = emptyReasonState()
  spRs = applyReasonAssert(spRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Beacon', object: 'Cairn', prop: 'north'}).reason
  spRs = applyReasonAssert(spRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Cairn', object: 'Dune', prop: 'west'}).reason
  const qSp = readVisitorMessage('What is the relation of Dune to Beacon?', reader)
  const wmSp = await buildWorkingMemory({
    sessionState: {...createEmptySessionState(), reasonState: spRs},
    partReading: qSp.parts[0],
    kb,
    enableDeduction: true
  })
  assert.equal(wmSp.conclusions[0]?.answer, 'southeast of')
})

test('Step 3: Variant 2 (--arg-conditioning successive --contrastive-margin 0.15) achieves 100% Float32 PyTorch <-> JS <-> WASM parity', async () => {
  const {config, wasmBytes} = await getEnv()
  const tmpDir = resolve(ROOT, 'runs/_test_v2_parity')
  rmSync(tmpDir, {recursive: true, force: true})
  mkdirSync(tmpDir, {recursive: true})

  const sampleConvs = [
    {
      id: 'v2p-1',
      turns: [
        {
          say: 'Squad Alder has 14 people, and Squad Birch has 9 people.',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: '14 people', role: 'Squad Alder'}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: '9 people', role: 'Squad Birch'}}
          ]
        },
        {
          say: 'How many more people are in Squad Alder than in Squad Birch?',
          calls: [
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: 'Squad Alder'}},
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: 'Squad Birch'}},
            {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: '@v1', b: '@v2'}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
          ]
        }
      ]
    }
  ]

  const shardsDir = join(tmpDir, 'shards')
  const packed = await packConversationsToBinaryShards(sampleConvs, {
    outDir: shardsDir,
    numWorkers: 1,
    chunkerPath: CHUNKER_PATH,
    wasmPath: WASM_PATH,
    csPath: CS_PATH,
    catalogDir: CATALOG_DIR
  })
  writeFileSync(join(shardsDir, 'manifest.json'), JSON.stringify({shards: packed.shards}, null, 2))
  const holdoutDir = join(shardsDir, 'holdout')
  const hPacked = await packConversationsToBinaryShards(sampleConvs, {
    outDir: holdoutDir,
    numWorkers: 1,
    existingVocab: packed.vocab,
    chunkerPath: CHUNKER_PATH,
    wasmPath: WASM_PATH,
    csPath: CS_PATH,
    catalogDir: CATALOG_DIR
  })
  writeFileSync(join(holdoutDir, 'manifest.json'), JSON.stringify({shards: hPacked.shards}, null, 2))
  writeFileSync(join(holdoutDir, 'validation-conversations.jsonl'), sampleConvs.map(c => JSON.stringify(c)).join('\n') + '\n')

  const zipPath = join(tmpDir, 'v2.zip')
  const predsPath = join(tmpDir, 'preds.json')
  const pyBin = existsSync(resolve( process.env.HOME, 'nlp-venv/bin/python'))
    ? resolve(process.env.HOME, 'nlp-venv/bin/python')
    : 'python3'

  execFileSync(
    pyBin,
    [
      resolve(ROOT, 'training/fit_vsallm.py'),
      '--shards-dir', shardsDir,
      '--out', zipPath,
      '--epochs', '3',
      '--batch-size', '8',
      '--device', 'cpu',
      '--arg-conditioning', 'successive',
      '--contrastive-margin', '0.15',
      '--dump-val-preds', predsPath
    ],
    {encoding: 'utf8'}
  )

  const {verifyPyJsParity} = await import('../scripts/verify-py-js-parity.mjs')
  const rep = await verifyPyJsParity({
    shardsDir,
    archivePath: zipPath,
    pyPredsPath: predsPath,
    chunkerPath: CHUNKER_PATH,
    wasmPath: WASM_PATH,
    csPath: CS_PATH,
    catalogDir: CATALOG_DIR,
    minFloat32Agreement: 1.0,
    numWorkers: 1
  })
  assert.equal(rep.float32FullDecisionAgreement, 1.0)
  assert.equal(rep.jsFloat32VsWasmAgreement, 1.0)

  const buf = readFileSync(zipPath)
  const mod = await createVsaModel({
    archiveBytes: buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
    wasmBytes,
    config
  })
  assert.equal(mod.manifest.argConditioning, 'successive')
  rmSync(tmpDir, {recursive: true, force: true})
})
