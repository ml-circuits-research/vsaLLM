// Unit Tests for 6-Step Cognitive Repair Loop, Canonical Decomposition Replay, and Browser Staging
// (`tests/jsminibrain-loop-repair.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {openSyntaxReader, readProgrammingRequest} from '../src/jsminibrain/reading.mjs'
import {createEmptyProgramGraph, applyProgramEdit, registerReadingLiterals} from '../src/jsminibrain/ir.mjs'
import {
  verifyDecompositionReplay,
  generateSingleMutationRepairCases
} from '../src/jsminibrain/decompose.mjs'
import {
  createJsMiniBrainSession,
  createEmptyJsSessionState,
  buildJsMiniBrainWorkingMemory,
  encodeTurnStateForDecision,
  executeJsMiniBrainTool,
  appendJsStepResultWires
} from '../src/jsminibrain/loop.mjs'
import {buildBootstrapArchive, createVsaModel} from '../src/vsa/index.mjs'
import {stageJsMiniBrainWebBundle} from '../scripts/stage-web-jsminibrain.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')

test('6-step repair loop exposes real intermediate @obs.* and @mis.* wires after failing run-checks, then passes after repair', async () => {
  const config = await compileJsMiniBrainMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const sopCatalog = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')

  const examples = [
    {id: 'ex.1', origin: 'editor', inputs: [[4, 9, 2, 9, 7]], output: 7},
    {id: 'ex.2', origin: 'editor', inputs: [[6, 6]], output: null}
  ]
  const reading = readProgrammingRequest(
    'Return the second largest distinct number in a list, or null if fewer than two distinct numbers.',
    reader,
    {examples}
  )

  // Build passing graph, verify 100% decomposition replay equivalence, and generate single-mutation repair trajectories
  let prog = registerReadingLiterals(createEmptyProgramGraph({exportName: 'secondLargest'}), reading)
  for (const [type, args] of [
    ['tool.js-fn-def', {kind: 'fnkind.entry', returnType: 'type.any'}],
    ['tool.js-param-add', {fn: 'fn.1', ptype: 'type.list', hint: 'spec.in1'}],
    ['tool.js-node-add', {fn: 'fn.1', op: 'op.group_unique', a: 'var.1'}],
    ['tool.js-node-add', {fn: 'fn.1', op: 'op.order_desc', a: 'node.1'}],
    ['tool.js-node-add', {fn: 'fn.1', op: 'op.select_rank', a: 'node.2', b: 'const.2', c: 'const.null'}],
    ['tool.js-node-add', {fn: 'fn.1', op: 'op.return', a: 'node.3'}]
  ]) {
    const r = applyProgramEdit(prog, {type, args})
    assert(r.ok, r.reason)
    prog = r.prog
  }

  const replay = await verifyDecompositionReplay(prog, examples, {reading, config})
  assert.equal(replay.ok, true)
  assert.equal(replay.previewNativeParity, true)

  const repairs = await generateSingleMutationRepairCases(prog, examples, {reading, maxVariants: 2})
  assert(repairs.length >= 1, 'Expected at least 1 verified single-mutation repair trajectory')
  const orderRepair = repairs.find(r => r.mutationKind === 'replace-op')
  assert(orderRepair)

  // Step through `orderRepair.calls` inside the live circuit encoder to confirm `@obs.*` & `@mis.*` reach `enc`!
  let state = {
    ...createEmptyJsSessionState(),
    program: registerReadingLiterals(createEmptyProgramGraph(), reading),
    examples
  }
  const wm = await buildJsMiniBrainWorkingMemory({sessionState: state, reading})
  const encoded = encodeTurnStateForDecision(config, state, reading, wm)

  let sawFailedCheckWires = false
  let sawPassedCheckWires = false
  for (let i = 0; i < orderRepair.calls.length; i++) {
    const call = orderRepair.calls[i]
    const knownCircuitIds = new Set(encoded.enc.handles.filter(Boolean))
    const execRes = await executeJsMiniBrainTool(call, {
      stepNumber: i + 1,
      sessionState: state,
      reading,
      workingMemory: wm,
      knownCircuitIds
    })
    assert.notEqual(execRes.outcome.status, 'rejected')
    state = execRes.nextSessionState
    appendJsStepResultWires(encoded, execRes.wires)
    if (call.type === 'tool.js-run-checks' && execRes.outcome.checkStatus === 'failed') {
      assert(execRes.wires.some(w => w.type === 'js.trace'))
      assert(execRes.wires.some(w => w.type === 'js.mismatch'))
      sawFailedCheckWires = true
    }
    if (call.type === 'tool.js-run-checks' && execRes.outcome.checkStatus === 'all_passed') {
      sawPassedCheckWires = true
    }
  }
  assert(sawFailedCheckWires && sawPassedCheckWires)
  assert(state.submittedCode.includes('export function solve'))

  // Also smoke-test `createJsMiniBrainSession` end-to-end with standalone bootstrap archive
  const archiveBytes = await buildBootstrapArchive(config)
  const policy = await createVsaModel({archiveBytes, config})
  const session = createJsMiniBrainSession({policy, reader, sopText: sopCatalog, config})
  const assetRep = session.getAssetReport()
  assert.equal(assetRep.application, 'jsMiniBrain')
  assert.equal(assetRep.mode, 'jsMiniBrain')
  assert(assetRep.kbRecords >= 30)
})

test('stageJsMiniBrainWebBundle stages standalone browser bundle with ZERO vsaLLM or WebMeet archives', async () => {
  const {manifest} = await stageJsMiniBrainWebBundle()
  assert.equal(manifest.application, 'jsMiniBrain')
  assert(manifest.files['index.html'])
  assert(manifest.files['worker.mjs'])
  assert(manifest.files['app.mjs'])
  assert(manifest.files['assets/jsminibrain.zip'])
  assert(manifest.files['src/jsminibrain/schemas/k-js/catalog.sop'])
  assert(manifest.files['src/jsminibrain/schemas/js-ir/schema.sop'])
  assert(!manifest.files['assets/vsallm.zip'])
})
