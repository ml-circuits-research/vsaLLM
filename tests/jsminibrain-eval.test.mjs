// Automated Tests for `jsMiniBrain` End-to-End Free-Run Evaluation, Full-Fit Float32/WASM Parity,
// and Standalone Web Bundle Dry-Run Staging (`tests/jsminibrain-eval.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync, rmSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {resolveSharedSyntaxAssetPaths} from '../scripts/workspace-root.mjs'
import {scoreExportedJsOffline, evaluateSingleArchive} from '../eval/evaluate-jsminibrain.mjs'
import {stageJsMiniBrainWebBundle} from '../scripts/stage-web-jsminibrain.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {openSyntaxReader} from '../src/jsminibrain/reading.mjs'
import {createCodeKnowledgeBase} from '../src/jsminibrain/kb-code.mjs'
import {createEmptyProgramGraph, applyProgramEdit} from '../src/jsminibrain/ir.mjs'
import {runNativeExportOnInput} from '../src/jsminibrain/runner.mjs'
import {unpack} from '../src/vsa/index.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SYNTAX_ASSETS = resolveSharedSyntaxAssetPaths(import.meta.dirname)

test('scoreExportedJsOffline enforces exact output equality, input immutability, and step budget', () => {
  const tests = [
    {inputs: [[3, 1, 4, 2]], output: [1, 2, 3, 4]},
    {inputs: [[9]], output: [9]}
  ]

  const pureOk = scoreExportedJsOffline(
    'export function solve(xs) { return [...xs].sort((a, b) => a - b); }',
    tests
  )
  assert.equal(pureOk.runnable, true)
  assert.equal(pureOk.mutated, false)
  assert.equal(pureOk.passedAll, true)
  assert.equal(pureOk.passedCount, 2)

  // In-place `.sort()` mutates caller array -> must NOT pass!
  const mutating = scoreExportedJsOffline(
    'export function solve(xs) { return xs.sort((a, b) => a - b); }',
    tests
  )
  assert.equal(mutating.mutated, true)
  assert.equal(mutating.passedAll, false)

  const empty = scoreExportedJsOffline('', tests)
  assert.equal(empty.runnable, false)
  assert.equal(empty.passedAll, false)
})

test('Infinite self-recursion, exponential branching recursion, and infinite loops terminate cleanly in < 50 ms', () => {
  // 1. Build a ProgramGraph with exponential branching recursion (`solve(n) = solve(n - 1) + solve(n - 1)` on `n = 100`, 2^100 calls!)
  let prog = createEmptyProgramGraph({exportName: 'solve'})
  for (const call of [
    {type: 'tool.js-fn-def', args: {kind: 'fnkind.entry', returnType: 'type.num'}},
    {type: 'tool.js-param-add', args: {fn: 'fn.1', ptype: 'type.num'}},
    {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.cmp_lte', a: 'var.1', b: 'const.0', c: 'arg.none'}},
    {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.arith_sub', a: 'var.1', b: 'const.1', c: 'arg.none'}},
    {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.call', a: 'fn.1', b: 'node.2', c: 'arg.none'}},
    {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.call', a: 'fn.1', b: 'node.2', c: 'arg.none'}},
    {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.arith_add', a: 'node.3', b: 'node.4', c: 'arg.none'}},
    {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.branch_if', a: 'node.1', b: 'const.1', c: 'node.5'}},
    {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.return', a: 'node.6', b: 'arg.none', c: 'arg.none'}}
  ]) {
    const r = applyProgramEdit(prog, call)
    assert.equal(r.ok, true)
    prog = r.prog
  }

  const t0 = performance.now()
  const runGraphRes = runNativeExportOnInput(prog, [100], {maxSteps: 4000, maxTimeMs: 40})
  const elapsedGraphMs = performance.now() - t0
  assert.equal(runGraphRes.status, 'interrupted')
  assert(elapsedGraphMs < 50, `Expected exponential recursive ProgramGraph interruption < 50ms, took ${elapsedGraphMs.toFixed(2)}ms`)

  const t1 = performance.now()
  const scoreGraph = scoreExportedJsOffline(prog, [{inputs: [100], output: 0}], {maxSteps: 4000, maxTimeMs: 40})
  const elapsedScoreGraphMs = performance.now() - t1
  assert.equal(scoreGraph.interrupted, true)
  assert.equal(scoreGraph.passedAll, false)
  assert(elapsedScoreGraphMs < 50, `Expected scoreExportedJsOffline(prog) < 50ms, took ${elapsedScoreGraphMs.toFixed(2)}ms`)

  // 2. Also verify raw uninstrumented JS strings passed directly to `scoreExportedJsOffline` terminate cleanly in < 50 ms!
  const t2 = performance.now()
  const scoreRawExpRec = scoreExportedJsOffline(
    'export function solve(n) { return n <= 0 ? 1 : solve(n - 1) + solve(n - 1); }',
    [{inputs: [100], output: 0}],
    {maxSteps: 4000, maxTimeMs: 40}
  )
  const elapsedRawRecMs = performance.now() - t2
  assert.equal(scoreRawExpRec.interrupted, true)
  assert.equal(scoreRawExpRec.passedAll, false)
  assert(elapsedRawRecMs < 50, `Expected raw exponential recursion < 50ms, took ${elapsedRawRecMs.toFixed(2)}ms`)

  const t3 = performance.now()
  const scoreRawLoop = scoreExportedJsOffline(
    'export function solve(n) { while (true) { n = n + 1; } return n; }',
    [{inputs: [1], output: 1}],
    {maxSteps: 4000, maxTimeMs: 40}
  )
  const elapsedRawLoopMs = performance.now() - t3
  assert.equal(scoreRawLoop.interrupted, true)
  assert.equal(scoreRawLoop.passedAll, false)
  assert(elapsedRawLoopMs < 50, `Expected raw infinite loop < 50ms, took ${elapsedRawLoopMs.toFixed(2)}ms`)
})

test('stageJsMiniBrainWebBundle stages standalone bundle without Node-only modules or external archives', async () => {
  const tmpTarget = resolve(ROOT, 'runs/staged-web/test-jsminibrain-stage')
  const v2Archive =
    [
      resolve(ROOT, 'runs/fits/jsminibrain-v2-soup.zip'),
      resolve(ROOT, 'runs/fits/jsminibrain-v2-trial30.zip')
    ].find(p => existsSync(p)) ?? null
  try {
    const {targetDir, manifest} = await stageJsMiniBrainWebBundle({
      targetDir: tmpTarget,
      policyArchivePath: v2Archive
    })
    assert.equal(manifest.application, 'jsMiniBrain')
    assert.equal(manifest.contractVersion, 'jsMiniBrain-v2')
    assert(existsSync(join(targetDir, 'index.html')))
    assert(existsSync(join(targetDir, 'worker.mjs')))
    assert(existsSync(join(targetDir, 'standalone-runner-worker.mjs')))
    assert(existsSync(join(targetDir, 'app.mjs')))
    assert(existsSync(join(targetDir, 'assets/jsminibrain.zip')))
    assert(existsSync(join(targetDir, 'assets/chunker-i8.sc.gz')))
    assert(existsSync(join(targetDir, 'src/jsminibrain/schemas/k-js/catalog.sop')))
    assert(!existsSync(join(targetDir, 'src/kb/catalog-node.mjs')))
    if (v2Archive) {
      assert.equal(manifest.policyUntrained, false)
    }
  } finally {
    rmSync(tmpTarget, {recursive: true, force: true})
  }
})

test('Full-fit jsminibrain-v1 Float32/WASM parity and free-run evaluation report invariants', async t => {
  const soupParityPath = resolve(ROOT, 'runs/jsminibrain-v1-soup-parity.json')
  const lastParityPath = resolve(ROOT, 'runs/jsminibrain-v1-last-parity.json')
  const evalReportPath = resolve(ROOT, 'runs/jsminibrain-v1-eval-report.json')
  const soupArchivePath = resolve(ROOT, 'runs/fits/jsminibrain-v1-soup.zip')

  if (!existsSync(soupParityPath) || !existsSync(evalReportPath) || !existsSync(soupArchivePath)) {
    t.skip('Full-fit jsminibrain-v1 artifacts not present in runs/')
    return
  }

  const soupParity = JSON.parse(readFileSync(soupParityPath, 'utf8'))
  assert.equal(soupParity.float32OpAgreement, 1.0)
  assert.equal(soupParity.float32FullDecisionAgreement, 1.0)
  assert.equal(soupParity.jsFloat32VsWasmAgreement, 1.0)
  assert.equal(soupParity.decisionsCompared, 1593)

  if (existsSync(lastParityPath)) {
    const lastParity = JSON.parse(readFileSync(lastParityPath, 'utf8'))
    assert.equal(lastParity.float32OpAgreement, 1.0)
    assert.equal(lastParity.float32FullDecisionAgreement, 1.0)
    assert.equal(lastParity.jsFloat32VsWasmAgreement, 1.0)
    assert.equal(lastParity.decisionsCompared, 1593)
  }

  const evalRep = JSON.parse(readFileSync(evalReportPath, 'utf8'))
  assert.equal(evalRep.leakVerification.sealedMbppTest11To510Touched, 0)
  assert.equal(evalRep.leakVerification.multiPlEUsedInTrainingOrKb, false)
  assert.equal(evalRep.leakVerification.checkBatchTrainVsDev, 'ok')
  assert.equal(evalRep.leakVerification.trainDevProblemBody5GramOverlaps, 0)

  for (const name of ['best', 'last', 'soup']) {
    const ckpt = evalRep.checkpoints[name]
    assert(ckpt, `Expected checkpoint ${name} in evaluation report`)
    assert.equal(ckpt.byDataset.mbppDev.assignedTotal, 74)
    assert.equal(ckpt.byDataset.mbppDev.implementedTotal, 34)
    assert.equal(ckpt.byDataset.mbppDev.featureNotImplemented, 40)
    assert.equal(ckpt.byDataset.appsIntroDev.implementedTotal, 23)
    assert.equal(ckpt.overall.implementedTasksTotal, 57)
    assert.equal(ckpt.overall.assignedTasksTotal, 97)
    assert.equal(ckpt.overall.previewNativeDisagreements, 0)
    assert.equal(ckpt.heldOutRepairSuite.episodesTotal, 58)
  }

  // Live 2-task free-run smoke test on soup archive when archive matches current menu contract
  const config = await compileJsMiniBrainMenu()
  const unpackedSoup = await unpack(readFileSync(soupArchivePath))
  const soupManifest = unpackedSoup.get('manifest.json') ?? {}
  if (soupManifest.dataset !== config.dataset) {
    return
  }
  const corpus = JSON.parse(readFileSync(resolve(ROOT, 'runs/jsminibrain-verified-corpus.json'), 'utf8'))
  const chunkerPath = SYNTAX_ASSETS.chunkerPath
  const wasmPath = SYNTAX_ASSETS.wasmPath
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes})
  const codeKb = createCodeKnowledgeBase({
    sopText: readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')
  })

  const smoke = await evaluateSingleArchive({
    label: 'soup-smoke',
    archivePath: soupArchivePath,
    config,
    reader,
    codeKb,
    wasmBytes,
    devTasks: corpus.devTasks.slice(0, 2),
    mbppDevUnimplementedCount: 0,
    devRepairEpisodes: []
  })
  assert.equal(smoke.overall.implementedTasksTotal, 2)
  assert.equal(smoke.overall.previewNativeDisagreements, 0)
})
