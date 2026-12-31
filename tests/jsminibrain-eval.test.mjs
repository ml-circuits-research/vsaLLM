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
import {mulberry32, sampleTopKSoftmax} from '../src/vsa/calls.mjs'
import {createEmptyJsSessionState, runJsMiniBrainTurn} from '../src/jsminibrain/loop.mjs'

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

test('Full-fit jsminibrain-v2 parity (2283/2283), evaluation report, canonical train.jsonl.gz, and staged web self-repair + standalone worker', async t => {
  const lastParityPath = resolve(ROOT, 'runs/jsminibrain-v2-last-parity.json')
  const evalV2Path = resolve(ROOT, 'runs/jsminibrain-v2-eval-report.json')
  if (!existsSync(lastParityPath) || !existsSync(evalV2Path)) {
    t.skip('Full-fit jsminibrain-v2 artifacts not present in runs/')
    return
  }

  const pRep = JSON.parse(readFileSync(lastParityPath, 'utf8'))
  assert.equal(pRep.episodesCompared, 151)
  assert.equal(pRep.decisionsCompared, 2283)
  assert.equal(pRep.float32OpAgreement, 1.0)
  assert.equal(pRep.float32FullDecisionAgreement, 1.0)
  assert.equal(pRep.jsFloat32VsWasmAgreement, 1.0)

  const eRep = JSON.parse(readFileSync(evalV2Path, 'utf8'))
  assert.equal(eRep.leakVerification.sealedMbppTest11To510Touched, 0)
  assert.equal(eRep.leakVerification.multiPlEUsedInTrainingOrKb, false)
  assert.equal(eRep.leakVerification.checkBatchTrainVsDev, 'ok')
  assert.equal(eRep.leakVerification.checkBatchTrainVsSealedMbppTest, 'ok')
  assert.equal(eRep.leakVerification.checkBatchTrainVsWebmeet, 'ok')

  for (const name of ['best', 'last', 'soup']) {
    const ckpt = eRep.checkpoints[name]
    assert(ckpt, `Expected ${name} in v2 eval report`)
    assert.equal(ckpt.overall.assignedTasksTotal, 97)
    assert.equal(ckpt.overall.implementedTasksTotal, 68)
    assert.equal(ckpt.byDataset.mbppDev.implementedTotal, 45)
    assert.equal(ckpt.byDataset.appsIntroDev.implementedTotal, 23)
    assert.equal(ckpt.overall.previewNativeDisagreements, 0)
    assert.equal(ckpt.overall.readableJsDisagreements, 0)
    assert.equal(ckpt.heldOutRepairSuite.episodesTotal, 70)
    assert.equal(ckpt.heldOutRepairSuite.ranChecksFirstCount, 70)
    assert(ckpt.heldOutRepairSuite.repairedAndSubmittedPassAllTestsCount >= 58)
  }

  // Verify staged web bundle (`runs/staged-web/jsMiniBrain`) runs genuine VSA self-repair AND executes clean JS in standalone worker!
  const stagedDir = resolve(ROOT, 'runs/staged-web/jsMiniBrain')
  if (existsSync(join(stagedDir, 'assets/jsminibrain.zip'))) {
    const {createVsaModel} = await import('../src/vsa/network.mjs')
    const {createJsMiniBrainSession, executeJsMiniBrainTool} = await import('../src/jsminibrain/loop.mjs')
    const {readProgrammingRequest} = await import('../src/jsminibrain/reading.mjs')
    const {registerReadingLiterals} = await import('../src/jsminibrain/ir.mjs')
    const vm = await import('node:vm')

    const config = await compileJsMiniBrainMenu()
    const rawZip = readFileSync(join(stagedDir, 'assets/jsminibrain.zip'))
    const wasmBytes = readFileSync(join(stagedDir, 'assets/kernels.wasm'))
    const chunkerBytes = readFileSync(join(stagedDir, 'assets/chunker-i8.sc.gz'))
    const policy = await createVsaModel({
      archiveBytes: rawZip.buffer.slice(rawZip.byteOffset, rawZip.byteOffset + rawZip.byteLength),
      wasmBytes,
      config
    })
    assert.equal(policy.untrained, false)
    const reader = await openSyntaxReader(chunkerBytes, {wasm: wasmBytes})
    const codeKb = createCodeKnowledgeBase({
      sopText: readFileSync(join(stagedDir, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')
    })
    const session = createJsMiniBrainSession({policy, reader, codeKb, config, enableDeduction: true})

    // Seed buggy sort-direction draft (`op.order_asc` instead of `op.order_desc`)
    const prompt =
      'Check the current program against the examples and repair the sort direction so it returns the second largest distinct number.'
    const examples = [
      {inputs: [[4, 9, 2, 9, 7]], output: 7},
      {inputs: [[10, 20, 30]], output: 20}
    ]
    const reading = readProgrammingRequest(prompt, reader, {examples})
    let st = session.getState()
    st.examples = examples
    st.program = registerReadingLiterals(st.program, reading)
    st.program.exportName = 'secondLargest'
    const known = new Set(reading.wires.map(w => w.id))
    let sn = 0
    for (const call of [
      {type: 'tool.js-fn-def', args: {kind: 'fnkind.entry', returnType: 'type.any'}},
      {type: 'tool.js-param-add', args: {fn: 'fn.1', hint: 'arg.none', ptype: 'type.list'}},
      {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.group_unique', a: 'var.1', b: 'arg.none', c: 'arg.none'}},
      {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.order_asc', a: 'node.1', b: 'arg.none', c: 'arg.none'}},
      {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.select_at', a: 'node.2', b: 'const.1', c: 'const.null'}},
      {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.return', a: 'node.3', b: 'arg.none', c: 'arg.none'}}
    ]) {
      const out = await executeJsMiniBrainTool(call, {
        stepNumber: ++sn,
        sessionState: st,
        reading,
        workingMemory: {activeExamples: examples},
        codeKb,
        knownCircuitIds: known
      })
      st = out.nextSessionState
    }
    session.setState(st)

    const turn = await session.send(prompt, {examples})
    const cleanJs = turn.exchange.finalCode
    assert(!cleanJs.includes('_m'), 'Expected zero _m memo table in clean exported JS')
    assert(!cleanJs.includes('_h_'), 'Expected zero _h_ thunk wrapper in clean exported JS')

    // Execute the repaired clean JS inside staged `standalone-runner-worker.mjs`!
    const workerSrc = readFileSync(join(stagedDir, 'standalone-runner-worker.mjs'), 'utf8')
    let handler = null
    const msgs = []
    const ctx = vm.createContext({
      self: {
        addEventListener(ev, fn) {
          if (ev === 'message') handler = fn
        },
        postMessage(m) {
          msgs.push(m)
        }
      },
      performance,
      Object,
      Array,
      Number,
      BigInt,
      Math,
      String,
      Boolean,
      JSON,
      RegExp,
      Error,
      TypeError,
      RangeError,
      Function
    })
    vm.runInContext(workerSrc, ctx)
    handler({
      data: {
        runId: 99,
        code: cleanJs,
        entryName: 'secondLargest',
        tests: [
          ...examples,
          {inputs: [[6, 6]], output: null}
        ]
      }
    })
    assert.equal(msgs[0]?.ok, true)
    assert.equal(msgs[0]?.passedCount, 3)
    assert.equal(msgs[0]?.failedCount, 0)
  }
})

test('Policy-sampled Best-of-K keeps greedy parity at K=1, is deterministic with seed at K=4, and only scores visible examples', async () => {
  // 1. PRNG & Top-K Softmax deterministic behavior
  const r1 = mulberry32(42)
  const r2 = mulberry32(42)
  assert.deepEqual([r1(), r1(), r1()], [r2(), r2(), r2()])

  const entries = [
    {index: 10, score: 0.9},
    {index: 20, score: 0.8},
    {index: 30, score: 0.7},
    {index: 40, score: -0.5}
  ]
  assert.equal(sampleTopKSoftmax(entries, 0, 4, r1), 10)
  assert.equal(sampleTopKSoftmax(entries, 0.2, 4, null), 10)

  const seenA = []
  const seenB = []
  const rngA = mulberry32(999)
  const rngB = mulberry32(999)
  for (let i = 0; i < 20; i++) {
    seenA.push(sampleTopKSoftmax(entries, 0.25, 3, rngA))
    seenB.push(sampleTopKSoftmax(entries, 0.25, 3, rngB))
  }
  assert.deepEqual(seenA, seenB)
  assert(seenA.every(idx => idx !== 40), 'topK=3 must exclude lowest-scoring 4th entry')

  // 2. End-to-end Best-of-K on a mock policy verifying greedy K=1 parity, K=4 determinism, and visible-only scoring
  const config = await compileJsMiniBrainMenu()
  const reader = await openSyntaxReader(readFileSync(SYNTAX_ASSETS.chunkerPath), {
    wasm: existsSync(SYNTAX_ASSETS.wasmPath) ? readFileSync(SYNTAX_ASSETS.wasmPath) : null
  })
  const codeKb = createCodeKnowledgeBase({
    sopText: readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')
  })

  const samplingCalls = []
  const makeMockPolicy = () => ({
    mode: 'jsMiniBrain',
    manifest: {argConditioning: 'successive'},
    untrained: false,
    begin(meta) {
      samplingCalls.push(Boolean(meta?.sampling && meta.sampling.temperature > 0))
      const plan = [
        {type: 'tool.js-fn-def', args: {kind: 'fnkind.entry', returnType: 'type.num'}},
        {type: 'tool.js-param-add', args: {fn: 'fn.1', ptype: 'type.num'}},
        {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.arith_add', a: 'var.1', b: 'var.1', c: 'arg.none'}},
        {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.return', a: 'node.1', b: 'arg.none', c: 'arg.none'}}
      ]
      let i = 0
      return () => {
        if (i < plan.length) return {call: plan[i++], stop: false, metrics: null, latencyMs: 0.1}
        return {call: null, stop: true, metrics: null, latencyMs: 0.1}
      }
    }
  })

  const visExamples = [{inputs: [2], output: 4}, {inputs: [5], output: 10}]
  const greedyRes = await runJsMiniBrainTurn({
    text: 'Double the number n.',
    examples: visExamples,
    sessionState: createEmptyJsSessionState({exportName: 'solve'}),
    policy: makeMockPolicy(),
    reader,
    codeKb,
    config,
    numCandidates: 1,
    maxRepairRounds: 0
  })
  assert.equal(greedyRes.exchange.searchStats, undefined, 'K=1, R=0 must preserve exact single-pass greedy path')
  assert.deepEqual(samplingCalls, [false])

  samplingCalls.length = 0
  const bestOf4Res = await runJsMiniBrainTurn({
    text: 'Double the number n.',
    examples: visExamples,
    sessionState: createEmptyJsSessionState({exportName: 'solve'}),
    policy: makeMockPolicy(),
    reader,
    codeKb,
    config,
    numCandidates: 4,
    maxRepairRounds: 2,
    samplingConfig: {seed: 2026}
  })
  assert.equal(bestOf4Res.exchange.searchStats.numCandidates, 4)
  assert.equal(bestOf4Res.exchange.searchStats.candidatesEvaluated, 1, 'Should exit early when greedy passes all visible examples')
  assert.equal(bestOf4Res.exchange.searchStats.repairRoundsUsed, 0)
  assert.equal(bestOf4Res.exchange.searchStats.visibleExamplesCount, 2)
  assert.equal(bestOf4Res.exchange.searchStats.bestVisibleStatus, 'all_passed')
  assert.deepEqual(samplingCalls, [false])

  // Failing visible example triggers all K=4 rollouts + R=2 repair rounds, never touching any hidden test object
  samplingCalls.length = 0
  const wrongExamples = [{inputs: [2], output: 999}]
  const failRes = await runJsMiniBrainTurn({
    text: 'Double the number n.',
    examples: wrongExamples,
    sessionState: createEmptyJsSessionState({exportName: 'solve'}),
    policy: makeMockPolicy(),
    reader,
    codeKb,
    config,
    numCandidates: 4,
    maxRepairRounds: 2,
    samplingConfig: {seed: 2026}
  })
  assert.equal(failRes.exchange.searchStats.candidatesEvaluated, 4)
  assert.equal(failRes.exchange.searchStats.repairRoundsUsed, 2)
  assert.equal(failRes.exchange.searchStats.bestVisibleStatus, 'failed')
  assert.deepEqual(samplingCalls, [false, true, true, true, false, true])
})
