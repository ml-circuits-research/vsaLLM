// Parallelized End-to-End Python-vs-JavaScript Float32 & WASM Decision Parity Verifier for jsMiniBrain
// (`scripts/verify-jsminibrain-parity.mjs`) — jsMiniBrain.md §5 & Gate 3.
//
// Parallelized across `node:worker_threads` (12 CPU lanes) with deterministic episode-index sorting:
// Replays 100% of `holdout/validation-episodes.jsonl` through `src/jsminibrain/loop.mjs` + `src/vsa/network.mjs`
// (`createVsaModel` pure Float32 JS AND browser `kernels.wasm`) with `--arg-conditioning successive`
// and compares every single decision (`op` + conditioned `args`) against `training/fit_vsallm.py`!

import assert from 'node:assert/strict'
import {existsSync, readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads'
import {resolveSopworldsRoot} from './workspace-root.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/jsminibrain/reading.mjs'
import {createCodeKnowledgeBase} from '../src/jsminibrain/kb-code.mjs'
import {
  buildJsMiniBrainWorkingMemory,
  encodeTurnStateForDecision,
  executeJsMiniBrainTool,
  appendJsStepResultWires
} from '../src/jsminibrain/loop.mjs'
import {prepareInitialStateForEpisode} from '../training/replay-jsminibrain.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

function extractRawDecisionIndices(config, enc, dec) {
  if (dec.stop) return {op: 0, args: []}
  if (dec.missingSlot) return {op: config.ops.indexOf(dec.missingSlot.type), args: []}
  const op = config.ops.indexOf(dec.call.type)
  const slots = config.slots[op] ?? []
  const args = slots.map(k => {
    const h = dec.call.args?.[k]
    return h === undefined ? -1 : enc.handles.indexOf(h)
  })
  return {op, args}
}

async function evaluateSliceInProcess({
  items,
  archivePath,
  chunkerPath,
  wasmPath,
  kJsCatalogPath
}) {
  const config = await compileJsMiniBrainMenu()
  const archiveBuf = readFileSync(archivePath)
  const ab = archiveBuf.buffer.slice(archiveBuf.byteOffset, archiveBuf.byteOffset + archiveBuf.byteLength)
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null

  const jsModelF32 = await createVsaModel({archiveBytes: ab, wasmBytes: null, config})
  const jsModelWasm = wasmBytes ? await createVsaModel({archiveBytes: ab, wasmBytes, config}) : null
  assert.equal(jsModelF32.mode, 'jsMiniBrain')
  assert.equal(jsModelF32.manifest.argConditioning, 'successive')

  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes})
  const codeKb = createCodeKnowledgeBase({sopText: readFileSync(kJsCatalogPath, 'utf8')})

  const jsPredsF32 = []
  const jsPredsWasm = []

  for (const {epIdx, epRec} of items) {
    const prep = await prepareInitialStateForEpisode(epRec, {reader})
    assert(prep.ok, `Failed setup on validation episode ${epRec.id}: ${prep.reason}`)

    let currentState = prep.state
    const reading = prep.reading
    const wm = await buildJsMiniBrainWorkingMemory({
      sessionState: currentState,
      reading,
      codeKb,
      enableDeduction: true
    })
    const encoded = encodeTurnStateForDecision(config, currentState, reading, wm)

    const stepperF32 = jsModelF32.begin({inputWires: encoded.allVisibleWires, workingMemory: wm})
    const stepperWasm = jsModelWasm
      ? jsModelWasm.begin({inputWires: encoded.allVisibleWires, workingMemory: wm})
      : null

    const calls = epRec.supervisedCalls ?? epRec.calls ?? []
    for (let sIdx = 0; sIdx <= calls.length; sIdx++) {
      const stepPos = encoded.enc.features.length - 1
      const decF32 = stepperF32(encoded.enc)
      const rawF32 = extractRawDecisionIndices(config, encoded.enc, decF32)
      jsPredsF32.push({ep: epIdx, stepPos, op: rawF32.op, args: rawF32.args})

      if (stepperWasm) {
        const decW = stepperWasm(encoded.enc)
        const rawW = extractRawDecisionIndices(config, encoded.enc, decW)
        jsPredsWasm.push({ep: epIdx, stepPos, op: rawW.op, args: rawW.args})
      }

      if (sIdx === calls.length) break
      const goldCall = calls[sIdx]
      const knownCircuitIds = new Set(encoded.enc.handles.filter(Boolean))
      const execRes = await executeJsMiniBrainTool(goldCall, {
        stepNumber: sIdx + 1,
        sessionState: currentState,
        reading,
        workingMemory: wm,
        codeKb,
        knownCircuitIds
      })
      currentState = execRes.nextSessionState
      appendJsStepResultWires(encoded, execRes.wires)
    }
  }

  return {jsPredsF32, jsPredsWasm}
}

if (!isMainThread && workerData?.isJsMiniBrainParityWorker) {
  const out = await evaluateSliceInProcess(workerData)
  parentPort.postMessage(out)
  process.exit(0)
}

export async function verifyJsMiniBrainParity({
  shardsDir = resolve(ROOT, 'runs/pack-jsminibrain-v1'),
  archivePath = resolve(ROOT, 'runs/fits/jsminibrain-v1-soup.zip'),
  pyPredsPath = resolve(ROOT, 'runs/fits/jsminibrain-v1-soup-val-preds.json'),
  chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'),
  wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm'),
  kJsCatalogPath = resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'),
  minFloat32Agreement = 0.999,
  maxEpisodes = 0,
  numWorkers = 12
} = {}) {
  const t0 = performance.now()
  assert(existsSync(archivePath), `Missing jsMiniBrain archive at ${archivePath}`)
  assert(existsSync(pyPredsPath), `Missing Python validation predictions at ${pyPredsPath}`)
  const valJsonlPath = join(shardsDir, 'holdout/validation-episodes.jsonl')
  assert(existsSync(valJsonlPath), `Missing validation-episodes.jsonl at ${valJsonlPath}`)

  const pyPayload = JSON.parse(readFileSync(pyPredsPath, 'utf8'))
  const pyArchivePreds = pyPayload.archiveFloat32Preds
  const pyPreQuantPreds = pyPayload.preQuantFloat32Preds

  const allValEpisodes = readFileSync(valJsonlPath, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))
  const valEpisodes = maxEpisodes > 0 ? allValEpisodes.slice(0, maxEpisodes) : allValEpisodes
  const indexedItems = valEpisodes.map((epRec, epIdx) => ({epIdx, epRec}))

  let jsPredsF32 = []
  let jsPredsWasm = []

  const activeWorkers = maxEpisodes > 0 && maxEpisodes <= 16 ? 1 : Math.max(1, Math.min(numWorkers, indexedItems.length))
  if (activeWorkers === 1) {
    const out = await evaluateSliceInProcess({
      items: indexedItems,
      archivePath,
      chunkerPath,
      wasmPath,
      kJsCatalogPath
    })
    jsPredsF32 = out.jsPredsF32
    jsPredsWasm = out.jsPredsWasm
  } else {
    const workerPromises = []
    for (let w = 0; w < activeWorkers; w++) {
      const slice = indexedItems.filter((_, idx) => idx % activeWorkers === w)
      if (!slice.length) continue
      workerPromises.push(
        new Promise((res, rej) => {
          const worker = new Worker(new URL(import.meta.url), {
            workerData: {
              isJsMiniBrainParityWorker: true,
              items: slice,
              archivePath,
              chunkerPath,
              wasmPath,
              kJsCatalogPath
            }
          })
          worker.on('message', res)
          worker.on('error', rej)
          worker.on('exit', code => {
            if (code !== 0) rej(new Error(`Parity worker ${w} exited with code ${code}`))
          })
        })
      )
    }
    const outs = await Promise.all(workerPromises)
    const sortByEpStep = (a, b) => a.ep - b.ep || a.stepPos - b.stepPos
    jsPredsF32 = outs.flatMap(o => o.jsPredsF32).sort(sortByEpStep)
    jsPredsWasm = outs.flatMap(o => o.jsPredsWasm).sort(sortByEpStep)
  }

  const expectedPySlice = maxEpisodes > 0 ? pyArchivePreds.slice(0, jsPredsF32.length) : pyArchivePreds
  assert.equal(
    jsPredsF32.length,
    expectedPySlice.length,
    `Decision count mismatch: JS ${jsPredsF32.length} vs Python ${expectedPySlice.length}`
  )

  let f32OpMatches = 0
  let f32FullMatches = 0
  let int8OpMatches = 0
  let int8FullMatches = 0
  let wasmFullMatches = 0
  const sampleDisagreements = []
  const sameArgs = (a, b) => a.length === b.length && a.every((v, i) => v === b[i])

  for (let i = 0; i < jsPredsF32.length; i++) {
    const jsP = jsPredsF32[i]
    const pyP = expectedPySlice[i]
    assert.equal(jsP.ep, pyP.ep, `Episode index mismatch at ${i}: JS ${jsP.ep} vs Py ${pyP.ep}`)
    assert.equal(jsP.stepPos, pyP.stepPos, `stepPos mismatch at ${i}: JS ${jsP.stepPos} vs Py ${pyP.stepPos}`)

    if (jsP.op === pyP.op) {
      f32OpMatches++
      if (sameArgs(jsP.args, pyP.args)) f32FullMatches++
      else if (sampleDisagreements.length < 5) sampleDisagreements.push({index: i, kind: 'arg', jsP, pyP})
    } else if (sampleDisagreements.length < 5) {
      sampleDisagreements.push({index: i, kind: 'op', jsP, pyP})
    }

    if (pyPreQuantPreds) {
      const preP = pyPreQuantPreds[i]
      if (jsP.op === preP.op) {
        int8OpMatches++
        if (sameArgs(jsP.args, preP.args)) int8FullMatches++
      }
    }

    if (jsPredsWasm.length === jsPredsF32.length) {
      const wP = jsPredsWasm[i]
      if (jsP.op === wP.op && sameArgs(jsP.args, wP.args)) wasmFullMatches++
    }
  }

  const total = Math.max(1, jsPredsF32.length)
  const float32OpAgreement = Number((f32OpMatches / total).toFixed(6))
  const float32FullDecisionAgreement = Number((f32FullMatches / total).toFixed(6))
  const int8VsPreQuantOpAgreement = pyPreQuantPreds
    ? Number((int8OpMatches / total).toFixed(6))
    : null
  const int8VsPreQuantDecisionAgreement = pyPreQuantPreds
    ? Number((int8FullMatches / total).toFixed(6))
    : null
  const jsFloat32VsWasmAgreement = jsPredsWasm.length
    ? Number((wasmFullMatches / total).toFixed(6))
    : null

  assert(
    float32FullDecisionAgreement >= minFloat32Agreement,
    `Python-vs-JS Float32 decision agreement ${float32FullDecisionAgreement} < ${minFloat32Agreement}: ${JSON.stringify(sampleDisagreements)}`
  )

  return {
    archivePath,
    episodesCompared: valEpisodes.length,
    decisionsCompared: jsPredsF32.length,
    wallSeconds: Number(((performance.now() - t0) / 1000).toFixed(2)),
    float32OpAgreement,
    float32FullDecisionAgreement,
    int8VsPreQuantOpAgreement,
    int8VsPreQuantDecisionAgreement,
    jsFloat32VsWasmAgreement,
    sampleDisagreements
  }
}

if (isMainThread && import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (f, d) => {
    const i = args.indexOf(f)
    return i >= 0 ? args[i + 1] : d
  }
  const rep = await verifyJsMiniBrainParity({
    shardsDir: resolve(opt('--shards-dir', resolve(ROOT, 'runs/pack-jsminibrain-v1'))),
    archivePath: resolve(opt('--archive', resolve(ROOT, 'runs/fits/jsminibrain-v1-soup.zip'))),
    pyPredsPath: resolve(opt('--py-preds', resolve(ROOT, 'runs/fits/jsminibrain-v1-soup-val-preds.json'))),
    minFloat32Agreement: Number(opt('--min-agree', '0.999')),
    numWorkers: Number(opt('--workers', '12'))
  })
  const outPath = opt('--out', null)
  if (outPath) writeFileSync(resolve(outPath), JSON.stringify(rep, null, 2) + '\n')
  console.log(JSON.stringify(rep, null, 2))
}
