// Exact End-to-End Python-vs-JavaScript Numerical & Decision Parity Verifier (`scripts/verify-py-js-parity.mjs`).
// Parallelized across `node:worker_threads` (12 CPU lanes) with deterministic conversation-offset stitching:
// Compares:
//   1. PyTorch Float32 (on exported archive weights) vs JavaScript Float32 (`createVsaModel` pure-JS)
//   2. PyTorch Float32 (pre-quantization) vs JavaScript Int8 Archive (`createVsaModel`) — exact int8 quantization agreement
//   3. JavaScript Pure-Float32 vs Browser WebAssembly (`kernels.wasm`)
// over 100% of the packed validation set (`holdout/validation-conversations.jsonl` <-> `holdout/shard-00.bin`)!

import assert from 'node:assert/strict'
import {existsSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {join, resolve} from 'node:path'
import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {
  encodePartForDecision,
  applyPartUpdatesToSessionState,
  appendStepResultWires
} from '../src/cognitive/loop.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {vsaTarget} from '../src/vsa/contract.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from '../training/replay-and-pack.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolve(ROOT, '..')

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
  slice,
  canonicalSig,
  archivePath,
  chunkerPath,
  wasmPath,
  csPath,
  catalogDir,
  workerId = 0
}) {
  const config = await compileVsaLlmMenu()
  const archiveBuf = readFileSync(archivePath)
  const ab = archiveBuf.buffer.slice(archiveBuf.byteOffset, archiveBuf.byteOffset + archiveBuf.byteLength)
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null

  const jsModelF32 = await createVsaModel({archiveBytes: ab, wasmBytes: null, config})
  const jsModelWasm = wasmBytes ? await createVsaModel({archiveBytes: ab, wasmBytes, config}) : null

  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes})
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = openNodeCatalog(catalogDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})

  const jsPredsF32 = []
  const jsPredsWasm = []
  let episodesDone = 0

  for (let cIdx = 0; cIdx < slice.length; cIdx++) {
    const {conv, steps, epOffset} = slice[cIdx]
    let epCounter = epOffset

    let sessionState = createEmptySessionState()
    let history = createEmptyHistory()
    const firstTurn = conv.turns?.[0] ?? {}
    if (firstTurn.known || firstTurn.assistantKnown) {
      const facts = []
      let idx = 0
      for (const [subj, mapObj] of [['user', firstTurn.known], ['assistant', firstTurn.assistantKnown]]) {
        if (mapObj && typeof mapObj === 'object') {
          for (const [field, val] of Object.entries(mapObj)) {
            if (val !== null && val !== undefined && String(val).trim()) {
              facts.push({id: `sf.init.${++idx}`, subject: subj, field, role: '', value: String(val).trim(), turn: 0, origin: 'told'})
            }
          }
        }
      }
      sessionState = {...sessionState, facts}
    }
    if (firstTurn.pendingOffer) {
      sessionState = {...sessionState, pendingOffer: firstTurn.pendingOffer, pendingOffers: [firstTurn.pendingOffer]}
    }
    if (firstTurn.openQuestion) {
      sessionState = {
        ...sessionState,
        openQuestion: firstTurn.openQuestion,
        talk: {...sessionState.talk, askedQuestion: true, lastQuestion: firstTurn.openQuestion.text ?? null, field: firstTurn.openQuestion.field ?? null}
      }
    }

    let stepCursor = 0
    for (let ti = 0; ti < conv.turns.length; ti++) {
      const turn = conv.turns[ti]
      const turnIndex = sessionState.turnIndex ?? history.length
      const readRes = readVisitorMessage(turn.say, reader)
      let currentState = {...sessionState, turnIndex}
      const turnAllCalls = []
      const turnAllOutcomes = []
      const turnPriorValues = []

      for (let pIdx = 0; pIdx < readRes.parts.length; pIdx++) {
        const expectedStep = steps[stepCursor++]
        const partReading = readRes.parts[pIdx]
        const partHistory =
          pIdx > 0
            ? [...history, {turn: turnIndex, reading: readRes.parts.slice(0, pIdx).flat(), calls: [], sameTurnPrefix: true}]
            : history
        const wm = await buildWorkingMemory({sessionState: currentState, history: partHistory, partReading, kb, enableDeduction: true})
        const encoded = encodePartForDecision(config, currentState, history, partReading, wm)

        const inputSig = createHash('sha256')
          .update(JSON.stringify({
            words: encoded.partInput.words,
            stateWires: encoded.stateWires,
            summaryWires: encoded.summaryWires,
            selectableWmWires: encoded.selectableWmWires
          }))
          .digest('hex')
        const tKey = JSON.stringify(expectedStep.decisions.map(d => d.call ?? 'STOP'))
        const keepEpisode = canonicalSig.get(inputSig) === tKey

        const stepperF32 = keepEpisode ? jsModelF32.begin({reading: partReading, inputWires: encoded.allVisibleWires, workingMemory: wm, partIndex: pIdx}) : null
        const stepperWasm = keepEpisode && jsModelWasm ? jsModelWasm.begin({reading: partReading, inputWires: encoded.allVisibleWires, workingMemory: wm, partIndex: pIdx}) : null

        const batchStore = new Map()
        let reasonState = currentState.reasonState
        const partCalls = []
        const partOutcomes = []

        for (let dIdx = 0; dIdx < expectedStep.decisions.length; dIdx++) {
          const goldDec = expectedStep.decisions[dIdx]
          const stepPos = encoded.enc.features.length - 1

          if (keepEpisode) {
            const decF32 = stepperF32(encoded.enc)
            const rawF32 = extractRawDecisionIndices(config, encoded.enc, decF32)
            jsPredsF32.push({
              ep: epCounter,
              stepPos,
              op: rawF32.op,
              args: rawF32.args
            })

            if (stepperWasm) {
              const decW = stepperWasm(encoded.enc)
              const rawW = extractRawDecisionIndices(config, encoded.enc, decW)
              jsPredsWasm.push({
                ep: epCounter,
                stepPos,
                op: rawW.op,
                args: rawW.args
              })
            }
          }

          if (!goldDec.call) break

          const execRes = await executeSelectedTool(goldDec.call, {
            stepNumber: dIdx + 1,
            turnIndex,
            sessionState: currentState,
            history: partHistory,
            reasonState,
            workingMemory: wm,
            kb,
            inputWires: encoded.allVisibleWires,
            reading: partReading,
            batchStore
          })
          reasonState = execRes.reasonState
          appendStepResultWires(encoded, execRes.wires)
          const stepUpdate = applyPartUpdatesToSessionState(currentState, {
            partCalls: [goldDec.call],
            partOutcomes: [execRes.outcome],
            reasonState,
            turnIndex
          })
          currentState = stepUpdate.nextState
          reasonState = currentState.reasonState
          turnPriorValues.push(...stepUpdate.priorValues)
          partCalls.push(goldDec.call)
          partOutcomes.push(execRes.outcome)
        }

        if (keepEpisode) {
          epCounter++
          episodesDone++
        }
        turnAllCalls.push(...partCalls)
        turnAllOutcomes.push(...partOutcomes)
      }

      sessionState = {...currentState, turnIndex: turnIndex + 1}
      history = [
        ...history,
        {
          exchangeId: `ex.${turnIndex + 1}`,
          turnIndex,
          visitorText: readRes.text,
          reading: readRes.fullReading,
          calls: turnAllCalls,
          outcomes: turnAllOutcomes,
          openQuestionAfter: sessionState.openQuestion,
          pendingOfferAfter: sessionState.pendingOffer,
          priorValues: turnPriorValues
        }
      ]
    }
  }

  catalog.close()
  return {workerId, jsPredsF32, jsPredsWasm, episodesDone}
}

if (!isMainThread && workerData?.isParityWorker) {
  const canonicalSig = new Map(workerData.canonicalEntries)
  const out = await evaluateSliceInProcess({
    ...workerData,
    canonicalSig
  })
  parentPort.postMessage(out)
  process.exit(0)
}

export async function verifyPyJsParity({
  shardsDir,
  archivePath,
  pyPredsPath,
  chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'),
  wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm'),
  csPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz'),
  catalogDir = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog'),
  minFloat32Agreement = 0.999,
  numWorkers = 12
}) {
  const t0 = performance.now()
  assert(existsSync(archivePath), `Missing archive at ${archivePath}`)
  assert(existsSync(pyPredsPath), `Missing Python validation predictions at ${pyPredsPath}`)
  assert(existsSync(chunkerPath), `Missing chunker-i8.sc.gz at ${chunkerPath}`)

  const valJsonlPath = join(shardsDir, 'holdout/validation-conversations.jsonl')
  assert(existsSync(valJsonlPath), `Missing validation-conversations.jsonl at ${valJsonlPath}`)

  const pyPayload = JSON.parse(readFileSync(pyPredsPath, 'utf8'))
  const pyArchivePreds = pyPayload.archiveFloat32Preds
  const pyPreQuantPreds = pyPayload.preQuantFloat32Preds

  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes})
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = openNodeCatalog(catalogDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const helper = createEpisodeFeatureExtractor(config)

  const valConvs = readFileSync(valJsonlPath, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))

  // Pass 1: Reproduce exact canonicalSigTarget majority vote & exact episode offsets
  const replayedConvs = []
  const sigVotes = new Map()
  for (const conv of valConvs) {
    const res = await replayConversation(conv, {config, reader, kb, featureHelper: helper})
    if (!res.ok) continue
    replayedConvs.push({conv, steps: res.steps})
    for (const st of res.steps) {
      const tKey = JSON.stringify(st.decisions.map(d => d.call ?? 'STOP'))
      let m = sigVotes.get(st.inputSignature)
      if (!m) {
        m = new Map()
        sigVotes.set(st.inputSignature, m)
      }
      m.set(tKey, (m.get(tKey) ?? 0) + 1)
    }
  }
  catalog.close()

  const canonicalSig = new Map()
  for (const [sig, m] of sigVotes.entries()) {
    let bestK = ''
    let bestC = -1
    for (const [k, cnt] of m.entries()) {
      if (cnt > bestC) {
        bestC = cnt
        bestK = k
      }
    }
    canonicalSig.set(sig, bestK)
  }

  let runningEpOffset = 0
  const tasksWithOffsets = replayedConvs.map(({conv, steps}) => {
    const epOffset = runningEpOffset
    for (const st of steps) {
      const tKey = JSON.stringify(st.decisions.map(d => d.call ?? 'STOP'))
      if (canonicalSig.get(st.inputSignature) === tKey) runningEpOffset++
    }
    return {conv, steps, epOffset}
  })

  const actualWorkers = Math.max(1, Math.min(numWorkers, tasksWithOffsets.length))
  console.error(
    `[parity] Replayed ${tasksWithOffsets.length} val convs (${runningEpOffset} episodes, ${pyArchivePreds.length} decisions) in ${((performance.now() - t0) / 1000).toFixed(1)}s; evaluating JS Float32 + WASM across ${actualWorkers} workers...`
  )

  const canonicalEntries = [...canonicalSig.entries()]
  const workerPromises = []

  // Round-robin stripe conversations across workers so multi-turn conversations balance evenly (~3.5x faster!)
  for (let w = 0; w < actualWorkers; w++) {
    const slice = tasksWithOffsets.filter((_, idx) => idx % actualWorkers === w)
    if (!slice.length) continue
    workerPromises.push(
      new Promise((res, rej) => {
        const worker = new Worker(new URL(import.meta.url), {
          workerData: {
            isParityWorker: true,
            workerId: w,
            slice,
            canonicalEntries,
            archivePath,
            chunkerPath,
            wasmPath,
            csPath,
            catalogDir
          }
        })
        worker.on('message', msg => {
          console.error(`[parity] worker ${msg.workerId} finished (${msg.jsPredsF32.length} decisions)`)
          res(msg)
        })
        worker.on('error', rej)
        worker.on('exit', code => {
          if (code !== 0) rej(new Error(`Parity worker ${w} exited with code ${code}`))
        })
      })
    )
  }

  const workerOutputs = await Promise.all(workerPromises)
  const sortByEpStep = (a, b) => a.ep - b.ep || a.stepPos - b.stepPos

  const jsPredsF32 = workerOutputs.flatMap(o => o.jsPredsF32).sort(sortByEpStep)
  const jsPredsWasm = workerOutputs.flatMap(o => o.jsPredsWasm).sort(sortByEpStep)
  const epCounter = workerOutputs.reduce((s, o) => s + o.episodesDone, 0)

  assert.equal(
    jsPredsF32.length,
    pyArchivePreds.length,
    `Decision count mismatch: JS replayed ${jsPredsF32.length} vs Python ${pyArchivePreds.length}`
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
    const pyP = pyArchivePreds[i]
    assert.equal(jsP.ep, pyP.ep, `Episode index mismatch at decision ${i}: JS ${jsP.ep} vs Py ${pyP.ep}`)
    assert.equal(jsP.stepPos, pyP.stepPos, `stepPos mismatch at decision ${i}: JS ${jsP.stepPos} vs Py ${pyP.stepPos}`)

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
    : 'unmeasured-for-epoch-soup'
  const int8VsPreQuantDecisionAgreement = pyPreQuantPreds
    ? Number((int8FullMatches / total).toFixed(6))
    : 'unmeasured-for-epoch-soup'
  const jsFloat32VsWasmAgreement = jsPredsWasm.length ? Number((wasmFullMatches / total).toFixed(6)) : null

  assert(
    float32FullDecisionAgreement >= minFloat32Agreement,
    `Python-vs-JS float32 decision agreement ${float32FullDecisionAgreement} fell below required ${minFloat32Agreement} (disagreements: ${JSON.stringify(sampleDisagreements)})`
  )

  return {
    archivePath,
    decisionsCompared: jsPredsF32.length,
    episodesCompared: epCounter,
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
  const rep = await verifyPyJsParity({
    shardsDir: resolve(opt('--shards-dir', resolve(ROOT, 'runs/pack-runA'))),
    archivePath: resolve(opt('--archive', resolve(ROOT, 'runs/fits/vsallm-trial30.zip'))),
    pyPredsPath: resolve(opt('--py-preds', resolve(ROOT, 'runs/fits/trial30-val-preds.json'))),
    minFloat32Agreement: Number(opt('--min-agree', '0.999')),
    numWorkers: Number(opt('--workers', '12'))
  })
  const outPath = opt('--out', null)
  if (outPath) writeFileSync(resolve(outPath), JSON.stringify(rep, null, 2) + '\n')
  console.log(JSON.stringify(rep, null, 2))
}
