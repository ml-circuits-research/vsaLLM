// Exact End-to-End Python-vs-JavaScript Numerical & Decision Parity Verifier (`scripts/verify-py-js-parity.mjs`).
// Pass 1 encodes `holdout/validation-conversations.jsonl` sequentially on one single `kb` instance (matching
// `replay-and-pack.mjs`'s single-worker holdout packing 1-to-1 so `valueSemCache` state is identical!).
// Pass 2 fans the encoded episodes across lightweight `node:worker_threads` (no SQLite, no chunker in workers!)
// comparing:
//   1. PyTorch Float32 (on exported archive weights) vs JavaScript Float32 (`createVsaModel` pure-JS)
//   2. PyTorch Float32 (pre-quantization) vs JavaScript Int8 Archive (`createVsaModel`) — exact int8 quantization agreement
//   3. JavaScript Pure-Float32 vs Browser WebAssembly (`kernels.wasm`)
// over 100% of the packed validation set (`holdout/validation-conversations.jsonl` <-> `holdout/shard-00.bin`).

import {SOPWORLDS_ROOT} from './workspace-root.mjs'
import assert from 'node:assert/strict'
import {existsSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {join, resolve} from 'node:path'
import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {unpack} from '../src/vsa/archive.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {
  encodePartForDecision,
  applyPartUpdatesToSessionState,
  appendStepResultWires
} from '../src/cognitive/loop.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from '../training/replay-and-pack.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = SOPWORLDS_ROOT

function extractRawDecisionIndices(config, enc, dec) {
  const value = dec.valueEstimate ?? null
  if (dec.stop) return {op: 0, args: [], value}
  if (dec.missingSlot) return {op: config.ops.indexOf(dec.missingSlot.type), args: [], value}
  const op = config.ops.indexOf(dec.call.type)
  const slots = config.slots[op] ?? []
  const args = slots.map(k => {
    const h = dec.call.args?.[k]
    return h === undefined ? -1 : enc.handles.indexOf(h)
  })
  return {op, args, value}
}

async function evaluateEncodedEpisodesInWorker({
  episodes,
  archivePath,
  wasmPath,
  workerId = 0
}) {
  const config = await compileVsaLlmMenu()
  const archiveBuf = readFileSync(archivePath)
  const ab = archiveBuf.buffer.slice(archiveBuf.byteOffset, archiveBuf.byteOffset + archiveBuf.byteLength)
  const wasmBytes = wasmPath && existsSync(wasmPath) ? readFileSync(wasmPath) : null

  const jsModelF32 = await createVsaModel({archiveBytes: ab, wasmBytes: null, config})
  const jsModelWasm = wasmBytes ? await createVsaModel({archiveBytes: ab, wasmBytes, config}) : null

  const jsPredsF32 = []
  const jsPredsWasm = []

  for (const epObj of episodes) {
    const stepperF32 = jsModelF32.begin({})
    const stepperWasm = jsModelWasm ? jsModelWasm.begin({}) : null
    for (const st of epObj.steps) {
      const rep = {
        ...epObj.encBase,
        features: epObj.finalFeatures.slice(0, st.featLen),
        handles: epObj.finalHandles.slice(0, st.handleLen),
        types: epObj.finalTypes.slice(0, st.typeLen)
      }
      const decF32 = stepperF32(rep)
      const rawF32 = extractRawDecisionIndices(config, rep, decF32)
      jsPredsF32.push({
        ep: epObj.ep,
        stepPos: st.stepPos,
        op: rawF32.op,
        args: rawF32.args,
        value: rawF32.value
      })
      if (stepperWasm) {
        const decW = stepperWasm(rep)
        const rawW = extractRawDecisionIndices(config, rep, decW)
        jsPredsWasm.push({
          ep: epObj.ep,
          stepPos: st.stepPos,
          op: rawW.op,
          args: rawW.args,
          value: rawW.value
        })
      }
    }
  }

  return {workerId, jsPredsF32, jsPredsWasm, episodesDone: episodes.length}
}

if (!isMainThread && workerData?.isParityWorker) {
  const out = await evaluateEncodedEpisodesInWorker(workerData)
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

  const rawZipBuf = readFileSync(archivePath)
  const archiveFiles = await unpack(
    rawZipBuf.buffer.slice(rawZipBuf.byteOffset, rawZipBuf.byteOffset + rawZipBuf.byteLength)
  )
  const archiveManifest = archiveFiles.get('manifest.json') ?? {}
  const enableStepWmRefresh = Boolean(archiveManifest.enableStepWmRefresh)
  const hasValueHead = Boolean(archiveManifest.hasValueHead || archiveManifest.tensors?.['value_head.weight'])

  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes})
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = openNodeCatalog(catalogDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()
  const helper = createEpisodeFeatureExtractor(config)

  const valConvs = readFileSync(valJsonlPath, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))

  // Pass 1a: Exact canonicalSigTarget majority vote matching `holdout/shard-00.bin`
  const replayedConvs = []
  const sigVotes = new Map()
  for (const conv of valConvs) {
    const res = await replayConversation(conv, {
      config,
      reader,
      kb,
      enableStepWmRefresh,
      featureHelper: helper
    })
    if (!res.ok) continue
    replayedConvs.push({conv, steps: res.steps})
    for (const st of res.steps) {
      if (st.unsupervisedSetupFallback) continue
      const tKey = JSON.stringify(st.decisions.map(d => d.call ?? 'STOP'))
      let m = sigVotes.get(st.inputSignature)
      if (!m) {
        m = new Map()
        sigVotes.set(st.inputSignature, m)
      }
      m.set(tKey, (m.get(tKey) ?? 0) + 1)
    }
  }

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

  // Pass 1b: Encode all kept episodes sequentially on a FRESH single `kb` instance matching `holdout/shard-00.bin` cold start!
  const kb2 = createKnowledgeBase({commonsense: cs, catalog})
  await kb2.ensureCycles()
  const encodedEpisodes = []
  let epCounter = 0
  for (const {conv, steps} of replayedConvs) {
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
        let wm = await buildWorkingMemory({
          sessionState: currentState,
          history: partHistory,
          partReading,
          kb: kb2,
          enableDeduction: true
        })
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
        const keepEpisode = !expectedStep.unsupervisedSetupFallback && canonicalSig.get(inputSig) === tKey

        const batchStore = new Map()
        let reasonState = currentState.reasonState
        const partCalls = []
        const partOutcomes = []
        const stepActions = expectedStep.allStepActions ?? expectedStep.decisions
        const epSteps = []

        for (let dIdx = 0; dIdx < stepActions.length; dIdx++) {
          const goldDec = stepActions[dIdx]
          const stepPos = encoded.enc.features.length - 1
          if (keepEpisode && !goldDec.simulatedMistake) {
            epSteps.push({
              stepPos,
              featLen: encoded.enc.features.length,
              handleLen: encoded.enc.handles.length,
              typeLen: encoded.enc.types.length
            })
          }
          if (!goldDec.call) break

          const stepNum = goldDec.stepNumber ?? dIdx + 1
          const execRes = await executeSelectedTool(goldDec.call, {
            stepNumber: stepNum,
            turnIndex,
            sessionState: currentState,
            history: partHistory,
            reasonState,
            workingMemory: wm,
            kb: kb2,
            inputWires: encoded.allVisibleWires,
            reading: partReading,
            batchStore
          })
          reasonState = execRes.reasonState
          if (enableStepWmRefresh) {
            throw new Error('enableStepWmRefresh=true is not enabled on vsaLLM main (use exp/agentic-wm-runc worktree)')
          } else {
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
          }
          partCalls.push(goldDec.call)
          partOutcomes.push(execRes.outcome)
        }

        if (keepEpisode) {
          const {features: _f, handles: _h, types: _t, ...rawBase} = encoded.enc
          const encBase = Object.fromEntries(Object.entries(rawBase).filter(([, v]) => typeof v !== 'function'))
          encodedEpisodes.push({
            ep: epCounter++,
            encBase,
            finalFeatures: encoded.enc.features,
            finalHandles: encoded.enc.handles,
            finalTypes: encoded.enc.types,
            steps: epSteps
          })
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

  const actualWorkers = Math.max(1, Math.min(numWorkers, encodedEpisodes.length))
  console.error(
    `[parity] Encoded ${replayedConvs.length} val convs (${encodedEpisodes.length} episodes, ${pyArchivePreds.length} decisions) on single KB in ${((performance.now() - t0) / 1000).toFixed(1)}s; evaluating JS Float32 + WASM across ${actualWorkers} lightweight workers...`
  )

  const workerPromises = []
  for (let w = 0; w < actualWorkers; w++) {
    const slice = encodedEpisodes.filter((_, idx) => idx % actualWorkers === w)
    if (!slice.length) continue
    workerPromises.push(
      new Promise((res, rej) => {
        const worker = new Worker(new URL(import.meta.url), {
          workerData: {
            isParityWorker: true,
            workerId: w,
            episodes: slice,
            archivePath,
            wasmPath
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
  const totalEpisodesDone = workerOutputs.reduce((s, o) => s + o.episodesDone, 0)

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
  let valueHeadCompared = 0
  let valueHeadMatches = 0
  let maxValueHeadAbsDiff = 0
  let maxValueHeadWasmAbsDiff = 0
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

    if (pyP.value !== undefined && pyP.value !== null) {
      assert(
        jsP.value !== undefined && jsP.value !== null,
        `Missing JS valueEstimate at decision ${i} while Python archive exported value=${pyP.value}`
      )
      valueHeadCompared++
      const diff = Math.abs(Number(jsP.value) - Number(pyP.value))
      if (diff > maxValueHeadAbsDiff) maxValueHeadAbsDiff = diff
      if (diff <= 1e-4) valueHeadMatches++
      else if (sampleDisagreements.length < 5) {
        sampleDisagreements.push({index: i, kind: 'value_head', jsVal: jsP.value, pyVal: pyP.value, diff})
      }
      if (jsPredsWasm.length === jsPredsF32.length && jsPredsWasm[i].value !== null) {
        const wDiff = Math.abs(Number(jsP.value) - Number(jsPredsWasm[i].value))
        if (wDiff > maxValueHeadWasmAbsDiff) maxValueHeadWasmAbsDiff = wDiff
      }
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
  const valueHeadAgreement =
    valueHeadCompared > 0 ? Number((valueHeadMatches / valueHeadCompared).toFixed(6)) : null

  assert(
    float32FullDecisionAgreement >= minFloat32Agreement,
    `Python-vs-JS float32 decision agreement ${float32FullDecisionAgreement} fell below required ${minFloat32Agreement} (disagreements: ${JSON.stringify(sampleDisagreements)})`
  )
  if (hasValueHead || valueHeadCompared > 0) {
    assert(
      valueHeadCompared === jsPredsF32.length && valueHeadAgreement >= minFloat32Agreement,
      `value_head float32 agreement ${valueHeadAgreement} (maxAbsDiff=${maxValueHeadAbsDiff}) fell below ${minFloat32Agreement}`
    )
  }

  return {
    archivePath,
    enableStepWmRefresh,
    hasValueHead,
    decisionsCompared: jsPredsF32.length,
    episodesCompared: totalEpisodesDone,
    wallSeconds: Number(((performance.now() - t0) / 1000).toFixed(2)),
    float32OpAgreement,
    float32FullDecisionAgreement,
    int8VsPreQuantOpAgreement,
    int8VsPreQuantDecisionAgreement,
    jsFloat32VsWasmAgreement,
    ...(valueHeadCompared > 0
      ? {
          valueHeadAgreement,
          maxValueHeadAbsDiff: Number(maxValueHeadAbsDiff.toFixed(7)),
          maxValueHeadWasmAbsDiff: Number(maxValueHeadWasmAbsDiff.toFixed(7))
        }
      : {}),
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
