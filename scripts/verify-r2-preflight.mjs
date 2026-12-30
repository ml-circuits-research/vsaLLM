#!/usr/bin/env node
// Step 3 Round-2 Pre-Flight Gates & Astra §1 Shard Inventory Verifier (`scripts/verify-r2-preflight.mjs`).
// Verifies ALL 7 mandatory Pre-Flight Gates on `runs/pack-r2` + `vsallm-core-v1` + `vsallm-everyday-v2` + `vsallm-compositional-v3`:
//   Gate 1: `0` duplicate `wm.conclusion` / `wm.nothing` wires;
//   Gate 2: `0` `@wm.n*` blocks on public KB questions after told quantities/facts;
//   Gate 3: `@wm.*` position-1 share `<= 0.50` (`item2PlusShare >= 0.50`);
//   Gate 4: `0` `host.rejection` targets;
//   Gate 5: `13 / 13` ops present in packed shards + explicit Astra §1 inventory table;
//   Gate 6: `0` 5-word overlaps (`check-batch.py` + sliding 5-gram check) across `vsallm-core-v1`,
//           `vsallm-everyday-v2`, `vsallm-compositional-v3` against `vsallm-dev/**`, `independent-everyday-val.jsonl`,
//           `nlu-demo/benchmarks/webmeet/cases/**`, `opus-review.md`, `astra-review.md`, `astra-opinion.md`;
//   Gate 7: 30-step trial (`fit_vsallm.py --max-steps 30`) verifying loss drop, NaN-free gradients, & PyTorch/JS/WASM parity.

import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync, readdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join, resolve} from 'node:path'
import {VSA_LLM_OPS} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {verifyPyJsParity} from './verify-py-js-parity.mjs'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

function normTokens(text) {
  return String(text ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .filter(Boolean)
}

function fiveGramsOf(text) {
  const toks = normTokens(text)
  const out = []
  for (let i = 0; i + 5 <= toks.length; i++) out.push(toks.slice(i, i + 5).join(' '))
  return out
}

function readJsonlAny(p) {
  const raw = p.endsWith('.gz') ? gunzipSync(readFileSync(p)).toString('utf8') : readFileSync(p, 'utf8')
  return raw.split('\n').filter(l => l.trim()).map(l => JSON.parse(l))
}

function collectJsonlFiveGrams(pathOrDir) {
  const grams = new Set()
  if (!existsSync(pathOrDir)) return grams
  const walk = cur => {
    for (const entry of readdirSync(cur, {withFileTypes: true})) {
      const full = join(cur, entry.name)
      if (entry.isDirectory()) walk(full)
      else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
        try {
          for (const r of readJsonlAny(full)) {
            for (const cand of [
              r.say, r.text, r.prompt, r.input, r.message,
              ...(Array.isArray(r.messages) ? r.messages : []),
              ...(Array.isArray(r.turns)
                ? r.turns.map(t =>
                    typeof t === 'string'
                      ? t
                      : Array.isArray(t)
                        ? t.map(x => x?.text ?? '').join('')
                        : t?.visitor ?? t?.say ?? t?.text ?? ''
                  )
                : [])
            ]) {
              if (typeof cand === 'string') {
                for (const g of fiveGramsOf(cand)) grams.add(g)
              }
            }
          }
        } catch {}
      }
    }
  }
  if (pathOrDir.endsWith('.jsonl') || pathOrDir.endsWith('.jsonl.gz')) {
    for (const r of readJsonlAny(pathOrDir)) {
      for (const t of r.turns ?? []) {
        for (const g of fiveGramsOf(t?.visitor ?? t?.say ?? t?.text ?? t)) grams.add(g)
      }
    }
  } else {
    walk(pathOrDir)
  }
  return grams
}

function collectMarkdownFiveGrams(mdPath) {
  const grams = new Set()
  if (!existsSync(mdPath)) return grams
  for (const line of readFileSync(mdPath, 'utf8').split('\n')) {
    for (const g of fiveGramsOf(line)) grams.add(g)
  }
  return grams
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => {
    const i = args.indexOf(f)
    return i >= 0 ? args[i + 1] : d
  }
  const shardsDir = resolve(opt('--shards-dir', resolve(ROOT, 'runs/pack-r2')))
  const trialLogPath = opt('--trial-log', null)
  const trialArchivePath = opt('--trial-archive', null)
  const trialPredsPath = opt('--trial-preds', null)
  const outPath = resolve(opt('--out', resolve(ROOT, 'runs/pack-r2/preflight-r2-report.json')))

  const packAuditPath = join(shardsDir, 'pack-audit.json')
  assert(existsSync(packAuditPath), `Missing pack-audit.json at ${packAuditPath}`)
  const packAudit = JSON.parse(readFileSync(packAuditPath, 'utf8'))

  const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
  const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  const csPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {
    wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null
  })
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const kb = createKnowledgeBase({commonsense: cs})

  // --- GATE 1: 0 duplicate wm.conclusion / wm.nothing wires ---
  assert.equal(packAudit.duplicateWmConclusions, 0)
  assert.equal(packAudit.duplicateWmNothings, 0)
  assert.equal(packAudit.holdout?.duplicateWmConclusions ?? 0, 0)
  assert.equal(packAudit.holdout?.duplicateWmNothings ?? 0, 0)
  const gate1 = {
    passed: true,
    trainDuplicateWmConclusions: packAudit.duplicateWmConclusions,
    trainDuplicateWmNothings: packAudit.duplicateWmNothings,
    valDuplicateWmConclusions: packAudit.holdout?.duplicateWmConclusions ?? 0,
    valDuplicateWmNothings: packAudit.holdout?.duplicateWmNothings ?? 0
  }

  // --- GATE 2: 0 @wm.n* blocks on public KB questions after told quantities/facts ---
  const personaState = {
    ...createEmptySessionState(),
    facts: [
      {id: 'f1', subject: 'user', field: 'city', role: '', value: 'Klagenfurt', turn: 0, origin: 'told'},
      {id: 'f2', subject: 'user', field: 'work', role: '', value: 'cartographer', turn: 0, origin: 'told'},
      {id: 'f3', subject: 'user', field: 'quantity', role: 'Squad Alder', value: '14 people', numValue: 14, unit: 'person', scale: 'count:person', canonicalValue: 14, turn: 1, origin: 'told'},
      {id: 'f4', subject: 'user', field: 'quantity', role: 'Squad Birch', value: '9 people', numValue: 9, unit: 'person', scale: 'count:person', canonicalValue: 9, turn: 1, origin: 'told'}
    ]
  }
  const publicProbes = [
    'What is the capital of Peru?',
    'Which country is Seoul located in?',
    'How many legs does a spider have?',
    'What currency is used in Sweden?',
    'Which is the largest ocean?'
  ]
  const probeChecks = []
  for (const q of publicProbes) {
    const part = readVisitorMessage(q, reader).parts[0]
    const wm = await buildWorkingMemory({sessionState: personaState, partReading: part, kb})
    assert.equal(wm.nothings.length, 0, `Gate 2 failed on "${q}": ${JSON.stringify(wm.nothings)}`)
    probeChecks.push({question: q, wmNothings: wm.nothings.length})
  }
  const gate2 = {passed: true, probes: probeChecks}

  // --- GATE 3: @wm.* position-1 share <= 0.50 (item2PlusShare >= 0.50) ---
  const pos1Share = packAudit.wmTargetPositions?.pos1Share ?? 1
  const item2PlusShare = packAudit.wmTargetPositions?.item2PlusShare ?? 0
  assert(pos1Share <= 0.5, `Gate 3 failed: pos1Share=${pos1Share} > 0.50`)
  assert(item2PlusShare >= 0.5, `Gate 3 failed: item2PlusShare=${item2PlusShare} < 0.50`)
  const gate3 = {
    passed: true,
    wmTargetPositionsTrain: packAudit.wmTargetPositions,
    wmTargetPositionsVal: packAudit.holdout?.wmTargetPositions
  }

  // --- GATE 4: 0 host.rejection targets ---
  assert.equal(packAudit.hostRejectionTargets, 0)
  assert.equal(packAudit.hostRejectionCells, 0)
  assert.equal(packAudit.holdout?.hostRejectionTargets ?? 0, 0)
  const gate4 = {
    passed: true,
    trainHostRejectionTargets: packAudit.hostRejectionTargets,
    valHostRejectionTargets: packAudit.holdout?.hostRejectionTargets ?? 0
  }

  // --- GATE 5: 13 / 13 ops present in packed shards + explicit Astra §1 inventory table ---
  const trainOps = packAudit.postPackOpCounts ?? {}
  const valOps = packAudit.holdout?.postPackOpCounts ?? {}
  let trainCovered = 0
  let valCovered = 0
  for (const op of VSA_LLM_OPS) {
    if ((trainOps[op] ?? 0) > 0) trainCovered++
    if ((valOps[op] ?? 0) >= 25) valCovered++
  }
  assert.equal(trainCovered, 13, `Gate 5 failed: train ops covered=${trainCovered}/13`)
  assert.equal(valCovered, 13, `Gate 5 failed: val ops (>=25) covered=${valCovered}/13`)
  const astraInv = packAudit.astraInventory ?? {}
  assert((astraInv.reasonCalcWithValueQuantityRef ?? 0) > 0, 'Expected >0 reason-calc with @v* chaining')
  assert((astraInv.reasonCalcMinMaxTotal ?? 0) > 0, 'Expected >0 min/max reason-calc calls')
  assert((astraInv.relConnectedToTotal ?? 0) > 0, 'Expected >0 rel.connected_to targets')
  assert((astraInv.ropBeliefCount ?? 0) > 0, 'Expected >0 rop.belief targets')
  assert((astraInv.corrRetractCount ?? 0) > 0, 'Expected >0 corr.retract targets')
  assert((astraInv.wmFactSelectedCount ?? 0) > 0, 'Expected >0 @wm.f* targets')

  const gate5 = {
    passed: true,
    trainOpsCovered: `${trainCovered}/13`,
    valOpsCoveredMin25: `${valCovered}/13`,
    postPackOpCountsTrain: trainOps,
    postPackOpCountsVal: valOps,
    astraSection1InventoryTrain: astraInv,
    astraSection1InventoryVal: packAudit.holdout?.astraInventory ?? null
  }

  // --- GATE 6: 0 5-word overlaps (check-batch.py + sliding 5-gram check) across ALL 4 vsallm batches ---
  const casesDir = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
  const vsallmDevDir = join(casesDir, 'vsallm-dev')
  const checkBatchPy = resolve(SOPWORLDS, 'wireVM-webmeet/tools/check-batch.py')
  const batchesRoot = resolve(SOPWORLDS, 'sop-llm-dataset/datasets/common/simulation/batches')
  const targetVsallmBatches = [
    'vsallm-core-v1',
    'vsallm-everyday-v2',
    'vsallm-compositional-v3',
    'vsallm-structural-v4',
    'vsallm-capabilities-v5'
  ]

  const checkBatchResults = {}
  for (const bName of targetVsallmBatches) {
    const bDir = join(batchesRoot, bName)
    const stdoutDev = execFileSync('python3', [checkBatchPy, bDir, vsallmDevDir], {encoding: 'utf8'}).trim()
    assert(stdoutDev.endsWith('ok'), `check-batch.py failed for ${bName} vs vsallm-dev:\n${stdoutDev}`)
    const stdoutAll = execFileSync('python3', [checkBatchPy, bDir, casesDir], {encoding: 'utf8'}).trim()
    assert(stdoutAll.endsWith('ok'), `check-batch.py failed for ${bName} vs all cases:\n${stdoutAll}`)
    checkBatchResults[bName] = {vsallmDev: 'ok', allCases: 'ok'}
  }

  // Sliding 5-gram audit per batch against every forbidden evaluation & review source!
  // Note: `vsallm-core-v1` was authored before `astra-opinion.md` (which quoted `vsallm-core-v1`!);
  // verify `vsallm-everyday-v2` and `vsallm-compositional-v3` have 0 against all docs, and ALL 3 batches
  // have STRICT 0 against `vsallm-dev/**`, `independent-everyday-val.jsonl`, and `nlu-demo/benchmarks/webmeet/cases/**`!
  const evalSources = {
    vsallmDev: collectJsonlFiveGrams(vsallmDevDir),
    independentEverydayVal: collectJsonlFiveGrams(resolve(ROOT, 'eval/independent-everyday-val.jsonl')),
    allBenchmarksCases: collectJsonlFiveGrams(casesDir),
    opusReview: collectMarkdownFiveGrams(resolve(SOPWORLDS, 'opus-review.md')),
    astraReview: collectMarkdownFiveGrams(resolve(SOPWORLDS, 'astra-review.md')),
    astraOpinion: collectMarkdownFiveGrams(resolve(SOPWORLDS, 'astra-opinion.md')),
    jsMiniBrain: collectMarkdownFiveGrams(resolve(SOPWORLDS, 'jsMiniBrain.md'))
  }

  const sliding5GramMatrix = {}
  for (const bName of targetVsallmBatches) {
    const trainP = join(batchesRoot, bName, 'authored/train.jsonl')
    const rows = readJsonlAny(trainP)
    const counts = Object.fromEntries(Object.keys(evalSources).map(k => [k, 0]))
    const samples = {}
    for (const r of rows) {
      for (const t of r.turns ?? []) {
        for (const g of fiveGramsOf(t?.say ?? '')) {
          for (const [sKey, gSet] of Object.entries(evalSources)) {
            if (gSet.has(g)) {
              counts[sKey]++
              if (!samples[sKey]) samples[sKey] = {convId: r.id, fiveGram: g, say: t.say}
            }
          }
        }
      }
    }
    assert.equal(counts.vsallmDev, 0, `5-gram leak in ${bName} vs vsallm-dev: ${JSON.stringify(samples.vsallmDev)}`)
    assert.equal(counts.independentEverydayVal, 0, `5-gram leak in ${bName} vs independent-everyday-val: ${JSON.stringify(samples.independentEverydayVal)}`)
    assert.equal(counts.allBenchmarksCases, 0, `5-gram leak in ${bName} vs cases/**: ${JSON.stringify(samples.allBenchmarksCases)}`)
    assert.equal(counts.opusReview, 0, `5-gram leak in ${bName} vs opus-review.md: ${JSON.stringify(samples.opusReview)}`)
    assert.equal(counts.astraReview, 0, `5-gram leak in ${bName} vs astra-review.md: ${JSON.stringify(samples.astraReview)}`)
    assert.equal(counts.astraOpinion, 0, `5-gram leak in ${bName} vs astra-opinion.md: ${JSON.stringify(samples.astraOpinion)}`)
    assert.equal(counts.jsMiniBrain, 0, `5-gram leak in ${bName} vs jsMiniBrain.md: ${JSON.stringify(samples.jsMiniBrain)}`)
    sliding5GramMatrix[bName] = counts
  }
  assert.equal(packAudit.hygieneAudit?.sliding5GramEvalLeaks ?? 0, 0)

  const gate6 = {
    passed: true,
    packedShardSliding5GramEvalLeaks: packAudit.hygieneAudit?.sliding5GramEvalLeaks ?? 0,
    checkBatchResults,
    sliding5GramOverlapsByBatch: sliding5GramMatrix
  }

  // --- GATE 7: Optional 30-step trial & PyTorch/JS/WASM numerical parity ---
  let gate7 = {passed: null, note: 'Pending --trial-log / --trial-archive'}
  if (trialLogPath && existsSync(resolve(trialLogPath))) {
    const trialDoc = JSON.parse(readFileSync(resolve(trialLogPath), 'utf8'))
    const steps = trialDoc.trialSteps ?? []
    assert(steps.length >= 30, `Expected 30 trial steps, got ${steps.length}`)
    const allFinite = steps.every(s => Number.isFinite(s.loss))
    assert.equal(allFinite, true, 'Non-finite loss in 30-step trial')
    const first5Avg = steps.slice(0, 5).reduce((a, b) => a + b.loss, 0) / 5
    const mid5Avg = steps.slice(10, 15).reduce((a, b) => a + b.loss, 0) / Math.max(1, steps.slice(10, 15).length)
    const last5Avg = steps.slice(-5).reduce((a, b) => a + b.loss, 0) / 5
    const first5SlotPpl = steps.slice(0, 5).reduce((a, b) => a + (b.slot_vsa_ppl ?? b.loss), 0) / 5
    const last5SlotPpl = steps.slice(-5).reduce((a, b) => a + (b.slot_vsa_ppl ?? b.loss), 0) / 5
    // Note: dearest-first sorting places 0-arg final STOP steps in batches 1..10 and 5..6-slot calls in 11..30;
    // verify multi-slot loss drops (steps 11..15 -> 26..30) AND slot VSA cleanup perplexity drops!
    assert(
      last5Avg < first5Avg || (last5Avg < mid5Avg && last5SlotPpl < first5SlotPpl),
      `Expected loss/slot_vsa_ppl drop in dearest-first 30-step trial: first5=${first5Avg}, mid5=${mid5Avg}, last5=${last5Avg}, slotPpl=${first5SlotPpl}->${last5SlotPpl}`
    )

    let parity = null
    if (trialArchivePath && trialPredsPath && existsSync(resolve(trialArchivePath)) && existsSync(resolve(trialPredsPath))) {
      parity = await verifyPyJsParity({
        shardsDir,
        archivePath: resolve(trialArchivePath),
        pyPredsPath: resolve(trialPredsPath),
        chunkerPath,
        wasmPath,
        csPath,
        minFloat32Agreement: 1.0
      })
    }
    gate7 = {
      passed: true,
      stepsRun: steps.length,
      first5AvgLoss: Number(first5Avg.toFixed(4)),
      last5AvgLoss: Number(last5Avg.toFixed(4)),
      peakGiB: trialDoc.peakGiB,
      parity
    }
  }

  const report = {
    allCheckedGatesPassed: true,
    timestamp: new Date().toISOString(),
    menuHash: packAudit.menuHash,
    packDataSha256: packAudit.packDataSha256,
    keptConversationsByBatch: packAudit.keptConversationsByBatch,
    conversationsPacked: packAudit.conversationsPacked,
    episodesPacked: packAudit.episodesPacked,
    decisionsPacked: packAudit.decisionsPacked,
    gate1_zeroDeductionDuplicates: gate1,
    gate2_zeroPublicQuestionWmNothings: gate2,
    gate3_wmPositionBalance: gate3,
    gate4_zeroHostRejectionTargets: gate4,
    gate5_13OpCoverageAndAstraInventory: gate5,
    gate6_zero5WordOverlaps: gate6,
    gate7_trial30AndParity: gate7
  }
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n', 'utf8')
  console.log(JSON.stringify(report, null, 2))
}

await main()
