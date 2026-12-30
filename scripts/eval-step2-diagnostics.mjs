#!/usr/bin/env node
// Multi-Suite Diagnostic Evaluator for `eval/independent-everyday-val.jsonl` and `vsallm-dev/conversations.jsonl`
// (`scripts/eval-step2-diagnostics.mjs`).
//
// Runs free multi-turn rollouts on the EXACT browser-worker-parity environment (`chunker-i8.sc.gz` + `kernels.wasm`
// + `commonsense.json.gz` + lazy gzipped `knowledgeBase` shards + `createCognitiveSession`) under BOTH
// Deduction ON and Deduction OFF, writing prediction JSONLs and summary reports strictly under `--out-dir`
// (default `runs/step2-diag/`, never writing inside `nlu-demo`!).

import assert from 'node:assert/strict'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {dirname, join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'
import {evaluateConversationSuite} from '../eval/harness.mjs'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')

function readJsonl(p) {
  return readFileSync(p, 'utf8')
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean)
    .map(JSON.parse)
}

const sha256File = p => createHash('sha256').update(readFileSync(p)).digest('hex')

function median(nums) {
  if (!nums.length) return 0
  const sorted = [...nums].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1
    ? Number(sorted[mid].toFixed(2))
    : Number(((sorted[mid - 1] + sorted[mid]) / 2).toFixed(2))
}

async function loadBrowserParityEnv() {
  assert(existsSync(CHUNKER_PATH), `Real chunker-i8.sc.gz required at ${CHUNKER_PATH}`)
  const t0 = performance.now()
  const config = await compileVsaLlmMenu()
  const chunkerBuf = readFileSync(CHUNKER_PATH)
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const csBuf = existsSync(CS_PATH) ? readFileSync(CS_PATH) : null

  const reader = await openSyntaxReader(chunkerBuf, {wasm: wasmBuf, allowTestChunker: false})
  const cs = csBuf ? await loadCommonsense(csBuf) : null
  const sharedAssetLoadMs = Number((performance.now() - t0).toFixed(3))

  const kbShardsDir = resolve(ROOT, 'runs/eval-kb-shards')
  const kbManifestPath = join(kbShardsDir, 'manifest.json')
  if (!existsSync(kbManifestPath) || !existsSync(join(kbShardsDir, 'procedures.json.gz'))) {
    mkdirSync(kbShardsDir, {recursive: true})
    exportKbShards({catalogDir: resolveDefaultCatalogDir(), outDir: kbShardsDir})
  }

  const makeKb = () => {
    const browserCat = createBrowserCatalog({
      commonsense: cs,
      loadDomainShard: async domain => {
        const p = join(kbShardsDir, `${domain}.json.gz`)
        if (!existsSync(p)) return null
        const gz = readFileSync(p)
        const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))
        return JSON.parse(await new Response(stream).text())
      }
    })
    return createKnowledgeBase({commonsense: cs, catalog: browserCat})
  }

  return {config, reader, wasmBuf, makeKb, sharedAssetLoadMs}
}

async function loadModelFromZip(zipPath, env) {
  const t0 = performance.now()
  const buf = readFileSync(zipPath)
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
  const model = await createVsaModel({archiveBytes: ab, wasmBytes: env.wasmBuf, config: env.config})
  model.archiveLoadMs = Number((performance.now() - t0).toFixed(3))
  return model
}

// Classify first error stage & turn index on an `independent-everyday-val.jsonl` trace
function classifyIndepValFirstError(convCase, convTrace) {
  if (convTrace.resolved) return null
  const turns = convTrace.turns ?? []
  for (let ti = 0; ti < turns.length; ti++) {
    const tr = turns[ti]
    const g = tr.grade
    if (!g || g.outcome3Way === null || g.outcome3Way === 'right') continue
    const isFinal = ti === turns.length - 1
    const prefix = isFinal ? 'final' : 'setup'
    if (tr.policyEmptyStop) {
      return {stage: `${prefix}_policy_empty_stop`, turn: ti, reason: g.gradeReason}
    }
    const hasRejected = (tr.outcomes ?? []).some(o => o?.status === 'rejected')
    if (hasRejected) {
      return {stage: `${prefix}_tool_rejected`, turn: ti, reason: g.gradeReason}
    }
    if (g.statementStored === false) {
      return {stage: `${prefix}_statement_not_stored`, turn: ti, reason: g.gradeReason}
    }
    if (g.unnecessaryRefusal) {
      return {stage: `${prefix}_unnecessary_refusal`, turn: ti, reason: g.gradeReason}
    }
    if (g.outcome3Way === 'unanswered') {
      return {stage: `${prefix}_unanswered`, turn: ti, reason: g.gradeReason}
    }
    return {stage: `${prefix}_${g.gradeReason || 'wrong_answer'}`, turn: ti, reason: g.gradeReason}
  }
  return {stage: 'unknown_unresolved', turn: Math.max(0, turns.length - 1), reason: convTrace.gradeReason}
}

async function evalIndependentEverydayVal(valPath, model, env, enableDeduction) {
  const rows = readJsonl(valPath)
  const kb = env.makeKb()
  const assetColdLoadMs = Number((env.sharedAssetLoadMs + (model.archiveLoadMs ?? 0)).toFixed(3))

  const rep = await evaluateConversationSuite({
    suite: rows,
    systemName: `vsallm (${enableDeduction ? 'Deduction ON' : 'Deduction OFF'})`,
    kb,
    disclosure: {assetColdLoadMs, datasetStatus: 'independent-everyday-val'},
    createAdapter: () =>
      createCognitiveSession({
        policy: model,
        reader: env.reader,
        kb,
        config: env.config,
        enableDeduction
      })
  })

  const turnLatencies = []
  const bySlice = {}
  const firstErrorByStage = {}
  const firstErrorByTurn = {}
  let finalQuestionsTotal = 0
  let finalQuestionsRight = 0

  for (let i = 0; i < rows.length; i++) {
    const row = rows[i]
    const tr = rep.traces[i]
    const s = (bySlice[row.slice] ??= {
      conversations: 0,
      resolved: 0,
      gradedTurns: 0,
      turnsRight: 0,
      finalQuestions: 0,
      finalRight: 0,
      emptyTurns: 0
    })
    s.conversations++
    if (tr.resolved) s.resolved++

    for (const t of tr.turns ?? []) {
      if (t.timings?.totalMs !== undefined) turnLatencies.push(t.timings.totalMs)
      if (t.policyEmptyStop) s.emptyTurns++
      if (t.grade?.outcome3Way !== null && t.grade?.outcome3Way !== undefined) {
        s.gradedTurns++
        if (t.grade.outcome3Way === 'right') s.turnsRight++
      }
    }

    const lastTurn = tr.turns?.at(-1)
    if (lastTurn?.grade?.outcome3Way !== null && lastTurn?.grade?.outcome3Way !== undefined) {
      finalQuestionsTotal++
      s.finalQuestions++
      if (lastTurn.grade.outcome3Way === 'right') {
        finalQuestionsRight++
        s.finalRight++
      }
    }

    const err = classifyIndepValFirstError(row, tr)
    if (err) {
      firstErrorByStage[err.stage] = (firstErrorByStage[err.stage] ?? 0) + 1
      firstErrorByTurn[`turn_${err.turn}`] = (firstErrorByTurn[`turn_${err.turn}`] ?? 0) + 1
    }
  }

  for (const s of Object.values(bySlice)) {
    s.resolvedPct = Number(((100 * s.resolved) / Math.max(1, s.conversations)).toFixed(1))
    s.turnRightPct = Number(((100 * s.turnsRight) / Math.max(1, s.gradedTurns)).toFixed(1))
    s.finalRightPct = Number(((100 * s.finalRight) / Math.max(1, s.finalQuestions)).toFixed(1))
  }

  const c = rep.counts
  return {
    deductionEnabled: enableDeduction,
    conversationsTotal: c.conversationsTotal,
    gradedConversations: c.gradedConversations,
    conversationsResolved: c.conversationsResolved,
    conversationsResolvedPct: Number(((100 * c.conversationsResolved) / Math.max(1, c.gradedConversations)).toFixed(1)),
    gradedTurns: c.gradedTurns,
    turnsRight: c.right,
    turnsWrong: c.wrong,
    turnsUnanswered: c.unanswered,
    gradedTurnPct: Number(((100 * c.right) / Math.max(1, c.gradedTurns)).toFixed(1)),
    finalQuestionsTotal,
    finalQuestionsRight,
    finalQuestionPct: Number(((100 * finalQuestionsRight) / Math.max(1, finalQuestionsTotal)).toFixed(1)),
    emptyPolicyTurns: c.emptyPolicyTurns,
    turnsTotal: c.turnsTotal,
    emptyPolicyTurnPct: Number(((100 * c.emptyPolicyTurns) / Math.max(1, c.turnsTotal)).toFixed(1)),
    medianTurnMs: median(turnLatencies),
    meanTurnMs: rep.meanTurnLatencyMs,
    counts: c,
    bySlice,
    firstErrorInChain: {
      byStage: firstErrorByStage,
      byTurn: firstErrorByTurn
    }
  }
}

// Diagnose the earliest breakdown stage in a multi-turn `vsallm-dev` rollout
function diagnoseVsallmDevChain(conv, exchanges) {
  const n = exchanges.length
  for (let ti = 0; ti < n - 1; ti++) {
    const ex = exchanges[ti]
    if (ex?.policyEmptyStop || !(ex?.calls?.length > 0)) {
      return {firstErrorStage: 'setup_policy_empty_stop', firstErrorTurn: ti}
    }
    const allRejected = (ex.outcomes ?? []).length > 0 && (ex.outcomes ?? []).every(o => o?.status === 'rejected')
    if (allRejected) {
      return {firstErrorStage: 'setup_tool_rejected', firstErrorTurn: ti}
    }
    const onlySocialOnStatement = (ex.calls ?? []).every(c => c?.type === 'tool.dialog-say')
    if (onlySocialOnStatement && !/^(?:hi|hello|hey|thanks|thank you)\b/i.test(String(conv.turns?.[ti] ?? '').trim())) {
      return {firstErrorStage: 'setup_not_stored_social_only', firstErrorTurn: ti}
    }
  }

  const lastIdx = Math.max(0, n - 1)
  const lastEx = exchanges[lastIdx]
  if (!lastEx || lastEx.policyEmptyStop || !(lastEx.calls?.length > 0)) {
    return {firstErrorStage: 'query_policy_empty_stop', firstErrorTurn: lastIdx}
  }
  const lastCalls = lastEx.calls ?? []
  const lastOutcomes = lastEx.outcomes ?? []
  if (lastOutcomes.length > 0 && lastOutcomes.every(o => o?.status === 'rejected')) {
    return {firstErrorStage: 'query_tool_rejected', firstErrorTurn: lastIdx}
  }
  if (
    lastCalls.every(
      c =>
        c?.type === 'tool.dialog-say' &&
        c?.args?.act !== 'act.no-answer' &&
        !String(c?.args?.about ?? '').startsWith('wm.n')
    )
  ) {
    return {firstErrorStage: 'query_social_courtesy_only', firstErrorTurn: lastIdx}
  }
  if (
    lastCalls.every(c => c?.type === 'tool.session-remember' || c?.type === 'tool.reason-assert')
  ) {
    return {firstErrorStage: 'query_treated_as_statement', firstErrorTurn: lastIdx}
  }
  if (
    conv.goldKind === 'answer' &&
    lastOutcomes.some(o => o?.status === 'miss') &&
    !lastOutcomes.some(o => o?.status === 'found')
  ) {
    return {firstErrorStage: 'query_lookup_or_deduction_miss', firstErrorTurn: lastIdx}
  }
  return {firstErrorStage: 'query_wrong_value_or_verdict', firstErrorTurn: lastIdx}
}

async function rolloutVsallmDev(casesPath, model, env, enableDeduction) {
  const cases = readJsonl(casesPath)
  const kb = env.makeKb()
  const preds = []
  let emptyTurns = 0
  let totalTurns = 0

  for (const c of cases) {
    const session = createCognitiveSession({
      policy: model,
      reader: env.reader,
      kb,
      config: env.config,
      enableDeduction
    })
    const exchanges = []
    let lastRes = null
    let convMs = 0
    for (const msg of c.turns ?? []) {
      totalTurns++
      lastRes = await session.send(msg)
      exchanges.push(lastRes.exchange)
      if (lastRes.exchange?.policyEmptyStop) emptyTurns++
      convMs += lastRes.exchange?.timings?.totalMs ?? 0
    }
    const diag = diagnoseVsallmDevChain(c, exchanges)
    preds.push({
      id: c.id,
      reply: String(lastRes?.replyText ?? ''),
      ms: Number((lastRes?.exchange?.timings?.totalMs ?? convMs).toFixed(2)),
      convTotalMs: Number(convMs.toFixed(2)),
      policyEmptyStop: Boolean(lastRes?.exchange?.policyEmptyStop),
      firstErrorStage: diag.firstErrorStage,
      firstErrorTurn: diag.firstErrorTurn,
      turnTraces: exchanges.map((ex, idx) => ({
        turn: idx,
        policyEmptyStop: Boolean(ex?.policyEmptyStop),
        calls: (ex?.calls ?? []).map(cl => cl?.type),
        statuses: (ex?.outcomes ?? []).map(o => o?.status)
      }))
    })
  }

  return {
    preds,
    turnStats: {
      totalTurns,
      emptyTurns,
      emptyTurnPct: Number(((100 * emptyTurns) / Math.max(1, totalTurns)).toFixed(1))
    }
  }
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }

  const weightsPath = resolve(opt('--weights', resolve(ROOT, 'weights/vsallm-runA.zip')))
  const indepValPath = resolve(opt('--indep-val', resolve(ROOT, 'eval/independent-everyday-val.jsonl')))
  const vsallmDevPath = resolve(
    opt('--vsallm-dev', resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl'))
  )
  const outDir = resolve(opt('--out-dir', resolve(ROOT, 'runs/step2-diag')))
  mkdirSync(outDir, {recursive: true})

  assert(existsSync(weightsPath), `Missing policy weights archive: ${weightsPath}`)
  assert(existsSync(indepValPath), `Missing independent validation set: ${indepValPath}`)

  const env = await loadBrowserParityEnv()
  const model = await loadModelFromZip(weightsPath, env)
  const weightsSha256 = sha256File(weightsPath)

  // 1. Evaluate `eval/independent-everyday-val.jsonl` (Deduction ON vs Deduction OFF)
  const indepOn = await evalIndependentEverydayVal(indepValPath, model, env, true)
  const indepOff = await evalIndependentEverydayVal(indepValPath, model, env, false)
  const indepReport = {
    suite: 'eval/independent-everyday-val.jsonl',
    weightsPath,
    weightsSha256,
    note: 'Pre-retrain diagnostic with Round-1 weights (untrained on Step 2 @wm.f*, @v*, min/max, field.pet).',
    deductionOn: indepOn,
    deductionOff: indepOff,
    deltaOnMinusOff: {
      conversationsResolvedPct: Number((indepOn.conversationsResolvedPct - indepOff.conversationsResolvedPct).toFixed(1)),
      gradedTurnPct: Number((indepOn.gradedTurnPct - indepOff.gradedTurnPct).toFixed(1)),
      finalQuestionPct: Number((indepOn.finalQuestionPct - indepOff.finalQuestionPct).toFixed(1))
    }
  }
  const indepOutPath = join(outDir, 'indep-everyday-val-runA.json')
  writeFileSync(indepOutPath, JSON.stringify(indepReport, null, 2) + '\n', 'utf8')
  console.log(`=== eval/independent-everyday-val.jsonl (${weightsPath}) ===`)
  console.log(
    JSON.stringify(
      {
        deductionOn: {
          convResolvedPct: indepOn.conversationsResolvedPct,
          gradedTurnPct: indepOn.gradedTurnPct,
          finalQuestionPct: indepOn.finalQuestionPct,
          emptyPolicyTurns: `${indepOn.emptyPolicyTurns}/${indepOn.turnsTotal} (${indepOn.emptyPolicyTurnPct}%)`,
          medianTurnMs: indepOn.medianTurnMs,
          bySliceFinalPct: Object.fromEntries(Object.entries(indepOn.bySlice).map(([k, v]) => [k, v.finalRightPct])),
          firstErrorInChain: indepOn.firstErrorInChain
        },
        deductionOff: {
          convResolvedPct: indepOff.conversationsResolvedPct,
          gradedTurnPct: indepOff.gradedTurnPct,
          finalQuestionPct: indepOff.finalQuestionPct,
          emptyPolicyTurns: `${indepOff.emptyPolicyTurns}/${indepOff.turnsTotal} (${indepOff.emptyPolicyTurnPct}%)`,
          medianTurnMs: indepOff.medianTurnMs,
          bySliceFinalPct: Object.fromEntries(Object.entries(indepOff.bySlice).map(([k, v]) => [k, v.finalRightPct])),
          firstErrorInChain: indepOff.firstErrorInChain
        },
        deltaOnMinusOff: indepReport.deltaOnMinusOff
      },
      null,
      2
    )
  )

  // 2. Evaluate `nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl` (read-only!) if present
  if (existsSync(vsallmDevPath)) {
    const devOn = await rolloutVsallmDev(vsallmDevPath, model, env, true)
    const devOff = await rolloutVsallmDev(vsallmDevPath, model, env, false)

    const predsOnPath = join(outDir, 'vsallm-dev-preds-on.jsonl')
    const predsOffPath = join(outDir, 'vsallm-dev-preds-off.jsonl')
    const devReportPath = join(outDir, 'vsallm-dev-report.json')

    writeFileSync(predsOnPath, devOn.preds.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8')
    writeFileSync(predsOffPath, devOff.preds.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8')

    const scorerPath = join(dirname(vsallmDevPath), 'score-vsallm-dev.mjs')
    assert(existsSync(scorerPath), `Missing official scorer at ${scorerPath}`)
    const scorerStdout = execFileSync(
      process.execPath,
      [scorerPath, vsallmDevPath, predsOnPath, '--deduction-off', predsOffPath, '--out', devReportPath],
      {encoding: 'utf8'}
    )
    console.log('\n' + scorerStdout.trim())

    const scoredDoc = JSON.parse(readFileSync(devReportPath, 'utf8'))
    scoredDoc.weightsPath = weightsPath
    scoredDoc.weightsSha256 = weightsSha256
    scoredDoc.turnEmptyStopStats = {
      deductionOn: devOn.turnStats,
      deductionOff: devOff.turnStats
    }
    scoredDoc.note =
      'Pre-retrain diagnostic with Round-1 weights (untrained on Step 2 @wm.f*, @v*, min/max, field.pet).'
    writeFileSync(devReportPath, JSON.stringify(scoredDoc, null, 2) + '\n', 'utf8')
    console.log(
      '\nvsallm-dev firstErrorInChain (Deduction ON):',
      JSON.stringify(scoredDoc.deductionOn?.firstErrorInChain ?? null)
    )
    console.log(
      'vsallm-dev firstErrorInChain (Deduction OFF):',
      JSON.stringify(scoredDoc.deductionOff?.firstErrorInChain ?? null)
    )
    console.log('vsallm-dev turnEmptyStopStats:', JSON.stringify(scoredDoc.turnEmptyStopStats))
  }
}

await main()
