#!/usr/bin/env node
// Checkpoint Selector Strictly on `vsallm-dev/conversations.jsonl` (`scripts/select-on-vsallm-dev.mjs`).
//
// Evaluates candidate policy archives via free multi-turn browser-parity rollouts (`chunker-i8.sc.gz` +
// `kernels.wasm` + `commonsense.json.gz` + lazy `.json.gz` KB shards + `createCognitiveSession`) under
// BOTH Deduction ON and Deduction OFF, scores them with the official conclusion-span scorer
// (`nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs`), and promotes the winner
// to `--promote` (NEVER selecting on `coreVal400`!).

import assert from 'node:assert/strict'
import {cpSync, existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {dirname, join, resolve, basename} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')

const readJsonl = p =>
  readFileSync(p, 'utf8')
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean)
    .map(JSON.parse)

const sha256File = p => createHash('sha256').update(readFileSync(p)).digest('hex')

function medianOf(nums) {
  if (!nums.length) return 0
  const s = [...nums].sort((a, b) => a - b)
  const mid = Math.floor(s.length / 2)
  return s.length % 2 === 1 ? Number(s[mid].toFixed(2)) : Number(((s[mid - 1] + s[mid]) / 2).toFixed(2))
}

// Classify an empty/rejected turn's exact policy/execution stop symptom into 4 mutually exclusive buckets:
//   - `explicit_stop_before_call`
//   - `all_calls_rejected`
//   - `missing_arg_ref`
//   - `step_limit_reached`
function classifyExchangeStopSymptom(ex) {
  if (!ex) return 'explicit_stop_before_call'
  const parts = ex.partTraces ?? []
  const calls = ex.calls ?? []
  const outcomes = ex.outcomes ?? []

  const hasMissingArgRef =
    parts.some(pt => pt?.stopReason === 'missing-slot') ||
    outcomes.some(o => /^missing-slot:|^missing-|^unresolved-ref/i.test(String(o?.reason ?? '')))
  if (hasMissingArgRef) return 'missing_arg_ref'

  if (calls.length === 0) return 'explicit_stop_before_call'

  const hitStepLimit = parts.some(pt => pt?.stopReason === 'max-calls-reached')
  if (hitStepLimit && (ex.policyEmptyStop || ex.replyStatus === 'unanswered')) {
    return 'step_limit_reached'
  }

  if (outcomes.length > 0 && outcomes.every(o => o?.status === 'rejected')) {
    return 'all_calls_rejected'
  }

  if (ex.policyEmptyStop) {
    return hitStepLimit ? 'step_limit_reached' : 'explicit_stop_before_call'
  }
  return null
}

function diagnoseVsallmDevChain(conv, exchanges) {
  const n = exchanges.length
  const policyChosenActions = exchanges.map(ex => {
    const calls = ex?.calls ?? []
    return calls.length ? calls.map(c => c?.type || 'unknown') : ['STOP']
  })
  let firstUnstoredSetupTurn = -1
  let firstStopSymptom = null
  let firstStopTurn = -1

  for (let ti = 0; ti < n - 1; ti++) {
    const ex = exchanges[ti]
    const sym = classifyExchangeStopSymptom(ex)
    if (sym && firstStopTurn < 0) {
      firstStopSymptom = sym
      firstStopTurn = ti
    }
    const calls = ex?.calls ?? []
    const outcomes = ex?.outcomes ?? []
    const committedAnyState = outcomes.some(
      (o, oi) =>
        o?.status === 'found' &&
        ['tool.session-remember', 'tool.reason-assert', 'tool.session-apply-correction'].includes(calls[oi]?.type)
    )
    const isPureGreeting = /^(?:hi|hello|hey|thanks|thank you)\b/i.test(String(conv.turns?.[ti] ?? '').trim())
    if (!committedAnyState && !isPureGreeting && firstUnstoredSetupTurn < 0) {
      firstUnstoredSetupTurn = ti
    }
  }

  if (firstStopTurn >= 0) {
    return {
      firstErrorStage: `setup_${firstStopSymptom}`,
      firstObservedSymptom: firstStopSymptom,
      firstErrorTurn: firstStopTurn,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  if (firstUnstoredSetupTurn >= 0) {
    return {
      firstErrorStage: 'setup_not_stored_social_only',
      firstObservedSymptom: 'setup_not_stored_social_only',
      firstErrorTurn: firstUnstoredSetupTurn,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }

  const lastIdx = Math.max(0, n - 1)
  const lastEx = exchanges[lastIdx]
  const lastSym = classifyExchangeStopSymptom(lastEx)
  if (lastSym) {
    return {
      firstErrorStage: `query_${lastSym}`,
      firstObservedSymptom: lastSym,
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  const lastCalls = lastEx?.calls ?? []
  const lastOutcomes = lastEx?.outcomes ?? []
  if (
    lastCalls.every(
      c =>
        c?.type === 'tool.dialog-say' &&
        c?.args?.act !== 'act.no-answer' &&
        !String(c?.args?.about ?? '').startsWith('wm.n')
    )
  ) {
    return {
      firstErrorStage: 'query_social_courtesy_only',
      firstObservedSymptom: 'query_social_courtesy_only',
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  if (lastCalls.every(c => c?.type === 'tool.session-remember' || c?.type === 'tool.reason-assert')) {
    return {
      firstErrorStage: 'query_treated_as_statement',
      firstObservedSymptom: 'query_treated_as_statement',
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  if (
    conv.goldKind === 'answer' &&
    lastOutcomes.some(o => o?.status === 'miss') &&
    !lastOutcomes.some(o => o?.status === 'found')
  ) {
    return {
      firstErrorStage: 'query_lookup_or_deduction_miss',
      firstObservedSymptom: 'query_lookup_or_deduction_miss',
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  return {
    firstErrorStage: 'query_wrong_value_or_verdict',
    firstObservedSymptom: 'query_wrong_value_or_verdict',
    firstErrorTurn: lastIdx,
    firstUnstoredSetupTurn,
    policyChosenActions
  }
}

async function loadEnv() {
  assert(existsSync(CHUNKER_PATH), `Missing chunker at ${CHUNKER_PATH}`)
  const config = await compileVsaLlmMenu()
  const chunkerBuf = readFileSync(CHUNKER_PATH)
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const csBuf = existsSync(CS_PATH) ? readFileSync(CS_PATH) : null
  const reader = await openSyntaxReader(chunkerBuf, {wasm: wasmBuf, allowTestChunker: false})
  const cs = csBuf ? await loadCommonsense(csBuf) : null

  const catalogDir = resolveDefaultCatalogDir()
  const catalogJsonSha = sha256File(join(catalogDir, 'catalog.json'))
  const kbShardsDir = resolve(ROOT, 'runs/eval-kb-shards')
  const manifestPath = join(kbShardsDir, 'manifest.json')
  const stampPath = join(kbShardsDir, '.catalog-sha256')
  const currentStamp = existsSync(stampPath) ? readFileSync(stampPath, 'utf8').trim() : ''
  if (
    !existsSync(manifestPath) ||
    !existsSync(join(kbShardsDir, 'procedures.json.gz')) ||
    currentStamp !== catalogJsonSha
  ) {
    mkdirSync(kbShardsDir, {recursive: true})
    exportKbShards({catalogDir, outDir: kbShardsDir})
    writeFileSync(stampPath, catalogJsonSha + '\n')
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
  return {config, reader, wasmBuf, makeKb}
}

async function rolloutCases(cases, model, env, enableDeduction) {
  const kb = env.makeKb()
  const preds = []
  let emptyTurns = 0
  let totalTurns = 0
  const turnStopReasons = {
    explicit_stop_before_call: 0,
    all_calls_rejected: 0,
    missing_arg_ref: 0,
    step_limit_reached: 0
  }
  const firstObservedSymptomCounts = {
    explicit_stop_before_call: 0,
    all_calls_rejected: 0,
    missing_arg_ref: 0,
    step_limit_reached: 0
  }
  const finalTurnLatencies = []
  const convTotalLatencies = []
  const warmTurnLatencies = []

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
      const ex = lastRes.exchange
      exchanges.push(ex)
      const tMs = ex?.timings?.totalMs ?? 0
      convMs += tMs
      if (totalTurns > 25) warmTurnLatencies.push(tMs)
      if (ex?.policyEmptyStop) emptyTurns++
      const sym = classifyExchangeStopSymptom(ex)
      if (sym && Object.hasOwn(turnStopReasons, sym)) {
        turnStopReasons[sym]++
      }
    }
    const finalTurnMs = Number((lastRes?.exchange?.timings?.totalMs ?? convMs).toFixed(2))
    const convTotalMs = Number(convMs.toFixed(2))
    finalTurnLatencies.push(finalTurnMs)
    convTotalLatencies.push(convTotalMs)

    const diag = diagnoseVsallmDevChain(c, exchanges)
    if (Object.hasOwn(firstObservedSymptomCounts, diag.firstObservedSymptom)) {
      firstObservedSymptomCounts[diag.firstObservedSymptom]++
    }
    preds.push({
      id: c.id,
      reply: String(lastRes?.replyText ?? ''),
      ms: finalTurnMs,
      finalTurnMs,
      convTotalMs,
      policyEmptyStop: Boolean(lastRes?.exchange?.policyEmptyStop),
      firstErrorStage: diag.firstErrorStage,
      firstObservedSymptom: diag.firstObservedSymptom,
      firstErrorTurn: diag.firstErrorTurn,
      firstUnstoredSetupTurn: diag.firstUnstoredSetupTurn,
      policyChosenActions: diag.policyChosenActions
    })
  }
  return {
    preds,
    timingSummary: {
      finalTurnMedianMs: medianOf(finalTurnLatencies),
      convTotalMedianMs: medianOf(convTotalLatencies),
      warmTurnMedianMs: medianOf(warmTurnLatencies)
    },
    turnStats: {
      totalTurns,
      emptyTurns,
      emptyTurnPct: Number(((100 * emptyTurns) / Math.max(1, totalTurns)).toFixed(1)),
      stopReasons: turnStopReasons,
      firstObservedSymptomCounts
    }
  }
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => {
    const i = args.indexOf(f)
    return i >= 0 ? args[i + 1] : d
  }
  const candSpec = opt('--candidates', '')
  const promotePath = opt('--promote', null)
  const outDir = resolve(opt('--out-dir', resolve(ROOT, 'runs/vsallm-dev-select')))
  const outJson = opt('--out', join(outDir, 'selection.json'))
  const casesPath = resolve(
    opt('--vsallm-dev', resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl'))
  )
  const scorerPath = join(dirname(casesPath), 'score-vsallm-dev.mjs')

  assert(candSpec, 'Requires --candidates label1=path1,label2=path2 (or path)')
  assert(existsSync(casesPath), `Missing vsallm-dev conversations at ${casesPath}`)
  assert(existsSync(scorerPath), `Missing official scorer at ${scorerPath}`)
  mkdirSync(outDir, {recursive: true})

  const env = await loadEnv()
  const cases = readJsonl(casesPath)
  const results = []

  for (const pair of candSpec.split(',').filter(Boolean)) {
    const eqIdx = pair.indexOf('=')
    const relP = eqIdx >= 0 ? pair.slice(eqIdx + 1) : pair
    const label = eqIdx >= 0 ? pair.slice(0, eqIdx) : basename(relP, '.zip')
    const fullP = resolve(relP)
    if (!existsSync(fullP)) continue
    const buf = readFileSync(fullP)
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
    const model = await createVsaModel({archiveBytes: ab, wasmBytes: env.wasmBuf, config: env.config})

    const devOn = await rolloutCases(cases, model, env, true)
    const devOff = await rolloutCases(cases, model, env, false)

    const predsOnPath = join(outDir, `${label}-preds-on.jsonl`)
    const predsOffPath = join(outDir, `${label}-preds-off.jsonl`)
    const repPath = join(outDir, `${label}-report.json`)
    writeFileSync(predsOnPath, devOn.preds.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8')
    writeFileSync(predsOffPath, devOff.preds.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8')

    execFileSync(
      process.execPath,
      [scorerPath, casesPath, predsOnPath, '--deduction-off', predsOffPath, '--out', repPath],
      {encoding: 'utf8'}
    )
    const scored = JSON.parse(readFileSync(repPath, 'utf8'))
    const onOverall = {
      ...scored.deductionOn.overall,
      finalTurnMedianMs: devOn.timingSummary.finalTurnMedianMs,
      convTotalMedianMs: devOn.timingSummary.convTotalMedianMs,
      warmTurnMedianMs: devOn.timingSummary.warmTurnMedianMs
    }
    const offOverall = {
      ...scored.deductionOff.overall,
      finalTurnMedianMs: devOff.timingSummary.finalTurnMedianMs,
      convTotalMedianMs: devOff.timingSummary.convTotalMedianMs,
      warmTurnMedianMs: devOff.timingSummary.warmTurnMedianMs
    }
    results.push({
      label,
      archivePath: fullP,
      sha256: sha256File(fullP),
      bytes: buf.length,
      argConditioning: model.manifest?.argConditioning ?? 'none',
      parameters: model.parameterCount,
      deductionOnOverall: onOverall,
      deductionOffOverall: offOverall,
      finalTurnMedianMs: {deductionOn: devOn.timingSummary.finalTurnMedianMs, deductionOff: devOff.timingSummary.finalTurnMedianMs},
      convTotalMedianMs: {deductionOn: devOn.timingSummary.convTotalMedianMs, deductionOff: devOff.timingSummary.convTotalMedianMs},
      warmTurnMedianMs: {deductionOn: devOn.timingSummary.warmTurnMedianMs, deductionOff: devOff.timingSummary.warmTurnMedianMs},
      deltaRightPct: scored.deltaOnMinusOff?.overallDeltaRightPct ?? 0,
      turnEmptyStopStats: {deductionOn: devOn.turnStats, deductionOff: devOff.turnStats},
      byKindOn: scored.deductionOn.byKind,
      byKindOff: scored.deductionOff.byKind,
      firstErrorInChainOn: scored.deductionOn.firstErrorInChain ?? null,
      firstErrorInChainOff: scored.deductionOff.firstErrorInChain ?? null
    })
    console.error(
      `[select-vsallm-dev] ${label}: ON=${onOverall.rightPct}% (${onOverall.right}/${onOverall.total}, wrong=${onOverall.wrongPct}%), OFF=${offOverall.rightPct}%, finalTurnMedianMs=${onOverall.finalTurnMedianMs}, convTotalMedianMs=${onOverall.convTotalMedianMs}, emptyTurns=${devOn.turnStats.emptyTurnPct}%`
    )
  }

  assert(results.length > 0, 'No candidate archives found to evaluate')
  // Stage 1 hygiene: break ties on `Deduction ON` `right` by FEWER `wrong` ON before `Deduction OFF`!
  results.sort(
    (a, b) =>
      b.deductionOnOverall.right - a.deductionOnOverall.right ||
      a.deductionOnOverall.wrong - b.deductionOnOverall.wrong ||
      b.deductionOffOverall.right - a.deductionOffOverall.right ||
      a.turnEmptyStopStats.deductionOn.emptyTurns - b.turnEmptyStopStats.deductionOn.emptyTurns
  )
  const winner = results[0]

  if (promotePath) {
    const dst = resolve(promotePath)
    mkdirSync(dirname(dst), {recursive: true})
    cpSync(winner.archivePath, dst)
  }

  const summary = {
    selectionDataset: 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl (NEVER coreVal400)',
    scorer: 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs',
    selectedWinner: winner.label,
    promotedTo: promotePath ? resolve(promotePath) : null,
    winnerSha256: winner.sha256,
    winnerBytes: winner.bytes,
    winnerDeductionOn: winner.deductionOnOverall,
    winnerDeductionOff: winner.deductionOffOverall,
    candidates: results
  }
  writeFileSync(resolve(outJson), JSON.stringify(summary, null, 2) + '\n', 'utf8')
  console.log(JSON.stringify(summary, null, 2))
}

await main()
