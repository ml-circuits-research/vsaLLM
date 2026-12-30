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
import {dirname, join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolve(ROOT, '..')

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
  if (lastCalls.every(c => c?.type === 'tool.session-remember' || c?.type === 'tool.reason-assert')) {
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

async function loadEnv() {
  assert(existsSync(CHUNKER_PATH), `Missing chunker at ${CHUNKER_PATH}`)
  const config = await compileVsaLlmMenu()
  const chunkerBuf = readFileSync(CHUNKER_PATH)
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const csBuf = existsSync(CS_PATH) ? readFileSync(CS_PATH) : null
  const reader = await openSyntaxReader(chunkerBuf, {wasm: wasmBuf, allowTestChunker: false})
  const cs = csBuf ? await loadCommonsense(csBuf) : null

  const kbShardsDir = resolve(ROOT, 'runs/eval-kb-shards')
  if (!existsSync(join(kbShardsDir, 'manifest.json')) || !existsSync(join(kbShardsDir, 'procedures.json.gz'))) {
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
  return {config, reader, wasmBuf, makeKb}
}

async function rolloutCases(cases, model, env, enableDeduction) {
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
      firstErrorTurn: diag.firstErrorTurn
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

  assert(candSpec, 'Requires --candidates label1=path1,label2=path2')
  assert(existsSync(casesPath), `Missing vsallm-dev conversations at ${casesPath}`)
  assert(existsSync(scorerPath), `Missing official scorer at ${scorerPath}`)
  mkdirSync(outDir, {recursive: true})

  const env = await loadEnv()
  const cases = readJsonl(casesPath)
  const results = []

  for (const pair of candSpec.split(',').filter(Boolean)) {
    const [label, relP] = pair.split('=')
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
    results.push({
      label,
      archivePath: fullP,
      sha256: sha256File(fullP),
      bytes: buf.length,
      argConditioning: model.manifest?.argConditioning ?? 'none',
      parameters: model.parameterCount,
      deductionOnOverall: scored.deductionOn.overall,
      deductionOffOverall: scored.deductionOff.overall,
      deltaRightPct: scored.deltaOnMinusOff?.overallDeltaRightPct ?? 0,
      turnEmptyStopStats: {deductionOn: devOn.turnStats, deductionOff: devOff.turnStats},
      byKindOn: scored.deductionOn.byKind,
      byKindOff: scored.deductionOff.byKind,
      firstErrorInChainOn: scored.deductionOn.firstErrorInChain ?? null,
      firstErrorInChainOff: scored.deductionOff.firstErrorInChain ?? null
    })
    console.error(
      `[select-vsallm-dev] ${label}: ON=${scored.deductionOn.overall.rightPct}% (${scored.deductionOn.overall.right}/${scored.deductionOn.overall.total}, wrong=${scored.deductionOn.overall.wrongPct}%), OFF=${scored.deductionOff.overall.rightPct}%, emptyTurns=${devOn.turnStats.emptyTurnPct}%`
    )
  }

  assert(results.length > 0, 'No candidate archives found to evaluate')
  results.sort(
    (a, b) =>
      b.deductionOnOverall.right - a.deductionOnOverall.right ||
      b.deductionOffOverall.right - a.deductionOffOverall.right ||
      a.deductionOnOverall.wrong - b.deductionOnOverall.wrong ||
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
