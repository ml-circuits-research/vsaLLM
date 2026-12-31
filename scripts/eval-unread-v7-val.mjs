#!/usr/bin/env node
// Blind Aggregate Evaluator for Unread `vsallm-public-train-v7/authored/val.jsonl.gz` (257 cases).
//
// Strictly read-only & aggregate-only: NEVER prints individual `val.jsonl.gz` prompts or replies
// so the split stays completely unread for promotion gating (Opus Review 18 §1, §3.1, §3.2, §6).
//
// Usage:
//   node scripts/eval-unread-v7-val.mjs --archives v4=runs/archived-weights/vsallm-r4-v4.zip,v5=runs/fits/v5-succ-soup.zip [--out runs/eval-v7-val.json]

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {dirname, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'
import {scoreSingleCase} from '../../nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../wireVM-webmeet'))
  ? resolve(ROOT, '..')
  : resolve(ROOT, '../..')

const VAL_PATH = resolve(
  SOPWORLDS,
  'sop-llm-dataset/datasets/common/simulation/batches/vsallm-public-train-v7/authored/val.jsonl.gz'
)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')

const sha256File = p => createHash('sha256').update(readFileSync(p)).digest('hex')
const stripField = s => String(s ?? '').replace(/^field\./, '').trim().toLowerCase()
const ACK_REPLY_RE = /^(?:got it|i see|ok(?:ay)?|sure|noted|alright|understood|fair enough|thanks?|sounds good)[.!,\s]*$/i

function pct(n, d) {
  return d === 0 ? 0 : Number(((100 * n) / d).toFixed(1))
}

function medianOf(nums) {
  if (!nums.length) return 0
  const s = [...nums].sort((a, b) => a - b)
  const m = Math.floor(s.length / 2)
  return s.length % 2 === 1 ? Number(s[m].toFixed(2)) : Number(((s[m - 1] + s[m]) / 2).toFixed(2))
}

async function ensureEvalShards(shardsDir) {
  const indexPath = resolve(shardsDir, 'index.json')
  if (!existsSync(indexPath)) {
    const catalogDir = resolveDefaultCatalogDir()
    mkdirSync(shardsDir, {recursive: true})
    exportKbShards({catalogDir, outDir: shardsDir})
  }
  const shardManifest = JSON.parse(readFileSync(indexPath, 'utf8'))
  const readGzipJson = async p => {
    if (!existsSync(p)) return null
    const gz = readFileSync(p)
    const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))
    const payload = JSON.parse(await new Response(stream).text())
    return {payload, bytes: gz.length}
  }
  const catalog = createBrowserCatalog({
    manifest: shardManifest,
    loadDomainIndex: async domain => readGzipJson(resolve(shardsDir, `${domain}.index.json.gz`)),
    loadDomainBucket: async (domain, bucket) =>
      readGzipJson(resolve(shardsDir, `${domain}-b${String(bucket).padStart(2, '0')}.json.gz`)),
    loadDomainShard: async domain => readGzipJson(resolve(shardsDir, `${domain}.json.gz`))
  })
  return catalog
}

async function evaluateArchiveOnV7Val({label, archivePath, cases, config, reader, cs, catalog, enableDeduction}) {
  const raw = readFileSync(archivePath)
  const sha = sha256File(archivePath)
  const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const policy = await createVsaModel({archiveBytes: ab, wasmBytes, config})

  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()

  let right = 0
  let wrong = 0
  let noAnswer = 0
  let empty = 0
  let recallTotal = 0
  let recallFieldExact = 0
  let requestedFieldExact = 0
  let recallRenderedValueExact = 0
  let recallFieldWrong = 0
  let recallNoCall = 0
  let correctionTotal = 0
  let activeValueAfterCorrectionExact = 0
  let nonCorrectedSlotsIntact = 0
  let questionAckCount = 0
  let questionDialogOnlyCount = 0
  const byKind = {}
  const latencies = []

  for (const c of cases) {
    const sess = createCognitiveSession({policy, reader, kb, config, enableDeduction})
    let lastRes = null
    for (const t of c.turns) {
      lastRes = await sess.send(t.say)
    }
    const ex = lastRes?.exchange
    const replyText = String(lastRes?.replyText ?? '').trim()
    if (typeof ex?.elapsedMs === 'number') latencies.push(ex.elapsedMs)

    const verdict = scoreSingleCase(c, {id: c.id, reply: replyText, replyText})
    if (verdict === 'right') right++
    else if (verdict === 'wrong') wrong++
    else if (verdict === 'empty') empty++
    else noAnswer++

    const kindKey = String(c.kind || c.group || c.sourceDataset || 'other')
    if (!byKind[kindKey]) byKind[kindKey] = {total: 0, right: 0, wrong: 0, noAnswer: 0, empty: 0}
    byKind[kindKey].total++
    if (verdict === 'right') byKind[kindKey].right++
    else if (verdict === 'wrong') byKind[kindKey].wrong++
    else if (verdict === 'empty') byKind[kindKey].empty++
    else byKind[kindKey].noAnswer++

    // Check question-answered-with-ack & dialog-only (`Opus §3.2`)
    const lastTurn = c.turns.at(-1)
    const calls = ex?.calls ?? []
    const lastReplyLow = replyText.toLowerCase()
    const isAckReply = ACK_REPLY_RE.test(lastReplyLow)
    const isQuestionTurn = /\?/.test(String(lastTurn?.say ?? ''))
    if (isQuestionTurn) {
      if (isAckReply) questionAckCount++
      if (
        calls.length > 0 &&
        calls.every(cl => cl?.type === 'tool.dialog-say') &&
        ['act.ack', 'act.interest'].includes(String(calls[0]?.args?.act ?? ''))
      ) {
        questionDialogOnlyCount++
      }
    }

    // Separate `requestedFieldExact`, `recallFieldExact`, `renderedValueExact`, and `activeValueAfterCorrectionExact` (`Astra §2`)
    const goldPartCalls = (lastTurn?.partCalls ?? []).flat()
    const goldRecall = goldPartCalls.find(cl => cl?.type === 'tool.session-recall')
    const hadCorrectionTurn = c.turns.slice(0, -1).some(t =>
      (t?.partCalls ?? []).flat().some(cl => cl?.type === 'tool.session-remember' || cl?.type === 'tool.session-apply-correction')
    ) && c.turns.slice(0, -1).length >= 2
    if (goldRecall) {
      recallTotal++
      if (verdict === 'right') recallRenderedValueExact++
      const goldField = stripField(goldRecall.args?.field)
      const predRecalls = calls.filter(cl => cl?.type === 'tool.session-recall')
      if (!predRecalls.length) {
        recallNoCall++
      } else {
        const predFields = predRecalls.map(cl => stripField(cl.args?.field))
        const outFields = (ex?.outcomes ?? [])
          .filter(o => o?.field && String(o?.origin ?? '').includes('session-recall'))
          .map(o => stripField(o.field))
        if (predFields.includes(goldField)) requestedFieldExact++
        if (predFields.includes(goldField) || outFields.includes(goldField)) {
          recallFieldExact++
        } else {
          recallFieldWrong++
        }
      }
      if (hadCorrectionTurn) {
        correctionTotal++
        const stFacts = (sess.getState()?.facts ?? []).filter(f => f && !f.retracted)
        const activeMatch = stFacts.findLast(f => stripField(f.field) === goldField)
        const goldForms = [...(c.goldAnswers ?? []), ...(c.acceptedAnswers ?? [])]
          .map(a => String(a ?? '').toLowerCase().trim())
          .filter(Boolean)
        const activeValLow = String(activeMatch?.value ?? '').toLowerCase().trim()
        if (activeValLow && goldForms.some(gf => activeValLow.includes(gf) || gf.includes(activeValLow))) {
          activeValueAfterCorrectionExact++
        }
        const otherGoldFields = new Set(
          c.turns
            .slice(0, -1)
            .flatMap(t => (t?.partCalls ?? []).flat())
            .filter(cl => cl?.type === 'tool.session-remember' && stripField(cl.args?.field) !== goldField)
            .map(cl => stripField(cl.args?.field))
            .filter(Boolean)
        )
        if ([...otherGoldFields].every(of => stFacts.some(f => stripField(f.field) === of && f.value))) {
          nonCorrectedSlotsIntact++
        }
      }
    }
  }

  const total = cases.length
  return {
    label,
    archivePath,
    archiveSha256: sha,
    deductionEnabled: enableDeduction,
    overall: {
      total,
      right,
      wrong,
      noAnswer,
      empty,
      rightPct: pct(right, total),
      wrongPct: pct(wrong, total),
      noAnswerPct: pct(noAnswer, total),
      emptyPct: pct(empty, total),
      medianMs: medianOf(latencies)
    },
    recallFieldAudit: {
      recallTotal,
      requestedFieldExact,
      requestedFieldAccuracyPct: pct(requestedFieldExact, recallTotal),
      recallFieldExact,
      recallFieldWrong,
      recallNoCall,
      recallFieldAccuracyPct: pct(recallFieldExact, recallTotal),
      recallFieldConditionalAccPct: pct(recallFieldExact, recallFieldExact + recallFieldWrong),
      renderedValueExact: recallRenderedValueExact,
      renderedValueAccuracyPct: pct(recallRenderedValueExact, recallTotal)
    },
    correctionAudit: {
      correctionTotal,
      activeValueAfterCorrectionExact,
      activeValueAccuracyPct: pct(activeValueAfterCorrectionExact, correctionTotal),
      nonCorrectedSlotsIntact,
      nonCorrectedSlotsIntactPct: pct(nonCorrectedSlotsIntact, correctionTotal)
    },
    questionAckAudit: {
      questionAckReplies: questionAckCount,
      questionDialogAckOrInterestCalls: questionDialogOnlyCount
    },
    byKind: Object.fromEntries(
      Object.entries(byKind)
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([k, v]) => [
          k,
          {
            ...v,
            rightPct: pct(v.right, v.total),
            wrongPct: pct(v.wrong, v.total)
          }
        ])
    )
  }
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => {
    const i = args.indexOf(f)
    return i >= 0 ? args[i + 1] : d
  }
  const archivesArg = opt('--archives', '')
  const outPath = opt('--out', resolve(ROOT, 'runs/eval-v7-val.json'))
  const shardsDir = resolve(opt('--shards-dir', resolve(ROOT, 'runs/eval-kb-shards')))
  const onlyOn = args.includes('--only-on')

  const entries = archivesArg
    .split(',')
    .map(s => s.trim())
    .filter(Boolean)
    .map(pair => {
      const idx = pair.indexOf('=')
      return idx > 0 ? [pair.slice(0, idx), resolve(pair.slice(idx + 1))] : [pair, resolve(pair)]
    })
  if (!entries.length) {
    throw Error('Usage: node scripts/eval-unread-v7-val.mjs --archives label1=path1.zip,label2=path2.zip [--out report.json]')
  }

  const cases = gunzipSync(readFileSync(VAL_PATH))
    .toString('utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l))

  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = await ensureEvalShards(shardsDir)

  const results = {}
  for (const [label, archivePath] of entries) {
    const on = await evaluateArchiveOnV7Val({label, archivePath, cases, config, reader, cs, catalog, enableDeduction: true})
    const off = onlyOn
      ? null
      : await evaluateArchiveOnV7Val({label, archivePath, cases, config, reader, cs, catalog, enableDeduction: false})
    results[label] = {deductionOn: on, ...(off ? {deductionOff: off} : {})}
    console.error(
      `[v7-val] ${label}: ON ${on.overall.right}/${on.overall.wrong}/${on.overall.noAnswer} (${on.overall.rightPct}%) | recallField ${on.recallFieldAudit.recallFieldExact}/${on.recallFieldAudit.recallTotal} (${on.recallFieldAudit.recallFieldAccuracyPct}%) | qAck=${on.questionAckAudit.questionAckReplies}`
    )
  }

  const report = {
    benchmark: 'vsallm-public-train-v7-val-unread',
    casesCount: cases.length,
    sourceSha256: sha256File(VAL_PATH),
    timestamp: new Date().toISOString(),
    results
  }
  mkdirSync(dirname(outPath), {recursive: true})
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n')
  console.log(JSON.stringify(report, null, 2))
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await main()
}
