#!/usr/bin/env node
// Evaluator for `eval/independent-public-unfiltered-val.jsonl` (120 pre-filter public cases)
// plus per-conversation `graphs_in_words` retention diagnostic (`Astra Review 19 §1.2`).
//
// Usage:
//   node scripts/eval-unfiltered-public-val.mjs --archives v4=...,v5=... [--out runs/eval-unfiltered.json] [--with-graph-retention runs/eval-v6b-gate]

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {dirname, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'
import {scoreSingleCase} from '../../nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../wireVM-webmeet')) ? resolve(ROOT, '..') : resolve(ROOT, '../..')
const UNFILT_PATH = resolve(ROOT, 'eval/independent-public-unfiltered-val.jsonl')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')

const sha256File = p => createHash('sha256').update(readFileSync(p)).digest('hex')
const pct = (n, d) => (d === 0 ? 0 : Number(((100 * n) / d).toFixed(1)))

async function ensureEvalShards(shardsDir) {
  const indexPath = resolve(shardsDir, 'index.json')
  if (!existsSync(indexPath)) {
    mkdirSync(shardsDir, {recursive: true})
    exportKbShards({catalogDir: resolveDefaultCatalogDir(), outDir: shardsDir})
  }
  const shardManifest = JSON.parse(readFileSync(indexPath, 'utf8'))
  const readGzipJson = async p => {
    if (!existsSync(p)) return null
    const gz = readFileSync(p)
    const text = await new Response(new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))).text()
    return {payload: JSON.parse(text), bytes: gz.length}
  }
  return createBrowserCatalog({
    manifest: shardManifest,
    loadDomainIndex: d => readGzipJson(resolve(shardsDir, `${d}.index.json.gz`)),
    loadDomainBucket: (d, b) => readGzipJson(resolve(shardsDir, `${d}-b${String(b).padStart(2, '0')}.json.gz`)),
    loadDomainShard: d => readGzipJson(resolve(shardsDir, `${d}.json.gz`))
  })
}

async function computeWmCeiling(cases, reader, kb) {
  let hits = 0
  const byKind = {}
  for (const c of cases) {
    const k = c.kind || 'other'
    if (!byKind[k]) byKind[k] = {total: 0, wmMatchesGold: 0}
    byKind[k].total++
    const combined = c.turns.map(t => t.say).join(' ')
    const readRes = readVisitorMessage(combined, reader)
    const wm = await buildWorkingMemory({
      sessionState: createEmptySessionState(),
      history: createEmptyHistory(),
      partReading: readRes.parts.at(-1) ?? [],
      kb,
      enableDeduction: true
    })
    const bestAns = String(wm.conclusions?.[0]?.answer ?? wm.conclusions?.[0]?.explanation ?? '').trim()
    if (bestAns && scoreSingleCase(c, {id: c.id, reply: bestAns, replyText: bestAns}) === 'right') {
      hits++
      byKind[k].wmMatchesGold++
    }
  }
  return {total: cases.length, wmMatchesGold: hits, wmMatchesGoldPct: pct(hits, cases.length), byKind}
}

async function evalArchive(label, archivePath, cases, config, reader, cs, catalog, enableDeduction) {
  const raw = readFileSync(archivePath)
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const policy = await createVsaModel({
    archiveBytes: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
    wasmBytes,
    config
  })
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()

  let right = 0, wrong = 0, noAnswer = 0, empty = 0
  const byKind = {}
  for (const c of cases) {
    const sess = createCognitiveSession({policy, reader, kb, config, enableDeduction})
    let lastRes = null
    for (const t of c.turns) lastRes = await sess.send(t.say)
    const reply = String(lastRes?.replyText ?? '').trim()
    const v = scoreSingleCase(c, {id: c.id, reply, replyText: reply})
    const k = c.kind || 'other'
    if (!byKind[k]) byKind[k] = {total: 0, right: 0, wrong: 0, noAnswer: 0, empty: 0}
    byKind[k].total++
    if (v === 'right') { right++; byKind[k].right++ }
    else if (v === 'wrong') { wrong++; byKind[k].wrong++ }
    else if (v === 'empty') { empty++; byKind[k].empty++ }
    else { noAnswer++; byKind[k].noAnswer++ }
  }
  return {
    label,
    archiveSha256: sha256File(archivePath),
    deductionEnabled: enableDeduction,
    overall: {
      total: cases.length,
      right,
      wrong,
      noAnswer,
      empty,
      rightPct: pct(right, cases.length),
      wrongPct: pct(wrong, cases.length),
      noAnswerPct: pct(noAnswer, cases.length)
    },
    byKind
  }
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : d }
  const archivesArg = opt('--archives', '')
  const outPath = opt('--out', resolve(ROOT, 'runs/eval-unfiltered-public-val.json'))
  const shardsDir = resolve(opt('--shards-dir', resolve(ROOT, 'runs/eval-kb-shards')))
  const entries = archivesArg.split(',').map(s => s.trim()).filter(Boolean).map(pair => {
    const idx = pair.indexOf('=')
    return idx > 0 ? [pair.slice(0, idx), resolve(pair.slice(idx + 1))] : [pair, resolve(pair)]
  })
  if (!entries.length) throw Error('Usage: --archives label=path.zip,...')

  const cases = readFileSync(UNFILT_PATH, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = await ensureEvalShards(shardsDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()

  const wmCeiling = await computeWmCeiling(cases, reader, kb)
  const results = {}
  for (const [label, archivePath] of entries) {
    const on = await evalArchive(label, archivePath, cases, config, reader, cs, catalog, true)
    const off = args.includes('--only-on') ? null : await evalArchive(label, archivePath, cases, config, reader, cs, catalog, false)
    results[label] = {deductionOn: on, ...(off ? {deductionOff: off} : {})}
    console.error(`[unfilt-val] ${label}: ON ${on.overall.right}/${on.overall.wrong}/${on.overall.noAnswer} (${on.overall.rightPct}%) | wmCeiling=${wmCeiling.wmMatchesGold}/${wmCeiling.total}`)
  }

  const report = {
    benchmark: 'independent-public-unfiltered-val',
    casesCount: cases.length,
    sourceSha256: sha256File(UNFILT_PATH),
    timestamp: new Date().toISOString(),
    wmConclusionPresentCeiling: wmCeiling,
    results
  }
  mkdirSync(dirname(outPath), {recursive: true})
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n')
  console.log(JSON.stringify(report, null, 2))
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await main()
}
