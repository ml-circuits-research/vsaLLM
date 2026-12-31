#!/usr/bin/env node
// Evaluator for `eval/independent-public-unfiltered-val.jsonl` with a separate
// workingMemory / Decision / Execution audit on each actual conversation.
//
// Usage:
//   node scripts/eval-unfiltered-public-val.mjs --archives v4=...,v5=... [--out runs/eval-unfiltered.json] [--only-on]

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {dirname, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'
import {conclusionAuditContract, createConclusionAudit, observePolicy} from './conclusion-audit.mjs'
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

async function evalArchive(label, archivePath, cases, config, reader, cs, catalog, enableDeduction) {
  const raw = readFileSync(archivePath)
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const policy = await createVsaModel({
    archiveBytes: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength),
    requireFitted: true,
    wasmBytes,
    config
  })
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()

  let right = 0, wrong = 0, noAnswer = 0, empty = 0
  const byKind = {}
  const audit = createConclusionAudit()
  for (const c of cases) {
    const observer = observePolicy(policy)
    const sess = createCognitiveSession({policy: observer.policy, reader, kb, config, enableDeduction})
    const turns = []
    let lastRes = null
    for (const t of c.turns) {
      lastRes = await sess.send(t.say)
      turns.push(observer.finishTurn(lastRes.exchange))
    }
    const reply = String(lastRes?.replyText ?? '').trim()
    const scoreInput = {...c, turns: c.turns.map(t => t.say)}
    const v = scoreSingleCase(scoreInput, {id: c.id, reply, replyText: reply})
    const k = c.kind || 'other'
    audit.add(turns, k, c.goldAnswers, text => scoreSingleCase(scoreInput, {id: c.id, reply: text, replyText: text}) === 'right')
    if (!byKind[k]) byKind[k] = {total: 0, right: 0, wrong: 0, noAnswer: 0, empty: 0}
    byKind[k].total++
    if (v === 'right') { right++; byKind[k].right++ }
    else if (v === 'wrong') { wrong++; byKind[k].wrong++ }
    else if (v === 'empty') { empty++; byKind[k].empty++ }
    else { noAnswer++; byKind[k].noAnswer++ }
  }
  return {
    label,
    archiveSha256: createHash('sha256').update(raw).digest('hex'),
    archiveVersion: policy.manifest.version ?? policy.manifest.archiveVersion ?? policy.manifest.contractVersion ?? config.contractVersion,
    policyMode: policy.mode,
    policyUntrained: policy.untrained,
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
    byKind,
    conclusionAudit: {conversation: audit.conversation, finalTurn: audit.finalTurn}
  }
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => { const i = args.indexOf(f); return i >= 0 ? args[i + 1] : d }
  const archivesArg = opt('--archives', '')
  const outPath = opt('--out', resolve(ROOT, 'runs/eval-unfiltered-public-val-audited.json'))
  const shardsDir = resolve(opt('--shards-dir', resolve(ROOT, 'runs/eval-kb-shards')))
  const entries = archivesArg.split(',').map(s => s.trim()).filter(Boolean).map(pair => {
    const idx = pair.indexOf('=')
    return idx > 0 ? [pair.slice(0, idx), resolve(pair.slice(idx + 1))] : [pair, resolve(pair)]
  })
  if (!entries.length) throw Error('Usage: --archives label=path.zip,...')
  if (new Set(entries.map(([label]) => label)).size !== entries.length) throw Error('Duplicate archive label')
  for (const [, path] of entries) if (!existsSync(path)) throw Error('Missing archive: ' + path)

  const cases = readFileSync(UNFILT_PATH, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l))
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = await ensureEvalShards(shardsDir)

  let codeCommit = 'unknown'
  try {
    codeCommit = execFileSync('git', ['-C', ROOT, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim()
  } catch {}
  const results = {}
  for (const [label, archivePath] of entries) {
    const on = await evalArchive(label, archivePath, cases, config, reader, cs, catalog, true)
    const off = args.includes('--only-on') ? null : await evalArchive(label, archivePath, cases, config, reader, cs, catalog, false)
    results[label] = {deductionOn: on, ...(off ? {deductionOff: off} : {})}
    for (const run of [on, off].filter(Boolean)) {
      const {right, wrong, noAnswer, rightPct} = run.overall
      const a = run.conclusionAudit.finalTurn.overall
      console.error(`[unfilt-val] ${label} Deduction ${run.deductionEnabled ? 'ON' : 'OFF'} ${right}/${wrong}/${noAnswer} (${rightPct}%) | final turn (${a.exactEligible} with aliases) produced=${a.producedExact} visible=${a.visibleExact} selected=${a.selectedExact} toolOnly=${a.toolResultOnlyExact}`)
    }
  }

  const report = {
    benchmark: 'independent-public-unfiltered-val',
    casesCount: cases.length,
    sourceSha256: sha256File(UNFILT_PATH),
    scoreInput: 'Visitor strings in order, including the final turn for echo detection',
    scorerSha256: sha256File(resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs')),
    chunkerSha256: sha256File(CHUNKER_PATH),
    wasmSha256: wasmBytes ? sha256File(WASM_PATH) : null,
    commonsenseSha256: cs ? sha256File(CS_PATH) : null,
    kbIndexSha256: sha256File(resolve(shardsDir, 'index.json')),
    timestamp: new Date().toISOString(),
    codeCommit,
    conclusionAuditContract,
    results
  }
  mkdirSync(dirname(outPath), {recursive: true})
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n')
  console.log(JSON.stringify(report, null, 2))
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await main()
}
