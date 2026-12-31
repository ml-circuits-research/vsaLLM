#!/usr/bin/env node
// Diagnostic on synthetic TRAINING material. Compare edge state after each turn.
// Expected plans are never passed into the session. This is not an answer scorer.
import {readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {createHash} from 'node:crypto'
import {parseArgs} from 'node:util'
import {execFileSync} from 'node:child_process'
import {SOPWORLDS_ROOT, REPO_ROOT} from './workspace-root.mjs'
import {openReplay} from '../training/gen-graph-composition.mjs'
import {loadGraphComposition} from '../training/replay-and-pack.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'

const key = (a,b) => [a.toLowerCase(),b.toLowerCase()].sort().join('|')
export function compareEdges(expected, premises) {
  const active = premises.filter(p => !p.retracted && !p.superseded)
  const seen = new Set(active.filter(p => p.rel === 'connected_to' && p.polarity === 1)
    .map(p => key(p.rawSubject ?? p.subject, p.rawObject ?? p.object)))
  const missing = [...expected].filter(k => !seen.has(k)).length
  const extra = active.length - (expected.size - missing)
  return {missing, extra, exact: missing === 0 && extra === 0}
}

export async function measure(row, session) {
  const expected = new Set()
  const turns = []
  for (const {say,partCalls} of row.turns) {
    const {exchange} = await session.send(say)
    for (const call of partCalls.flat()) {
      if (call.type === 'tool.reason-assert') expected.add(key(call.args.subject,call.args.object))
    }
    const state = session.getState()
    const delta = compareEdges(expected,state.reasonState.premises)
    turns.push({...delta, expected:expected.size, calls:exchange.calls.map(c => c.type),
      stop:exchange.partTraces.map(t => t.stopReason), rejected:exchange.outcomes.filter(o => o.status === 'rejected').length})
  }
  return {id:row.id, slice:row.slice, turns}
}

export function summarize(rows) {
  const variants = {}
  for (const r of rows) {
    const v = r.id.split('-').at(-1)
    const group = variants[v] ??= {total:0, allTurnsExact:0, finalExact:0, missing:0, extra:0, query:0, render:0, finalStops:{}}
    group.total++
    const final = r.turns.at(-1)
    if (r.turns.every(t => t.exact)) group.allTurnsExact++
    if (final.exact) group.finalExact++
    if (final.missing) group.missing++
    if (final.extra) group.extra++
    if (final.calls.includes('tool.reason-query')) group.query++
    if (final.calls.includes('tool.reason-render')) group.render++
    const stop = final.stop.join('+')
    group.finalStops[stop] = (group.finalStops[stop] ?? 0) + 1
  }
  return variants
}

async function main() {
  const {values:{archive,out}} = parseArgs({options:{archive:{type:'string'},out:{type:'string'}}})
  if (!archive || !out) throw Error('Use --archive PATH --out PATH')
  const {config,reader,kb} = await openReplay()
  const bytes = readFileSync(resolve(archive))
  const wasmBytes = readFileSync(join(SOPWORLDS_ROOT, 'wireVM-webmeet/models/common/assets/kernels.wasm'))
  const policy = await createVsaModel({archiveBytes:bytes,wasmBytes,config,requireFitted:true})
  const batch = loadGraphComposition(join(SOPWORLDS_ROOT,'sop-llm-dataset/datasets/common/simulation/batches'))
  const git = (...args) => execFileSync('git',['-C',REPO_ROOT,...args])
  const hash = data => createHash('sha256').update(data).digest('hex')
  const revision = git('rev-parse','HEAD').toString().trim()
  const diff = hash(git('diff','HEAD','--','src'))
  const rows = []
  for (const row of batch.rows) {
    const session = createCognitiveSession({policy,reader,kb,config,enableDeduction:true})
    rows.push(await measure(row, session))
  }
  if (diff !== hash(git('diff','HEAD','--','src')) || revision !== git('rev-parse','HEAD').toString().trim()) {
    throw Error('Source changed during measurement')
  }
  const report = {revision, srcDiffSha256:diff, scriptSha256:hash(readFileSync(import.meta.filename)),
    description:'Seen training material. Exact undirected positive edges, no additional active premises. No answer score. Query and render count attempted calls in the last turn.',
    catalog:'node', deduction:true, model:'vsaLLM', archiveSha256:hash(bytes), batchSha256:batch.sha256,
    summary:summarize(rows), rows}
  writeFileSync(out, JSON.stringify(report,null,2) + '\n',{flag:'wx'})
  console.log(report.summary)
}

if (process.argv[1] && resolve(process.argv[1]) === import.meta.filename) await main()
