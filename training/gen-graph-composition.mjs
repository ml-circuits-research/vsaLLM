#!/usr/bin/env node
// Matched training conversations for learning whether to keep acting or STOP.
// Only the turn boundaries vary within a world. No policy predictions or case texts generate labels.
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {createRng, syntheticName, hasLeak, loadForbidden5Grams} from './gen-vsallm-review19-v8.mjs'
import {createEpisodeFeatureExtractor, replayConversation} from './replay-and-pack.mjs'

const batch = 'vsallm-graph-composition-v9'
const seed = 3126129
const dataset = join(SOPWORLDS_ROOT, 'sop-llm-dataset')
const out = join(dataset, 'datasets/common/simulation/batches', batch)
const variants = ['combined', 'split', 'separate']
const wordings = [
  (a,b) => a + ' connects to ' + b + '.',
  (a,b) => a + ' is linked to ' + b + '.',
  (a,b) => a + ' links to ' + b + '.',
  (a,b) => a + ' is connected to ' + b + '.'
]

function graph(shape, n) {
  const edges = []
  for (let i = 0; i < n; i++) {
    switch (shape) {
      case 'chain': edges.push([i, i + 1]); break
      case 'branch': edges.push([Math.floor(i / 2), i + 1]); break
      case 'star': edges.push([0, i + 1]); break
      case 'cycle': edges.push([i, (i + 1) % n]); break
      case 'disjoint': {
        const start = i < Math.ceil(n / 2) ? i : i + 1
        edges.push([start, start + 1])
        break
      }
      default: throw Error('Unknown graph shape')
    }
  }
  return edges
}

// Independent all-pairs shortest paths on the generated graph. No imports from Deduction.
export function oracle(edges, source, target) {
  const nodes = [...new Set(edges.flat())]
  const near = new Map(nodes.map(n => [n, new Set()]))
  for (const [a,b] of edges) {
    near.get(a).add(b)
    near.get(b).add(a)
  }
  const d = nodes.map(a => nodes.map(b => a === b ? 0 : near.get(a).has(b) ? 1 : Infinity))
  for (const k of d.keys()) for (const i of d.keys()) for (const j of d.keys()) {
    d[i][j] = Math.min(d[i][j], d[i][k] + d[k][j])
  }
  return {degree: near.get(source).size, distance: d[nodes.indexOf(source)][nodes.indexOf(target)]}
}

const ask = {
  reach: [
    (a,b) => 'Does ' + a + ' reach ' + b + '?',
    (a,b) => 'Can we reach ' + b + ' from ' + a + '?',
    (a,b) => 'Is there a path from ' + a + ' to ' + b + '?',
    (a,b) => 'Can we get from ' + a + ' to ' + b + '?'
  ],
  distance: [
    (a,b) => 'How many steps from ' + a + ' to ' + b + '?',
    (a,b) => 'How many hops from ' + a + ' to ' + b + '?'
  ],
  degree: [
    a => 'How many direct connections does ' + a + ' have?',
    a => 'How many neighbors does ' + a + ' have?'
  ]
}

export function makeTrio({rng, id, shape, n, task}) {
  const template = graph(shape, n)
  const used = new Set()
  const names = Array.from({length: Math.max(...template.flat()) + 1}, () => syntheticName(rng, used))
  const edges = rng.pickN(template, n).map(pair => (rng.next() < 0.5 ? [...pair].reverse() : pair).map(i => names[i]))
  const pairs = names.flatMap(a => names.filter(b => a !== b).map(b => [a,b,oracle(edges,a,b)]))
  const options = pairs.filter(([, , result]) =>
    task === 'degree' || (Number.isFinite(result.distance) === !(shape === 'disjoint' && task === 'reach')))
  const [source, other, result] = rng.pick(options)
  const target = task === 'degree' ? 'arg.none' : other
  const question = rng.pick(ask[task])(source, other)
  const verdict = task === 'reach' && !Number.isFinite(result.distance) ? 'unknown' : 'yes'
  const facts = edges.map(([subject,object]) => ({
    say: rng.pick(wordings)(subject,object),
    call: {type:'tool.reason-assert', args:{rel:'rel.connected_to', polarity:'mod.pos', weight:'wt.all', subject, object}}
  }))
  function turn(items, query = false) {
    const text = items.map(f => f.say)
    const calls = items.map(f => f.call)
    if (query) {
      text.push(question)
      calls.push({type:'tool.reason-query', args:{op:'rop.check', rel:'rel.connected_to', subject:source, object:target, prop:'arg.none'}})
      calls.push({type:'tool.reason-render', args:{format:'rout.answer', verdict:'verdict.' + calls.length, focus:'arg.none'}})
    }
    return {say:text.join(' '), ...(query && {expectedVerdict:verdict}), partCalls:[calls]}
  }
  const turns = [[turn(facts,true)], [turn(facts),turn([],true)], [...facts.map(f => turn([f])),turn([],true)]]
  const slice = shape + '_' + task
  const rows = turns.map((items,i) => ({id:id + '-' + variants[i], batch, slice, kind:slice, turns:items}))
  return {rows, edges, source, target, task, verdict, result}
}

export function checkReplay(world, row, replay) {
  if (!replay.ok) return Object.keys(replay.droppedReasons)[0] ?? 'replay-failed'
  if (replay.steps.length !== row.turns.length) return 'part-count'
  if (replay.steps.some((s,i) => s.outcomes.length !== row.turns[i].partCalls[0].length)) return 'call-count'
  const active = replay.finalState.reasonState.premises.filter(p => !p.retracted && !p.superseded)
  if (active.length !== world.edges.length || active.some((p,i) => p.rel !== 'connected_to' || p.polarity !== 1 ||
      p.subject !== world.edges[i][0].toLowerCase() || p.object !== world.edges[i][1].toLowerCase())) return 'premises'
  const writes = replay.history.flatMap(t => t.outcomes).slice(0,-2)
  if (writes.length !== world.edges.length || writes.some((outcome,i) =>
    outcome.items?.length !== 1 || outcome.duplicate ||
    outcome.items[0].rawSubject !== world.edges[i][0] || outcome.items[0].rawObject !== world.edges[i][1] ||
    outcome.originalHints?.subject !== world.edges[i][0] || outcome.originalHints?.object !== world.edges[i][1])) {
    return 'edge-write'
  }
  const [query,render] = replay.history.at(-1).outcomes.slice(-2)
  const item = query?.items?.[0]
  const target = world.target === 'arg.none' ? '' : world.target.toLowerCase()
  if (item?.rel !== 'connected_to' || item.subject !== world.source.toLowerCase() || item.object !== target) return 'endpoints'
  if (query.verdict !== world.verdict || item.verdict !== world.verdict) return 'verdict'
  if (render.selectedRef !== query.verdictId || !render.reply || render.status !== query.status) return 'render'
  if (world.task === 'reach' && (render.items?.[0]?.verdict !== world.verdict || item.openQuery)) return 'reach'
  if (world.task !== 'reach') {
    const wanted = world.result[world.task]
    const actual = world.task === 'degree' ? item.degree : item.shortestDistance
    if (actual !== wanted || !item.openQuery || Number.parseInt(render.items?.[0],10) !== wanted) return 'numeric'
  }
  return null
}

export async function openReplay() {
  const asset = p => readFileSync(join(SOPWORLDS_ROOT, 'wireVM-webmeet/models', p))
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(asset('textVSA/weights/chunker-i8.sc.gz'), {wasm:asset('common/assets/kernels.wasm')})
  const kb = createKnowledgeBase({
    commonsense:await loadCommonsense(asset('textVSA/weights/commonsense.json.gz')),
    catalog:openNodeCatalog(join(dataset,'worlds/common/catalog'))
  })
  await kb.ensureCycles()
  return {config, reader, kb, featureHelper:createEpisodeFeatureExtractor(config)}
}

export async function verifyTrio(world, env) {
  for (const row of world.rows) {
    const result = await replayConversation(row,env)
    const reason = checkReplay(world,row,result)
    if (reason) return reason
  }
  return null
}

async function generate(verify) {
  function emit(path,text) {
    const file = join(out,path)
    if (verify) {
      if (readFileSync(file,'utf8') !== text) throw Error('Generated contents differ for ' + file)
    } else writeFileSync(file,text,{flag:'wx'})
  }
  if (!verify && existsSync(out)) throw Error('Refusing to overwrite ' + out)
  const rng = createRng(seed)
  const env = await openReplay()
  const forbidden = loadForbidden5Grams({includeReviews:false})
  const rows = [], rejected = [], bySlice = {}, rejectionCounts = {}
  let serial = 0
  // Cross each applicable layout with all question types and all three boundaries.
  for (let n = 2; n <= 6; n++) {
    const shapes = ['chain','disjoint']
    if (n >= 3) shapes.push('star','cycle')
    if (n >= 4) shapes.push('branch')
    for (const shape of shapes) for (const task of Object.keys(ask)) {
      for (let rep = 0; rep < 8; rep++) {
        const id = 'g9-' + String(++serial).padStart(5,'0')
        const world = makeTrio({rng,id,shape,n,task})
        const reason = world.rows.some(r => hasLeak(r.turns,forbidden)) ? 'overlap' : await verifyTrio(world,env)
        if (reason) {
          rejectionCounts[reason] = (rejectionCounts[reason] ?? 0) + 1
          for (const row of world.rows) rejected.push({...row,reason})
          continue
        }
        rows.push(...world.rows)
        const slice = world.rows[0].slice
        bySlice[slice] = (bySlice[slice] ?? 0) + 3
      }
    }
    console.log({n,groups:rows.length/3,rejectionCounts})
  }
  if (!rows.length) throw Error('No validated trios')
  const files = {}
  for (const [dir,list] of [['authored',rows],['rejected',rejected]]) {
    if (!list.length) continue
    if (!verify) mkdirSync(join(out,dir),{recursive:true})
    const path = dir + '/train.jsonl'
    const text = list.map(row => JSON.stringify(row)).join('\n') + '\n'
    emit(path,text)
    files[path] = {rows:list.length,sha256:createHash('sha256').update(text).digest('hex')}
  }
  const manifest = {batch,status:'replay_verified_training_only',totalConversations:rows.length,
    bySlice,seed,attemptedWorlds:serial,rejectedWorlds:rejectionCounts,files}
  emit('manifest.json',JSON.stringify(manifest,null,2) + '\n')
}

if (import.meta.url === 'file://' + process.argv[1]) await generate(process.argv.includes('--verify'))
