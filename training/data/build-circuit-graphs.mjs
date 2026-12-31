// Offline supervision only. All text is verbatim train wording. Never infer
// a graph operation from a prompt, a model prediction or a generated reply.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gzipSync, gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT, REPO_ROOT} from '../../scripts/workspace-root.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {exclusionReason, loadExclusions} from '../quality/circuit-hygiene.mjs'
import {graphShapes, inspectGraphDiversity, loadGraphTrain} from '../quality/inspect-graph-diversity.mjs'

const V5 = 'vsallm-capabilities-v5', V6 = 'vsallm-generic-v6'
const base = join(SOPWORLDS_ROOT, 'sop-llm-dataset/datasets/common/simulation/batches')
const model = 'proceduralVSA', batch = 'graphs-v1', file = 'fit/train.jsonl.gz'
const folder = join(base, 'vsaLLM', model, batch)
const builder = 'training/data/build-circuit-graphs.mjs'
const json = JSON.stringify
const hash = data => createHash('sha256').update(data).digest('hex')
const identity = edges => hash(json(edges.map(e => json([e.subject, e.object].sort())).sort()))
const count = (table, key) => { table[key] = (table[key] ?? 0) + 1 }
const tokens = text => wordsOf(text).map(t => t.text.normalize('NFKC').toLowerCase())
const input = row => json(row.turns.flatMap(t => tokens(t.say)))

function readSource(name, path, sources) {
  const spec = JSON.parse(readFileSync(join(base, name, 'manifest.json'))).files[path]
  const bytes = readFileSync(join(base, name, path))
  assert.equal(hash(bytes), spec.sha256)
  sources[name] = spec.sha256
  const rows = (path.endsWith('.gz') ? gunzipSync(bytes) : bytes).toString().trim().split('\n')
  assert.equal(rows.length, spec.rows)
  return rows.map(line => JSON.parse(line))
}

// Check the generator semantics using only typed inputs. No route or
// algorithm choice is stored. Unknown means an open graph lacks a proof.
function label({edges, goal}) {
  const names = [...new Set(edges.flatMap(e => [e.subject, e.object]))]
  const d = names.map((_, i) => names.map((_, j) => i === j ? 0 : Infinity))
  for (const {subject, object, rel, polarity, weight} of edges) {
    assert(rel === 'rel.connected_to' && polarity === 'mod.pos' && weight === 'wt.all')
    const a = names.indexOf(subject), b = names.indexOf(object)
    assert.equal(d[a][b], Infinity, 'Expected a simple graph')
    d[a][b] = d[b][a] = 1
  }
  const a = names.indexOf(goal.subject), b = names.indexOf(goal.object)
  if (a < 0) return null
  if (goal.rel === 'rel.neighbor_count') {
    assert.equal(goal.object, undefined)
    return d[a].filter(v => v === 1).length
  }
  assert(b >= 0)
  for (const k of d.keys()) for (const i of d.keys()) for (const j of d.keys()) {
    d[i][j] = Math.min(d[i][j], d[i][k] + d[k][j])
  }
  if (goal.rel === 'rel.reachable') return Number.isFinite(d[a][b]) ? 'yes' : 'unknown'
  assert(goal.rel === 'rel.min_hops' && Number.isFinite(d[a][b]))
  return d[a][b]
}

// v5 explicitly distinguishes degree by query arity only. Binary queries
// conflate cost, adjacency, distance and reachability. v6 has a subtype.
export function extendGraphSource(sourceDataset, raw) {
  const {id, turns, subSlice} = raw
  assert(sourceDataset === V5 || sourceDataset === V6)
  assert(!raw.split || raw.split === 'train')
  if (sourceDataset === V6 && !['reachable_path_varied_wording', 'neighbor_degree_and_isolated'].includes(subSlice)) {
    return {reason: 'outside-three-goals'}
  }
  const [query, render, ...extra] = turns.at(-1).calls
  assert(query.type === 'tool.reason-query' && query.args.rel === 'rel.connected_to' &&
    query.args.op === 'rop.check' && render.type === 'tool.reason-render' && !extra.length)
  if (sourceDataset === V5 && query.args.object !== undefined) return {reason: 'ambiguous-binary-operation'}
  const {subject, object} = query.args
  const reach = subSlice === 'reachable_path_varied_wording'
  assert.equal(object !== undefined, reach)
  const goal = reach ? {rel:'rel.reachable', subject, object} : {rel:'rel.neighbor_count', subject}
  const edges = [], spans = []
  const full = turn => ({turn, start: 0, exclusiveEnd: turns[turn].say.length})
  for (const [turn, {calls}] of turns.slice(0, -1).entries()) {
    for (const {type, args} of calls) {
      assert.equal(type, 'tool.reason-assert')
      if (sourceDataset === V6 && !reach && turn === 0 && args.rel === 'rel.is_a') continue
      assert(!args.prop && args.subject && args.object, 'Unexpected weighted or incomplete edge')
      edges.push({turn, ...args})
      spans.push(calls.length === 1 ? full(turn) : null)
    }
  }
  const answer = label({edges, goal})
  if (answer === null) return {reason: 'missing-node-declaration'}
  // The v6 generator's negative assumes closure. This batch has no
  // closed-world scope annotation, so neither relabel nor train it.
  if (answer === 'unknown') return {reason: 'closed-world-negative'}
  return {row: {id, sourceDataset, sourceItemId: id, sourceTask: reach ? 'reach' : 'degree',
    group: identity(edges), turns: turns.map(({say}) => ({say})), edges, goal, answer,
    answerOrigin: 'offline-graph', partial: false, spans: {edges: spans, goal: full(turns.length - 1)}}}
}

// Preserve every exact occurrence in the source range. A multi-edge turn
// with unknown sentence boundaries is not assigned invented clause spans.
function evidence(row) {
  function bindings({subject, object}, {turn, start, exclusiveEnd}) {
    const {say} = row.turns[turn]
    assert(start >= 0 && start < exclusiveEnd && exclusiveEnd <= say.length)
    const words = wordsOf(say.slice(start, exclusiveEnd))
    const ends = new Set(words.map(t => start + t.end))
    function mentions(name) {
      const found = words.flatMap(w => {
        const at = start + w.start, end = at + name.length
        return ends.has(end) && say.startsWith(name, at) ? [{turn, start: at, exclusiveEnd: end}] : []
      })
      assert(found.length, 'A labeled argument has no matching whole mention')
      return found
    }
    return {subject: mentions(subject), ...(object && {object: mentions(object)})}
  }
  return {edges: row.edges.map((edge, i) => bindings(edge, row.spans.edges[i] ??
    {turn: edge.turn, start: 0, exclusiveEnd: row.turns[edge.turn].say.length})),
    goal: bindings(row.goal, row.spans.goal)}
}

export function selectGraphs(rows, exclusions, earlier = new Set()) {
  const rejected = {}, accepted = [], inputs = new Map(), layouts = new Set(), seen = new Set()
  const reasons = new Map()
  for (const row of rows) {
    assert(!seen.has(row.id), 'Repeated source ID')
    seen.add(row.id)
    assert.equal(row.group, identity(row.edges))
    const reason = exclusionReason(row, exclusions) || (earlier.has(row.group) && 'prior-relation-parent')
    if (reason) reasons.set(row.group, reasons.get(row.group) ?? reason)
  }
  for (const row of rows) {
    const reason = reasons.get(row.group) || (row.partial && 'missing-node-declaration')
    if (reason) { count(rejected, reason); continue }
    assert.equal(label(row), row.answer, 'Unverified graph answer')
    const key = input(row), layout = json(row.turns.map(t => tokens(t.say)))
    const semantics = json([row.group, row.edges.map(e => [e.subject, e.object]),
      row.goal.rel, row.goal.subject, row.goal.object, row.answer])
    assert(!inputs.has(key) || inputs.get(key) === semantics, 'Same wording has conflicting supervision')
    inputs.set(key, semantics)
    if (layouts.has(layout)) { count(rejected, 'duplicate-input'); continue }
    layouts.add(layout)
    const split = parseInt(row.group.slice(0, 8), 16) % 5 === 0 ? 'held' : 'train'
    accepted.push({...row, directed: false, split, bindings: evidence(row)})
  }
  return {accepted, rejected}
}

function overlap(train, held) {
  const trainKeys = new Set(train.map(r => r.group))
  assert(held.every(r => !trainKeys.has(r.group)))
  const shapes = train.map(graphShapes)
  const graphs = new Set(shapes.map(s => s.graph)), queries = new Set(shapes.map(s => s.query))
  const parents = new Map(held.map(r => [json([r.group, r.goal]), graphShapes(r)]))
  return {heldParents: parents.size, namedGraphsInBoth: 0,
    unseenStructures: [...parents.values()].filter(s => !graphs.has(s.graph)).length,
    unseenOrderedQueries: [...parents.values()].filter(s => !queries.has(s.query)).length}
}

function build(mode) {
  assert(['--inspect', '--write', '--verify'].includes(mode))
  const {hashes: sources, items} = loadGraphTrain()
  const exclusions = loadExclusions()
  const earlier = new Set(readSource('vsaLLM/deductionVSA/relations-v1', file, sources)
    .filter(r => r.conclusion.rel === 'rel.reachable').map(r => identity(r.premises)))
  const skipped = {}
  const families = [[V5, 'word_graphs_dijkstra_and_degree'], [V6, 'graphs_8mode_open_closed_and_weights']]
  for (const [source, family] of families) {
    for (const raw of readSource(source, 'authored/train.jsonl', sources)) {
      if (raw.slice !== family) continue
      const {row, reason} = extendGraphSource(source, raw)
      if (reason) count(skipped, reason)
      else items.push(row)
    }
  }
  const {accepted, rejected} = selectGraphs(items, exclusions, earlier)
  const train = accepted.filter(r => r.split === 'train'), held = accepted.filter(r => r.split === 'held')
  assert(train.length && held.length)
  const availability = overlap(train, held)
  const audit = inspectGraphDiversity(accepted, exclusions)
  assert.equal(audit.after.all.rows, accepted.length)
  const compact = part => ({all: part.all, byTask: part.byTask,
    bySource: Object.fromEntries(Object.entries(part.bySource).map(([k, v]) => [k, v.all]))})
  const diversity = {train: compact(audit.train), held: compact(audit.held),
    coverage: audit.completeHeldCoverageWithinSourceAndTask}
  const bytes = gzipSync(accepted.map(r => json(r) + '\n').join(''), {level: 9})
  console.log(json({skipped, offered: items.length, rejected, train: train.length, held: held.length,
    bytes: bytes.length, availability, parents: audit.after.all.orderedQueries,
    bySource: Object.fromEntries(Object.entries(audit.after.bySource).map(([k, v]) => [k, v.all.rows]))}))
  if (mode === '--inspect') return
  const generator = Object.fromEntries([builder, 'training/quality/circuit-hygiene.mjs', 'training/data/graph-supervision.mjs',
    'training/quality/inspect-graph-diversity.mjs', 'src/vendor/nlu/reader-input.mjs'].map(name =>
    [name, hash(readFileSync(join(REPO_ROOT, name)))]))
  const dest = join(folder, 'manifest.json')
  const git = (...args) => execFileSync('git', ['-C', REPO_ROOT, ...args])
  const generatorCommit = mode === '--verify' ? JSON.parse(readFileSync(dest)).generatorCommit :
    git('rev-parse', 'HEAD').toString().trim()
  assert(/^[0-9a-f]{40}$/.test(generatorCommit))
  if (mode === '--write') {
    for (const [name, digest] of Object.entries(generator)) {
      assert.equal(hash(git('show', generatorCommit + ':' + name)), digest, 'Commit the generator before writing')
    }
  }
  const manifest = {model, batch, status: 'graph-result-supervision', sources, generatorCommit, generator,
    skipped, offered: items.length, rejected, train: train.length, held: held.length,
    files: {[file]: {sha256: hash(bytes), rows: accepted.length}}, exclusionFiles: exclusions.files,
    availability, diversity}
  const readme = `# proceduralVSA / graphs-v1

Astra projected ${train.length} train and ${held.length} internal diagnostic conversations from project-authored synthetic train batches. Keep the attribution and terms of each source. No external text or v7 answers were added. The manifest pins the generator and source bytes. Rebuild with node training/data/build-circuit-graphs.mjs --verify in vsaLLM.

Only turns are language inputs. Typed edges, goals, answers, spans and mention bindings are offline supervision. A typed solver diagnostic may receive edges and goal explicitly. Report it separately from language understanding. These labels do not specify a solution method. All links are undirected. Keep the ordered subject and object of each source assertion and question. Two directions of mention are not two edges.

## Evidence

- v9 supplies three message layouts for the same statements, edges and ordered goal. Its task annotation distinguishes path existence, shortest hop count and neighbor count. Unproved reachability is unknown. The source's separate layout establishes exact clause boundaries for its siblings.
- v8 records a verdict only for reachability. Query arity distinguishes the two numeric tasks. The declaration alone does not enumerate the isolated node in its typed arguments. Omit incomplete negatives and keep declaration text as context only.
- v5 supplies unambiguous unary degree queries. Skip binary queries because their stored type conflates weighted cost, hop count, adjacency and reachability.
- v6 supplies explicit graph subtypes. Keep degree questions about edge endpoints and supported reachability. Exclude undeclared isolated targets, unrelated tasks and the generator's closed-world negatives. Its disconnected result would contradict v9 without an explicit closure policy.
- v2 and v4 already support relations-v1. Exclude their named graph parents here. v3 lacks a stored reachability versus distance distinction. Raw public GraphQA and NLGraph lack annotated endpoint pairs. No text pattern resolves these omissions.

The source verdict supervises v8/v9 reachability. Other results follow from the typed graph and source task. An independent all-pairs check validates every stored answer. Indices are zero-based UTF-16 offsets with exclusive end. Null edge spans denote multiple assertions without known sentence boundaries. Bindings then retain all exact name occurrences in the turn. They do not resolve ambiguous occurrences.

## Separation and limits

Remove whole named graphs on any shared exclusion hit. Group by the sorted undirected named edges independent of order, wording, query, source and message layout. Digest bucket zero modulo five is held. Matching normalized prompts must agree on their graph, goal and result. Only distinct message layouts survive. The ${availability.heldParents} held graph-question pairs include ${availability.unseenOrderedQueries} unseen ordered question structures. Repeated structures and shared generator wording can inflate results. The diagnostics cannot establish performance on free conversation, directed graphs, weighted paths or unobserved isolated nodes.
`
  const output = {[file]: bytes, 'manifest.json': JSON.stringify(manifest, null, 2) + '\n', 'README.md': readme}
  if (mode === '--write') {
    assert(!existsSync(folder), 'Batch already exists')
    mkdirSync(join(folder, 'fit'), {recursive: true})
    for (const [name, data] of Object.entries(output)) writeFileSync(join(folder, name), data, {flag:'wx'})
  } else {
    for (const [name, data] of Object.entries(output)) assert.equal(hash(readFileSync(join(folder, name))), hash(data), name)
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) build(process.argv[2] ?? '--inspect')
