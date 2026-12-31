// Offline inventory only. No prompts, entity names, solutions or indices leave
// this script. Held is a training-source diagnostic, not independent evaluation.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {SOPWORLDS_ROOT} from '../../scripts/workspace-root.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {exclusionReason, loadExclusions} from './circuit-hygiene.mjs'
import {graphSupervision} from '../data/graph-supervision.mjs'

const json = JSON.stringify
const distinct = values => new Set(values).size
const histogram = values => Object.fromEntries(Object.entries(Object.groupBy(values, String))
  .map(([key, members]) => [key, members.length]))

export function loadGraphTrain(root = SOPWORLDS_ROOT) {
  const hashes = {}, rows = []
  for (const source of ['vsallm-review19-v8', 'vsallm-graph-composition-v9']) {
    const dir = join(root, 'sop-llm-dataset/datasets/common/simulation/batches', source)
    const file = 'authored/train.jsonl'
    const spec = JSON.parse(readFileSync(join(dir, 'manifest.json'))).files[file]
    const bytes = readFileSync(join(dir, file))
    hashes[source] = createHash('sha256').update(bytes).digest('hex')
    assert.equal(hashes[source], spec.sha256, 'Unexpected train source digest')
    const items = bytes.toString().trim().split('\n').map(line => JSON.parse(line))
    assert.equal(items.length, spec.rows, 'Unexpected train row count')
    assert(items.every(item => item.batch === source), 'Unexpected source label')
    rows.push(...items)
  }
  return {hashes, items: graphSupervision(rows)}
}

// Exact for these tiny simple undirected graphs. Isomorphisms preserve
// degrees. Enumerate every labeling within equal-degree classes, minimizing
// the adjacency bits first and then the ordered goal positions. The ordinary
// graph signature ignores the question. Isolated declarations missing from
// the annotation are never invented.
export function graphShapes({edges, goal, partial}) {
  const vertices = [...new Set(edges.flatMap(e => [e.subject, e.object]))]
  const neighbors = new Map(vertices.map(v => [v, new Set()]))
  for (const {subject, object} of edges) {
    assert(subject !== object && !neighbors.get(subject).has(object), 'Expected a simple graph')
    neighbors.get(subject).add(object)
    neighbors.get(object).add(subject)
  }
  const roles = [goal.subject, goal.object].filter(v => v !== undefined)
  assert(partial || roles.every(v => neighbors.has(v)), 'Missing query vertex')
  const degree = v => neighbors.get(v).size
  vertices.sort((a, b) => degree(a) - degree(b))
  let graph, query
  function enumerate(i) {
    if (i === vertices.length) {
      let bits = ''
      for (let u = 0; u < i; u++) {
        for (let v = u + 1; v < i; v++) bits += +neighbors.get(vertices[u]).has(vertices[v])
      }
      if (graph === undefined || bits < graph) graph = bits
      const key = json([bits, goal.rel, roles.map(v => vertices.indexOf(v))])
      if (query === undefined || key < query) query = key
      return
    }
    for (let j = i; j < vertices.length && degree(vertices[j]) === degree(vertices[i]); j++) {
      const original = vertices[i]
      vertices[i] = vertices[j]
      vertices[j] = original
      enumerate(i + 1)
      vertices[j] = vertices[i]
      vertices[i] = original
    }
  }
  enumerate(0)
  return {graph, query: partial ? null : query}
}

function describe(row) {
  const {group, edges, goal, turns} = row
  const namedQuery = json([group, goal.rel, goal.subject, goal.object ?? null])
  const text = turns.map(t => t.say)
  // Mask only annotated edge and query turns. v8 also has declaration
  // turns whose lists are not fully labeled. Keep those in raw counts
  // and exclusions. Match whole sourced entities using the NLU tokenizer.
  const positions = new Set(edges.map(e => e.turn).concat(text.length - 1))
  const entities = [...new Set([...edges, goal].flatMap(e => [e.subject, e.object]).filter(Boolean))]
    .sort((a, b) => b.length - a.length)
  const observed = new Set()
  const masked = text.filter((_, i) => positions.has(i)).map(say => {
    let result = '', end = 0
    const tokens = wordsOf(say)
    const ends = new Set(tokens.map(token => token.end))
    for (const {start} of tokens) {
      if (start < end) continue
      const entity = entities.find(name => ends.has(start + name.length) && say.startsWith(name, start))
      if (!entity) continue
      observed.add(entity)
      result += say.slice(end, start) + '<entity>'
      end = start + entity.length
    }
    return result + say.slice(end)
  })
  const {graph, query} = graphShapes(row)
  return {...row, namedQuery, graph, query, exact: json(text), joined: text.join(' '),
    masked: json(masked), maskedJoined: masked.join(' '), skippedTurns: text.length - positions.size,
    unmaskedEntities: entities.length - observed.size}
}

function answers(rows) {
  const counts = histogram(rows.map(row => row.answer))
  const peak = Math.max(0, ...Object.values(counts))
  const modes = Object.keys(counts).filter(key => counts[key] === peak).sort()
  return {n: rows.length, counts, modes, modalShare: rows.length ? peak / rows.length : null}
}

function parents(rows) {
  return Object.values(Object.groupBy(rows, r => r.namedQuery)).map(variants => {
    assert.equal(distinct(variants.map(r => r.answer)), 1, 'Inconsistent answer for ordered query')
    return variants[0]
  })
}

function profile(rows) {
  const complete = rows.filter(r => !r.partial)
  const partial = rows.filter(r => r.partial)
  const edges = rows.flatMap(r => r.spans.edges)
  return {rows: rows.length, namedGraphs: distinct(rows.map(r => r.group)),
    orderedQueries: distinct(rows.map(r => r.namedQuery)),
    observedGraphShapes: distinct(rows.map(r => r.graph)),
    completeOrderedQueryShapes: distinct(complete.map(r => r.query)),
    wording: {turns: distinct(rows.map(r => r.exact)), joined: distinct(rows.map(r => r.joined)),
      maskedTurns: distinct(rows.map(r => r.masked)), maskedJoined: distinct(rows.map(r => r.maskedJoined)),
      skippedDeclarationTurns: rows.reduce((n, r) => n + r.skippedTurns, 0),
      incompleteMaskRows: rows.filter(r => r.unmaskedEntities).length},
    spans: {edges: edges.length, alignedEdges: edges.filter(Boolean).length,
      alignedQueries: rows.filter(r => r.spans.goal).length},
    answersByRow: answers(rows), completeParents: answers(parents(complete)),
    partialParents: answers(parents(partial))}
}

function breakdown(rows) {
  const tasks = group => Object.fromEntries(Object.entries(Object.groupBy(group, r => r.sourceTask))
    .map(([task, items]) => [task, profile(items)]))
  return {all: profile(rows), byTask: tasks(rows),
    bySource: Object.fromEntries(Object.entries(Object.groupBy(rows, r => r.sourceDataset))
      .map(([source, items]) => [source, {all: profile(items), byTask: tasks(items)}]))}
}

// One vote per distinct ordered query, regardless of its message layouts.
// Report each tied train mode separately. Held labels never decide the mode.
function heldCoverage(train, held) {
  const seen = key => new Set(train.map(r => r[key]))
  const shapes = seen('graph'), queries = seen('query'), wording = seen('maskedJoined')
  const cases = parents(held)
  const seenWording = new Set(held.filter(r => wording.has(r.maskedJoined)).map(r => r.namedQuery))
  const modes = answers(parents(train)).modes
  return {parents: cases.length, graphSeen: cases.filter(r => shapes.has(r.graph)).length,
    orderedQueryShapeSeen: cases.filter(r => queries.has(r.query)).length,
    maskedJoinedSeen: seenWording.size,
    trainModalMatches: Object.fromEntries(modes.map(mode =>
      [mode, cases.filter(r => String(r.answer) === mode).length]))}
}

export function inspectGraphDiversity(items, exclusions) {
  const reasons = items.map(row => exclusionReason(row, exclusions))
  const blocked = new Set(items.filter((_, i) => reasons[i]).map(r => r.group))
  const before = items.map(describe)
  const after = before.filter(r => !blocked.has(r.group))
  const isHeld = r => parseInt(r.group.slice(0, 8), 16) % 5 === 0
  const train = after.filter(r => !isHeld(r)), held = after.filter(isHeld)
  const coverage = {}
  for (const source of new Set(before.map(r => r.sourceDataset))) {
    const tasks = new Set(before.filter(r => r.sourceDataset === source).map(r => r.sourceTask))
    coverage[source] = {}
    for (const task of tasks) {
      const include = r => r.sourceDataset === source && r.sourceTask === task && !r.partial
      coverage[source][task] = heldCoverage(train.filter(include), held.filter(include))
    }
  }
  return {exclusions: {files: exclusions.files, directlyBlocked: histogram(reasons.filter(Boolean)),
    blockedGraphs: blocked.size, blockedSiblings: before.length - after.length - reasons.filter(Boolean).length},
    before: breakdown(before), after: breakdown(after), train: breakdown(train), held: breakdown(held),
    completeHeldCoverageWithinSourceAndTask: coverage}
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const {hashes, items} = loadGraphTrain()
  console.log(JSON.stringify({hashes, ...inspectGraphDiversity(items, loadExclusions())}, null, 2))
}
