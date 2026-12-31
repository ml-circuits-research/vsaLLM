// Offline only. Input is the authored training rows, never rejected rows,
// predictions or replay output. Only turns are visible to the language model.
// Recover missing numeric labels from the generator's stated graph semantics.
//
// Source inventory before exclusions (sop-llm-dataset, 31 December 2026):
// v9: 486 rows / 162 named graphs, three message formats per graph. All
// 1,797 edge annotations and 486 queries have exact sibling-derived spans.
// v8: 480 graph rows, 389 complete and 91 partial negatives with missing
// declarations. Only 464/960 edge spans are individually recoverable.
// Both v8 numeric families (141 each) have a constant answer of two.
// Keep partial rows separate and split by group before using any supervision.
import {createHash} from 'node:crypto'

const V8 = 'vsallm-review19-v8'
const V9 = 'vsallm-graph-composition-v9'
const predicates = new Map([['reach', 'rel.reachable'], ['degree', 'rel.neighbor_count'],
  ['distance', 'rel.min_hops']])

function check(ok, id) {
  if (!ok) throw new Error('Inconsistent graph supervision in ' + id)
}

// The archived generator uses all-pairs distances. Recompute by breadth-first
// traversal here, without importing its replay, policies or scorer dependencies.
function graphLabel(pairs, source, target) {
  const neighbors = new Map(pairs.flat().map(v => [v, new Set()]))
  for (const [a, b] of pairs) {
    neighbors.get(a).add(b)
    neighbors.get(b).add(a)
  }
  const distances = new Map([[source, 0]])
  const queue = [source]
  for (const v of queue) {
    for (const next of neighbors.get(v)) {
      if (distances.has(next)) continue
      distances.set(next, distances.get(v) + 1)
      queue.push(next)
    }
  }
  return {degree: neighbors.get(source).size, distance: distances.get(target)}
}

function normalize({id, batch, slice, turns}) {
  const calls = turns.flatMap(({partCalls, say}, turn) => {
    check(typeof say === 'string' && say.length && partCalls.length === 1, id)
    return partCalls[0].map(c => ({...c, turn}))
  })
  const render = calls.pop()
  const query = calls.pop()
  check(render?.type === 'tool.reason-render' && query?.type === 'tool.reason-query' &&
    render.turn === turns.length - 1 && query.turn === render.turn, id)
  const {subject, object, rel, op, prop} = query.args
  check(subject && object && rel === 'rel.connected_to' && op === 'rop.check' && prop === 'arg.none', id)
  const verdict = turns.at(-1).expectedVerdict
  // v8 graph modes 0/1 record a reachability verdict. Modes 2/3 have no
  // verdict and differ in query arity. v9 instead declares the task in slice.
  const unary = object === 'arg.none'
  const task = batch === V9 ? slice.split('_').at(-1)
    : verdict !== undefined ? 'reach' : unary ? 'degree' : 'distance'
  check(predicates.has(task) && (task === 'degree') === unary &&
    render.args.format === (batch === V8 && task === 'reach' ? 'rout.explain' : 'rout.answer'), id)
  const goal = {rel: predicates.get(task), subject, ...(!unary && {object})}
  const edges = []
  for (const {type, args, turn} of calls) {
    check(type === 'tool.reason-assert' && args.polarity === 'mod.pos' && args.weight === 'wt.all' &&
      args.subject && args.object, id)
    // v8 emits only the first named member of a declared group. This is
    // neither an edge nor a full inventory of nodes.
    if (batch === V8 && args.rel === 'rel.is_a') continue
    check(args.rel === 'rel.connected_to', id)
    edges.push({turn, rel: args.rel, subject: args.subject, object: args.object,
      polarity: args.polarity, weight: args.weight})
  }
  const pairs = edges.map(p => [p.subject, p.object])
  const nodes = new Set(pairs.flat())
  check(nodes.has(subject), id)
  const partial = batch === V8 && task === 'reach' && verdict === 'no' && !nodes.has(object)
  check(unary || partial || nodes.has(object), id)
  let answer = verdict
  if (!partial) {
    const result = graphLabel(pairs, subject, object)
    if (task === 'reach') {
      check(verdict === (Number.isFinite(result.distance) ? 'yes' : 'unknown'), id)
    } else {
      check(verdict === (batch === V9 ? 'yes' : undefined) && Number.isFinite(result[task]), id)
      answer = result[task]
    }
  }
  // Group by the undirected named graph, independent of question or ordering.
  const signature = pairs.map(pair => JSON.stringify([...pair].sort())).sort()
  const group = createHash('sha256').update(JSON.stringify(signature)).digest('hex')
  return {id, sourceDataset: batch, sourceItemId: id, sourceTask: task, group,
    turns: turns.map(({say}) => ({say})), edges, goal, answer,
    answerOrigin: task === 'reach' ? 'expectedVerdict' : 'offline-graph',
    partial, ...(partial && {limitation: 'missing-node-declaration'})}
}

// In v9 the separate variant supplies exact sentence boundaries. Transfer
// only across identical ordered edges, goals and literal concatenations.
// For v8 there is no matching sibling. Keep multi-edge spans unknown.
function align(item, separate) {
  const {id, turns, edges, goal} = item
  const indexes = edges.map(e => e.turn).concat(turns.length - 1)
  if (separate) {
    check(separate.turns.length === indexes.length &&
      separate.edges.every((e, i) => e.turn === i && e.subject === edges[i].subject &&
        e.object === edges[i].object) && JSON.stringify(separate.goal) === JSON.stringify(goal), id)
  }
  const spans = []
  for (const [turn, {say}] of turns.entries()) {
    const slots = indexes.flatMap((t, i) => t === turn ? [i] : [])
    if (!slots.length) continue
    const parts = separate ? slots.map(i => separate.turns[i].say) : [say]
    check(parts.join(' ') === say, id)
    let start = 0
    for (const [i, slot] of slots.entries()) {
      if (!separate && slots.length > 1) {
        spans[slot] = null
        continue
      }
      const exclusiveEnd = start + parts[i].length
      spans[slot] = {turn, start, exclusiveEnd}
      start = exclusiveEnd + 1
    }
  }
  return {edges: spans.slice(0, -1), goal: spans.at(-1)}
}

export function graphSupervision(rows) {
  const items = []
  const separate = new Map()
  const ids = new Set()
  const world = id => id.slice(0, id.lastIndexOf('-'))
  for (const row of rows) {
    if ('reason' in row || (row.split !== undefined && row.split !== 'train')) continue
    if (row.batch !== V9 && !(row.batch === V8 && row.slice === 'people_graphs')) continue
    check(row.id && !ids.has(row.id), row.id)
    ids.add(row.id)
    const item = normalize(row)
    items.push(item)
    if (row.batch === V9 && row.id.endsWith('-separate')) separate.set(world(row.id), item)
  }
  return items.map(item => ({...item, spans: align(item,
    item.sourceDataset === V9 ? separate.get(world(item.id)) : undefined)}))
}
