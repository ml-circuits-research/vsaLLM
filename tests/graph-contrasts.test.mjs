import assert from 'node:assert/strict'
import {test} from 'node:test'
import {graphShapes} from '../training/quality/inspect-graph-diversity.mjs'
import {selectGraphs} from '../training/data/build-circuit-graphs.mjs'
import {contrasts, donorPools, rebind, renderPair, topologyPairs} from '../training/data/build-graph-contrasts.mjs'

// Opaque punctuation, reversed role order, unequal entity lengths and
// repeated numeric prefixes ensure that only recorded spans can be used.
function donor(id, task) {
  const a = 'P' + id, b = 'PX' + id
  const unary = task === 'degree'
  const turns = [{say:b + ' ::  ' + a + '.'}, {say: unary ? a + '?' : b + ' ⟷ ' + a + '?'}]
  const range = (turn, text = turns[turn].say) => {
    const start = turns[turn].say.indexOf(text)
    return {turn, start, exclusiveEnd: start + text.length}
  }
  const relation = {degree:'rel.neighbor_count', reach:'rel.reachable', distance:'rel.min_hops'}
  return {id, group: String(id), split:'train', directed:false, partial:false, sourceTask:task,
    sourceDataset:'vsallm-graph-composition-v9', turns,
    edges:[{rel:'rel.connected_to', subject:a, object:b, polarity:'mod.pos', weight:'wt.all', turn:0}],
    goal:{rel:relation[task], subject:a, ...(!unary && {object:b})},
    spans:{edges:[range(0)], goal:range(1)},
    bindings:{edges:[{subject:[range(0, a)], object:[range(0, b)]}],
      goal:{subject:[range(1, a)], ...(!unary && {object:[range(1, b)]})}}}
}
const donors = Array.from({length: 30}, (_, i) => donor(i, ['degree', 'distance', 'reach'][i % 3]))
const pairs = topologyPairs(new Set(), 6)
const canon = graph => graphShapes({edges:graph.map(([subject, object]) => ({subject, object})),
  goal:{subject:0}}).graph

test('only unique source spans change, regardless of ordering and UTF-16 lengths', () => {
  const row = donor(12, 'reach')
  assert.equal(rebind(row, 0, ['X', '💭B']), '💭B ::  X.')
  assert.equal(rebind(row, null, ['Left', 'Z']), 'Z ⟷ Left?')
  const bad = structuredClone(row)
  bad.bindings.edges[0].object.push(bad.bindings.edges[0].object[0])
  assert.throws(() => rebind(bad, 0, ['A','B']))
  assert.throws(() => rebind({...row, directed:true}, 0, ['A','B']))
  assert.throws(() => rebind({...row, split:'held'}, 0, ['A','B']))
})

test('complete donor parents are deterministic, disjoint and train-source only', () => {
  const a = donorPools(donors)
  assert.deepEqual(a, donorPools(donors.toReversed()))
  const reserved = new Set(a.held.edges.map(e => e.row.group))
  assert(reserved.size && a.train.edges.every(e => !reserved.has(e.row.group)))
  for (const name of a.train.names.keys()) assert(!a.held.names.has(name))
  assert.throws(() => donorPools([{...donors[0], split:'held'}]), /held/)
})

test('each graph is used once up to isomorphism and no banned topology recurs', () => {
  assert(pairs.length > 1)
  const signatures = pairs.flatMap(p => p.graphs.map(canon))
  assert.equal(new Set(signatures).size, signatures.length)
  const blocked = new Set(signatures)
  assert.equal(topologyPairs(blocked, 6).length, 0)
  for (const {graphs:[a,b], n} of pairs) {
    assert.equal(a.length, b.length)
    assert.equal(new Set(a.flat()).size, n)
    assert.equal(new Set(b.flat()).size, n)
    assert.equal(a.flat().filter((v,i) => v !== b.flat()[i]).length, 1)
  }
})

test('paired outcomes differ when either one edge or one question role changes', () => {
  for (const pair of pairs) for (const task of ['reach', 'degree', 'distance']) {
    const {edge, endpoint} = contrasts(pair, task)
    assert.notEqual(edge[0].answer, edge[1].answer)
    assert.deepEqual(edge[0].roles, edge[1].roles)
    if (task === 'reach') assert.deepEqual(edge.map(t => t.answer), ['unknown','yes'])
    if (endpoint) {
      assert.equal(endpoint[0].graph, endpoint[1].graph)
      assert.notEqual(endpoint[0].answer, endpoint[1].answer)
      assert.equal(endpoint[0].roles.filter((v, i) => v !== endpoint[1].roles[i]).length, 1)
    }
  }
})

test('all layouts preserve exact clauses and pass independent graph and binding checks', () => {
  const pair = pairs.at(-1)
  const pool = donorPools(donors)[pair.split]
  const rows = renderPair(pair, pool)
  assert.deepEqual(rows, renderPair(pair, pool))
  const {accepted, rejected} = selectGraphs(rows, {check: () => null})
  assert.deepEqual(rejected, {})
  assert.equal(accepted.length, rows.length)
  for (const siblings of Object.values(Object.groupBy(accepted, r => r.sourceItemId))) {
    const [combined, split, separate, reverse] = siblings
    assert.equal(siblings.length, 4)
    assert.equal(new Set(siblings.map(r => r.answer)).size, 1)
    assert.equal(combined.turns[0].say, separate.turns.map(t => t.say).join(' '))
    assert.equal(combined.turns[0].say, split.turns.map(t => t.say).join(' '))
    assert.equal(reverse.turns[0].say, separate.turns.slice(0, -1).reverse().map(t => t.say).join(' '))
    assert.deepEqual(reverse.turns.at(-1), split.turns.at(-1))
    assert.deepEqual(reverse.edges, split.edges.toReversed())
  }
})
