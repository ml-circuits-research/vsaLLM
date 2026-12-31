import assert from 'node:assert/strict'
import {test} from 'node:test'
import {graphSupervision} from '../training/data/graph-supervision.mjs'

const V9 = 'vsallm-graph-composition-v9'
const V8 = 'vsallm-review19-v8'
const edge = (subject, object, rel = 'rel.connected_to') => ({
  type: 'tool.reason-assert', args: {subject, object, rel, polarity: 'mod.pos', weight: 'wt.all'}
})
const turn = (say, calls, expectedVerdict) => ({say, partCalls: [calls], expectedVerdict})
const query = (object, format = 'rout.answer') => [
  {type: 'tool.reason-query', args: {rel: 'rel.connected_to', subject: 'A', object,
    op: 'rop.check', prop: 'arg.none'}},
  {type: 'tool.reason-render', args: {format}}
]

function trio() {
  const meta = {batch: V9, slice: 'chain_distance'}
  const a = edge('A', 'B'), b = edge('C', 'B'), q = query('C')
  // Opaque text deliberately carries no usable query cue.
  return [
    {...meta, id: 'g9-1-combined', turns: [turn('x. y. z.', [a, b, ...q], 'yes')]},
    {...meta, id: 'g9-1-split', turns: [turn('x. y.', [a, b]), turn('z.', q, 'yes')]},
    {...meta, id: 'g9-1-separate', turns: [turn('x.', [a]), turn('y.', [b]), turn('z.', q, 'yes')]}
  ]
}

test('v9 uses the annotated operation and transfers exact spans across sibling messages', () => {
  const rows = trio()
  const before = structuredClone(rows)
  const items = graphSupervision(rows)
  assert.deepEqual(rows, before)
  assert.equal(new Set(items.map(i => i.group)).size, 1)
  assert.equal(items.length, 3)
  for (const item of items) {
    assert.deepEqual(item.goal, {rel: 'rel.min_hops', subject: 'A', object: 'C'})
    assert.equal(item.answer, 2)
    assert.equal(item.answerOrigin, 'offline-graph')
    assert.equal(item.partial, false)
    const pieces = [...item.spans.edges, item.spans.goal].map(({turn, start, exclusiveEnd}) =>
      item.turns[turn].say.slice(start, exclusiveEnd))
    assert.deepEqual(pieces, ['x.', 'y.', 'z.'])
    for (const t of item.turns) assert.deepEqual(Object.keys(t), ['say'])
  }
})

test('v9 disconnected remains unknown, contrary labels and mismatched siblings fail closed', () => {
  const source = {batch: V9, slice: 'disjoint_reach', id: 'g9-2-combined',
    turns: [turn('opaque', [edge('A', 'B'), edge('C', 'D'), ...query('D')], 'unknown')]}
  const [item] = graphSupervision([source])
  assert.equal(item.answer, 'unknown')
  assert.equal(item.spans.goal, null)
  assert.equal(item.answerOrigin, 'expectedVerdict')
  source.turns[0].expectedVerdict = 'no'
  assert.throws(() => graphSupervision([source]), /Inconsistent/)
  const mismatch = trio()
  mismatch[0].turns[0].say = 'edited'
  assert.throws(() => graphSupervision(mismatch), /Inconsistent/)
})

test('v8 incomplete node declarations are never invented as graph edges', () => {
  const row = {batch: V8, id: 'v8-example', slice: 'people_graphs', turns: [
    turn('declaration', [edge('A', 'group', 'rel.is_a')]),
    turn('facts', [edge('A', 'B'), edge('B', 'C')]),
    turn('query', query('D', 'rout.explain'), 'no')
  ]}
  const [item] = graphSupervision([row])
  assert.equal(item.answer, 'no')
  assert.equal(item.partial, true)
  assert.equal(item.limitation, 'missing-node-declaration')
  assert.deepEqual(item.edges.map(e => [e.subject, e.object]), [['A', 'B'], ['B', 'C']])
  assert.deepEqual(item.spans.edges, [null, null])
  assert.deepEqual(item.goal, {rel: 'rel.reachable', subject: 'A', object: 'D'})
})

test('v8 numeric task labels use typed arity and unique undirected neighbors', () => {
  const row = {batch: V8, id: 'v8-count', slice: 'people_graphs', turns: [
    turn('a', [edge('A', 'B'), edge('C', 'A'), edge('A', 'D')]),
    turn('b', query('arg.none'))
  ]}
  const [item] = graphSupervision([row])
  assert.equal(item.answer, 3)
  assert.deepEqual(item.goal, {rel: 'rel.neighbor_count', subject: 'A'})
  row.turns[1] = turn('b', query('C'))
  const [distance] = graphSupervision([row])
  assert.equal(distance.answer, 1)
  assert.equal(distance.goal.rel, 'rel.min_hops')
})

test('never include rejected variants, held examples, or social statements', () => {
  const [item] = trio()
  assert.deepEqual(graphSupervision([
    {...item, reason: 'replay-failed'}, {...item, split: 'held'},
    {batch: V8, slice: 'social_graph_contrast'}
  ]), [])
  assert.throws(() => graphSupervision([item, item]), /Inconsistent/)
})
