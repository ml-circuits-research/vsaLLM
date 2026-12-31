import assert from 'node:assert/strict'
import {test} from 'node:test'
import {graphShapes, inspectGraphDiversity} from '../training/quality/inspect-graph-diversity.mjs'

const none = {files: 0, check: () => null}
function chain(group, names, {split = false, reverse = false} = {}) {
  const [a, b, c] = names
  const edges = [{subject: a, object: b, turn: 0}, {subject: b, object: c, turn: 0}]
  const goal = {rel: 'rel.min_hops', subject: reverse ? b : a, object: reverse ? a : b}
  const parts = [a + ' to ' + b + '. ' + b + ' to ' + c + '.', goal.subject + ' to ' + goal.object + '?']
  const turns = (split ? parts : [parts.join(' ')]).map(say => ({say}))
  return {sourceDataset: 'train-source', sourceTask: 'distance', group,
    sourceItemId: group + String(split) + String(reverse), edges, goal, turns,
    spans: {edges: [null, null], goal: {}}, partial: false, answer: 1}
}

test('renaming and reordering edges preserve shapes, role order survives canonicalization', () => {
  const row = chain('00000001', ['A', 'B', 'C'])
  const other = chain('00000002', ['R', 'Q', 'P'])
  other.edges.reverse()
  for (const edge of other.edges) [edge.object, edge.subject] = [edge.subject, edge.object]
  const reversed = chain('00000001', ['A', 'B', 'C'], {reverse: true})
  assert.deepEqual(graphShapes(row), graphShapes(other))
  assert.equal(graphShapes(row).graph, graphShapes(reversed).graph)
  assert.notEqual(graphShapes(row).query, graphShapes(reversed).query)
  const {all} = inspectGraphDiversity([row, other, reversed], none).after
  assert.equal(all.namedGraphs, 2)
  assert.equal(all.orderedQueries, 3)
  assert.equal(all.observedGraphShapes, 1)
  assert.equal(all.completeOrderedQueryShapes, 2)
})

test('canonical graph distinguishes a cycle from two triangles of identical vertex degrees', () => {
  const cycle = names => [...names].map((subject, i) => ({subject, object: names[(i + 1) % names.length]}))
  const goal = {subject: 'A', rel: 'rel.neighbor_count'}
  const one = graphShapes({edges: cycle('ABCDEF'), goal})
  const two = graphShapes({edges: cycle('ABC').concat(cycle('DEF')), goal})
  assert.notEqual(one.graph, two.graph)
})

test('keep every variant in the same partition and drop the whole parent on one overlap', () => {
  const rows = [false, true].map(split => chain('00000000', ['A', 'B', 'C'], {split}))
  const audit = inspectGraphDiversity(rows, {check: (_, texts) => texts.length > 1 ? 'overlap' : null})
  assert.equal(audit.before.all.rows, 2)
  assert.equal(audit.before.all.orderedQueries, 1)
  assert.equal(audit.exclusions.directlyBlocked.overlap, 1)
  assert.equal(audit.exclusions.blockedSiblings, 1)
  assert.equal(audit.after.all.rows, 0)
  assert.equal(audit.held.all.rows, 0)
  assert.equal(audit.train.all.rows, 0)
})

test('mask whole annotated names, preserve message layouts, hide raw text and weight parents once', () => {
  const names = ['Unit', 'Unit 1', 'Unit 11']
  const rows = [chain('00000001', names), chain('00000001', names, {split: true}),
    chain('00000000', ['Alpha', 'Beta', 'Gamma'])]
  const report = inspectGraphDiversity(rows, none)
  assert(!JSON.stringify(report).includes('Unit'))
  assert.equal(report.after.all.wording.incompleteMaskRows, 0)
  assert.equal(report.after.all.wording.maskedJoined, 1)
  assert.equal(report.after.all.wording.maskedTurns, 2)
  assert.equal(report.after.all.wording.joined, 2)
  assert.equal(report.after.all.wording.turns, 3)
  assert.equal(report.train.all.rows, 2)
  assert.equal(report.train.all.completeParents.n, 1)
  assert.equal(report.held.all.rows, 1)
  const held = report.completeHeldCoverageWithinSourceAndTask['train-source'].distance
  assert.deepEqual(held.trainModalMatches, {1: 1})
  assert.equal(held.orderedQueryShapeSeen, 1)
  assert.equal(held.maskedJoinedSeen, 1)
})

test('partial labels never enter complete shape or held answer statistics', () => {
  const row = chain('00000000', ['A', 'B', 'C'])
  row.goal = {subject: 'A', object: 'D', rel: 'rel.reachable'}
  row.sourceTask = 'reach'
  row.answer = 'no'
  row.partial = true
  const report = inspectGraphDiversity([row], none)
  assert.equal(report.held.all.completeParents.n, 0)
  assert.equal(report.held.all.completeOrderedQueryShapes, 0)
  assert.deepEqual(report.held.all.partialParents.counts, {no: 1})
  assert.equal(report.completeHeldCoverageWithinSourceAndTask['train-source'].reach.parents, 0)
})

test('reject disagreement between labels on the same ordered query', () => {
  const row = chain('00000001', ['A', 'B', 'C'])
  assert.throws(() => inspectGraphDiversity([row, {...row, answer: 2}], none), /Inconsistent answer/)
})
