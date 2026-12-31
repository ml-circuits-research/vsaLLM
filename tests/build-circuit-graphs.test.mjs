import assert from 'node:assert/strict'
import {test} from 'node:test'
import {extendGraphSource, selectGraphs} from '../training/data/build-circuit-graphs.mjs'

const V5 = 'vsallm-capabilities-v5', V6 = 'vsallm-generic-v6'
const none = {check: () => null}
const link = (subject, object) => ({type: 'tool.reason-assert', args: {
  subject, object, rel:'rel.connected_to', polarity:'mod.pos', weight:'wt.all'}})
function source({query = 'N 1', goal, id = 'a'} = {}) {
  const args = {op: 'rop.check', rel: 'rel.connected_to', subject: query, ...(goal && {object: goal})}
  return {id, turns: [
    {say: 'N 1 — N 11. N 1 — N 2.', calls: [link('N 1', 'N 11'), link('N 1', 'N 2')]},
    {say: goal ? query + ' … ' + goal + '?' : query + '?',
      calls: [{type: 'tool.reason-query', args}, {type: 'tool.reason-render'}]}
  ]}
}

test('preserve ordered edges and exact alternative bindings without guessing clause boundaries', () => {
  const {row} = extendGraphSource(V5, source())
  const {accepted: [item]} = selectGraphs([row], none)
  assert.equal(item.answer, 2)
  assert.equal(item.directed, false)
  assert.deepEqual(item.goal, {rel: 'rel.neighbor_count', subject:'N 1'})
  assert.deepEqual(item.spans.edges, [null, null])
  assert.equal(item.bindings.edges[0].subject.length, 2)
  for (const span of item.bindings.edges[0].subject) {
    assert.equal(item.turns[span.turn].say.slice(span.start, span.exclusiveEnd), 'N 1')
  }
  assert.equal(item.bindings.edges[0].object.length, 1)
  assert.deepEqual(item.bindings.goal.subject, [{turn:1, start:0, exclusiveEnd:3}])
})

test('v6 supplies an operation by subtype, v5 cannot disambiguate the same binary call', () => {
  const raw = source({query:'N 11', goal:'N 2'})
  assert.equal(extendGraphSource(V5, raw).reason, 'ambiguous-binary-operation')
  raw.subSlice = 'reachable_path_varied_wording'
  const {row} = extendGraphSource(V6, raw)
  assert.equal(row.answer, 'yes')
  assert.deepEqual(row.goal, {rel:'rel.reachable', subject:'N 11', object:'N 2'})
  raw.turns[0].calls[1] = link('N 4', 'N 2')
  assert.equal(extendGraphSource(V6, raw).reason, 'closed-world-negative')
  raw.subSlice = 'direct_edge_yes'
  assert.equal(extendGraphSource(V6, raw).reason, 'outside-three-goals')
})

test('no isolated, weighted, repeated, partial or ungrounded edge is silently converted', () => {
  assert.equal(extendGraphSource(V5, source({query:'N 3'})).reason, 'missing-node-declaration')
  const bad = source()
  bad.turns[0].calls[0].args.prop = 'weight 3'
  assert.throws(() => extendGraphSource(V5, bad), /weighted/)
  bad.turns[0].calls[0] = link('N 2', 'N 1')
  assert.throws(() => extendGraphSource(V5, bad), /simple graph/)
  const {row} = extendGraphSource(V5, source())
  assert.equal(selectGraphs([{...row, partial:true}], none).accepted.length, 0)
  assert.throws(() => selectGraphs([{...row, answer:9}], none), /Unverified/)
  row.turns[0].say = 'N 1 — N 2.'
  assert.throws(() => selectGraphs([row], none), /whole mention/)
})

test('group across sources, question roles, edge order and direction before splitting or excluding', () => {
  const one = extendGraphSource(V5, source()).row
  const raw = source({query:'N 11', goal:'N 2', id:'b'})
  raw.subSlice = 'reachable_path_varied_wording'
  raw.turns[0].calls = [link('N 2', 'N 1'), link('N 11', 'N 1')]
  raw.turns[0].say = 'N 2 — N 1. N 11 — N 1.'
  const two = extendGraphSource(V6, raw).row
  const rows = [one, two]
  const {accepted} = selectGraphs(rows, none)
  assert.equal(accepted.length, 2)
  assert.equal(accepted[0].group, accepted[1].group)
  assert.equal(accepted[0].split, accepted[1].split)
  const check = r => r.id === 'b' ? 'overlap' : null
  assert.deepEqual(selectGraphs(rows, {check}).rejected, {overlap:2})
  assert.equal(selectGraphs(rows, none, new Set([one.group])).accepted.length, 0)
})

test('collapse duplicate inputs but reject conflicting ordered supervision', () => {
  const one = extendGraphSource(V5, source()).row
  const two = extendGraphSource(V5, source({id:'b'})).row
  const result = selectGraphs([one, two], none)
  assert.equal(result.accepted.length, 1)
  assert.equal(result.rejected['duplicate-input'], 1)
  two.edges.reverse()
  assert.throws(() => selectGraphs([one, two], none), /conflicting supervision/)
})
