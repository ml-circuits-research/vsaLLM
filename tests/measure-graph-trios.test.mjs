import test from 'node:test'
import assert from 'node:assert/strict'
import {compareEdges, measure, summarize} from '../scripts/measure-graph-trios.mjs'

const edge = (subject, object) => ({rel: 'connected_to', subject, object, polarity: 1})

test('exact state checks all active premises and ignores direction only for positive connections', () => {
  const expected = new Set(['a|b', 'b|c'])
  const facts = [edge('B', 'A'), edge('B', 'C')]
  assert.deepEqual(compareEdges(expected, facts), {missing: 0, extra: 0, exact: true})
  assert.deepEqual(compareEdges(expected, [facts[0], edge('A', 'B')]), {missing: 1, extra: 1, exact: false})
  assert.equal(compareEdges(expected, [...facts, edge('D', 'E')]).exact, false)
  for (const change of [{polarity: -1}, {rel: 'reachable'}, {retracted: true}, {superseded: true}]) {
    assert.equal(compareEdges(expected, [facts[0], {...facts[1], ...change}]).missing, 1)
  }
})

test('the scorer sends only the message and separates final recovery from earlier omissions', async () => {
  const turns = [
    {say: 'first', partCalls: [[{type: 'tool.reason-assert', args: {subject: 'A', object: 'B'}}]]},
    {say: 'second', partCalls: [[]]}
  ]
  const received = []
  const session = {
    async send(...args) {
      received.push(args)
      return {exchange: {calls: [], partTraces: [], outcomes: []}}
    },
    getState() { return {reasonState: {premises: received.length === 1 ? [] : [edge('A', 'B')]}} }
  }
  const result = await measure({id: 'trial-split', turns}, session)
  assert.deepEqual(received, [['first'], ['second']])
  const {split} = summarize([result])
  assert.equal(split.finalExact, 1)
  assert.equal(split.allTurnsExact, 0)
  assert.equal(split.render, 0)
})
