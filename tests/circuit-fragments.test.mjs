import {test} from 'node:test'
import assert from 'node:assert/strict'
import {inspectGraph, discover, reconstruct} from '../scripts/circuit-fragments.mjs'

const none = 'arg.none'
const constants = new Map([['zero', {ptype: 'type.int'}], ['one', {ptype: 'type.int'}]])
const node = (id, op, a, b = none, fnId = 'entry') =>
  ({id, fnId, op: 'op.' + op, args: {a, b, c: none}, outType: 'type.num'})
function program(name, value = 'zero', other = name) {
  return {
    functions: [{id: 'entry'}],
    params: [...new Set([name, other])].map(id => ({id, ptype: 'type.num', fnId: 'entry'})),
    literals: {},
    nodes: [node('a', 'arith_sub', name, value), node('b', 'arith_mul', 'a', other),
      node('out', 'return', 'b')]
  }
}
const analyze = p => inspectGraph(p, constants)

test('shared inputs keep their identity across renaming and constant changes', () => {
  const a = analyze(program('x'))
  const b = analyze(program('y', 'one'))
  const c = analyze(program('x', 'one', 'y'))
  assert.equal(a.fragments.length, 1)
  assert.equal(a.fragments[0].key, b.fragments[0].key)
  assert.notEqual(a.fragments[0].key, c.fragments[0].key)
  assert.equal(discover([a, b]).size, 0)
  assert.equal(discover([a, c]).size, 0)
})

test('discover on distinct parents, reconstruct a third with its own bindings', () => {
  const a = program('x')
  const b = program('y')
  b.nodes.splice(2, 0, node('d', 'arith_abs', 'b'))
  b.nodes.at(-1).args.a = 'd'
  const library = discover([analyze(a), analyze(b)])
  assert.equal(library.size, 1)
  const target = program('z', 'one')
  const {matches, expanded} = reconstruct(target, analyze(target).fragments, library)
  assert.deepEqual(matches[0].args, ['z', 'one'])
  assert.deepEqual(expanded, target)
  const damaged = structuredClone(library)
  damaged.values().next().value.definition.code[0][0] = 'op.arith_sub'
  assert.throws(() => reconstruct(target, analyze(target).fragments, damaged), /Expansion changed/)
})

test('constant construction and cross-function dependencies cannot become part of a fragment', () => {
  const graph = program('x')
  graph.nodes[0].args.a = 'one'
  assert.equal(analyze(graph).staticNodes, 1)
  assert.equal(analyze(graph).fragments.length, 0)
  const captured = program('y')
  captured.functions.push({id: 'helper'})
  captured.nodes[1].fnId = 'helper'
  assert.equal(analyze(captured).fragments.length, 0)
})

test('shared producers remain explicit, opaque algorithms are never promoted', () => {
  const graph = program('x')
  graph.nodes.splice(2, 0, node('c', 'arith_sub', 'a', 'b'))
  graph.nodes.at(-1).args.a = 'c'
  const {fragments} = analyze(graph)
  assert.equal(fragments.length, 1)
  assert.deepEqual(fragments[0].ids, ['c', 'b'])
  assert.deepEqual(fragments[0].args, ['a', 'x'])
  graph.nodes[1].op = 'op.math_gcd'
  assert.equal(analyze(graph).fragments.length, 0)
})
