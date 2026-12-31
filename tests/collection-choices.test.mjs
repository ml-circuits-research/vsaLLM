import test from 'node:test'
import assert from 'node:assert/strict'
import {encodeChoice} from '../src/models/common/choice-memory.mjs'
import {collectionSteps, solveCollection} from '../src/models/proceduralVSA/collection-choices.mjs'
import {collectionTraining, measureCollections} from '../training/proceduralVSA/fit-collections.mjs'

const edge = ([subject, object], i) => ({subject, object, rel:'rel.connected_to',
  scope:'example', turn:i, version:i + 1, weight:'wt.all', polarity:'mod.pos'})
const row = (group, pairs, args, answer, rel = 'sample') => ({
  group, edges:pairs.map(edge), goal:{rel, subject:args[0], object:args[1]},
  answer, split:'train', sourceTask:rel
})
const train = [
  row('a', [['s','v'],['t','v']], ['s','t'], 'yes'),
  row('b', [['r','s'],['t','v']], ['s','t'], 'unknown'),
  row('c', [['s','t']], ['s','t'], 'yes'),
  row('d', [['t','s'],['v','t']], ['s','t'], 'yes'),
  row('e', [['s','t'],['t','v'],['w','v']], ['s','w'], 'yes'),
  row('f', [['s','t'],['v','w'],['w','s']], ['s'], 2, 'other'),
  row('g', [['v','s']], ['s'], 1, 'other')
]
const {library, decisions, plans} = collectionTraining(train)
const fixture = vectors => {
  const model = {blocks:4, width:4096, weights:new Float32Array(16384)}
  for (const vector of vectors) {
    for (const x of encodeChoice(vector, model)) model.weights[Math.abs(x) - 1] += Math.sign(x)
  }
  return {model, library}
}

test('only train rows can supervise choices and all equivalent role orders compete', () => {
  assert.throws(() => collectionTraining([{...train[0], split:'held'}]), /complete train/)
  assert(decisions.every(d => d.targets.every(i => i >= 0 && i < d.alternatives.length)))
  assert(decisions.some(d => d.targets.length > 1 && d.alternatives[0][0][0] === 'collection/bind'))
  assert.doesNotMatch(JSON.stringify(library), /sample|connected_to/)
  const directed = [
    row('x', [['A','B']], ['A','B'], 'yes'),
    row('y', [['B','A'],['C','A']], ['A','B'], 'unknown')
  ]
  const example = collectionTraining(directed)
  assert.equal(example.library.length, 1)
  assert(example.decisions.every(d => d.targets.length === 1))
})

test('neither a single collection nor a single method can force a prediction', () => {
  const {goal, edges} = train[0]
  const stopped = solveCollection(fixture([]), edges, goal)
  assert.equal(stopped.status, 'abstain-relation')
  assert.equal(stopped.trace.length, 1)
  assert.equal(stopped.result, null)
  const steps = collectionSteps([library[0]], edges, goal)
  assert.equal(steps.next().value.candidates.length, 2)
  assert.deepEqual(steps.next(1).value.candidates, [null, library[0].id])
  assert.equal(steps.next(0).value.status, 'abstain-method')
  assert.equal(solveCollection(fixture([]), [], goal).status, 'no-collection')
})

test('the same choices run with real typed references, no expected output, and distinct scopes', () => {
  const {goal, edges} = train[0]
  const facts = [
    {...edges[0], rel:'different'},
    ...edges,
    {...edges[0], scope:'hypothesis'},
    {...edges[0], active:false},
    {...edges[0], polarity:'mod.neg'}
  ]
  const steps = collectionSteps(library, facts, goal)
  const vectors = []
  let step = steps.next()
  assert.deepEqual(step.value.candidates.slice(1).map(c => c.indices), [[0],[1,2],[3]])
  while (!step.done) {
    const {decision, candidates, alternatives, slot} = step.value
    const selected = decision === 'relation' ? 2 : decision === 'method'
      ? candidates.indexOf(library.find(p => p.arity === 2).id)
      : decision === 'bind' ? candidates.indexOf(slot) : candidates.indexOf('stop')
    vectors.push(alternatives[selected])
    step = steps.next(selected)
  }
  assert.equal(step.value.result, true)
  const head = fixture(vectors)
  const actual = solveCollection(head, facts, goal)
  assert.equal(actual.status, 'returned')
  assert.equal(actual.result, true)
  assert.deepEqual(actual.inputs, ['s','t'])
  assert.deepEqual(actual.refs, [0,1])
  assert.deepEqual(actual.support, [{index:1, scope:'example', turn:0, version:1},
    {index:2, scope:'example', turn:1, version:2}])
  assert.equal(actual.trace.at(-1).selected, 'stop')
  assert(actual.trace.every(d => d.origin === 'proceduralVSA' && d.candidates.length === d.scores.length))
})

test('the model can reject a completed computation and cannot silently repair duplicate arguments', () => {
  const {goal, edges} = train[0]
  const binary = library.filter(p => p.arity === 2)
  for (const second of [0,1]) {
    const steps = collectionSteps(binary, edges, goal)
    steps.next()
    steps.next(1)
    steps.next(1)
    steps.next(1)
    let step = steps.next(second + 1)
    if (!second) assert.equal(step.value.status, 'duplicate-role')
    else {
      assert.equal(step.value.computed, true)
      step = steps.next(0)
      assert.equal(step.value.status, 'abstain-finish')
    }
    assert.equal(step.value.result, null)
  }
})

test('diagnostics count unanswered rows and collapse copies before structure and modal comparisons', () => {
  const one = {...row('new', [['1','2'],['2','3'],['3','4'],['4','5']], ['1','5'], 'yes'), split:'held'}
  const stats = measureCollections(fixture([]), train, [one, {...one}], plans)
  assert.equal(stats.total.total, 2)
  assert.equal(stats.total.abstained, 2)
  assert.equal(stats.total.modalRight, 2)
  assert.equal(stats.unique.total, 1)
  assert.equal(stats.unique.unanswered, 1)
  assert.equal(stats.unseenGraph.sample.total, 1)
  assert.equal(stats.unseenQuery.sample.total, 1)
  assert.equal(stats.total.right, 0)
})
