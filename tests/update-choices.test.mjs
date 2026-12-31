import test from 'node:test'
import assert from 'node:assert/strict'
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {encodeChoice} from '../src/models/common/choice-memory.mjs'
import {frame} from '../src/models/vsaLLM/choices.mjs'
import {updateMenus, updateProposals} from '../src/models/vsaLLM/update-choices.mjs'
import {induceSlots, updateDecisions} from '../training/vsaLLM/update-choices.mjs'

const reader = {read(say) {return {...readerInput(say), chunks: []}}}
const turns = ['Try North Bay for two please', 'Wait a second.', 'South Bay', 'East Bay'].map(say => ({say}))
const span = (turn, value) => {
  const start = turns[turn].say.indexOf(value)
  return {turn, value, start, exclusiveEnd: start + value.length}
}
const role = {service: 'sample', slot: 'city'}
const number = {service: 'sample', slot: 'count'}
const row = {
  split: 'train', action: 'update', turns, updates: [
    {...number, ...span(0, 'two')},
    {...role, ...span(0, 'North Bay')},
    {...role, ...span(2, 'South Bay'), previous: span(0, 'North Bay')},
    {...role, ...span(3, 'East Bay'), previous: span(2, 'South Bay')}
  ]
}
const roles = induceSlots([row])

test('the inventory contains only train roles and no service is injected into the reading', () => {
  const other = {...row, split: 'held', updates: [{service: 'hidden', slot: 'hidden'}]}
  assert.deepEqual(induceSlots([other, row]), [role, number])
  assert.deepEqual([...updateDecisions(roles, other, reader)], [])
  const renamed = {...row, sourceDataset: 'changed', sourceItemId: 'changed'}
  assert.deepEqual([...updateDecisions(roles, row, reader)], [...updateDecisions(roles, renamed, reader)])
})

test('supervision uses surface order, no unlabelled turns and the latest supported prior index', () => {
  const seen = []
  const steps = [...updateDecisions(roles, row, {read(say) {seen.push(say); return reader.read(say)}})]
  assert.deepEqual(seen, [turns[0].say, turns[2].say, turns[3].say])
  function replay(turn, state) {
    const menus = updateMenus(roles, frame(reader.read(turns[turn].say)), state)
    let step = menus.next()
    while (!step.done) {
      const sample = steps.shift()
      assert.deepEqual(sample.alternatives, step.value.alternatives)
      step = menus.next(step.value.candidates[sample.targets[0]])
    }
    return step.value
  }
  const a = replay(0, [])
  assert.equal(a.reason, 'stop')
  assert.deepEqual(a.proposals, [
    {...role, value: 'North Bay', first: 1, last: 2, previous: null},
    {...number, value: 'two', first: 4, last: 4, previous: null}
  ])
  const state = a.proposals.map(p => ({...p, active: true}))
  const b = replay(2, state)
  assert.equal(b.proposals[0].previous, 0)
  assert.equal(b.reason, 'end-of-input')
  state[0].active = false
  state.push({...b.proposals[0], active: true})
  assert.equal(replay(3, state).proposals[0].previous, 2)
  assert.equal(steps.length, 0)
})

test('an unknown boundary or overlapping span cannot teach a STOP or fabricate later state', () => {
  const bad = {...row.updates[1], start: row.updates[1].start + 1, value: 'orth Bay'}
  for (const label of [bad, {...row.updates[0], ...role}]) {
    const broken = {...row, updates: [row.updates[0], label, ...row.updates.slice(2)]}
    assert.deepEqual([...updateDecisions(roles, broken, reader)], [])
  }
  const stale = {...row, updates: [row.updates[1], row.updates[3]]}
  assert.throws(() => [...updateDecisions(roles, stale, reader)], /Missing prior/)
})

// Synthetic scores exercise the runtime choice boundary, not model quality.
const fixture = vectors => {
  const model = {blocks: 2, width: 4096, weights: new Float32Array(8192)}
  for (const pairs of vectors) {
    for (const x of encodeChoice(pairs, model)) model.weights[Math.abs(x) - 1] += Math.sign(x)
  }
  return model
}

test('a policy can decline even a single available slot', () => {
  const result = updateProposals(fixture([]), [role], frame(reader.read('New')), [])
  assert.deepEqual(result.proposals, [])
  assert.equal(result.trace.reason, 'stop')
  assert.deepEqual(result.trace.decisions[0].candidates, [null, 0])
})

test('a replacement is only a proposal and cannot silently switch a prior reference', () => {
  const state = Object.freeze([
    Object.freeze({...role, value: 'Old', active: false}),
    Object.freeze({...role, value: 'Last', active: true}),
    Object.freeze({...number, value: 'two', active: true})
  ])
  const current = frame(reader.read('New'))
  for (const previous of [1, 2, null]) {
    const menus = updateMenus([role], current, state)
    const inputs = {first: 0, last: 0, service: role.service, slot: role.slot, previous}
    const vectors = []
    let step = menus.next()
    while (!step.done) {
      const {kind, candidates, alternatives} = step.value
      if (kind === 'previous') assert.deepEqual(candidates, [null, 1, 2])
      vectors.push(alternatives[candidates.indexOf(inputs[kind])])
      step = menus.next(inputs[kind])
    }
    const result = updateProposals(fixture(vectors), [role], current, state)
    assert.equal(result.trace.decisions.at(-1).selected, previous)
    if (previous === 1) {
      assert.deepEqual(result.proposals, [{...role, value: 'New', first: 0, last: 0, previous: 1}])
    } else {
      assert.deepEqual(result.proposals, [])
      assert.equal(result.trace.reason, previous === null ? 'unresolved-replacement' : 'incompatible-reference')
    }
    assert.equal(state[1].active, true)
    assert.equal(state[1].value, 'Last')
  }
})
