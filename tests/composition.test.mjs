import test from 'node:test'
import assert from 'node:assert/strict'
import {compositionSteps} from '../src/models/proceduralVSA/composition.mjs'
import {compositionLibrary, compositionDecisions} from '../training/proceduralVSA/composition.mjs'
import {arithmeticTarget} from '../training/induction/arithmetic.mjs'
import {goalView} from '../src/reading/quantities.mjs'

const trainRow = (group, expression, result) => ({group, expression, result, split:'train'})
const view = (...words) => goalView({words:words.map(String), chunks:[]})
const diff = trainRow('one', ['-', 8, 3], 5)
const product = trainRow('two', ['*', 4, 6], 24)
const divide = trainRow('three', ['/', 9, 3], 3)
const train = [diff, product, divide].flatMap(row => [row, {...row, group:row.group + '-other'}])
const library = compositionLibrary(train)
const subtractId = arithmeticTarget(diff.expression).id
const multiplyId = arithmeticTarget(product.expression).id

test('only explicit cardinal and numeric references get operand labels',()=>{
  const problem=view('A','left','an','item','and','one','of','3')
  assert.deepEqual(problem.tokens,['a','left','an','item','and','#','of','#'])
  assert.deepEqual(problem.amounts.map(a=>a.index),[5,7])
  const row=trainRow('one-in-text',['-',3,1],2)
  const decisions=[...compositionDecisions(library,row,problem)]
  assert.deepEqual(decisions[2].targets,[1])
  assert.equal(decisions[2].alternatives.length,3)
  assert.deepEqual([...compositionDecisions(library,row,view('3','and','an','item'))][2].targets,[0])
})

// Exercise the shared execution protocol with synthetic selections only.
function replay(machine, decisions, lastTie = false) {
  let state = machine.next()
  for (const {alternatives, targets} of decisions) {
    assert(!state.done)
    assert.deepEqual(state.value.alternatives, alternatives)
    state = machine.next(targets.at(lastTie ? -1 : 0))
  }
  assert(state.done)
  return state.value
}

test('only recurrent verified binary procedures enter the library', () => {
  assert.deepEqual(compositionLibrary([diff, {...diff, split:'held', group:'two'},
    {...diff, result:99, group:'three'}]), [])
  const row = trainRow('tree', ['*', ['-', 10, 3], 4], 28)
  const learned = compositionLibrary([...train, row, {...row, group:'tree2'}])
  assert.equal(learned.length, 3)
  assert(learned.every(p => p.arity === 2))
  assert.throws(() => [...compositionDecisions(learned, {...row, split:'held'}, view(10, 3, 4))], /training/)
})

test('postorder composes two producers, not an equal input, and explicitly returns the result', () => {
  const row = trainRow('tree', ['-', ['*', 2, 4], ['-', 8, 3]], 3)
  const goal = view(2, 4, 8, 3, 2)
  const decisions = [...compositionDecisions(library, row, goal)]
  assert.equal(decisions.length, 10)
  assert.deepEqual(decisions[1].targets, [1, 5])
  assert.deepEqual(decisions[4].targets, [3])
  assert.deepEqual(decisions[7].targets, [6])
  assert.deepEqual(decisions[8].targets, [7])
  for (const lastTie of [true, false]) {
    const out = replay(compositionSteps(library, goal), decisions, lastTie)
    assert.equal(out.status, 'returned')
    assert.equal(out.result, 3)
    assert.deepEqual(out.calls.map(c => c.id), [multiplyId, subtractId, subtractId])
    assert.deepEqual(out.calls.map(c => c.refs), [[lastTie ? 4 : 0, 1], [2, 3], [5, 6]])
    assert.deepEqual({id:out.id, values:out.values}, arithmeticTarget(row.expression))
  }
})

test('no unobserved operation, invented input, partial answer or forward reference', () => {
  const goal = view(8, 3)
  const missing = trainRow('partial', ['+', ['-', 8, 3], 8], 13)
  const decisions = [...compositionDecisions(library, missing, goal)]
  assert.equal(decisions.length, 4)
  assert.deepEqual(decisions.at(-1).targets, [0])
  const partial = replay(compositionSteps(library, goal), decisions)
  assert.equal(partial.status, 'abstained')
  assert.equal(partial.result, null)
  const incomplete = trainRow('unbound', ['-', 8, 2], 6)
  const d = [...compositionDecisions(library, incomplete, goal)]
  assert.equal(replay(compositionSteps(library, goal), d).status, 'unbound')
  const steps = compositionSteps(library, goal)
  const first = steps.next().value
  assert(!first.candidates.includes('stop'))
  assert.deepEqual(steps.next(first.candidates.indexOf(subtractId)).value.candidates, [null, 0, 1])
  assert.equal(steps.next(3).value.status, 'unbound')
})

test('an invalid call or budget exhaustion fails even after a valid intermediate', () => {
  for (const budget of [1, 2]) {
    const steps = compositionSteps(library, view(8, 3, 0), budget)
    const first = steps.next().value
    steps.next(first.candidates.indexOf(subtractId))
    steps.next(1)
    const next = steps.next(2).value
    assert.equal(next.previous, 5)
    const divideId = arithmeticTarget(divide.expression).id
    let state = steps.next(next.candidates.indexOf(divideId))
    if (budget === 2) {
      steps.next(4)
      state = steps.next(3)
    }
    assert(state.done)
    assert.equal(state.value.status, budget === 1 ? 'call-budget' : 'invalid-execution')
    assert.equal(state.value.result, null)
  }
})

test('reusing a completed call twice yields a DAG without exponential expansion', () => {
  const steps = compositionSteps(library, view(8, 3))
  const first = steps.next().value
  steps.next(first.candidates.indexOf(subtractId))
  steps.next(1)
  const next = steps.next(2).value
  steps.next(next.candidates.indexOf(multiplyId))
  steps.next(3)
  const stop = steps.next(3).value
  const done = steps.next(stop.candidates.indexOf('stop'))
  assert(done.done)
  assert.equal(done.value.result, 25)
  assert.equal(done.value.id, null)
})
