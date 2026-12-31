import assert from 'node:assert/strict'
import {test} from 'node:test'
import {arithmeticTarget, induceArithmetic} from '../training/induction/arithmetic.mjs'
import {runArithmetic} from '../src/execution/arithmetic.mjs'

const first = {split: 'train', group: 'a', expression: ['*', 7, ['-', 12, 5]], result: 49}
const second = {split: 'train', group: 'b', expression: ['*', 5, ['-', 5, 4]], result: 5}

test('an empty library gains procedures only across verified, independent training groups', () => {
  assert.deepEqual(induceArithmetic([]), [])
  const rejected = [first, {...second, group: 'a'}, {...second, group: ''},
    {...second, split: undefined}, {...second, split: 'held'}, {...second, split: 'validation'}, {...second, result: 8},
    {...second, result: null}, {...second, expression: ['/', 6, 0]}]
  assert.deepEqual(induceArithmetic(rejected), [])
  const learned = induceArithmetic([...rejected, second])
  assert.equal(learned.length, 2)
  assert(learned.every(p => p.support === 2))
  assert.deepEqual(learned, induceArithmetic([second, {...first, say: 'unavailable', split: 'train'}]))
})

test('shared subexpressions count once per group, including in different parent procedures', () => {
  const repeated = {split: 'train', group: 'c', expression: ['+', ['-', 9, 4], ['-', 7, 3]], result: 9}
  assert.deepEqual(induceArithmetic([repeated]), [])
  const learned = induceArithmetic([first, repeated])
  assert.equal(learned.length, 1)
  assert.equal(learned[0].id, arithmeticTarget(['-', 9, 8]).id)
  assert.equal(runArithmetic(learned[0], [4, 9]), -5)
})

test('numeric leaves retain order, multiplicity and independent bindings after JSON transport', () => {
  const library = JSON.parse(JSON.stringify(induceArithmetic([first, second])))
  const {id, values} = arithmeticTarget(second.expression)
  const proc = library.find(p => p.id === id)
  assert.deepEqual(values, [5, 5, 4])
  assert.equal(proc.arity, 3)
  assert.equal(runArithmetic(proc, values), 5)
  assert.equal(runArithmetic(proc, [10, 3, 7]), -40)
  assert.equal(runArithmetic(proc, [10, 7, 3]), 40)
  assert.notEqual(id, arithmeticTarget(['*', ['-', 10, 7], 3]).id)
})

test('invalid references, cycles, unbound inputs and nonnumeric results fail without repair', () => {
  const [proc] = induceArithmetic([
    {split: 'train', group: 0, expression: ['/', 9, 3], result: 3},
    {split: 'train', group: 1, expression: ['/', 2, 4], result: 0.5}
  ])
  assert.equal(runArithmetic(proc, [7, 2]), 3.5)
  for (const values of [[], [1], [1, 2, 3], [1, -0], [1, NaN], ['3', 2], [1, Infinity],
    [Number.MAX_VALUE, Number.MIN_VALUE]]) assert.equal(runArithmetic(proc, values), null)
  for (const change of [
    p => { p.wires.at(-2).slots[4][2] = 'node.1' },
    p => { p.wires.at(-2).slots[5][2] = 'var.3' },
    p => { p.wires.at(-2).slots[1][2] = 'arith_mul' },
    p => { p.wires.at(-2).type = 'js-ir.native' },
    p => { p.wires.at(-1).slots[1][1] = 'str' },
    p => { p.wires[3].id = 'var.1' },
    p => { p.wires.pop() }
  ]) {
    const damaged = structuredClone(proc)
    change(damaged)
    assert.equal(runArithmetic(damaged, [3, 5]), null)
  }
  const cycle = ['+', 4]
  cycle.push(cycle)
  for (const x of [cycle, ['+', 4], ['-', 1, '2'], 5, ['/', 4, 0], ['native', 2, 3]]) {
    assert.equal(arithmeticTarget(x), null)
  }
})
