import test from 'node:test'
import assert from 'node:assert/strict'
import {choose, encodeChoice} from '../src/models/common/choice-memory.mjs'
import {fitChoices} from '../training/fit-choice-memory.mjs'
import {goalView} from '../src/reading/quantities.mjs'
import {solveArithmetic} from '../src/models/proceduralVSA/arithmetic.mjs'
import {derive} from '../src/models/deductionVSA/derive.mjs'
import {induceArithmetic} from '../training/induction/arithmetic.mjs'
import {induceDeductions} from '../training/induction/deductions.mjs'

const cfg = {blocks:4, width:256}
const zero = {...cfg, weights:new Float32Array(cfg.width * cfg.blocks)}

test('role binding and alternate targets survive option reordering and serialization', () => {
  const features = [[['a','x']],[['b','x']],[['c','x']]]
  assert.notDeepEqual(encodeChoice(features[0],cfg), encodeChoice(features[1],cfg))
  const {model} = fitChoices([{alternatives:features, targets:[1,2]}],{...cfg,passes:1})
  const first = choose(model,features)
  assert(first.scores[1] > first.scores[0] && first.scores[2] > first.scores[0])
  const restored = JSON.parse(JSON.stringify({...model,weights:Array.from(model.weights)}))
  const second = choose(restored, [...features].reverse())
  assert.deepEqual(first.scores,second.scores.reverse())
})

test('no implicit invocation when only one arithmetic method exists', () => {
  const library = induceArithmetic([1,2].map(group=>({group,split:'train',expression:['-',7,4],result:3})))
  assert.equal(library.length,1)
  const view = goalView({words:['7','4'],chunks:[]})
  const solved = solveArithmetic({model:zero,library},view)
  assert.equal(solved.result,null)
  assert.equal(solved.trace.length,1)
  assert.equal(solved.trace[0].scores.length,2)
})

test('a single supported deduction does not override abstention', () => {
  const premises = [{rel:'r',subject:'a',object:'b'},{rel:'r',subject:'b',object:'c'}]
  const conclusion = {rel:'s',subject:'a',object:'c'}
  const library = induceDeductions([1,2].map(group=>({group,split:'train',premises,conclusion,verdict:'yes'})))
  const result = derive({model:zero,library},premises)
  assert(result.trace.length > 1)
  assert.equal(result.derived.length,0)
  assert(result.trace.every(t=>t.best===0))
})
