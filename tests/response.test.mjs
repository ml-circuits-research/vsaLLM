import test from 'node:test'
import assert from 'node:assert/strict'
import {offerChoices} from '../src/vsa/response.mjs'
import {scoreOffer,withoutEvidence} from '../training/response.mjs'

const trace = {decisions:[]}
const action = 'recall'
const offer = value => ({action,evidence:{value},trace,menu:offerChoices(action,{value},trace)})
test('the answer target depends on the actual selected span, not just its availability',()=>{
  const example = {action,answer:'Ivy'}
  assert.equal(scoreOffer(example,offer('Ivy')),'answer')
  assert.equal(scoreOffer(example,offer('wrong subject')),'decline')
  assert.equal(scoreOffer(example,offer(null)),'decline')
  assert(!offer(null).menu.candidates.includes('answer'))
  assert(!offer(null).menu.candidates.includes('unknown'))
})
test('mask all matching earlier spans and never modify the original story',()=>{
  const row = {action,answer:'Ada',turns:['Ada.','Other.','Again Ada!','Which one?'].map(say=>({say}))}
  const missing = withoutEvidence(row)
  assert.equal(row.turns.length,4)
  assert.deepEqual(missing.turns,[row.turns[1],row.turns[3]])
  assert.equal(missing.answer,null)
})
test('mistaken premises cannot serve as the expected query during calibration',()=>{
  const conclusion = {rel:'rel.before',subject:'A',object:'B'}
  const expected = {action:'query',conclusion,verdict:'yes'}
  const evidence = {query:{...conclusion,subject:'B',object:'A'}}
  const menu = offerChoices('query',evidence,trace)
  assert.equal(scoreOffer(expected,{action:'query',menu,trace,evidence}),'decline')
  assert(menu.candidates.includes('unknown'))
})
