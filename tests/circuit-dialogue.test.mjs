import test from 'node:test'
import assert from 'node:assert/strict'
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {frame, intentChoices, recallChoices, responseChoices} from '../src/models/vsaLLM/choices.mjs'
import {composeGoal, dialogueSession} from '../src/models/vsaLLM/session.mjs'

const reader = {read(say) {
  const input = readerInput(say)
  return {...input,chunks:input.words.map((_,i)=>({kind:'nominal',first:i,last:i}))}
}}
const read = t => frame(reader.read(t))
const history = [{reading:read('Sam planted red roses.')},{reading:read('The next batch was blue.')}]

test('the conversation policy can distinguish articles and names from an explicit one',()=>{
  const current=read('A saw an item with 1 mark.')
  assert.deepEqual(current.amounts.map(a=>a.index),[5])
  assert.deepEqual(current.tokens,['a','saw','an','item','with','#','mark'])
  assert.equal(current.resolve(0,0),'A')
})

test('candidate references never include the future, the reply or a supplied gold span',()=>{
  const q = read('What did Sam plant?')
  assert(!intentChoices([],q).candidates.includes('recall'))
  assert(intentChoices(history,q).candidates.includes('recall'))
  const refs = recallChoices(history,q)
  assert.equal(refs.candidates.length,1+history.reduce((s,t)=>s+t.reading.tokens.length,0))
  assert.equal(refs.candidates[0],null)
  const ends = recallChoices(history,q,{turn:0,index:2})
  assert.deepEqual(ends.candidates,[null,{turn:0,index:2},{turn:0,index:3}])
  assert.equal(history[0].reading.resolve(2,3),'red roses')
})

test('the explicit goal keeps occurrence order across turns and includes zero',()=>{
  const g = composeGoal([read('Past 4 and 4.'),read('Then 0.')])
  assert.deepEqual(g.amounts.map(a=>a.value),[4,4,0])
  assert.deepEqual(g.amounts.map(a=>a.index),[1,3,5])
  assert(!responseChoices('solve',{value:null}).candidates.includes('answer'))
  assert(responseChoices('solve',{value:0}).candidates.includes('answer'))
})

test('no specialist runs on an inert policy, including after a numerical input',async()=>{
  const model = {width:16,blocks:2,weights:new Float32Array(32)}
  const s = dialogueSession({reader,conversation:{model,library:[]}})
  for (const t of ['I have 5 items.','How many if I add 2?']) {
    const {reply,trace} = await s.turn(t)
    assert.equal(reply,'')
    assert.equal(trace.decisions[0].selected,'stop')
    assert.equal(trace.decisions.length,1)
    assert.equal(trace.solution,undefined)
    assert.equal(trace.derivation,undefined)
  }
})

test('the conversation policy retains STOP and alternative continuations after a write',()=>{
  const q=read('First statement. Which one?')
  const options={collections:true,updates:true,knowledge:true}
  const initial=intentChoices(history,q,options)
  const follow=intentChoices(history,q,{...options,completed:['assert']})
  assert.deepEqual(follow.candidates,initial.candidates.filter(a=>a!=='assert'))
  assert(follow.candidates.includes('stop') && follow.candidates.includes('solveRelation'))
  assert(follow.candidates.includes('update'))
  assert(!intentChoices(history,q).candidates.includes('solveRelation'))
  assert.notDeepEqual(follow.alternatives[0],initial.alternatives[0])
})
