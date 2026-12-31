import test from 'node:test'
import assert from 'node:assert/strict'
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {frame, intentChoices, recallChoices} from '../src/models/vsaLLM/choices.mjs'
import {applyUpdates} from '../src/models/vsaLLM/update-choices.mjs'
import {referenceExamples} from '../training/vsaLLM/versioned-recall.mjs'
const turn = say=>({reading:frame({...readerInput(say),chunks:[]})})
const history = ['Red blue','Green gold','Green'].map(turn)
const query=turn('Which color?').reading
const field = {service:'toy',slot:'shade'}
const library = [field,{service:'toy',slot:'trim'}]
const obs=(value,previous=null)=>({...field,first:0,last:0,value,previous})
const put=(state,t,proposals,reason='stop')=>applyUpdates(state,t,history[t].reading,library,{proposals,trace:{reason}})
test('the actor has to authorize a write and unfinished sequences leave no partial mutations',()=>{
  assert(!intentChoices([],query).candidates.includes('update'))
  assert(intentChoices([],query,{updates:true}).candidates.includes('update'))
  const state=[]
  assert(put(state,0,[obs('Red')]).accepted)
  const before=structuredClone(state)
  for (const proposals of [[obs('Green')],[obs('Green',1)],[obs('wrong',0)],
      [obs('Green',0),{...obs('gold'),first:1,last:1}]]) {
    assert(!put(state,1,proposals).accepted)
    assert.deepEqual(state,before)
  }
  assert(!put(state,1,[obs('Green',0)],'duplicate-in-turn').accepted)
  assert.deepEqual(state,before)
  assert(put(state,1,[obs('Green',0)]).accepted)
  assert.deepEqual(state.map(s=>[s.value,s.turn,s.version,s.active]),[['Red',0,1,false],['Green',1,2,true]])
})
test('a prior value remains addressable, without exposing the expected answer in the menu',()=>{
  const state=[]
  put(state,0,[obs('Red')])
  put(state,1,[obs('Green',0)])
  const choices=recallChoices(history,query,null,state)
  assert.deepEqual(choices.candidates,recallChoices(history,query).candidates)
  assert(choices.alternatives[1].some(([,f])=>f==='active=false'))
  assert(choices.alternatives[3].some(([,f])=>f==='active=true'))
  const row={answer:'Green',turns:[{say:'Red blue'},{say:'Green gold'},{say:'Green'}]}
  assert.deepEqual(referenceExamples(row,history,query,state)[0].targets,[3,5])
  const selected=referenceExamples({...row,support:{turn:1,start:0,exclusiveEnd:5}},history,query,state)
  assert.deepEqual(selected[0].targets,[3])
  assert.deepEqual(selected[0].alternatives,choices.alternatives)
})
