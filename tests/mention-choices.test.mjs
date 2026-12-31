import test from 'node:test'
import assert from 'node:assert/strict'
import {linkMentions, mentionChoices} from '../src/models/vsaLLM/mention-choices.mjs'
import {mentionDecisions} from '../training/vsaLLM/mention-choices.mjs'

test('a single argument does not introduce a phantom second reference',()=>{
  const row={split:'train',premises:[{subject:'Lake'}],conclusion:{subject:'Lake'}}
  const steps=[...mentionDecisions([row])]
  assert(steps.length && steps.every(s=>s.targets[0]===1))
  const out=linkMentions({blocks:1,width:32,weights:new Float32Array(32)},row.premises,[row.conclusion])
  assert.equal(out.trace.length,1)
  assert.deepEqual(out.trace[0].candidates,[null,'Lake'])
})

test('matching capitalization features do not force a link or change the source record',()=>{
  const old = [{subject:'Place A',object:'Place B'}]
  const fresh = [{subject:'place b',object:'Place C'}]
  const options = mentionChoices('place b',['Place A','Place B'])
  assert.deepEqual(options.candidates,[null,'Place A','Place B'])
  const out = linkMentions({blocks:1,width:32,weights:new Float32Array(32)},old,fresh)
  assert.deepEqual(out.facts,fresh)
  assert.equal(out.trace[0].selected,null)
  assert.equal(old.length,1)
})
test('train-only reference supervision uses annotated identity and keeps novel entities',()=>{
  const row = {split:'train',premises:[{subject:'Lake',object:'Valley'}],conclusion:{subject:'Valley',object:'Hill'}}
  assert.deepEqual([...mentionDecisions([{...row,split:'held'}])],[])
  const decisions = [...mentionDecisions([row])]
  assert(decisions.some(d=>d.targets[0]===2))
  assert(decisions.some(d=>d.targets[0]===0))
})
