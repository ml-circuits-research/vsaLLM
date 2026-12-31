import test from 'node:test'
import assert from 'node:assert/strict'
import {bySegment} from '../scripts/reading-units.mjs'

test('segmentation passes every character and retains every visible reply including prior mistakes',async()=>{
  const texts=[]
  const session=bySegment({async turn(t){
    texts.push(t)
    return {reply:String(texts.length),trace:{turn:texts.length-1}}
  }})
  const full='  Earlier sentence. Another sentence! Final question?  '
  const first=await session.turn(full)
  assert.equal(texts.join(''),full)
  assert.equal(first.reply,'1\n2\n3')
  assert.equal(first.trace.turn,0)
  assert.deepEqual(first.trace.parts.map(p=>p.trace.turn),[0,1,2])
  const second=await session.turn('And then?')
  assert.equal(second.trace.turn,1)
  assert.equal(second.trace.parts[0].trace.turn,3)
})
test('the segment adapter neither skips an empty input nor swallows a failed step',async()=>{
  let calls=0
  const s=bySegment({async turn(){if(calls++)throw Error('failure');return {reply:'',trace:{turn:0}}}})
  assert.equal((await s.turn('')).trace.parts.length,1)
  await assert.rejects(s.turn('Try.'),/failure/)
})
