import test from 'node:test'
import assert from 'node:assert/strict'
import {inspectDiversity} from '../training/quality/inspect-circuit-diversity.mjs'
import {offeredRecall} from '../scripts/inspect-declines.mjs'

test('new numbers and repeated instructions need not mean new compositions',()=>{
  const stats = inspectDiversity([
    {split:'train',group:'x',say:'Combine 3 and 4',expression:['+',3,4],result:7},
    {split:'train',group:'y',say:'Combine 9 and 2',expression:['+',9,2],result:11},
    {split:'held',group:'z',say:'Combine 2 and 5, then double',expression:['*',['+',2,5],2],result:14}
  ])
  assert.equal(stats.question.distinct,2)
  assert.equal(stats.masked.distinct,1)
  assert.equal(stats.shape.largest,2)
  assert.equal(stats.shape.unseenHeldRows,1)
  assert.equal(stats.shapesWithSingleWording,1)
})
test('roles survive renaming and identify a new order of the question endpoints',()=>{
  function row(a,b,split,reverse=false) {
    const fact={subject:a,object:b,rel:'rel.after'}
    return {split,group:a,turns:[{say:a+' follows '+b},{say:'Is '+a+' after '+b+'?'}],
      premises:[fact],conclusion:reverse?{...fact,subject:b,object:a}:fact,verdict:'yes'}
  }
  const stats=inspectDiversity([row('East Bay','Hall','train'),row('K','J','train'),row('M','S','held',true)])
  assert.equal(stats.masked.distinct,1)
  assert.equal(stats.shape.distinct,1)
  assert.equal(stats.shape.unseenHeldRows,1)
  assert.throws(()=>inspectDiversity([row('A','B','train'),row('A','C','held')]))
})
test('diagnostic reconstruction requires a valid selection in an earlier turn',()=>{
  const ref={turn:0,index:1}
  const pred={steps:[{trace:{decisions:[{selected:'recall'},{slot:'start',selected:ref},{slot:'end',selected:ref}]}}]}
  assert.equal(offeredRecall(pred,['A place','Which?']),'place')
  ref.turn=1
  assert.throws(()=>offeredRecall(pred,['A place','Which?']))
})
