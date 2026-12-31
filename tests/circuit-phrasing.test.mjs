import test from 'node:test'
import assert from 'node:assert/strict'
import {inspectPhrasing} from '../training/quality/inspect-circuit-phrasing.mjs'

const math = (group,say,expression) => ({group,split:'train',say,expression})

test('incidental details and final phrasing are distinct measurements', () => {
  const stats = inspectPhrasing([
    math(1, 'Elena bought 7 oranges. How many oranges are left?', ['-',7,3]),
    math(2, 'Yesterday Ava packed 10 boxes. How many boxes are left?', ['-',10,4]),
    math(3, 'Cora stored 11 pears. How many pears are left?', ['+',11,2]),
    {split:'held'}
  ])
  assert.equal(stats.finalTurns.rows,3)
  assert.equal(stats.finalTurns.structures,2)
  assert.equal(stats.finalTurns.singleParentStructures,1)
  assert.equal(stats.setupSegments.rows,3)
  assert.equal(stats.finalSegments.literal.distinct,3)
  assert.equal(stats.finalSegments.frame.distinct,1)
  assert.equal(stats.finalSegments.frame.rowsSharedAcrossParents,3)
  assert.equal(stats.finalSegments.frame.rowsInMultipleStructures,3)
  assert.equal(stats.finalSegments.frame.structuresWithOneForm,2)
  assert.doesNotMatch(JSON.stringify(stats),/Elena|oranges|Cora/)
})

test('separate indefinite articles from numeric literals and cardinal words', () => {
  const stats = inspectPhrasing([
    math(1,'A parcel costs 1', ['+',1,1]),
    math(2,'A parcel costs two', ['+',2,2]),
    math(3,'One parcel costs 4', ['+',1,4])
  ]).finalTurns
  assert.equal(stats.articleReadAsOne,0)
  assert.equal(stats.articleAndExplicitOne,0)
  assert.equal(stats.masked.distinct,2)
  assert.equal(stats.frame.distinct,2)
})

test('only labeled spans are masked and replacement turns are counted once', () => {
  function row(group, first, second) {
    const a = {service:'synthetic',slot:'origin',turn:0,start:0,exclusiveEnd:first.length,value:first}
    const b = {...a,turn:1,value:second,exclusiveEnd:second.length,previous:a}
    return {group,sourceDataset:'test',split:'train',
      turns:[{say:first},{say:second + ' calls ' + second},{say:'Today'}],
      updates:[a,b,{service:'synthetic',slot:'time',turn:2,start:0,exclusiveEnd:5,value:'Today'}]}
  }
  const input = [row('a','East','North'), row('b','West','South')]
  const stats = inspectPhrasing(input)
  assert.equal(stats.updates,6)
  assert.equal(stats.unalignedUpdates,0)
  assert.equal(stats.labeledTurns.rows,6)
  assert.equal(stats.labeledTurns.structures,3)
  assert.equal(stats.replacementTurns.rows,2)
  assert.equal(stats.replacementTurns.masked.distinct,2)
  assert.equal(stats.replacementTurns.frame.distinct,1)
  assert.equal(stats.finalTurns.masked.distinct,1)
  input[0].updates[2].exclusiveEnd = 3
  assert.throws(() => inspectPhrasing(input), /span/)
})

test('multi-token referents are masked before counting wording across different parents', () => {
  function row(group,a,b) {
    const fact = {rel:'before',subject:a,object:b}
    return {group,split:'train',premises:[fact],conclusion:fact,
      turns:[{say:a + ' precedes ' + b + '.'},{say:'Is ' + a + ' before ' + b + '?'}]}
  }
  const result = inspectPhrasing([row(1,'North Point','Ohio'),row(2,'Ada','Big Market')])
  assert.equal(result.setupSegments.masked.distinct,1)
  assert.equal(result.finalTurns.masked.distinct,1)
  assert.equal(result.finalTurns.masked.rowsSharedAcrossParents,2)
})

test('optional syntax counts preserve roles and dependencies without copying token or marker text', () => {
  const examples = [math(1,'Start. You see Tom?', ['+',2,3]),
    math(2,'Go. She saw Ava?', ['+',2,4]),math(3,'Run. He gave Sue?', ['+',2,5])]
  let called = 0
  const fixture = {read(text) {
    assert.equal(text,examples[called++].say)
    const start = text.indexOf('.') + 2
    return {chunks:[
      {id:'k0',kind:'verb',start:0,end:start-2,request:1},
      {id:'k1',kind:'nominal',start,end:start+2,request:2,role:'subject',verb:'k2'},
      {id:'k2',kind:'verb',start:start+3,end:start+6,request:2},
      {id:'k3',kind:'nominal',start:start+7,end:text.length,request:2,marker:'placeholder',
        role:'complement',verb:called === 3 ? 'k0' : 'k2'}
    ]}
  }}
  const stats = inspectPhrasing(examples,fixture)
  assert.equal(called,3)
  assert.equal(stats.finalSegments.syntax.distinct,2)
  assert.equal(stats.setupSegments.syntax.distinct,1)
  assert.doesNotMatch(JSON.stringify(stats),/placeholder|Tom|Ava/)
})
