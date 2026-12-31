import test from 'node:test'
import assert from 'node:assert/strict'
import {inspectCircuitState} from '../scripts/inspect-circuit-state.mjs'

const step = (turn,actions,response,extra={}) => ({reply:'private-reply',trace:{
  turn,decisions:actions.map(selected => ({slot:'action',selected})),
  finalAction:actions.at(-1),response,...extra
}})
const prediction = (kind,steps) => ({id:'private-id-' + kind,steps})
function run(name,people) {
  const predictions = people.map(([kind,steps]) => prediction(kind,steps))
  const turns = predictions.reduce((n,p) => n+p.steps.length,0)
  return {name,report:{predictions,casesSha256:'same',overall:{total:predictions.length},
    scheduledTurns:turns,completedTurns:turns,failedSessions:0,
    byKind:Object.fromEntries(people.map(([kind]) => [kind,{total:1}]))}}
}

const role = {service:'private-service',slot:'private-slot'}
function update(turn,before,previous,accepted=true) {
  return step(turn,['update','stop'],'stop',{update:{
    proposals:[{...role,value:'private-content',first:2,last:3,previous}],
    commit:{before,after:before+Number(accepted),accepted}
  }})
}
function recall(turn,source,versions,support,response='answer',end=3) {
  const s = step(turn,['recall'],response,{recall:{turn:source,versions,support}})
  s.trace.decisions.push({slot:'start',selected:{turn:source,index:2}},
    {slot:'end',selected:{turn:source,index:end}})
  return s
}

test('counts exact citations at the time of recall, not retroactively', () => {
  const link = {...role,version:1,active:true,previous:null}
  const report = run('r1',[['updates',[
    update(0,0,null),recall(1,0,1,link),update(2,1,0),update(3,2,1,false),
    recall(4,0,2,{...link,active:false},'decline'),
    recall(5,0,2,{...link,active:false}),recall(6,0,2,undefined,'answer',4)
  ]]])
  const result = inspectCircuitState([report])
  const s = result.runs.r1.byKind.updates
  assert.equal(s.rejections,1)
  assert.equal(s.versions,2)
  assert.equal(s.replacements,1)
  assert.equal(s.activeAtEnd,1)
  assert.equal(s.activeCitations,1)
  assert.equal(s.supersededOffers,2)
  assert.equal(s.supersededCitations,1)
  assert.equal(s.partialSupersededCitations,1)
  assert.equal(s.versionsCited,1)
  assert.equal(s.supportMismatches,0)
  assert.equal(s.severalSelections,3)
  assert.equal(s.severalActions,0)
  assert.equal(s.visibleByAction.recall,4)
  assert.equal(s.answersByAction.recall,3)
  assert.doesNotMatch(JSON.stringify(result),/private-/)
})

test('separates a request from entry, policy decisions, returned value and visible answer', () => {
  function collection(i,relation,status,called,shown) {
    const event = {goal:{scope:'solveRelation',relation}}
    if (status) event.solution = {origin:'proceduralVSA',status,trace:called ? [{origin:'proceduralVSA'}] : []}
    if (shown) event.appended = [0,2]
    const actions = shown ? ['assert','solveRelation'] : ['solveRelation']
    return step(i,actions,shown ? 'answer' : 'decline',event)
  }
  const report = run('r2',[['typed',[
    collection(0),collection(1,{subject:'a'},'no-collection',false),
    collection(2,{subject:'a',object:'b'},'wrong-arity',true),
    collection(3,{subject:'b'},'returned',true,true)
  ]]])
  const {overall:s} = inspectCircuitState([report]).runs.r2
  assert.equal(s.collectionRequests,4)
  assert.equal(s.collectionCalls,3)
  assert.equal(s.collectionLearnedCalls,2)
  assert.equal(s.collectionLearnedSessions,1)
  assert.equal(s.collectionReturned,1)
  assert.equal(s.collectionAnswers,1)
  assert.deepEqual(s.collectionByArityAndStatus,
    {'unbound/not-called':1,'unary/no-collection':1,'binary/wrong-arity':1,'unary/returned':1})
  assert.equal(s.severalActions,1)
  assert.equal(s.writeTurnsWithReply,1)
  assert.equal(s.factWrites,2)
  assert.equal(s.versions,0)
  assert.deepEqual(s.visibleByAction,{solveRelation:4})
})

test('pairs fresh sessions by identifier, independent of order, without using labels', () => {
  const plain = [step(0,['stop'],'stop')]
  const before = run('old',[['first',plain],['second',[update(0,0,null)]]])
  const after = run('next',[['second',plain],['first',[update(0,0,null)]]])
  const {changes:[c]} = inspectCircuitState([before,after])
  assert.equal(c.delta.versions,0)
  assert.equal(c.paired.gainedVersions,1)
  assert.equal(c.paired.lostVersions,1)
  assert.equal(c.changedByKind.first.versions,1)
  assert.equal(c.changedByKind.second.versions,-1)
  after.report.casesSha256 = 'different'
  assert.throws(() => inspectCircuitState([before,after]),/same benchmark/)
})

test('rejects inconsistent transactions, ambiguous category membership and repeated sessions', () => {
  const invalid = run('broken',[['k',[update(0,0,0)]]])
  assert.throws(() => inspectCircuitState([invalid]),/replacement/)
  const ambiguous = run('bad',[['red',[]],['red_leaf',[]]])
  assert.throws(() => inspectCircuitState([ambiguous]),/ambiguous/)
  const duplicate = run('other',[['blue',[]],['blue',[]]])
  assert.throws(() => inspectCircuitState([duplicate]),/duplicate/)
})
