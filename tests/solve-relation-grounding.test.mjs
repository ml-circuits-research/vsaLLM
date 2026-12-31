import test from 'node:test'
import assert from 'node:assert/strict'
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {ground, relationView} from '../src/models/vsaLLM/relation-grounding.mjs'
import {trainGrounding} from '../training/vsaLLM/relation-grounding.mjs'

const reader = {read(say) {
  const {words} = readerInput(say)
  return {words, chunks: words.map((_,i) => ({first:i,last:i,kind:'nominal',request:1}))}
}}
const goal = (say, subject, object) => ({
  split:'train', mode:'solveRelation', turns:[{say}], premises:[],
  conclusion:{rel:'rel.synthetic',subject,...(object !== undefined && {object})}
})
const unary = goal('Where is Sunset Ridge?', 'Sunset Ridge')
const binary = goal('From Harbor to Sunset Ridge?', 'Sunset Ridge', 'Harbor')

function take(decisions,menu) {
  const {alternatives,targets} = decisions.shift()
  assert.deepEqual(alternatives,menu.alternatives)
  return targets.map(t => menu.candidates[t])
}

test('same relation can have learned unary and binary arities, never a dummy object', () => {
  const {library,decisions,coverage} = trainGrounding([unary,binary],reader)
  assert.equal(coverage.aligned,2)
  assert.equal(library.length,2)
  assert.doesNotMatch(JSON.stringify(library), /Sunset|Harbor|Ridge/)
  for (const [row,arity] of [[unary,1],[binary,2]]) {
    const view = relationView(library,reader.read(row.turns[0].say),row.mode)
    const [subject] = take(decisions,view.pointers('subject',0))
    assert.equal(view.value(subject),row.conclusion.subject)
    const schemas = view.schemas(subject)
    assert.notDeepEqual(schemas.alternatives[1],schemas.alternatives[2])
    const [type] = take(decisions,schemas)
    assert.equal(type.arity,arity)
    if (arity === 1) {
      assert.deepEqual(type.widths.object,[])
      assert.deepEqual(view.remainingSlots(type),[])
    } else {
      assert.deepEqual(view.remainingSlots(type),['object'])
      const [object] = take(decisions,view.pointers('object',0,subject,type))
      assert.equal(view.value(object),row.conclusion.object)
      assert(object.last < subject.first)
    }
  }
  assert.equal(decisions.length,0)
})

test('exact offsets supervise only the requested occurrence in a mixed turn', () => {
  const text = 'Ada met Jo. Jo met Kim. Who saw Ada?'
  const row = goal(text,'Ada')
  row.premises = [{turn:0,rel:'rel.met',subject:'Ada',object:'Jo'},
    {turn:0,rel:'rel.met',subject:'Jo',object:'Kim'}]
  const range = (start,exclusiveEnd) => ({turn:0,start,exclusiveEnd})
  row.spans = {edges:[range(0,11),range(12,23)],goal:range(24,text.length)}
  row.bindings = {goal:{subject:[range(32,35)]}}
  let reads = 0
  const {library,coverage,decisions} = trainGrounding([row],{read(say) {
    reads++
    assert.equal(say,text)
    return reader.read(say)
  }})
  assert.equal(reads,1)
  assert.equal(coverage.assertions,2)
  assert.equal(coverage.queries,1)
  const view = relationView(library,reader.read(text),row.mode)
  const pointers = view.pointers('subject',0)
  const targets = take(decisions.slice(-2),pointers)
  assert.equal(pointers.candidates.filter(s => s && view.value(s) === 'Ada').length,2)
  assert.deepEqual(targets,[{first:8,last:8}])
  row.bindings.goal.subject = [range(0,3)]
  assert.equal(trainGrounding([row],reader).coverage.unaligned,1)
})

test('an unannotated setup is context only and all equivalent goal occurrences compete', () => {
  const row = goal('Jo near Jo?', 'Jo')
  row.premises = [{turn:1,rel:'rel.met',subject:'Jo',object:'Kim'}]
  row.turns.unshift({say:'A declaration.'},{say:'Jo met Kim.'})
  const {decisions,coverage,library} = trainGrounding([row],reader)
  assert.equal(coverage.assertions,1)
  assert.equal(coverage.aligned,1)
  const view = relationView(library,reader.read(row.turns.at(-1).say),row.mode)
  const goalSteps = decisions.slice(3)
  const anchors = take(goalSteps, view.pointers('subject',0))
  assert.equal(anchors.length,2)
  for (const anchor of anchors) assert.equal(take(goalSteps,view.schemas(anchor))[0].arity,1)
  assert.equal(goalSteps.length,0)
})

test('held labels, answers and other modes supply no hidden goal', () => {
  const held = {...binary,split:'held'}
  assert.deepEqual(trainGrounding([unary],reader),trainGrounding([{...unary,answer:'unused'},held],reader))
  const {library} = trainGrounding([{...binary,mode:'query'}],reader)
  const result = ground(null,library,reader.read('Harbor to Sunset Ridge?'),'solveRelation')
  assert.deepEqual(result.facts,[])
  assert.equal(result.trace[0].status,'no-candidates')
  assert.equal(result.trace[0].slot,'subject')
  assert.equal(result.trace[0].best,undefined)
})
