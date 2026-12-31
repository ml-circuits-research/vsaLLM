import test from 'node:test'
import assert from 'node:assert/strict'
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {encodeChoice} from '../src/models/common/choice-memory.mjs'
import {frame} from '../src/models/vsaLLM/choices.mjs'
import {lookup, queryChoices, schemaChoices} from '../src/models/vsaLLM/knowledge-choices.mjs'
import {trainKnowledge} from '../training/vsaLLM/knowledge-choices.mjs'

const reader = {read(say) { return {...readerInput(say), chunks: []} }}
const row = {
  split: 'train', action: 'lookup',
  turns: [{say: 'Where is North Bay?'}],
  lookup: {source: 'knowledge.places', field: 'kb.country', query: 'North Bay', direction: 'direction.out'},
  evidenceId: 'k.example.1', answer: 'Canada'
}
const miss = {
  split: 'train', action: 'lookup', turns: [{say: 'What about Zorp?'}],
  lookup: {source: 'knowledge.language', field: null, direction: null, query: 'Zorp'},
  evidenceId: null, answer: null
}
const bindings=new Map([[JSON.stringify([row.lookup.source,row.lookup.field,row.lookup.direction]),'country']])
const current = frame(reader.read(row.turns[0].say))
const {library, decisions} = trainKnowledge([row, miss], reader, bindings)

// Synthetic vectors isolate a choice without fitting any model or loading
// archives. They test execution and provenance only, not predictive accuracy.
function fixture(...vectors) {
  const model = {blocks: 2, width: 4096, weights: new Float32Array(8192)}
  for (const pairs of vectors) {
    for (const x of encodeChoice(pairs, model)) model.weights[Math.abs(x) - 1] += Math.sign(x)
  }
  return model
}
const selected = d => d.alternatives[d.targets[0]]
const positive = fixture(selected(decisions[0]), selected(decisions[1]))

test('development rows, expected answers and source IDs never appear in policy inputs', () => {
  const held = {split: 'held', action: 'lookup'}
  const changed = {...row, evidenceId: 'k.other', answer: 'another answer'}
  const output = trainKnowledge([changed, miss, held], reader, bindings)
  assert.deepEqual(output, trainKnowledge([row, miss], reader, bindings))
  assert.doesNotMatch(JSON.stringify(library), /North|Bay|Zorp|Canada|example/)
  assert.deepEqual(decisions[0].alternatives, queryChoices(library, current).alternatives)
  assert.deepEqual(decisions[1].alternatives, schemaChoices(library, current).alternatives)
  const previous = frame(reader.read('Do you have a map?'))
  assert.notDeepEqual(decisions[1].alternatives, schemaChoices(library, {...current, previous}).alternatives)
})

test('repetitions are valid alternatives and unbound annotations never teach abstention', () => {
  const repeated = {...row, turns: [{say: 'North Bay, where is North Bay?'}]}
  const absent = {...row, turns: [{say: 'Which country?'}]}
  const result = trainKnowledge([repeated, absent], reader, bindings)
  assert.equal(result.coverage.repeated, 1)
  assert.equal(result.coverage.unaligned, 1)
  assert.equal(result.decisions.length, 2)
  assert.equal(result.decisions[0].targets.length, 2)
})

test('a zero preference or a declined schema makes no catalog request', async () => {
  const kb = {find: () => assert.fail('unexpected lookup')}
  const stopped = await lookup(fixture(), library, current, kb)
  assert.equal(stopped.trace.reason, 'unbound-query')
  assert.equal(stopped.value, null)
  assert.equal(stopped.evidenceId, null)
  assert.equal(stopped.trace.decisions[0].selected, null)
  const declined = await lookup(fixture(selected(decisions[0]), decisions[1].alternatives[0]), library, current, kb)
  assert.equal(declined.trace.reason, 'unbound-schema')
  assert.equal(declined.value, null)
})

const record = {id: 'k.example.1', fields: {name: 'North Bay', country: 'Canada'}, source: 'fixture'}
const kb = {
  async find(query, source) {
    assert.equal(query, 'North Bay')
    assert.equal(source, 'knowledge.places')
    return {status: 'found', records: [record]}
  },
  get() { throw Error('The legacy renderer must not choose the source') }
}

test('only the selected query and schema reach execution and evidence names the exact record', async () => {
  const result = await lookup(positive, JSON.parse(JSON.stringify(library)), current, kb)
  assert.equal(result.value, 'Canada')
  assert.equal(result.evidenceId, record.id)
  assert.deepEqual(result.trace.lookup, row.lookup)
  assert.deepEqual(result.trace.evidence, {id: record.id, source: 'fixture', slot: 'country'})
  assert.ok(result.trace.decisions.every(d => d.candidates.length === d.scores.length))
})

test('a lookup cannot replace ambiguous, degraded or unsupported results', async () => {
  for (const [reason, change] of [
    ['degraded', {find: async () => ({status: 'found', records: [record], degraded: true})}],
    ['pending', {find: async () => ({status: 'pending'})}],
    ['non-unique-value', {find: async () => ({status:'found',records:[
      record,{...record,id:'k.example.2',fields:{...record.fields,country:'Different'}}]})}],
    ['non-unique-value', {find: async () => ({status:'found',records:[
      {...record,fields:{...record.fields,country:['A','B']}}]})}],
    ['uncited-field', {find: async () => ({status:'found',records:[{...record,source:null}]})}],
    ['no-direct-slot', {find: async () => ({status: 'found', records: [
      {...record, fields: {name: 'North Bay', note: 'Canada'}}]})}]
  ]) {
    const result = await lookup(positive, library, current, {...kb, ...change})
    assert.equal(result.trace.reason, reason)
    assert.equal(result.value, null)
    assert.equal(result.evidenceId, null)
  }
})

test('matching sources retain separate evidence without multiplying answers', async () => {
  const other={...record,id:'k.example.2',source:'other'}
  const result=await lookup(positive,library,current,{...kb,
    find:async()=>({status:'found',records:[other,record]})})
  assert.equal(result.value,'Canada')
  assert.deepEqual(result.trace.citations,['other','fixture'])
  assert.deepEqual(result.trace.projections.map(e=>e.id),[other.id,record.id])
})

test('a find-only prediction cannot read a field even when the record exists', async () => {
  const findOnly = fixture(selected(decisions[2]), selected(decisions[3]))
  const result = await lookup(findOnly, library, frame(reader.read(miss.turns[0].say)), {
    find: async () => ({status: 'found', records: [record]}),
    get: () => assert.fail('unexpected field')
  })
  assert.equal(result.trace.reason, 'find-only')
  assert.equal(result.value, null)
})
