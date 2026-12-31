import test from 'node:test'
import assert from 'node:assert/strict'
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {ground, relationView} from '../src/models/vsaLLM/relation-grounding.mjs'
import {trainGrounding} from '../training/vsaLLM/relation-grounding.mjs'

const reader = {
  read(say) {
    const {words} = readerInput(say)
    const chunks = words.map((_, i) => ({kind: 'nominal', request: 1, first: i, last: i}))
    return {words, chunks}
  }
}
const row = {
  split: 'train',
  turns: [{say: 'Lake Point leads Hill. Hill trails West End today.'}, {say: 'Does West End trail Lake Point?'}],
  premises: [
    {rel: 'rel.before', subject: 'Lake Point', object: 'Hill', polarity: 'mod.pos', weight: 'wt.all'},
    {rel: 'rel.after', subject: 'Hill', object: 'West End', polarity: 'mod.pos', weight: 'wt.all'}
  ],
  conclusion: {rel: 'rel.before', subject: 'Lake Point', object: 'West End'}
}

test('training binds multiple relations in order and keeps equivalent subject references', () => {
  const {decisions, coverage, library} = trainGrounding([row], reader)
  assert.deepEqual(coverage, {rows: 1, aligned: 1, unaligned: 0, assertions: 2, queries: 1, turns: 2})
  const view = relationView(library, reader.read(row.turns[0].say), 'assert')
  function selected(step) {
    const {alternatives, targets} = decisions.shift()
    assert.deepEqual(alternatives, step.alternatives)
    return targets.map(i => step.candidates[i])
  }
  let from = 0
  for (const fact of row.premises) {
    const [object] = selected(view.pointers('object', from))
    assert.equal(view.value(object), fact.object)
    const [schema] = selected(view.schemas(object))
    assert.equal(schema.rel, fact.rel)
    const subjects = selected(view.pointers('subject', 0, object, schema))
    assert.deepEqual(subjects.map(view.value), from ? ['Hill', 'Hill'] : ['Lake Point'])
    from = object.last + 1
  }
  assert.deepEqual(selected(view.pointers('object', from)), [null])
  const query = relationView(library, reader.read(row.turns[1].say), 'query')
  const [object] = selected(query.pointers('object', 0))
  const [schema] = selected(query.schemas(object))
  const [subject] = selected(query.pointers('subject', 0, object, schema))
  assert.ok(object.last < subject.first)
  assert.equal(query.value(subject), row.conclusion.subject)
  assert.equal(query.value(object), row.conclusion.object)
  assert.equal(decisions.length, 0)
})

test('only train labels affect the inventory and no answer or entity enters it', () => {
  const batch = trainGrounding([row], reader)
  assert.deepEqual(trainGrounding([{split: 'held'}, {...row, answer: 'private'}], reader), batch)
  assert.doesNotMatch(JSON.stringify(batch.library), /Lake|Point|Hill|West|End|private/)
  const changedQuery = {...row, turns: [row.turns[0], {say: 'Lake Point before West End?'}]}
  const second = trainGrounding([changedQuery], reader)
  assert.deepEqual(batch.decisions.slice(0, -3), second.decisions.slice(0, -3))
  assert.notDeepEqual(batch.decisions.slice(-3), second.decisions.slice(-3))
})

test('property and polarity are explicit targets and missing labels do not imply STOP', () => {
  const fact = {rel: 'rel.more_than', subject: 'Zed', object: 'Jan', prop: 'speed'}
  const sample = {
    split: 'train', premises: [{...fact, polarity: 'mod.neg'}], conclusion: fact,
    turns: [{say: 'Zed lacks speed over Jan.'}, {say: 'Zed speed exceeds Jan?'}]
  }
  const {library, decisions} = trainGrounding([sample], reader)
  assert.equal(library.find(s => s.mode === 'assert').polarity, 'mod.neg')
  assert.equal(decisions.length, 8)
  assert.equal(decisions[3].alternatives[1][0][0], 'ground:assert:prop')
  const failed = trainGrounding([{...sample, conclusion: {...fact, object: 'absent'}}], reader)
  assert.equal(failed.coverage.unaligned, 1)
  assert.deepEqual(failed.decisions, [])
})

test('no model decision is attributed when a relation has no candidate bindings', () => {
  const reading = reader.read('No reference.')
  assert.throws(() => ground(null, [], reading, 'update'), /Invalid grounding mode/)
  const {facts, trace} = ground(null, [], reading, 'assert')
  assert.deepEqual(facts, [])
  assert.equal(trace[0].status, 'no-candidates')
  assert.equal(trace[0].best, undefined)
})
