import test from 'node:test'
import assert from 'node:assert/strict'
import {groupKnowledge, knowledgeLabel} from '../training/build-circuit-knowledge.mjs'
import {createBrowserCatalog, createKnowledgeBase} from '../src/kb/index.mjs'

const record = (id, name, number) => ({
  id, type: 'k.animals.animal', source: 'fixture', fields: {name, legs: number}
})
const provider = records => createKnowledgeBase({
  catalog: createBrowserCatalog({recordsByDomain: {general: records}})
})
const find = {type: 'tool.knowledge-find', args: {source: 'knowledge.general', query: 'Zeta'}}
const get = {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.legs', direction: 'direction.out'}}
const label = (kb, calls, say = 'How many legs has Zeta?') => knowledgeLabel(kb, 'fixture', {}, {say, calls})

test('a positive label must point to a direct SOP field, including zero', async () => {
  const kb = provider([record('k.test.zeta', 'Zeta', 0)])
  assert.deepEqual(await label(kb, [find, get]), {
    lookup: {query: 'Zeta', source: 'knowledge.general', field: 'kb.legs', direction: 'direction.out'},
    evidenceId: 'k.test.zeta', answer: '0'
  })
  assert.deepEqual(await label(kb, [find]), {reason: 'unverified-miss'})
  assert.deepEqual(await label(kb, [find, get], 'What about that animal?'), {reason: 'unbound-query'})
  const missing = {...get, args: {...get.args, batch: '@b2'}}
  assert.deepEqual(await label(kb, [find, missing]), {reason: 'unsupported-reference'})
  assert.deepEqual(await label(kb, [find, get, find, get]), {reason: 'unsupported-plan'})
})

test('incomplete loading cannot make a negative target and genuine misses have no evidence', async () => {
  const kb = provider([record('k.test.another', 'Other', 1)])
  assert.deepEqual(await label(kb, [find]), {
    lookup: {query: 'Zeta', source: 'knowledge.general', field: null, direction: null},
    evidenceId: null, answer: null
  })
  assert.deepEqual(await label(kb, [find, get]), {reason: 'missing-record'})
  for (const hit of [{status: 'pending'}, {status: 'miss', degraded: true, records: []}]) {
    await assert.rejects(label({find: async () => hit}, [find]), /Incomplete knowledge catalog/)
  }
})

test('ambiguous values, indirect answers and unsupported generic fields stay out', async () => {
  const kb = provider([record('k.test.a', 'Zeta', 1), record('k.test.b', 'Zeta', 2)])
  assert.deepEqual(await label(kb, [find, get]), {reason: 'multiple-values'})
  const other = {...get, args: {...get.args, field: 'kb.other'}}
  assert.deepEqual(await label(kb, [find, other]), {reason: 'unspecified-field'})
  const indirect = {...kb, get: () => ({status: 'found', values: ['Zeta'], citations: ['fixture']})}
  assert.deepEqual(await label(indirect, [find, get]), {reason: 'no-direct-slot'})
})

test('an annotated opposite must be on the named WordNet record', async () => {
  const language = [{id: 'k.words.absent.adjective.1', type: 'k.words.sense', name: 'absent',
    fields: {word: 'absent', opposite: 'present', gloss: 'fixture'}, source: 'fixture'}]
  const kb = createKnowledgeBase({catalog: createBrowserCatalog({recordsByDomain: {language}})})
  const turn = {say: 'Opposite of absent?', calls: [
    {...find, args: {source: 'knowledge.language', query: 'absent'}},
    {...get, args: {...get.args, field: 'kb.other'}}
  ]}
  const target = await knowledgeLabel(kb, 'vsallm-generic-v6', {subSlice: 'adjective_antonyms_and_absent_abstain'}, turn)
  assert.equal(target.lookup.field, 'kb.antonym')
  assert.equal(target.answer, 'present')
  assert.equal(target.evidenceId, language[0].id)
})

test('connected evidence, source parents and repeated misses never cross a split', () => {
  const row = (sourceItemId, evidenceId, query) => ({
    sourceItemId, sourceDataset: 'fixture', evidenceId, lookup: {source: 'test', query}
  })
  const rows = [row('A', 'k.a'), row('A', 'k.b'), row('B', 'k.b'), row('C', 'k.a'),
    row('D', null, 'Test'), row('E', null, 'test')]
  const siblings = new Map([['["fixture","B"]', 'held']])
  groupKnowledge(rows, siblings)
  assert.equal(new Set(rows.slice(0, 4).map(r => r.group)).size, 1)
  assert.ok(rows.slice(0, 4).every(r => r.split === 'held'))
  assert.equal(rows[4].group, rows[5].group)
  assert.notEqual(rows[0].group, rows[4].group)
  const groups = rows.map(r => r.group)
  groupKnowledge([...rows].reverse(), siblings)
  assert.deepEqual(rows.map(r => r.group), groups)
  siblings.set('["fixture","C"]', 'train')
  assert.throws(() => groupKnowledge(rows, siblings), /Conflicting upstream splits/)
})
