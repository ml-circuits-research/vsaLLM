import test from 'node:test'
import assert from 'node:assert/strict'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {mapLegacyBatchCall} from '../training/batch-contract.mjs'
import {
  bindCallArgumentsToHandles, categorizeTurnRecord, extractAnyTurnCalls, extractTurnCalls, replayConversation
} from '../training/replay-and-pack.mjs'

const config = await compileVsaLlmMenu()
const user = 'party.user'
const assistant = 'party.assistant'
const name = (subject, value = 'Ari') => ({subject, field: 'field.name', value})
const bind = (call, wires = []) => bindCallArgumentsToHandles(call, wires, null, null, config)

test('legacy comparisons are never taught as writes or plain lookups, even in explicit parts', async () => {
  const calls = [user, assistant].map(subject => ({type: 'tool.frame-confirm', args: name(subject)}))
  const reason = 'unsupported-op:tool.frame-confirm'
  const turn = {calls, known: {name: 'Ari'}, assistantKnown: {name: 'Mika'}}
  const original = structuredClone(turn)
  assert.deepEqual(mapLegacyBatchCall(calls[0]), {supported: false, reason})
  assert.equal(categorizeTurnRecord(turn), reason)
  assert.deepEqual(extractTurnCalls(turn), {ok: false, reason})
  assert.deepEqual(extractAnyTurnCalls({partCalls: [calls]}), {ok: false, reason})
  assert.deepEqual(bind(calls[1]), {ok: false, reason})
  const result = await replayConversation({turns: [turn]}, {config})
  assert.deepEqual(result, {ok: false, steps: [], droppedReasons: {[reason]: 1}})
  assert.deepEqual(turn, original)
})

test('two parties can have the same value and each can still be queried', () => {
  const calls = [user, assistant].flatMap(subject => [
    {type: 'tool.frame-set', args: name(subject)},
    {type: 'tool.frame-lookup', args: {subject, field: 'field.name'}}
  ])
  const result = extractTurnCalls({facts: [['name', 'Ari']], calls})
  assert.deepEqual(result.calls.map(c => [c.type, c.args.subject]), [
    ['tool.session-remember', user], ['tool.session-recall', user],
    ['tool.session-remember', assistant], ['tool.session-recall', assistant]
  ])
})

test('explicit facts preserve party and unit, collapsing only matching duplicate calls', () => {
  const amount = {field: 'field.quantity', value: '2', role: 'item'}
  const facts = [{subject: assistant, field: 'name', value: 'Ari'}, {...amount, unit: 'kg'}]
  const calls = [
    {type: 'tool.session-remember', args: name(assistant)},
    {type: 'tool.session-remember', args: name(user)},
    ...['kg', 'g'].map(unit => ({type: 'tool.frame-set', args: {...amount, unit}}))
  ]
  const result = extractTurnCalls({facts, calls})
  assert.deepEqual(result.calls.map(c => c.args), [
    name(assistant), {subject: user, ...amount, unit: 'kg'},
    name(user), {subject: user, ...amount, unit: 'g'}
  ])
  const fact = {field: 'name', value: 'Ari'}
  assert.deepEqual(extractTurnCalls({facts: [{...fact, subjectKey: 'assistant'}]}).calls[0].args, name(assistant))
  assert.deepEqual(extractTurnCalls({facts: [{...fact, subject: 'invalid'}]}),
    {ok: false, reason: 'unsupported-fact-subject'})
})

test('semantic or omitted values bind to the correct party, explicit handles never switch owners', () => {
  const wires = [user, assistant].map((subject, i) => ({
    id: 'wm.f' + (i + 1), type: 'wm.fact',
    payload: {subjectKey: subject.slice(6), field: 'name', value: 'Ari'}
  }))
  const remember = (subject, value) => bind({type: 'tool.session-remember', args: name(subject, value)}, wires)
  for (const value of ['wm.fact@name|Ari', '']) {
    assert.equal(remember(user, value).call.args.value, 'wm.f1')
    assert.equal(remember(assistant, value).call.args.value, 'wm.f2')
  }
  assert.equal(remember(assistant, '@wm.fact2').call.args.value, 'wm.f2')
  assert.deepEqual(remember(user, 'wm.f2'), {ok: false, reason: 'wm-fact-subject-mismatch'})
  assert.deepEqual(remember(assistant, '@wm.fact1'), {ok: false, reason: 'wm-fact-subject-mismatch'})
  wires[1] = {id: 'wm.f2', type: 'wm.fact', slots: [['ownerKind', 'atom', 'assistant']]}
  assert.equal(remember(user, 'wm.f2').ok, false)
})
