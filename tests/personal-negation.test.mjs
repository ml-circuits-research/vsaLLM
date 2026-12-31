// Isolate Retrieval, Execution and Update. These checks do not run the policy.
import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {buildPartInputWires, openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'

const root = [resolve(import.meta.dirname, '../..'), resolve(import.meta.dirname, '../../..')]
  .find(dir => existsSync(resolve(dir, 'wireVM-webmeet')))
const reader = await openSyntaxReader(readFileSync(resolve(root, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')))
const kb = createKnowledgeBase({catalog: openNodeCatalog(resolve(root, 'sop-llm-dataset/worlds/common/catalog'))})

async function prepare(message, sessionState = createEmptySessionState()) {
  const parts = readVisitorMessage(message, reader).parts
  assert.equal(parts.length, 1, message)
  const reading = parts[0]
  const workingMemory = await buildWorkingMemory({sessionState, partReading: reading, kb})
  const inputWires = [...buildPartInputWires(reading).wires, ...workingMemory.selectableWires]
  const turnIndex = sessionState.turnIndex
  async function execute(value, field, kind = null, role = 'arg.none') {
    assert.ok(inputWires.some(w => w.id === value), value)
    const call = kind
      ? {type: 'tool.session-offer-correction', args: {kind, field, value, role}}
      : {type: 'tool.session-remember', args: {subject: 'party.user', field, value, role, unit: 'arg.none'}}
    const {outcome, reasonState, wires} = await executeSelectedTool(call, {
      reading, sessionState, workingMemory, inputWires, kb, turnIndex
    })
    const {nextState} = applyPartUpdatesToSessionState(sessionState, {
      partCalls: [call], partOutcomes: [outcome], reasonState, turnIndex
    })
    if (outcome.status === 'rejected') {
      assert.equal(outcome.reason, 'negated-value-cannot-be-stored')
      assert.equal(outcome.guardDiagnostic.allowed, false)
      assert.deepEqual(wires.map(w => w.type), ['host.rejection'])
      assert.deepEqual(nextState.toldFacts, sessionState.toldFacts)
      assert.deepEqual(nextState.facts, sessionState.facts)
      assert.deepEqual(nextState.pendingOffers, sessionState.pendingOffers)
    }
    return {outcome, nextState}
  }
  return {execute, prepared: workingMemory.preparedFacts}
}

test('Negative verbs, corrections, noun phrases and fragments produce no positive personal fact', async () => {
  for (const [message, value, field] of [
    ["I don't live in Rome.", 'Rome', 'city'],
    ['Actually, I do not live in Rome.', 'Rome', 'city'],
    ['My name is not Iris.', 'Iris', 'name'],
    ['I have no pets.', 'pets', 'pet'],
    ['I never liked coffee.', 'coffee', 'preference'],
    ['I no longer live in Paris.', 'Paris', 'city'],
    ['Actually, not on Friday.', 'Friday', 'day'],
    ['I did not say my name was Opal.', 'Opal', 'name'],
    ['I do not want a reservation for five.', 'five', 'party_size'],
    ['I do not like tea or coffee.', 'coffee', 'preference']
  ]) {
    const {prepared, execute} = await prepare(message)
    assert.deepEqual(prepared, [], message)
    const {outcome} = await execute('literal.' + value, 'field.' + field)
    assert.equal(outcome.status, 'rejected', message)
    assert.equal(outcome.originalHints.value, value)
  }
})

test('A denied literal cannot become its affirmative sibling through value or role resolution', async () => {
  for (const message of [
    'I live in Paris but I do not live in Rome.',
    'I do not live in Rome, but I live in Paris.',
    'I live in Paris, not in Rome.',
    'Actually, I live in Paris, not Rome.'
  ]) {
    const {prepared, execute} = await prepare(message)
    assert.deepEqual(prepared.map(f => f.value), ['Paris'], message)
    assert.ok(!prepared[0].aliases.includes('Rome'))
    for (const role of ['arg.none', prepared[0].id]) {
      const {outcome} = await execute('literal.Rome', 'field.city', null, role)
      assert.equal(outcome.status, 'rejected', message)
      assert.equal(outcome.originalHints.value, 'Rome')
    }
    for (const value of ['literal.Paris', prepared[0].id]) {
      const {outcome} = await execute(value, 'field.city')
      assert.equal(outcome.committedFact?.value, 'Paris', message)
    }
  }
})

test('A local negation leaves the affirmative complement of the same verb intact', async () => {
  const {prepared, execute} = await prepare('I like tea but not coffee.')
  assert.deepEqual(prepared.map(f => f.value), ['tea'])
  assert.equal((await execute('literal.coffee', 'field.preference')).outcome.status, 'rejected')
  assert.equal((await execute(prepared[0].id, 'field.preference')).outcome.committedFact.value, 'tea')
  assert.equal((await execute('literal.tea', 'field.preference')).outcome.committedFact.value, 'tea')
})

test('A shared literal with opposite polarities needs the specific affirmative candidate', async () => {
  const {prepared, execute} = await prepare('I do not live in Rome and you live in Rome.')
  assert.equal((await execute('literal.Rome', 'field.city')).outcome.status, 'rejected')
  assert.equal(prepared.length, 1)
  const {outcome} = await execute(prepared[0].id, 'field.city')
  assert.equal(outcome.committedFact.subject, 'assistant')
  assert.equal(outcome.committedFact.value, 'Rome')
})

test('A prepared booking candidate attached to a negative request cannot be used as a positive replacement', async () => {
  const {prepared, execute} = await prepare('Can you not change the booking for 5?')
  const size = prepared.find(f => f.field === 'party_size')
  assert.ok(size?.sourceChunkId)
  const {outcome} = await execute(size.id, 'field.party_size', 'corr.replace')
  assert.equal(outcome.status, 'rejected')
  assert.equal(outcome.guardDiagnostic.chunkId, size.sourceChunkId)
  assert.equal(outcome.selectedRef, size.id)
})

test('Denial leaves prior facts active, allows explicit retraction offers and preserves affirmative corrections', async () => {
  const first = await prepare('My name is Iris.')
  const {nextState} = await first.execute('literal.Iris', 'field.name')
  assert.deepEqual(nextState.toldFacts.filter(f => f.active && f.kind === 'personal').map(f => f.object), ['Iris'])
  const denial = await prepare('Actually, my name is not Iris.', nextState)
  assert.equal((await denial.execute('literal.Iris', 'field.name')).outcome.status, 'rejected')
  assert.equal((await denial.execute('literal.Iris', 'field.name', 'corr.replace')).outcome.status, 'rejected')
  const offer = await denial.execute('literal.Iris', 'field.name', 'corr.retract')
  assert.equal(offer.outcome.status, 'pending')
  assert.equal(offer.outcome.pendingOffer.kind, 'retract')
  assert.deepEqual(offer.nextState.toldFacts, nextState.toldFacts)
  const correction = await prepare('No, my name is Zoe.', nextState)
  const changed = await correction.execute('literal.Zoe', 'field.name')
  assert.equal(changed.outcome.previousValue, 'Iris')
  assert.equal(changed.outcome.committedFact.value, 'Zoe')
})
