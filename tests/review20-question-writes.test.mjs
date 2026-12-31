// Execution and Update unit tests. Calls here exercise validation in isolation.
// They do not measure vsaLLM's choice of tool or value.
import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {buildPartInputWires, openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {get} from '../src/vsa/wires.mjs'

const root = resolve(import.meta.dirname, '../..')
const reader = await openSyntaxReader(readFileSync(resolve(root, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')))
const kb = createKnowledgeBase({catalog: openNodeCatalog(resolve(root, 'sop-llm-dataset/worlds/common/catalog'))})
await kb.ensureCycles()

async function attempt(message, {size, literal, role = 'arg.none', field = 'quantity'}, sessionState = createEmptySessionState()) {
  const parts = readVisitorMessage(message, reader).parts
  assert.equal(parts.length, 1, 'Test the full question-bearing part')
  const reading = parts[0]
  const workingMemory = await buildWorkingMemory({sessionState, partReading: reading, kb})
  const booking = workingMemory.preparedFacts.find(f => f.isBookingSlot && f.field === 'party_size' && f.value === size)
  if (size) assert.ok(booking, 'Exercise an actual booking candidate from Retrieval')
  const inputWires = [...buildPartInputWires(reading).wires, ...workingMemory.selectableWires]
  const value = booking?.id ?? literal
  assert.ok(inputWires.some(w => w.id === value))
  const call = {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.' + field, value, role, unit: 'arg.none'}}
  const {outcome, wires, reasonState} = await executeSelectedTool(call, {
    reading, sessionState, workingMemory, kb, inputWires, turnIndex: sessionState.turnIndex, stepNumber: 1
  })
  const {nextState} = applyPartUpdatesToSessionState(sessionState, {
    partCalls: [call], partOutcomes: [outcome], reasonState, turnIndex: sessionState.turnIndex
  })
  if (outcome.status === 'rejected') {
    assert.equal(outcome.reason, 'interrogative-clause-cannot-be-stored')
    assert.deepEqual(wires.map(w => w.type), ['host.rejection'])
    assert.equal(get(wires[0], 'reason'), outcome.reason)
    assert.deepEqual(nextState.toldFacts, sessionState.toldFacts)
    assert.deepEqual(nextState.facts, sessionState.facts)
  }
  return {outcome, nextState}
}

test('A booking candidate from a public question cannot create a reservation', async () => {
  const {outcome} = await attempt('Who chose 11 people for the committee?', {size: '11'})
  assert.equal(outcome.status, 'rejected')
  assert.equal(outcome.guardDiagnostic.evidence, 'interrogative-value-clause')
  assert.equal(outcome.guardDiagnostic.sentIdx, 0)
  assert.ok(outcome.guardDiagnostic.verbId)
  assert.equal(outcome.originalHints.value, '11')
})

test('Only the value linked to the booking request can change the existing party size', async () => {
  const initial = await attempt('Can you book a table for two?', {size: '2'})
  assert.equal(initial.outcome.status, 'found')
  const msg = 'Could you change my booking to four people and tell me who chose seven people?'
  const changed = await attempt(msg, {size: '4'}, initial.nextState)
  assert.equal(changed.outcome.guardDiagnostic.evidence, 'booking-request')
  assert.equal(changed.outcome.previousValue, '2')
  assert.equal(changed.outcome.committedFact.value, '4')
  const blocked = await attempt(msg, {size: '7'}, changed.nextState)
  assert.equal(blocked.outcome.status, 'rejected')
  assert.notEqual(blocked.outcome.guardDiagnostic.verbId, changed.outcome.guardDiagnostic.verbId)
})

test('Politeness, a prior request, and negation do not authorize a booking change', async () => {
  for (const [msg, size] of [
    ['Could you tell me who reserved a table for 8?', '8'],
    ['What can you book for 7 and who will attend?', '7'],
    ['Can you change the booking to 6 people? Did you book for 8?', '8'],
    ['Can you not change the booking for 5?', '5']
  ]) {
    const {outcome} = await attempt(msg, {size})
    assert.equal(outcome.status, 'rejected', msg)
  }
})

test('An explicit role supports the preceding declaration only', async () => {
  const msg = 'My aunt Nola is a teacher. Is Nola a doctor?'
  const args = {field: 'work', role: 'literal.Nola'}
  const declared = await attempt(msg, {...args, literal: 'literal.teacher'})
  assert.equal(declared.outcome.status, 'found')
  assert.equal(declared.outcome.guardDiagnostic.evidence, 'declaration')
  const queried = await attempt(msg, {...args, literal: 'literal.doctor'}, declared.nextState)
  assert.equal(queried.outcome.status, 'rejected')
  assert.equal(queried.outcome.guardDiagnostic.sentIdx, 1)
})

test('An open assistant question permits a matching answer fragment, never an unrelated public question', async () => {
  const state = createEmptySessionState()
  state.openQuestion = {id: 'q.0', kind: 'ask-field', field: 'quantity', turn: 0}
  const reply = await attempt('Four people?', {literal: 'literal.Four_20people'}, state)
  assert.equal(reply.outcome.status, 'found')
  assert.equal(reply.outcome.guardDiagnostic.evidence, 'answer-to-open-question')
  const unrelated = await attempt('Who chose 11 people for the committee?', {size: '11'}, state)
  assert.equal(unrelated.outcome.status, 'rejected')
})
