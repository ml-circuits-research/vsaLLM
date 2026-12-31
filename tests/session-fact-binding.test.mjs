// Isolated Execution and Update tests. These calls do not measure policy selection.
import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'
import {buildPartInputWires, openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'

const weights = join(SOPWORLDS_ROOT, 'wireVM-webmeet/models/textVSA/weights')
const reader = await openSyntaxReader(readFileSync(join(weights, 'chunker-i8.sc.gz')))
const kb = createKnowledgeBase({
  catalog: openNodeCatalog(join(SOPWORLDS_ROOT, 'sop-llm-dataset/worlds/common/catalog')),
  commonsense: await loadCommonsense(readFileSync(join(weights, 'commonsense.json.gz')))
})

async function setup(text) {
  const sessionState = {
    ...createEmptySessionState(),
    facts: [
      {id: 'sf.1', subject: 'user', field: 'city', role: '', value: 'Rome', origin: 'told'},
      {id: 'sf.2', subject: 'user', field: 'day', role: 'studio', value: 'Monday', origin: 'told'}
    ]
  }
  const reading = readVisitorMessage(text, reader).parts[0]
  const workingMemory = await buildWorkingMemory({sessionState, partReading: reading, kb})
  const inputWires = [...buildPartInputWires(reading).wires, ...workingMemory.selectableWires]
  const run = async (args, memory = workingMemory) => {
    const type = args.kind ? 'tool.session-offer-correction' : 'tool.session-remember'
    const call = {type, args: args.kind ? args : {subject: 'party.user', unit: 'arg.none', ...args}}
    const {outcome, reasonState} = await executeSelectedTool(call, {
      reading, sessionState, workingMemory: memory, kb, inputWires, turnIndex: 1, stepNumber: 1
    })
    const {nextState} = applyPartUpdatesToSessionState(sessionState, {
      partCalls: [call], partOutcomes: [outcome], reasonState, turnIndex: 1
    })
    return {outcome, nextState}
  }
  const prior = role => workingMemory.facts.find(f => f.source === 'session.facts' && f.role === role)
  return {run, prior, workingMemory}
}

test('A visitor role reference leaves the selected hobby and prior residence intact', async () => {
  const {run, prior} = await setup('My hobby is chess.')
  const owner = prior('')
  const {outcome, nextState} = await run({field: 'field.hobby', value: 'literal.chess', role: '@' + owner.id})
  assert.equal(outcome.committedFact.value, 'chess')
  assert.equal(outcome.committedFact.field, 'hobby')
  assert.equal(outcome.committedFact.role, '')
  assert.equal(outcome.originalHints.value, 'chess')
  assert.equal(outcome.selectedRef, undefined)
  assert.deepEqual(outcome.factRefs.role, {id: owner.id, source: owner.source, toldFactId: owner.toldFactId})
  assert.equal(nextState.facts.find(f => f.id === 'sf.1').retracted, false)
  const missing = await run({field: 'field.hobby', value: 'arg.none', role: owner.id})
  assert.equal(missing.outcome.reason, 'missing-field-or-value')
})

test('A typed owner can qualify a literal update or replacement without replaying the old value', async () => {
  const {run, prior} = await setup('Tuesday.')
  const owner = prior('studio')
  const args = {field: 'field.day', value: 'literal.Tuesday', role: owner.id}
  for (const choice of [args, {...args, kind: 'corr.replace'}]) {
    const {outcome} = await run(choice)
    const fact = outcome.committedFact ?? outcome.pendingOffer.replacements[0]
    assert.equal(fact.role, 'studio')
    assert.equal(fact.value, 'Tuesday')
    assert.equal(fact.previousValue, 'Monday')
    assert.equal(outcome.factRefs.role.id, owner.id)
  }
  const {outcome} = await run({...args, kind: 'corr.replace', value: 'arg.none'})
  assert.equal(outcome.status, 'ambiguous')
  assert.equal(outcome.pendingOffer, undefined)
})

test('Only current prepared fact values may supply a new fact, including on the wire payload path', async () => {
  const {run, prior, workingMemory} = await setup('I live in Paris.')
  const stored = prior('')
  const external = workingMemory.facts.find(f => f.origin !== 'told')
  assert.ok(external)
  const current = workingMemory.preparedFacts.find(f => f.value === 'Paris')
  for (const memory of [workingMemory, null]) {
    const args = {field: 'field.city', role: stored.id, value: current.id}
    const {outcome} = await run(args, memory)
    assert.equal(outcome.committedFact.value, 'Paris')
    assert.equal(outcome.selectedRef, current.id)
    assert.equal(outcome.factRefs.value.source, 'reading.candidate')
    for (const f of [stored, external]) {
      const result = await run({...args, value: f.id}, memory)
      assert.equal(result.outcome.status, 'rejected')
      assert.equal(result.outcome.reason, 'unsupported-session-fact-value')
      assert.equal(result.outcome.factRefs.value.source, f.source)
      assert.equal(result.nextState.facts.length, 2)
    }
    const badRole = await run({...args, role: external.id, value: 'literal.Paris'}, memory)
    assert.equal(badRole.outcome.reason, 'unsupported-session-fact-role')
  }
})

test('A prepared value cannot be reassigned to an unrelated typed owner', async () => {
  const {run, prior, workingMemory} = await setup('My studio is on Tuesday.')
  const value = workingMemory.preparedFacts.find(f => f.role === 'studio').id
  const {outcome} = await run({field: 'field.day', role: prior('').id, value})
  assert.equal(outcome.reason, 'conflicting-session-fact-owner')
  assert.equal(outcome.committedFact, undefined)
  const ownerOnly = await run({field: 'field.day', role: value, value: 'literal.Tuesday'})
  assert.equal(ownerOnly.outcome.committedFact.role, 'studio')
  assert.equal(ownerOnly.outcome.factRefs.role.id, value)
  assert.equal(ownerOnly.outcome.selectedRef, undefined)
})

test('An existing fact is a valid target of retraction, never a new replacement value', async () => {
  const {run, prior} = await setup('Monday.')
  const target = prior('studio')
  const args = {field: 'field.day', role: 'arg.none', value: target.id}
  const {outcome} = await run({...args, kind: 'corr.retract'})
  assert.deepEqual(outcome.pendingOffer.retractedFactIds, ['sf.2'])
  assert.equal(outcome.factRefs.value.toldFactId, target.toldFactId)
  const replacement = await run({...args, kind: 'corr.replace'})
  assert.equal(replacement.outcome.reason, 'unsupported-session-fact-value')
})
