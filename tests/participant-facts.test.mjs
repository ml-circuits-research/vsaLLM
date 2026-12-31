// Probe the evidence and the selected tool independently of policy accuracy.
import assert from 'node:assert/strict'
import test from 'node:test'
import {openReplay} from '../training/gen-graph-composition.mjs'
import {readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {executeSessionRemember} from '../src/tools/session-facts.mjs'

const {reader, kb} = await openReplay()

async function prepare(text, state = createEmptySessionState()) {
  const [reading] = readVisitorMessage(text, reader).parts
  const wm = await buildWorkingMemory({partReading: reading, sessionState: state, kb})
  return {reading, wm, state}
}

async function store({reading, wm, state}, value, field, subject = 'user') {
  const call = {type: 'tool.session-remember', args: {
    subject: 'party.' + subject, field: 'field.' + field, value, role: 'arg.none', unit: 'arg.none'
  }}
  const outcome = await executeSessionRemember(call, {
    sessionState: state, reading, kb, workingMemory: wm, turnIndex: state.turnIndex,
    resolveWireText: ref => ref.slice('literal.'.length)
  })
  assert.equal(outcome.status, 'found', outcome.reason)
  const {nextState} = applyPartUpdatesToSessionState(state, {
    partCalls: [call], partOutcomes: [outcome], reasonState: state.reasonState, turnIndex: state.turnIndex
  })
  return {nextState, outcome, fact: outcome.committedFact}
}

test('identity uses the same category in the prepared fact, literal call and selected reference', async () => {
  for (const name of ['Florence', 'June', 'Robin', 'Baker', 'Paris White']) {
    const context = await prepare('I am ' + name + '.')
    const candidate = context.wm.preparedFacts.find(f => f.value === name)
    assert.equal(candidate?.field, 'name', name)
    assert.equal(candidate.semanticCategory, 'name')
    for (const ref of [candidate.id, 'literal.' + name]) {
      const {fact} = await store(context, ref, 'name')
      assert.deepEqual([fact.field, fact.semanticCategory, fact.value], ['name', 'name', name])
    }
  }
})

test('an explicit name cannot supersede a location with the same spelling', async () => {
  const residence = await store(await prepare('I live in London.'), 'literal.London', 'city')
  const naming = await prepare('My name is London.', residence.nextState)
  const {nextState} = await store(naming, naming.wm.preparedFacts.find(f => f.field === 'name').id, 'name')
  const facts = nextState.toldFacts.filter(f => f.active && f.factRecord)
  assert.deepEqual(facts.map(f => [f.factRecord.semanticCategory, f.object]), [['place', 'London'], ['name', 'London']])
})

test('a prepositional complement, an article or another subject changes the interpretation', async () => {
  for (const [text, category] of [['I am in Florence.', 'place'], ['I am a Baker.', 'work'], ['It is June.', 'day']]) {
    const {wm} = await prepare(text)
    assert.ok(wm.preparedFacts.some(f => f.semanticCategory === category), text)
    assert.ok(!wm.preparedFacts.some(f => f.field === 'name'), text)
  }
})
