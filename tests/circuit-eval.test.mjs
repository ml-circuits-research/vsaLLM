import assert from 'node:assert/strict'
import {test} from 'node:test'
import {evaluateDialogue} from '../scripts/eval-circuit-dialogue.mjs'

// Synthetic fixtures only. No benchmark conversations or model assets are loaded.
function fixture(id, turns, gold = '17', kind = 'story_arithmetic') {
  return {id, turns, kind, goldKind: 'answer', goldAnswers: [gold], rivalAnswers: ['18']}
}

test('each conversation gets a fresh session, only text, and the official final-turn score', async () => {
  const cases = [
    fixture('a', ['First setup.', 'First follow-up?']),
    fixture('b', ['Second question?'], 'east', 'spatial_relations')
  ]
  const calls = []
  const sessions = []
  const report = await evaluateDialogue({
    cases,
    async createSession(...args) {
      const trace = {step: 0}
      const session = sessions.length
      sessions.push(args)
      return {async turn(...input) {
        calls.push(input)
        trace.step++
        return {reply: session ? 'east' : trace.step === 1 ? '17' : '18', trace}
      }}
    }
  })
  assert.deepEqual(sessions, [[], []])
  assert.deepEqual(calls, [['First setup.'], ['First follow-up?'], ['Second question?']])
  assert.equal(report.byKind.story_arithmetic.wrong, 1)
  assert.equal(report.byKind.spatial_relations.right, 1)
  assert.equal(report.completedTurns, 3)
  assert.equal(report.failedSessions, 0)
  assert.deepEqual(report.predictions[0].steps.map(s => s.trace.step), [1, 2])
  for (const p of report.predictions) {
    assert(p.ms >= 0 && p.ms === p.steps.at(-1).ms)
    assert(p.convTotalMs >= p.ms)
  }
})

test('failed sessions stay in the denominator, cannot reuse earlier answers and do not stop the suite', async () => {
  let index = 0
  const report = await evaluateDialogue({
    cases: [fixture('a', ['A']), fixture('b', ['B', 'C']), fixture('c', ['D']), fixture('d', ['E'])],
    async createSession() {
      const current = index++
      if (!current) throw new Error('setup failure')
      let turns = 0
      return {async turn() {
        if (++turns === 2) throw new Error('interrupted')
        if (current === 2) return {reply: 17, trace: {}}
        return {reply: '17', trace: {}}
      }}
    }
  })
  assert.equal(report.overall.total, 4)
  assert.equal(report.overall.right, 1)
  assert.equal(report.overall.empty, 3)
  assert.equal(report.failedSessions, 3)
  assert.equal(report.scheduledTurns, 5)
  assert.equal(report.completedTurns, 2)
  assert.deepEqual(report.firstErrorInChain.byStage, {createSession: 1, turn: 1, invalidResult: 1})
  assert.equal(report.predictions[1].firstErrorTurn, 2)
  assert.equal(report.predictions[1].ms, null)
  assert.equal(report.predictions[1].reply, '')
})

test('ordinary blank answers and abstentions are scored by the official scorer', async () => {
  const answers = [' ', "I don't know.", '117']
  const report = await evaluateDialogue({
    cases: answers.map((_, i) => fixture(String(i), ['A question?'])),
    createSession: async () => ({turn: async () => ({reply: answers.shift(), trace: {}})})
  })
  assert.equal(report.overall.empty, 1)
  assert.equal(report.overall.no_answer, 1)
  assert.equal(report.overall.wrong, 1)
  assert.equal(report.failedSessions, 0)
})

test('duplicate case IDs and nontext inputs cannot silently change the comparison', async () => {
  const createSession = () => assert.fail('must not receive an invalid case')
  const c = fixture('duplicate', ['Setup.'])
  await assert.rejects(evaluateDialogue({cases: [c, c], createSession}), /Duplicate case ID/)
  await assert.rejects(evaluateDialogue({cases: [fixture('bad', [{say: 'text'}])], createSession}))
})
