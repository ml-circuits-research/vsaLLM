import test from 'node:test'
import assert from 'node:assert/strict'
import {dialogueDiversity} from '../training/quality/dialogue-diversity.mjs'

const row = (texts, answer, group = 'group-a', action = 'memory', sourceDataset = 'synthetic') =>
  ({turns: texts.map(say => ({say})), answer, group, action, sourceDataset})

test('separate numeric, cross-turn equality and gold answer masks, without exposing the text', () => {
  const result = dialogueDiversity([
    row(['Ada stores 12 boxes in red_case.', 'Where is Ada?'], 'red_case'),
    row(['ＡＤＡ stores 12 boxes in red_case', 'where is ada'], 'red_case'),
    row(['Ada stores -3.5 boxes in red_case.', 'Where is Ada?'], 'red_case', 'group-b'),
    row(['Bea stores 7 boxes in red_case.', 'Where is Bea?'], 'red_case', 'group-c'),
    row(['Cyd stores 8 boxes in blue_case.', 'Where is Cyd?'], 'blue_case', 'group-d')
  ])
  const {normalized, numberMasked, sharedMasked, answerMasked} = result.prompts
  assert.deepEqual(normalized, {distinct: 4, repeatedRows: 2, largest: 2, largestShare: 2 / 5})
  assert.equal(numberMasked.distinct, 3)
  assert.equal(sharedMasked.distinct, 2)
  assert.equal(answerMasked.distinct, 1)
  assert.equal(result.groups.distinct, 4)
  assert.equal(result.answers.largestShare, 4 / 5)
  assert.equal(result.evidence.uniqueEarlier, 5)
  assert.equal(result.evidence.positionShapes.distinct, 1)
  assert.doesNotMatch(JSON.stringify(result), /stores|red_case|blue_case|group-a|Ada/i)
})

test('preserves equality roles, turn boundaries and the supplied labels even on identical texts', () => {
  const same = ['Ada calls Bea', 'Does Ada know Bea']
  const result = dialogueDiversity([
    row(same, null),
    row(['A calls B', 'Does B know A'], null),
    row(['Ada calls', 'Bea Does Ada know Bea'], null),
    row(same, null, 'group-a', 'ask', 'other'),
    row(same, null, 'group-b', 'ask')
  ])
  assert.equal(result.prompts.normalized.distinct, 3)
  assert.equal(result.prompts.sharedMasked.distinct, 3)
  assert.equal(result.groups.distinct, 3)
  assert.equal(result.byAction.memory.rows, 3)
  assert.equal(result.byAction.ask.rows, 2)
  assert.deepEqual(result.actionsBySource, {other: {ask: 1}, synthetic: {ask: 1, memory: 3}})
})

test('exact evidence separates earlier, final, absent, overlapping and missing answers', () => {
  const result = dialogueDiversity([
    row(['new york city', 'which?'], 'New York'),
    row(['a a a', 'a a'], 'a a'),
    row(['new', 'york', 'where?'], 'new york'),
    row(['x', 'final token'], 'token'),
    row(['x'], null),
    row(['x'], '!?'),
    row(['x new york', 'now', 'next'], 'new york')
  ])
  assert.deepEqual(result.evidence, {
    noAnswer: 1, noAnswerTokens: 1, earlierOnly: 2, finalOnly: 1, both: 1, absent: 1,
    uniqueEarlier: 2, multipleEarlier: 1,
    positionShapes: {distinct: 3, repeatedRows: 0, largest: 1, largestShare: 1 / 3}
  })
  assert.equal(result.answers.largestShare, 3 / 5)
})

test('empty denominators stay null and incomplete rows are rejected', () => {
  assert.equal(dialogueDiversity([]).groups.largestShare, null)
  assert.equal(dialogueDiversity([row(['hi'], null)]).evidence.positionShapes.largestShare, null)
  assert.throws(() => dialogueDiversity([row([], null)]), /wording/)
  assert.throws(() => dialogueDiversity([row(['ok'], null, 'g', '')]), /label/)
  assert.throws(() => dialogueDiversity([row(['ok'], 2)]), /answer/)
})

test('last turn diversity distinguishes different stories from different questions', () => {
  const {prompts} = dialogueDiversity([
    row(['Zoe sent me her notes.', 'Where is Zoe?'], null),
    row(['Li spoke.', 'Where is Li?'], null)
  ])
  assert.equal(prompts.lastTurn.distinct, 2)
  assert.equal(prompts.lastTurnSharedMasked.distinct, 1)
})
