import test from 'node:test'
import assert from 'node:assert/strict'
import {diversity} from '../training/quality/circuit-diversity.mjs'

const row = (id, say, expression) => ({sourceDataset: 'synthetic', sourceItemId: id, say, expression})

test('parents, exact prompts, numeric variants and repeated phrases use separate denominators', () => {
  const result = diversity([
    {...row(0, 'Ship FOUR parcels after the break.'), split: 'train'},
    {...row('0', 'ship four parcels after the break!'), split: 'dev'},
    row(1, 'Ship -3.5 parcels after the break.'),
    row(2, 'Ship 18 parcels after the break.')
  ])
  assert.equal(result.parents.distinct, 3)
  assert.equal(result.parents.inMultipleSplits, 1)
  assert.equal(result.prompts.normalized.distinct, 3)
  assert.equal(result.prompts.normalized.largestShare, 0.5)
  assert.equal(result.prompts.normalized.extraCopies, 1)
  assert.equal(result.prompts.normalized.repeatedRows, 2)
  assert.equal(result.prompts.numberMasked.distinct, 1)
  assert.equal(result.prompts.tokensPerRow.mean, 6)
  assert.deepEqual(result.prompts.numberMasked.fiveGrams, {windows: 8, distinct: 2, shared: 2, maxRows: 4})
  assert(!JSON.stringify(result).includes('parcels'))
})

test('five-gram recurrence requires different rows and does not bridge turns', () => {
  const result = diversity([
    row(1, 'A B C D E A B C D E'),
    {sourceDataset: 'synthetic', sourceItemId: '2', turns: [{say: 'A B C'}, {say: 'D E'}]}
  ])
  assert.equal(result.prompts.normalized.fiveGrams.shared, 0)
  assert.equal(result.prompts.normalized.fiveGrams.windows, 6)
  assert.equal(result.prompts.turnsPerRow.max, 2)
})

test('tree shape, nesting and ordered operand bindings remain distinct', () => {
  const result = diversity([
    row(0, 'A 3 B 8', ['-', 8, 3]),
    row(1, 'A 3 B 8', ['-', 3, 8]),
    row(2, 'C 9 D 6', ['-', 9, 6]),
    row(3, 'A 3 B 8', ['*', ['-', 8, 3], 8]),
    row(4, 'A 3 B 8', ['*', 8, ['-', 8, 3]])
  ]).expressions
  assert.equal(result.distinct, 3)
  assert.equal(result.withOperandPositions.distinct, 4)
  assert.equal(result.maskedFormsPerStructure.max, 2)
  assert.deepEqual(result.rootOperations, {'-': 3, '*': 2})
  assert.equal(result.rootMajorityShare, 3 / 5)
  assert.equal(result.depth.max, 2)
  assert.equal(result.nestedRows, 2)
  assert.equal(result.repeatedValueRows, 2)
  const ambiguous = diversity([row(1, 'A 3 B 3', ['+', 3, 1])]).expressions
  assert.equal(ambiguous.ambiguousPositionRows, 1)
  assert.equal(ambiguous.unmatchedValueRows, 1)
})

test('anonymized ordered facts preserve relations, polarity, repeated references and conclusion', () => {
  const fact = (subject, object) => ({subject, object, rel: 'edge', weight: 'all', polarity: 'pos'})
  const chain = (a, b, c) => ({say: 'Synthetic.', premises: [fact(a, b), fact(b, c)], conclusion: fact(a, c)})
  const x = chain('Alpha', 'Beta', 'Gamma')
  const result = diversity([x, chain('X', 'Y', 'Z'),
    {...x, premises: [x.premises[0], {...x.premises[1], polarity: 'neg'}]},
    {...x, premises: [x.premises[0], fact('Delta', 'Gamma')]},
    {...x, conclusion: fact('Gamma', 'Alpha')},
    {...x, conclusion: {...x.conclusion, rel: 'other'}}
  ])
  assert.equal(result.facts.distinct, 5)
  assert.equal(result.facts.reusedEntityRows, 5)
  assert.equal(result.facts.premisesPerRow.median, 2)
  assert(!JSON.stringify(result).includes('Alpha'))
})

test('empty input has no majority and malformed expressions cannot leak content', () => {
  const result = diversity([])
  assert.equal(result.rows, 0)
  assert.equal(result.expressions.rootMajorityShare, null)
  assert.equal(result.facts.maskedFormsPerStructure, null)
  assert.throws(() => diversity([row(0, 'Hello', ['bad', 1, 2])]), /binary arithmetic/)
  assert.throws(() => diversity([{turns: []}]), /Missing wording/)
})
