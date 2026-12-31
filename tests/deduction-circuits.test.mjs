import assert from 'node:assert/strict'
import {test} from 'node:test'
import {deductionCandidates, runDeduction} from '../src/execution/deductions.mjs'
import {induceDeductions} from '../training/induction/deductions.mjs'
import {deductionProposals} from '../src/execution/deductions.mjs'

const edge = (subject, object, rel = 'link', prop) => ({
  subject, object, rel, ...(prop === undefined ? {} : {prop})
})
const train = (group, premises, conclusion) => ({group, split: 'train', verdict: 'yes', premises, conclusion})
const chain = (group, a, b, c) => train(group,
  [edge(a, b), edge(b, c)], edge(a, c, 'path'))
const first = chain('g1', 'Alpha', 'Beta', 'Gamma')
const second = chain('g2', 'Lambda', 'Tau', 'Psi')
const transport = o => JSON.parse(JSON.stringify(o))

test('induction uses only positive training examples from distinct groups and never direct copies', () => {
  assert.deepEqual(induceDeductions([]), [])
  const invalid = [
    first, first, {...second, group: first.group}, {...second, group: ''},
    {...second, split: 'held'}, {...second, split: 'validation'},
    {...second, verdict: 'no'}, {...second, verdict: 'unknown'},
    {...second, conclusion: edge('Lambda', 'Missing', 'path')}
  ]
  assert.deepEqual(induceDeductions(invalid), [])
  assert.deepEqual(induceDeductions([first, second].map(r =>
    ({...r, conclusion: r.premises[0]}))), [])
  const expected = induceDeductions([first, second])
  assert.deepEqual(induceDeductions([...invalid, second]), expected)
  assert.equal(expected[0].support, 2)
  assert.doesNotMatch(JSON.stringify(expected), /Alpha|Lambda|Beta|Gamma|Tau|Psi/)
})

test('shared wiring generalizes over order and drops incidental facts', () => {
  const expanded = {...second, premises: [
    edge('Lambda', 'Noise'), edge('Extra', 'Fact', 'other'), ...second.premises.toReversed()]}
  const library = transport(induceDeductions([expanded, first]))
  assert.deepEqual(library, induceDeductions([first, second]))
  const facts = [edge('Two', 'Three'), edge('One', 'Two'), edge('Two', 'Four')]
  const choices = deductionCandidates(library, facts)
  assert.deepEqual(choices.map(c => c.refs), [[1, 0], [1, 2]])
  assert.deepEqual(choices.map(c => c.result), [edge('One', 'Three', 'path'), edge('One', 'Four', 'path')])
  for (const c of choices) {
    assert.deepEqual(runDeduction(library[0], facts, c.refs), c.result)
    assert(c.features.length && c.features.every(f => typeof f === 'string'))
    assert.doesNotMatch(JSON.stringify(c.features), /One|Two|Three|Four/)
  }
  assert.deepEqual(deductionCandidates(library, [facts[1], edge('Three', 'Two')]), [])
})

test('compound conditions must bind both attributes to the same subject', () => {
  const example = (g, name, x, y, z) => train(g, [
    edge(x, z, 'holds', y), edge(name, x, 'holds'), edge(name, y, 'holds')
  ], edge(name, z, 'holds'))
  const a = example(1, 'A', 'P', 'Q', 'R')
  const b = example(2, 'B', 'S', 'T', 'U')
  const c = example(3, 'C', 'X', 'Y', 'Z')
  const library = induceDeductions([a, {...b, premises: b.premises.toReversed()}])
  assert.equal(library.length, 1)
  assert.doesNotMatch(JSON.stringify(library), /"[ABPQRSTU]"/)
  const matched = deductionCandidates(library, c.premises)
  assert.equal(matched.length, 1)
  assert.equal(matched[0].refs.length, 3)
  assert.deepEqual(matched[0].result, c.conclusion)
  const partial = c.premises.slice(0, 2)
  assert.deepEqual(deductionCandidates(library, partial), [])
  assert.deepEqual(deductionCandidates(library, [...partial, edge('D', 'Y', 'holds')]), [])
  assert.deepEqual(deductionCandidates(library, [...partial, edge('C', 'X', 'holds')]), [])
  const unbound = [a, b].map(r => ({...r, premises: [
    {...r.premises[0], prop: 'unsupported'}, r.premises[1]
  ]}))
  assert.deepEqual(induceDeductions(unbound), [])
})

test('categorical alternatives and inverse directions are learned without choosing one', () => {
  const inverse = (g, output) => train(g, [edge(g, g + '2', 'cmp', 'less')],
    edge(g + '2', g, 'cmp', output))
  const lib = induceDeductions([
    inverse('a', 'more'), inverse('b', 'more'), inverse('c', 'later'), inverse('d', 'later'),
    inverse('e', 'unseen')])
  const input = [edge('X', 'Y', 'cmp', 'less')]
  assert.deepEqual(deductionCandidates(lib, input).map(c => c.result),
    [edge('Y', 'X', 'cmp', 'later'), edge('Y', 'X', 'cmp', 'more')])
  assert.deepEqual(deductionCandidates(lib, [edge('X', 'Y', 'cmp', 'more')]), [])
})

test('irrelevant facts in other scopes cannot change local choices or their features', () => {
  const library = induceDeductions([first, second])
  const base = first.premises
  const choices = deductionCandidates(library, base)
  assert.deepEqual(deductionCandidates(library, [
    ...base, {...edge('Alpha', 'Delta'), scope: 1}
  ]), choices)
  const [enriched] = deductionCandidates(library, [...base, edge('Alpha', 'Delta')])
  assert.deepEqual(enriched.result, choices[0].result)
  assert.notDeepEqual(enriched.features, choices[0].features)
})

test('inverted multi-hop bindings with the same property cannot mix categories', () => {
  function comparison(group, origin, middle, end) {
    return train(group, [edge(middle, end, 'rank', 'first'), edge(origin, middle, 'rank', 'first')],
      edge(end, origin, 'rank', 'last'))
  }
  const a = comparison(1, 'X', 'Y', 'Z')
  const b = comparison(2, 'J', 'K', 'L')
  const library = induceDeductions([a, {...b, premises: b.premises.toReversed()}])
  const c = comparison(3, 'M', 'N', 'O')
  const [match] = deductionCandidates(library, c.premises)
  assert.deepEqual(match.result, c.conclusion)
  assert.deepEqual(runDeduction(library[0], c.premises, match.refs), c.conclusion)
  assert.deepEqual(deductionCandidates(library, [c.premises[0], {...c.premises[1], prop: 'other'}]), [])
})

test('execution preserves exact conditions and scope, rejects invalid bindings without repair', () => {
  const qualify = p => ({...p, scope: 's1', polarity: 'positive', weight: 'universal'})
  const lib = induceDeductions([first, second].map(r => ({...r, premises: r.premises.map(qualify)})))
  const facts = first.premises.map(qualify)
  assert.deepEqual(runDeduction(lib[0], facts, [0, 1]), first.conclusion)
  for (const change of [{scope: 's2'}, {polarity: 'negative'}, {weight: 'existential'},
    {object: 'Alpha'}, {subject: 'Other'}, {prop: 'condition'}]) {
    const changed = [facts[0], {...facts[1], ...change}]
    assert.equal(runDeduction(lib[0], changed, [0, 1]), null)
    assert.deepEqual(deductionCandidates(lib, changed), [])
  }
  for (const refs of [[], [0], [1, 0], [0, 0], [0, 2], [-1, 1], ['0', 1], null]) {
    assert.equal(runDeduction(lib[0], facts, refs), null)
  }
  const broken = transport(lib[0])
  broken.head.rel = 'changed'
  assert.equal(runDeduction(broken, facts, [0, 1]), null)
})

test('proposal generation retains incorrect role orders without exposing a derived answer', () => {
  const library = induceDeductions([first, second])
  const proposed = deductionProposals(library, first.premises)
  assert.deepEqual(proposed.map(p => p.refs), [[0, 1], [1, 0]])
  assert.deepEqual(proposed, deductionProposals(library, second.premises))
  assert.notDeepEqual(proposed[0].features, proposed[1].features)
  for (const p of proposed) {
    assert.deepEqual(Object.keys(p).sort(), ['features', 'id', 'refs'])
    assert(p.features.every(f => typeof f === 'string'))
    assert.doesNotMatch(JSON.stringify(p), /Alpha|Beta|Gamma|path|result|valid|verdict/)
  }
  assert.deepEqual(runDeduction(library[0], first.premises, proposed[0].refs), first.conclusion)
  assert.equal(runDeduction(library[0], first.premises, proposed[1].refs), null)
  assert.deepEqual(deductionProposals(library, [
    ...first.premises, edge('Unrelated', 'Other'), {...edge('Beta', 'Delta'), scope: 'private'}
  ]), proposed)
})

test('proposals contrast attribute, sign and quantifier assignments before execution', () => {
  const input = { ...edge('A', 'B', 'cmp', 'smaller'), polarity: 'positive', weight: 'universal' }
  const library = induceDeductions(['g1', 'g2'].map(group =>
    train(group, [{...input, subject: group}], edge('B', group, 'cmp', 'larger'))))
  const [good] = deductionProposals(library, [input])
  for (const change of [{prop: 'faster'}, {polarity: 'negative'}, {weight: 'existential'}]) {
    const changed = [{...input, ...change}]
    const [other] = deductionProposals(library, changed)
    assert.equal(good.id, other.id)
    assert.deepEqual(good.refs, other.refs)
    assert.notDeepEqual(good.features, other.features)
    assert.doesNotMatch(JSON.stringify(other), /smaller|larger|faster|negative|existential/)
    assert.equal(runDeduction(library[0], changed, other.refs), null)
  }
})

test('all verified bindings survive proposal generation, including alternate conjunction supports', () => {
  function example(g) {
    return train(g, [edge('P' + g, 'R' + g, 'holds', 'Q' + g),
      edge(g, 'P' + g, 'holds'), edge(g, 'Q' + g, 'holds')], edge(g, 'R' + g, 'holds'))
  }
  const library = induceDeductions([example('a'), example('b')])
  const facts = [...example('c').premises, edge('d', 'Qc', 'holds'), edge('d', 'Pc', 'holds')]
  const candidates = deductionCandidates(library, facts)
  const proposals = deductionProposals(library, facts)
  assert.equal(candidates.length, 2)
  assert(proposals.length > candidates.length)
  const checked = proposals.flatMap(({id, refs}) => {
    const result = runDeduction(library.find(p => p.id === id), facts, refs)
    return result ? [{id, refs, result}] : []
  })
  assert.deepEqual(checked, candidates.map(({id, refs, result}) => ({id, refs, result})))
  assert.doesNotMatch(JSON.stringify(proposals), /Pc|Qc|Rc/)
})
