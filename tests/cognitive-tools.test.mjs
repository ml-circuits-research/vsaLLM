// Tool Families, Session Memory Isolation & Symbolic Solver Tests (`tests/cognitive-tools.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {createKnowledgeBase, buildCommonsenseIndex, createBrowserCatalog} from '../src/kb/index.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {
  emptyReasonState,
  applyReasonAssert,
  applyReasonScope,
  solveReasonQuery,
  computeReasonCalc
} from '../src/tools/reasoning.mjs'
import {wire, str} from '../src/vsa/wires.mjs'

test('conversation-local claims ("My train leaves at seven") stay in session memory and never enter public KB', async () => {
  const kb = createKnowledgeBase()
  const sessionState = createEmptySessionState()
  const inputWires = [
    wire('lit.train', 'vm.value', str('text', 'train')),
    wire('lit.seven', 'vm.value', str('text', 'seven'))
  ]

  const {outcome} = await executeSelectedTool(
    {
      type: 'tool.session-remember',
      args: {
        subject: 'party.user',
        field: 'field.schedule',
        value: 'lit.seven',
        role: 'lit.train',
        unit: 'arg.none'
      }
    },
    {sessionState, kb, inputWires, turnIndex: 0}
  )

  assert.equal(outcome.status, 'found')
  assert.equal(outcome.committedFact.origin, 'told')
  assert.equal(outcome.committedFact.role, 'train')
  assert.equal(outcome.committedFact.value, 'seven')

  const publicLookup = await kb.find('train', 'knowledge.general')
  assert.equal(publicLookup.status, 'miss', 'Visitor conversation claim must never pollute shared knowledgeBase')
})

test('knowledge-find / knowledge-get enforce Explanatory Coverage guard and distinguish found, miss, and pending', async () => {
  const cs = buildCommonsenseIndex({
    version: 1,
    rels: ['is_a', 'capable_of', 'habitat'],
    sources: ['test-kb'],
    capitals: {oslo: 'Norway'},
    countriesCapital: {norway: 'Oslo'},
    triples: [['otter', 0, 'mammal', 1, 1.0, 0, 0]]
  })
  const catalog = createBrowserCatalog({
    recordsByDomain: {
      places: [{id: 'p1', fields: {name: 'Norway', capital: 'Oslo'}, source: 'geonames'}]
    },
    pendingDomains: ['biography'],
    commonsense: cs
  })
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const batchStore = new Map()
  const inputWires = [
    wire('lit.norway', 'vm.value', str('text', 'Norway')),
    wire('lit.darwin', 'vm.value', str('text', 'Charles Darwin'))
  ]

  // 1. Found + valid field
  const findRes = await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'lit.norway', source: 'knowledge.places'}},
    {kb, inputWires, batchStore, stepNumber: 1}
  )
  assert.equal(findRes.outcome.status, 'found')
  assert.equal(findRes.outcome.count, 1)

  const getCap = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.capital', direction: 'direction.out'}},
    {kb, batchStore, stepNumber: 2}
  )
  assert.equal(getCap.outcome.status, 'found')
  assert.equal(getCap.outcome.reply, 'The capital of Norway is Oslo.')

  // 2. Explanatory Coverage guard: requesting an absent field (`kb.population`) MUST return genuine `miss`, never substituting capital!
  const getPop = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.population', direction: 'direction.out'}},
    {kb, batchStore, stepNumber: 3}
  )
  assert.equal(getPop.outcome.status, 'miss')

  // 3. Pending shard status
  const findBio = await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'lit.darwin', source: 'knowledge.biography'}},
    {kb, inputWires, batchStore, stepNumber: 4}
  )
  assert.equal(findBio.outcome.status, 'pending')
})

test('symbolic solver handles deductive chains, non-universal quantifiers, nested moved containers, false beliefs, and unit-converting calc', async () => {
  // 1. Non-universal quantifier guard ("Some otters are shy. Toby is an otter. Is Toby shy?" -> unknown)
  let rs = emptyReasonState()
  rs = applyReasonAssert(rs, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'Toby', object: 'otter'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.some', subject: 'otter', object: 'shy'}).reason
  const qSome = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.has_prop', subject: 'Toby', object: 'shy'})
  assert.equal(qSome.verdict, 'unknown')
  assert.equal(qSome.partial, true)

  // 2. Nested container movement ("coin in box", "box moves_to attic" -> coin in attic)
  let moveRs = emptyReasonState()
  moveRs = applyReasonAssert(moveRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'coin', object: 'box'}).reason
  moveRs = applyReasonAssert(moveRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'box', object: 'attic'}).reason
  const qLoc = solveReasonQuery(moveRs, {op: 'rop.temporal', rel: 'rel.at_loc', subject: 'coin'})
  assert.equal(qLoc.verdict, 'yes')
  assert.equal(qLoc.location, 'attic')

  // 3. Sally-Anne false-belief scope ("Felix sees coin=false" before coin moves from basket to drawer)
  let belRs = emptyReasonState()
  belRs = applyReasonAssert(belRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'coin', object: 'basket'}).reason
  belRs = applyReasonAssert(belRs, {rel: 'rel.sees', polarity: 'mod.neg', weight: 'wt.all', subject: 'Felix', object: 'coin'}).reason
  belRs = applyReasonAssert(belRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'coin', object: 'drawer'}).reason
  belRs = applyReasonScope(belRs, {mode: 'scope.believe', agent: 'Felix'})
  const qBel = solveReasonQuery(belRs, {op: 'rop.belief', rel: 'rel.at_loc', subject: 'coin'})
  assert.equal(qBel.believedLocation, 'basket')
  assert.equal(qBel.worldLocation, 'drawer')
  assert.equal(qBel.falseBelief, true)

  // 4. Unit-converting calculator ("1 week" vs "5 days" -> difference of 2 days)
  const calc = computeReasonCalc('calcop.sub', '1 week', '5 days')
  assert.equal(calc.ok, true)
  assert.equal(calc.value, 2)
  assert.equal(calc.unit, 'day')

  // 5. reason-render strictly rejects proof_graph and missing references
  const rejGraph = await executeSelectedTool({
    type: 'tool.reason-render',
    args: {format: 'rout.proof_graph', verdict: 'verdict.1'}
  })
  assert.equal(rejGraph.outcome.status, 'rejected')

  const rejEmpty = await executeSelectedTool({
    type: 'tool.reason-render',
    args: {format: 'rout.answer', verdict: 'arg.none'}
  })
  assert.equal(rejEmpty.outcome.status, 'rejected')
})
