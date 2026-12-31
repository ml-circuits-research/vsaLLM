import assert from 'node:assert/strict'
import test from 'node:test'
import {inspectTransfer} from '../scripts/inspect-collection-transfer.mjs'

// Synthetic trace fixtures only. No archives, reader or source rows are used.
const goal = {rel:'path', subject:'a', object:'c'}
const edge = (subject, object, turn) => ({rel:'link', subject, object, turn, polarity:'+', weight:'all'})
function fixture() {
  return ['unknown','yes'].flatMap((answer, i) =>
    ['combined','split','separate','split-reversed'].map(layout => {
      const edges = [edge('a','b',0), edge(i ? 'b' : 'd','c',+(layout === 'separate'))]
      if (layout === 'split-reversed') edges.reverse()
      const length = layout === 'combined' ? 1 : layout === 'separate' ? 3 : 2
      const turns = Array.from({length}, (_, t) => ({say:'private turn ' + t}))
      return {split:'held', sourceTask:'reach', sourceItemId:'test' + i, contrast:'contrast',
        kind:'edge', layout, turns, goal, edges, answer}
    }))
}

function steps(row) {
  let count = 0
  return row.turns.map((_, turn) => {
    const trace = {turn, decisions:[{slot:'action', selected:'assert'}], response:'stop'}
    const facts = row.edges.filter(e => e.turn === turn)
    if (facts.length) {
      trace.grounding = {facts:facts.map(f => ({...f, subject:'alias'}))}
      trace.references = facts.map((f, index) => ({index, role:'subject', selected:f.subject}))
      trace.appended = [count, count + facts.length]
      count += facts.length
    }
    if (turn + 1 < row.turns.length) return {reply:'', trace}
    if (facts.length) trace.assertion = {grounding:trace.grounding, references:trace.references}
    trace.grounding = {facts:[goal]}
    trace.references = []
    trace.finalAction = 'solveRelation'
    trace.goal = {relation:goal}
    trace.solution = {origin:'proceduralVSA', status:'returned', result:row.answer==='yes',
      support:row.edges.map(({turn}, index) => ({turn, index, version:index+1, scope:'session'}))}
    trace.response = row.answer
    return {reply:row.answer, trace}
  })
}

function harness() {
  const held = fixture()
  const inputs = [], calls = [], typed = []
  const outputs = held.map(steps)
  const results = held.map(row => ({status:'returned', result:row.answer==='yes'}))
  function createSession(...args) {
    const turns = outputs[calls.length]
    calls.push(args)
    return {async turn(...args) {
      inputs.push(args)
      const step = turns.shift()
      if (step instanceof Error) throw step
      return step
    }}
  }
  function solveTyped(...args) {
    const result = results[typed.length]
    typed.push(args)
    if (result instanceof Error) throw result
    return result
  }
  return {held, calls, inputs, typed, outputs, results, run:() => inspectTransfer({held, createSession, solveTyped})}
}

test('only turns enter a fresh session and the separate head sees only facts and goal', async () => {
  const h = harness()
  const report = await h.run()
  assert.deepEqual(h.calls, h.held.map(() => []))
  assert.deepEqual(h.inputs, h.held.flatMap(r => r.turns.map(t => [t.say])))
  assert.deepEqual(h.typed, h.held.map(r => [r.edges, r.goal]))
  assert.equal(report.overall.supportedRight, 8)
  assert.equal(report.overall.typedRight, 8)
  assert.equal(report.overall.unknownRight, 4)
  assert.equal(report.byTask.reach.entered, 8)
  assert.equal(report.byTaskLayout.reach.combined.exactFacts, 2)
  assert.equal(report.pairs.overall.supportedRight, 4)
  assert.equal(report.allLayouts.byTask.reach.right, 2)
  assert.equal(JSON.stringify(report).includes('private'), false)
})

test('strict final answer, decline, missing and failed dialogue stay distinct even with a correct typed result', async () => {
  const h = harness()
  h.outputs[0][0].trace = {response:'unknown', finalAction:'query'}
  h.outputs[1].at(-1).trace.response = 'decline'
  h.outputs[1].at(-1).reply = "I don't know."
  h.outputs[2].at(-1).reply = ''
  h.outputs[3][0].reply = 'unknown'
  h.outputs[3][1] = Error('private turn')
  h.outputs[4][0].reply = 'yes.'
  const report = await h.run()
  const {overall, pairs, allLayouts} = report
  assert.equal(overall.total, 8)
  assert.equal(overall.typedRight, 8)
  assert.equal(overall.right, 4)
  assert.equal(overall.supportedRight, 3)
  assert.equal(overall.unknownRight, 1)
  for (const key of ['wrong','missing','declined','broken']) assert.equal(overall[key], 1)
  assert.equal(pairs.overall.right, 0)
  assert.equal(allLayouts.overall.right, 0)
  assert.equal(JSON.stringify(report).includes('private'), false)
})

test('ordered roles, actual writes and support are checked independently of the reply', async () => {
  const h = harness()
  h.outputs[0][0].trace.goal = {relation:{...goal, subject:goal.object, object:goal.subject}}
  h.outputs[1][0].trace.references[1].selected = 'a'
  h.outputs[2].at(-1).trace.solution.support[0].version = 17
  h.results[0] = {status:'abstain-method', result:null}
  h.results[1] = Error('private')
  h.results[2].result = true
  const {overall, pairs, allLayouts} = await h.run()
  assert.equal(overall.right, 8)
  assert.equal(overall.exactFacts, 7)
  assert.equal(overall.matchingFacts, 15)
  assert.equal(overall.extraFacts, 1)
  assert.equal(overall.goalRoles, 7)
  assert.equal(overall.goalRelation, 8)
  assert.equal(overall.supportedRight, 5)
  assert.equal(pairs.overall.supportedRight, 1)
  assert.equal(allLayouts.overall.supportedRight, 1)
  assert.equal(overall.typedRight, 5)
  for (const key of ['typedWrong','typedMissing','typedBroken']) assert.equal(overall[key], 1)
})

test('incomplete or cross-split contrast families fail before the first call', async () => {
  for (const change of [r => r.pop(), r => r.splice(4), r => {r[0].split='train'}]) {
    const h = harness()
    change(h.held)
    await assert.rejects(h.run())
    assert.equal(h.calls.length + h.typed.length, 0)
  }
})
