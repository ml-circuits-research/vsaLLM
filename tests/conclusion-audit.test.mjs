import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {encodeCircuit} from '../src/vsa/encoder.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {createConclusionAudit, observePolicy} from '../scripts/conclusion-audit.mjs'
import {REPO_ROOT, SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'

const config = await compileVsaLlmMenu()
const render = 'tool.reason-render'
const wire = (id, type) => ({id, type, slots: []})
const conclusion = id => wire(id, 'wm.conclusion')
const stop = {stop: true}
const request = verdict => ({call: {type: render, args: {verdict}}})

// Isolated synthetic Decision observations. Nothing here drives a cognitive session.
function sample({answers = [], facts = [], wires = [], events = [], disabled = false}) {
  const workingMemory = {conclusions: answers.map((answer, i) => ({id: 'wm.c' + (i + 1), answer})), facts}
  const model = {config, begin: () => (_enc, meta) => events[meta.stepNumber - 1].decision}
  const observer = observePolicy(model)
  const stepper = observer.policy.begin({partIndex: 0, workingMemory})
  const enc = encodeCircuit(config, [], wires)
  if (disabled) enc.disabledOps = new Set([render])
  const steps = []
  let cursor = 0
  for (const {decision, added, sessionState = {}, outcome, capped} of events) {
    if (added) {
      enc.add(added)
      wires.push(...added)
    }
    assert.equal(stepper(enc, {stepNumber: ++cursor, allVisibleWires: wires, sessionState}), decision)
    if (!capped) steps.push({step: cursor, action: decision.stop ? 'STOP' : (decision.call ?? decision.missingSlot).type, outcome})
  }
  const stopReason = events.at(-1).capped ? 'max-calls-reached' : 'model-stop'
  return observer.finishTurn({partTraces: [{partIndex: 0, steps, stopReason}]})[0]
}

test('Strict answer aliases, wire visibility and Decision references stay local to each part', () => {
  const audit = createConclusionAudit()
  const hidden = sample({answers: ['13', '3 items', 3], wires: [conclusion('wm.c1'), conclusion('wm.c2')], events: [{decision: stop}]})
  const distractor = sample({answers: ['13'], wires: [conclusion('wm.c1')], events: [
    {decision: request('wm.c1'), outcome: {status: 'found', selectedRef: 'wm.c1'}}, {decision: stop}
  ]})
  audit.add([[hidden, distractor]], 'hidden', ['3'])
  assert.equal(audit.finalTurn.overall.producedExact, 1)
  assert.equal(audit.finalTurn.overall.visibleExact, 0)
  assert.equal(audit.finalTurn.overall.selectedExact, 0)

  const earlier = sample({answers: ['other', '  First   VALUE '], wires: [conclusion('wm.c1'), conclusion('wm.c2')], events: [
    {decision: request('@wm.c2'), outcome: {status: 'found', selectedRef: 'wm.c2'}}, {decision: stop}
  ]})
  audit.add([[earlier], [distractor]], 'earlier', ['first value'])
  assert.equal(audit.conversation.byKind.earlier.confirmedExact, 1)
  assert.equal(audit.finalTurn.byKind.earlier.producedExact, 0)
  audit.add([[earlier, distractor]], 'multiple', ['first value'])
  assert.equal(audit.finalTurn.byKind.multiple.confirmedExact, 1)
  assert.equal(audit.finalTurn.byKind.multiple.decisions, 4)
  assert.equal(audit.finalTurn.byKind.multiple.actions.STOP, 2)
  assert.deepEqual(audit.finalTurn.byKind.multiple.actionsWithVisibleExact, {[render]: 1, STOP: 1})
  audit.add([[earlier]], 'noAliases', ['', null])
  assert.equal(audit.conversation.byKind.noAliases.exactEligible, 0)
})

test('Execution changes, rejections, partial calls and capped calls remain distinct from confirmed model selections', () => {
  const run = (event, disabled = false) => {
    const part = sample({answers: ['x', 'y'], wires: [conclusion('wm.c1'), conclusion('wm.c2')], events: [event], disabled})
    const audit = createConclusionAudit()
    audit.add([[part]], 'synthetic', ['y'])
    return audit.finalTurn.overall
  }
  const changed = run({decision: request('wm.c1'), outcome: {status: 'found', selectedRef: 'wm.c2'}})
  assert.equal(changed.visibleExact, 1)
  assert.equal(changed.selectedExact, 0)
  assert.equal(changed.renderReferenceChanges, 1)
  const rejected = run({decision: request('wm.c2'), outcome: {status: 'rejected', selectedRef: 'wm.c2'}})
  assert.equal(rejected.selectedExact, 1)
  assert.equal(rejected.confirmedExact, 0)
  assert.equal(rejected.rejected, 1)
  const capped = run({decision: request('wm.c2'), capped: true})
  assert.equal(capped.capped, 1)
  assert.equal(capped.confirmedExact, 0)
  assert.equal(run({decision: {missingSlot: request('wm.c2').call}, outcome: {status: 'rejected'}}).selectedExact, 0)
  assert.equal(run({decision: stop}, true).visibleExact, 0)
  const mismatched = sample({answers: ['y'], wires: [wire('wm.c1', 'wm.fact')], events: [{decision: stop}]})
  const audit = createConclusionAudit()
  audit.add([[mismatched]], 'wrongType', ['y'])
  assert.equal(audit.finalTurn.overall.visibleExact, 0)
})

test('Only later Decisions see Execution results, including numeric zero. A batch alone is not an answer', () => {
  const part = sample({
    facts: [{id: 'wm.f1', source: 'session.premise'}], wires: [wire('wm.f1', 'wm.fact')],
    events: [
      {decision: {call: {type: 'tool.knowledge-find'}}, sessionState: {reasonState: {premises: [{}]}}},
      {decision: {call: {type: 'tool.knowledge-get'}}, added: [{id: 'b1', type: 'knowledge.batch', slots: [['total', 'atom', '1']]}],
        outcome: {status: 'found', reply: '0.'}},
      {decision: request('v2'), added: [{...wire('v2', 'value.quantity'), payload: {amount: 0}}], outcome: {status: 'found', selectedRef: 'v2'}},
      {decision: stop}
    ]
  })
  assert.equal(part.steps[1].toolResults.size, 0)
  assert.equal(part.steps[2].toolResults.get('v2'), 0)
  const audit = createConclusionAudit()
  audit.add([[part]], 'synthetic', ['0'], reply => reply === '0.')
  const row = audit.finalTurn.overall
  assert.equal(row.activePremises, 1)
  assert.equal(row.visibleSessionPremises, 1)
  assert.equal(row.nonemptyKnowledgeBatch, 1)
  assert.equal(row.producedExact, 0)
  assert.equal(row.selectedExact, 0)
  assert.equal(row.selectedToolResultExact, 1)
  assert.equal(row.toolResultOnlyExact, 1)
  assert.equal(row.rightToolReplyWithoutExactConclusion, 1)
})

test('A query value is distinct from its polarity and from stale sessionState verdicts', () => {
  const sessionState = {reasonState: {verdicts: {'verdict.1': {openQuery: true, verdict: 'yes', values: ['x']}}}}
  const part = sample({events: [
    {decision: {call: {type: 'tool.reason-query'}}, sessionState},
    {decision: stop, added: [wire('verdict.1', 'reason.verdict')], sessionState}
  ]})
  assert.equal(part.steps[0].toolResults.size, 0)
  const audit = createConclusionAudit()
  audit.add([[part]], 'value', ['x'])
  audit.add([[part]], 'polarity', ['yes'])
  assert.equal(audit.finalTurn.byKind.value.toolResultOnlyExact, 1)
  assert.equal(audit.finalTurn.byKind.polarity.toolResultOnlyExact, 0)
})

test('Observation preserves actual vsaLLM calls, outcomes, metrics and replies across synthetic turns', async () => {
  const assets = join(SOPWORLDS_ROOT, 'wireVM-webmeet/models')
  const wasmBytes = readFileSync(join(assets, 'common/assets/kernels.wasm'))
  const reader = await openSyntaxReader(readFileSync(join(assets, 'textVSA/weights/chunker-i8.sc.gz')), {wasm: wasmBytes})
  const raw = readFileSync(join(REPO_ROOT, 'weights/vsallm-runA.zip'))
  const model = await createVsaModel({archiveBytes: raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), wasmBytes, config})
  for (const enableDeduction of [true, false]) {
    const observer = observePolicy(model)
    const create = policy => createCognitiveSession({reader, config, kb: createKnowledgeBase(), policy, enableDeduction})
    const reference = create(model)
    const observed = create(observer.policy)
    for (const text of ['Mira is in Oslo.', 'Mira moves to Riga. Where is Mira now?']) {
      const before = await reference.send(text)
      const after = await observed.send(text)
      const parts = observer.finishTurn(after.exchange)
      assert.ok(parts.length)
      assert.equal(parts.length, before.exchange.partTraces.length)
      assert.equal(before.replyText, after.replyText)
      assert.deepEqual(before.sessionState, after.sessionState)
      for (const key of ['calls', 'outcomes', 'metrics', 'provenance']) {
        assert.deepEqual(before.exchange[key], after.exchange[key])
      }
    }
  }
})
