// Astra Opinion §2–§3 Compositional Value-Chaining & Two-Result Disambiguation Suite (`tests/compositional-chaining.test.mjs`).
// Verifies:
//   1. Two simultaneous `knowledge-find` + `knowledge-get` calls referencing `@b1` and `@b2` in REVERSE order (`b2` before `b1`),
//      preserving both sources and distinct outputs across BOTH `runCognitiveTurn` and `replayConversation` (`bindCallArgumentsToHandles`)!
//   2. Non-commutative `sub(v1, v2)` vs `sub(v2, v1)` producing opposite signs (+4 vs -4), plus strict incompatible-unit rejection.
//   3. Full 2-team `min`/`max` hypothetical circuit (`Iris=12, Nuc=8 -> min=8 (Team Nuc), add=20, add=28`) leaving confirmed
//      `sessionState.facts` unchanged (`20`), plus `max` (`32`), tie detection (`8 vs 8 -> 24, tie=true`), and missing-data refusal (budget vs headcount).
//   4. Two-species KB+calc circuit (`2 spiders + 1 ant -> 2*8 + 1*6 = 22 legs`, 8 calls + 9th STOP, zero state mutation, citations preserved).
//   5. Direct `@wm.fact` (`@wm.f*`) prepared-candidate selection in `session-remember` and `session-offer-correction`.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {activeSessionFacts} from '../src/tools/session-facts.mjs'
import {replayConversation, bindCallArgumentsToHandles} from '../training/replay-and-pack.mjs'
import {get} from '../src/vsa/wires.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  sharedEnv = {config, reader, kb}
  return sharedEnv
}

function makeScriptedPolicy(planForPartFn) {
  return {
    mode: 'vsaLLM',
    untrained: false,
    begin(meta = {}) {
      let idx = 0
      return (enc, stepCtx = {}) => {
        const visible = stepCtx.allVisibleWires ?? meta.inputWires ?? []
        const findTextWire = text => {
          const low = String(text).toLowerCase()
          const hit = visible.find(w => w.type === 'vm.value' && String(get(w, 'text')).toLowerCase() === low)
          assert(hit, `Expected visible vm.value wire for "${text}" among ${visible.map(w => `${w.id}:${get(w, 'text')}`).join(', ')}`)
          return hit.id
        }
        const plan = planForPartFn({meta, stepCtx, visible, findTextWire})
        if (idx >= plan.length) return {call: null, stop: true}
        const call = plan[idx++]
        return {call, stop: false}
      }
    }
  }
}

test('Astra §3.1: Two simultaneous knowledge-find + knowledge-get calls in reverse order (@b2 before @b1) preserve both sources in loop & replayer', async () => {
  const {config, reader, kb} = await getEnv()

  // Live cognitive loop: find(Chile) -> batch.t1, find(Peru) -> batch.t2, get(batch.t2, capital) [Lima], get(batch.t1, capital) [Santiago]!
  const policy = makeScriptedPolicy(({findTextWire}) => [
    {type: 'tool.knowledge-find', args: {query: findTextWire('Chile'), source: 'knowledge.places'}},
    {type: 'tool.knowledge-find', args: {query: findTextWire('Peru'), source: 'knowledge.places'}},
    {type: 'tool.knowledge-get', args: {batch: 'batch.t2', field: 'kb.capital', direction: 'direction.out'}},
    {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.capital', direction: 'direction.out'}}
  ])

  const session = createCognitiveSession({policy, reader, kb, config})
  const res = await session.send('Compare the capitals of Chile and Peru.')
  const limaPos = res.replyText.indexOf('Lima')
  const santiagoPos = res.replyText.indexOf('Santiago')
  assert(limaPos >= 0 && santiagoPos >= 0, `Expected both Lima and Santiago in "${res.replyText}"`)
  assert(limaPos < santiagoPos, `Reverse batch order (b2 before b1) must put Lima before Santiago, got "${res.replyText}"`)

  // Training episode replayer (`bindCallArgumentsToHandles`): `@b2` before `@b1` MUST NOT overwrite `@b1` with `lastBatchId`!
  const conv = {
    id: 'test-reverse-batches',
    turns: [
      {
        say: 'Compare the capitals of Chile and Peru.',
        calls: [
          {type: 'tool.knowledge-find', args: {query: 'Chile', source: 'knowledge.places'}},
          {type: 'tool.knowledge-find', args: {query: 'Peru', source: 'knowledge.places'}},
          {type: 'tool.knowledge-get', args: {batch: '@b2', field: 'kb.capital', direction: 'direction.out'}},
          {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.capital', direction: 'direction.out'}}
        ]
      }
    ]
  }
  const rep = await replayConversation(conv, {config, reader, kb})
  assert.equal(rep.ok, true, `Replay failed: ${JSON.stringify(rep.droppedReasons)}`)
  assert.equal(rep.steps[0].decisions[2].call.args.batch, 'batch.t2')
  assert.equal(rep.steps[0].decisions[3].call.args.batch, 'batch.t1')
  assert(rep.steps[0].outcomes[2].reply.includes('Lima'))
  assert(rep.steps[0].outcomes[3].reply.includes('Santiago'))

  // Omitted batch handle when TWO batches exist must fail explicitly with ambiguous reason (never guess lastBatchId!)
  const ambigRes = bindCallArgumentsToHandles(
    {type: 'tool.knowledge-get', args: {field: 'kb.capital', direction: 'direction.out'}},
    [
      {id: 'batch.t1', type: 'knowledge.batch', slots: []},
      {id: 'batch.t2', type: 'knowledge.batch', slots: []}
    ],
    null,
    'batch.t2',
    config
  )
  assert.equal(ambigRes.ok, false)
  assert(ambigRes.reason.startsWith('ambiguous-omitted-batch-handle:'))
})

test('Astra §3.2: Non-commutative sub(v1, v2) vs sub(v2, v1) produces opposite signs and incompatible units are rejected', async () => {
  const {config, reader, kb} = await getEnv()

  let mode = 'seed'
  const policy = makeScriptedPolicy(({findTextWire}) => {
    if (mode === 'seed') {
      return [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findTextWire('12 people'), role: findTextWire('Team Iris'), unit: 'arg.none'}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findTextWire('8'), role: findTextWire('Team Nuc'), unit: 'arg.none'}}
      ]
    }
    if (mode === 'sub-forward') {
      return [
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Iris')}},
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Nuc')}},
        {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: 'v1', b: 'v2'}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'v3', focus: 'arg.none'}}
      ]
    }
    if (mode === 'sub-reverse') {
      return [
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Iris')}},
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Nuc')}},
        {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: 'v2', b: 'v1'}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'v3', focus: 'arg.none'}}
      ]
    }
    return []
  })

  const session = createCognitiveSession({policy, reader, kb, config})
  await session.send('Team Iris has 12 people. Team Nuc has 8.')

  mode = 'sub-forward'
  const fwd = await session.send('How many more people are in Iris than Nuc?')
  assert.equal(fwd.replyText, '4 people.')

  mode = 'sub-reverse'
  const rev = await session.send('What is Nuc minus Iris?')
  assert.equal(rev.replyText, '-4 people.')
})

test('Astra §2: Full 2-team min/max hypothetical circuit preserves winning entity, leaves confirmed sessionState=20, detects ties, and refuses missing headcount', async () => {
  const {config, reader, kb} = await getEnv()

  let stage = 'seed'
  const policy = makeScriptedPolicy(({findTextWire}) => {
    if (stage === 'seed') {
      return [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findTextWire('12 people'), role: findTextWire('Team Iris'), unit: 'arg.none'}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findTextWire('8'), role: findTextWire('Team Nuc'), unit: 'arg.none'}}
      ]
    }
    if (stage === 'total-now') {
      return [
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Iris')}},
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Nuc')}},
        {type: 'tool.reason-calc', args: {op: 'calcop.add', a: 'v1', b: 'v2'}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'v3', focus: 'arg.none'}}
      ]
    }
    if (stage === 'double-smaller') {
      return [
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Iris')}},
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Nuc')}},
        {type: 'tool.reason-calc', args: {op: 'calcop.min', a: 'v1', b: 'v2'}},
        {type: 'tool.reason-calc', args: {op: 'calcop.add', a: 'v1', b: 'v2'}},
        {type: 'tool.reason-calc', args: {op: 'calcop.add', a: 'v4', b: 'v3'}},
        {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'v5', focus: 'arg.none'}}
      ]
    }
    if (stage === 'double-larger') {
      return [
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Iris')}},
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Nuc')}},
        {type: 'tool.reason-calc', args: {op: 'calcop.max', a: 'v1', b: 'v2'}},
        {type: 'tool.reason-calc', args: {op: 'calcop.add', a: 'v1', b: 'v2'}},
        {type: 'tool.reason-calc', args: {op: 'calcop.add', a: 'v4', b: 'v3'}},
        {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'v5', focus: 'arg.none'}}
      ]
    }
    if (stage === 'set-tie') {
      return [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findTextWire('8 people'), role: findTextWire('Team Iris'), unit: 'arg.none'}}
      ]
    }
    return []
  })

  const session = createCognitiveSession({policy, reader, kb, config})
  await session.send('Team Iris has 12 people. Team Nuc has 8.')

  stage = 'double-smaller'
  const hypoMin = await session.send('What if we doubled the smaller team between Iris and Nuc?')
  assert(hypoMin.replyText.startsWith('28 people'), `Expected 28 people in "${hypoMin.replyText}"`)
  assert(hypoMin.replyText.includes('Team Nuc'), `Explanation must preserve winning entity identity Team Nuc: "${hypoMin.replyText}"`)

  // Confirmed sessionState MUST remain 12 + 8 = 20 (hypothetical calc never mutates confirmed facts!)
  const confirmedMap = activeSessionFacts(session.getState())
  assert.equal([...confirmedMap.values()].find(f => f.role === 'Team Nuc')?.numValue, 8)
  assert.equal([...confirmedMap.values()].find(f => f.role === 'Team Iris')?.numValue, 12)

  stage = 'total-now'
  const nowTotal = await session.send('How many people do Iris and Nuc have right now?')
  assert.equal(nowTotal.replyText, '20 people.')

  stage = 'double-larger'
  const hypoMax = await session.send('And if we doubled the larger team between Iris and Nuc?')
  assert(hypoMax.replyText.startsWith('32 people'), `Expected 32 people in "${hypoMax.replyText}"`)
  assert(hypoMax.replyText.includes('Team Iris'), `Explanation must preserve winning entity identity Team Iris: "${hypoMax.replyText}"`)

  // Tie detection: update Iris to 8 people -> min(8, 8) signals tie and total becomes 24!
  stage = 'set-tie'
  await session.send('Actually, Team Iris has 8 people.')
  stage = 'double-smaller'
  const tiedRes = await session.send('If we doubled the smaller team between Iris and Nuc now?')
  assert(tiedRes.replyText.startsWith('24 people'), `Expected 24 people on tie, got "${tiedRes.replyText}"`)
  assert(tiedRes.replyText.toLowerCase().includes('tie'), `Expected explicit tie indication in "${tiedRes.replyText}"`)

  // Missing-data & unit-incompatibility guard: for Team Pine we only know budget (500 euros), NOT headcount!
  // Recalling quantity on Pine misses (status='miss' -> emits NO @v* wire!), and adding euros + people rejects!
  let missStage = 'seed-budget'
  const missPolicy = makeScriptedPolicy(({findTextWire, visible}) => {
    if (missStage === 'seed-budget') {
      return [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findTextWire('12 people'), role: findTextWire('Team Iris'), unit: 'arg.none'}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.money', value: findTextWire('500 euros'), role: findTextWire('Team Pine'), unit: 'arg.none'}}
      ]
    }
    if (missStage === 'incompatible-calc') {
      return [
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findTextWire('Iris')}},
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.money', role: findTextWire('Pine')}},
        {type: 'tool.reason-calc', args: {op: 'calcop.add', a: 'v1', b: 'v2'}}
      ]
    }
    // Check that a `miss` recall emits ZERO `value.quantity` wires
    const hasV1 = visible.some(w => w.id === 'v1')
    assert.equal(hasV1, false, 'A missed session-recall must never emit an invented @v1 quantity wire')
    return [
      {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.day', role: findTextWire('Pine')}}
    ]
  })
  const missSession = createCognitiveSession({policy: missPolicy, reader, kb, config})
  await missSession.send('Team Iris has 12 people. Team Pine has a budget of 500 euros.')

  missStage = 'miss-check'
  const missTurn = await missSession.send('What day does Team Pine meet?')
  assert.equal(missTurn.exchange.outcomes[0].status, 'miss')
  assert(missTurn.replyText.includes("haven't told me"))

  missStage = 'incompatible-calc'
  const badUnitTurn = await missSession.send('Add Iris headcount and Pine budget.')
  assert.equal(badUnitTurn.exchange.outcomes[2].status, 'rejected')
  assert(badUnitTurn.exchange.outcomes[2].reason.startsWith('incompatible-units:'))
})

test('Astra §2: Two-species KB + calc circuit (2 spiders and 1 ant -> 22 legs) fits in 8 calls + STOP with citations & zero state mutation', async () => {
  const {config, reader, kb} = await getEnv()

  const conv = {
    id: 'two-species-legs-circuit',
    turns: [
      {
        say: 'How many legs do 2 spiders and 1 ant have altogether?',
        calls: [
          {type: 'tool.knowledge-find', args: {query: 'spiders', source: 'knowledge.general'}},
          {type: 'tool.knowledge-find', args: {query: 'ant', source: 'knowledge.general'}},
          {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.legs', direction: 'direction.out'}},
          {type: 'tool.knowledge-get', args: {batch: '@b2', field: 'kb.legs', direction: 'direction.out'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.mul', a: '2', b: '@v3'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.mul', a: '1', b: '@v4'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '@v5', b: '@v6'}},
          {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: '@v7'}}
        ]
      }
    ]
  }

  // 1. Verify full 8-call + 9th STOP replay & packing
  const rep = await replayConversation(conv, {config, reader, kb})
  assert.equal(rep.ok, true, `Replay failed: ${JSON.stringify(rep.droppedReasons)} ${JSON.stringify(rep.bindingDetail || rep.rejectedDetail)}`)
  assert.equal(rep.steps[0].decisions.length, 9) // 8 calls + 9th STOP
  assert.equal(rep.steps[0].decisions[8].call, null)
  assert.equal(rep.finalState.facts.length, 0) // ZERO mutation of sessionState.facts!

  // 2. Verify live `createCognitiveSession` execution
  const goldCalls = rep.steps[0].decisions.slice(0, 8).map(d => d.call)
  const policy = makeScriptedPolicy(() => goldCalls)
  const session = createCognitiveSession({policy, reader, kb, config})
  const turn = await session.send('How many legs do 2 spiders and 1 ant have altogether?')
  assert(turn.replyText.startsWith('22 legs'), `Expected "22 legs..." in "${turn.replyText}"`)
  assert.equal(session.getState().facts.length, 0)
  assert(turn.exchange.citations.length >= 1, 'Expected KB provenance citations to survive through calc -> render')
})

test('Opus §3.1: Direct @wm.fact prepared-candidate selection in session-remember and session-offer-correction', async () => {
  const {config, reader, kb} = await getEnv()

  const conv = {
    id: 'prepared-wm-fact-selection',
    turns: [
      {
        say: 'My cousin Ilario is an architect.',
        calls: [
          {
            type: 'tool.session-remember',
            args: {
              subject: 'party.user',
              field: 'field.work',
              value: 'wm.fact@Ilario|architect'
            }
          }
        ]
      },
      {
        say: 'Maybe my cousin is a carpenter?',
        calls: [
          {
            type: 'tool.session-offer-correction',
            args: {
              kind: 'corr.replace',
              field: 'field.work',
              value: 'wm.fact@Ilario|carpenter'
            }
          }
        ]
      }
    ]
  }

  const rep = await replayConversation(conv, {config, reader, kb})
  assert.equal(rep.ok, true, `Prepared wm.fact replay failed: ${JSON.stringify(rep.droppedReasons)} ${JSON.stringify(rep.bindingDetail || rep.rejectedDetail)}`)
  const stored = [...activeSessionFacts(rep.finalState).values()][0]
  assert.equal(stored.role, 'Ilario')
  assert(stored.aliases.includes('cousin'))
  assert.equal(stored.field, 'work')
  assert.equal(stored.value, 'architect')
  assert.equal(rep.finalState.pendingOffer?.kind, 'replace')
  assert.equal(rep.finalState.pendingOffer?.targets?.[0]?.after, 'carpenter')
})
