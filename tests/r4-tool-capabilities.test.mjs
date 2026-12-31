// R4 Tool, `knowledgeBase` & `Reading -> Retrieval <-> Deduction` Capability Suite
// (`tests/r4-tool-capabilities.test.mjs`).
// Tests all 5 general symbolic capabilities inside the unchanged 13-tool `VSA_LLM_OPS` menu
// using 100% fresh synthetic examples (zero evaluation-case copies) and asserts V3 de-lexicalized
// `@wm.*` / `@v*` wire invariants.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu, VSA_LLM_OPS} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {
  emptyReasonState,
  applyReasonAssert,
  solveReasonQuery,
  computeReasonCalc
} from '../src/tools/reasoning.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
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

function assertZeroStrSlotsOnWmAndQuantityWires(wires) {
  for (const w of wires ?? []) {
    if (w?.type?.startsWith('wm.') || w?.type === 'value.quantity') {
      const strSlots = (w.slots ?? []).filter(([, s]) => s?.kind === 'str')
      assert.equal(
        strSlots.length,
        0,
        `De-lexicalization violation on wire ${w.id} (${w.type}): found str slots ${JSON.stringify(strSlots)}`
      )
    }
  }
}

test('R4 Capability 1: Choice-list grounded antonym, derivational antonym, commonsense predicate & multi-turn odd-one-out', async () => {
  const {reader, kb} = await getEnv()
  assert.equal(VSA_LLM_OPS.length, 13, '13-tool menu must remain strictly unchanged')

  // 1a. Multi-turn quoted target + choice-list antonym intersection
  const t0Read = readVisitorMessage('Consider the noun "optimism" in everyday usage.', reader)
  const history1 = [{turn: 0, visitorText: t0Read.text, reading: t0Read.fullReading}]
  const t1Read = readVisitorMessage(
    'Among "fragile", "pessimism", and "wooden", which word is the antonym of "optimism"?',
    reader
  )
  const wmAnt = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: history1,
    partReading: t1Read.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assertZeroStrSlotsOnWmAndQuantityWires(wmAnt.selectableWires)
  assert.equal(wmAnt.conclusions[0]?.answer?.toLowerCase(), 'pessimism')

  // 1b. Derivational `-ful` / `-less` choice-list antonym
  const derivRead = readVisitorMessage(
    'Between "harmless", "salty", and "purple", which option is the opposite of "harmful"?',
    reader
  )
  const wmDeriv = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [],
    partReading: derivRead.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert.equal(wmDeriv.conclusions[0]?.answer?.toLowerCase(), 'harmless')

  // 1c. Multi-turn 4-item odd-one-out from history quoted list
  const listTurn = readVisitorMessage('Here are four words: "sparrow", "falcon", "pelican", and "hammer".', reader)
  const oddTurn = readVisitorMessage('Three belong to the same kind; which one is the odd one out?', reader)
  const wmOdd = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [{turn: 0, visitorText: listTurn.text, reading: listTurn.fullReading}],
    partReading: oddTurn.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert.equal(wmOdd.conclusions[0]?.answer?.toLowerCase(), 'hammer')

  // 1d. Commonsense predicate choice intersection
  const predChoice = await kb.resolveChoiceRelation({
    options: ['pillow', 'scissors', 'cloud'],
    targets: [],
    relationCue: 'commonsense_pred',
    predicateRel: 'used_for',
    predicateObject: 'cutting'
  })
  assert.equal(predChoice?.chosen, 'scissors')
})

test('R4 Capability 2: Graph weighted Dijkstra shortest-path, direct-edge vs reachability, isolated vertex & node degree', async () => {
  const {reader, kb} = await getEnv()

  let rs = emptyReasonState()
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Node 1', object: 'Node 2 with weight 9'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Node 1', object: 'Node 3', prop: 'weight 2'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Node 3', object: 'Node 2', prop: '4'}).reason

  // Weighted shortest path 1 -> 3 -> 2 costs 2 + 4 = 6 (beating direct edge weight 9)
  const qShort = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 1', object: 'Node 2', prop: 'shortest_path'},
    {graphObjective: 'min_weight'}
  )
  assert.equal(qShort.verdict, 'yes')
  assert.equal(qShort.openQuery, true)
  assert.equal(qShort.values[0], '6')

  // Node degree of Node 3 is 2; undeclared Node 99 is 'unknown' (no prefix-matching isolated node invention!),
  // while explicitly declared isolated Node 7 in `declaredNodes` has degree 0 and no path
  const qDeg3 = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 3', object: '', prop: 'degree'},
    {graphObjective: 'neighbor_degree'}
  )
  assert.equal(qDeg3.values[0], '2')

  const qDegUndeclared = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 99', object: '', prop: 'degree'},
    {graphObjective: 'neighbor_degree'}
  )
  assert.equal(qDegUndeclared.verdict, 'unknown')

  const declaredWithIso = ['Node 1', 'Node 2', 'Node 3', 'Node 7']
  const qDegIso = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 7', object: '', prop: 'degree'},
    {graphObjective: 'neighbor_degree', declaredNodes: declaredWithIso}
  )
  assert.equal(qDegIso.values[0], '0')

  const qIsoPath = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 7', object: 'Node 1'},
    {graphObjective: 'reachable_path', declaredNodes: declaredWithIso, closedWorld: true}
  )
  assert.equal(qIsoPath.verdict, 'no')

  // Direct-edge check between Node 3 and an unlinked Node 4 (open world -> unknown; explicit closedWorld / strictRuleWorld -> no) vs transitive reachability
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Node 2', object: 'Node 4', prop: '1'}).reason
  const qDirectOpen = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 3', object: 'Node 4', prop: 'direct_edge'},
    {graphObjective: 'direct_edge'}
  )
  assert.equal(qDirectOpen.verdict, 'unknown')
  const qDirectClosed = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 3', object: 'Node 4', prop: 'direct_edge'},
    {graphObjective: 'direct_edge', closedWorld: true}
  )
  assert.equal(qDirectClosed.verdict, 'no')
  const qReach = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Node 3', object: 'Node 4'},
    {graphObjective: 'reachable_path'}
  )
  assert.equal(qReach.verdict, 'yes')

  // End-to-end Deduction on inline `"edge between"` + `"shortest path"`
  const inlineGraph = readVisitorMessage(
    'There is an edge between node 1 and node 2. There is an edge between node 2 and node 5. How many hops are in the shortest path from node 1 to node 5?',
    reader
  )
  const wmGraph = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    partReading: inlineGraph.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert.equal(wmGraph.conclusions[0]?.answer, '2')
})

test('R4 Capability 3: Unit-rate × duration conversion, fractions, percentages & multi-turn story arithmetic', async () => {
  const {reader, kb} = await getEnv()

  // Direct `computeReasonCalc`: dimensional rate × duration, percentage, and fraction
  const rateCalc = computeReasonCalc('calcop.mul', '$24 an hour', '45 minutes')
  assert.equal(rateCalc.ok, true)
  assert.equal(rateCalc.amount, 18)
  assert.equal(rateCalc.unit, 'dollar')

  const pctCalc = computeReasonCalc('calcop.mul', '25%', '80')
  assert.equal(pctCalc.ok, true)
  assert.equal(pctCalc.amount, 20)

  const fracCalc = computeReasonCalc('calcop.mul', 'a quarter', '64')
  assert.equal(fracCalc.ok, true)
  assert.equal(fracCalc.amount, 16)

  // Multi-turn rate × duration in `buildWorkingMemory`
  const rT0 = readVisitorMessage('Soren charges $24 an hour for tutoring.', reader)
  const rT1 = readVisitorMessage('On Tuesday, he tutored for 45 minutes.', reader)
  const rT2 = readVisitorMessage('How much did he earn?', reader)
  const wmRate = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [
      {turn: 0, visitorText: rT0.text, reading: rT0.fullReading},
      {turn: 1, visitorText: rT1.text, reading: rT1.fullReading}
    ],
    partReading: rT2.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assertZeroStrSlotsOnWmAndQuantityWires(wmRate.selectableWires)
  assert.equal(wmRate.conclusions[0]?.diff, 18)

  // Multi-turn hyphenated capacity + multiplier + fraction of remaining (`90 - (10 + 20) = 60; 1/3 * 60 = 20`)
  const bT0 = readVisitorMessage('Maren opened a 90-page notebook.', reader)
  const bT1 = readVisitorMessage('On Monday she filled 10 pages, and on Tuesday she filled twice as many pages as Monday.', reader)
  const bT2 = readVisitorMessage('If she writes a third of the remaining pages tomorrow, how many pages will she write?', reader)
  const wmBook = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [
      {turn: 0, visitorText: bT0.text, reading: bT0.fullReading},
      {turn: 1, visitorText: bT1.text, reading: bT1.fullReading}
    ],
    partReading: bT2.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert.equal(wmBook.conclusions[0]?.diff, 20)
})

test('R4 Capability 4: 8-direction + clock-face 2D vector spatial algebra & narrative temporal ordering', async () => {
  const {reader, kb} = await getEnv()

  // 4a. Multi-turn 2D vector cancellation with `"object labeled X"`, `"presents upper left to"`, and `"6 o'clock"`
  // K -> M is (-1, +1) [upper-left]; P -> K is (0, -1) [6 o'clock = below]; therefore P -> M is (-1, 0) = 'left'!
  const sp0 = readVisitorMessage('The object labeled K presents upper left to the object labeled M.', reader)
  const sp1 = readVisitorMessage("P is at the 6 o'clock position relative to K.", reader)
  const sp2 = readVisitorMessage('What is the relation of the agent P to the agent M?', reader)
  const wmSpat = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [
      {turn: 0, visitorText: sp0.text, reading: sp0.fullReading},
      {turn: 1, visitorText: sp1.text, reading: sp1.fullReading}
    ],
    partReading: sp2.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assertZeroStrSlotsOnWmAndQuantityWires(wmSpat.selectableWires)
  assert.match(wmSpat.conclusions[0]?.answer ?? '', /\bleft\b/i)

  // 4b. Narrative relative time anchors (`this morning` < `this afternoon`) on `moves_to`
  let rsTime = emptyReasonState()
  rsTime = applyReasonAssert(rsTime, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Rowan', object: 'conservatory', prop: 'this afternoon'}).reason
  rsTime = applyReasonAssert(rsTime, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Rowan', object: 'atrium', prop: 'this morning'}).reason
  const qBefore = solveReasonQuery(rsTime, {op: 'rop.temporal', rel: 'rel.at_loc', subject: 'Rowan', object: 'conservatory', prop: 'before'}, {isWhQuestion: true})
  assert.equal(qBefore.verdict, 'yes')
  assert.equal(qBefore.values[0], 'atrium')

  // 4c. Narrative event sequence ordering with `"after"` subordinator
  const ev0 = readVisitorMessage('Kieran stepped into the rehearsal room. Kieran locked the studio door after he packed his cello.', reader)
  const ev1 = readVisitorMessage(
    'Based on the sequence of events above, is it true that: Kieran packed his cello started before Kieran locked the studio door?',
    reader
  )
  const wmEv = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [{turn: 0, visitorText: ev0.text, reading: ev0.fullReading}],
    partReading: ev1.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert.equal(wmEv.conclusions[0]?.verdict, 'yes')
  assert.match(wmEv.conclusions[0]?.shortAnswer ?? '', /true/i)
})

test('R4 Capability 5: Multi-turn booking sub-slot updates, verb-object kinship + gender propagation & non-personal recall guard', async () => {
  const {config, reader, kb} = await getEnv()

  // 5a. Multi-turn booking slot extraction & revision without clobbering sibling sub-slots
  let stage = 'book-1'
  const bookingPolicy = {
    mode: 'test-scripted',
    begin({workingMemory: wm}) {
      let idx = 0
      const plan =
        stage === 'book-1' || stage === 'book-2'
          ? (wm.preparedFacts ?? []).map(pf => ({
              type: 'tool.session-remember',
              args: {subject: 'party.user', field: 'field.preference', value: pf.id, role: 'arg.none', unit: 'arg.none'}
            }))
          : stage === 'ask-cuisine'
            ? [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.preference', role: 'arg.none'}}]
            : [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: 'arg.none'}}]
      return () => (idx < plan.length ? {call: plan[idx++], stop: false} : {call: null, stop: true})
    }
  }
  const bookSession = createCognitiveSession({policy: bookingPolicy, reader, kb, config})
  await bookSession.send('Looking for Thai food in Cambridge for 2 people at 6:30 pm.')
  stage = 'book-2'
  await bookSession.send('Actually, some Korean type of food at 7:45 pm for four people would be better.')
  stage = 'ask-cuisine'
  const ansCuisine = await bookSession.send('What cuisine did I choose for my dinner booking?')
  assert.match(ansCuisine.replyText, /Korean/)
  stage = 'ask-party'
  const ansParty = await bookSession.send('How many guests is my table booking set for?')
  assert.match(ansParty.replyText, /\b4\b/)

  // 5b. Verb-object/PP kinship + pronominal gender propagation ("of her daughter Selene", "Torin's sister Selene thanked him")
  const k0 = readVisitorMessage('Miriam braided the hair of her daughter Selene.', reader)
  const k1 = readVisitorMessage("Torin's sister Selene thanked him for bringing hot tea.", reader)
  let rsKin = emptyReasonState()
  for (const partR of [k0.parts[0], k1.parts[0]]) {
    const pIn = buildPartInputWires(partR)
    const wmK = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: partR, kb})
    for (const kin of wmK.embeddedKinshipPremises) {
      const sWire = pIn.wires.find(w => w.type === 'vm.value')
      const execRes = await executeSelectedTool(
        {
          type: 'tool.reason-assert',
          args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: sWire.id, object: sWire.id, prop: 'arg.none'}
        },
        {sessionState: createEmptySessionState(), reasonState: rsKin, workingMemory: wmK, kb, inputWires: pIn.wires, reading: partR}
      )
      rsKin = execRes.reasonState
    }
  }
  const qSon = solveReasonQuery(rsKin, {op: 'rop.check', rel: 'rel.has_prop', subject: 'Torin', object: 'Miriam', prop: 'kinship'}, {isWhQuestion: true})
  assert.equal(qSon.verdict, 'yes')
  assert.equal(qSon.values[0], 'son')

  // 5c. Non-personal open-domain recall guard vs genuine untold personal attribute
  const stPersona = {
    ...createEmptySessionState(),
    facts: [
      {id: 'f1', subject: 'user', field: 'work', role: '', value: 'luthier', turn: 0, origin: 'told'},
      {id: 'f2', subject: 'user', field: 'favorite_color', role: '', value: 'indigo', turn: 0, origin: 'told'}
    ]
  }
  const openDomainQ = readVisitorMessage('Where did astronomers film the solar eclipse documentary?', reader).parts[0]
  const outOpen = await executeSelectedTool(
    {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: 'arg.none'}},
    {sessionState: stPersona, reasonState: emptyReasonState(), kb, inputWires: buildPartInputWires(openDomainQ).wires, reading: openDomainQ}
  )
  assert.equal(outOpen.outcome.status, 'miss')
  assert.doesNotMatch(outOpen.outcome.reply, /haven't told me/i)
  assert.doesNotMatch(outOpen.outcome.reply, /luthier|indigo/i)

  const untoldCarQ = readVisitorMessage('Which vehicle do I drive on weekends?', reader).parts[0]
  const outUntoldCar = await executeSelectedTool(
    {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.preference', role: 'arg.none'}},
    {sessionState: stPersona, reasonState: emptyReasonState(), kb, inputWires: buildPartInputWires(untoldCarQ).wires, reading: untoldCarQ}
  )
  assert.equal(outUntoldCar.outcome.status, 'miss')
  assert.match(outUntoldCar.outcome.reply, /You haven't told me your vehicle yet/i)
})
