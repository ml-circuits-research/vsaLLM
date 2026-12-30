// V3 De-Lexicalized Template + Inter-Wire Reference `workingMemory` & Structural Execution Tests (`tests/v3-template-wm.test.mjs`).
// Verifies:
//   1. Zero open-class prose, proper nouns, or raw concrete digits on `@wm.*` and `@v*` VSA wire slots;
//      `@part.meta` (`sentenceAct`) and entity designator (`Node 0`, `Agent 2`, `Room 3`, `Team 1`, `Unit B`) separation from measured quantities.
//   2. Competing candidates (`"Iris"` vs `"Nuc"`, `"Node 1"` vs `"Node 7"`) remain 100% distinguishable via `subjRef`/`objRef` + `qRole`.
//   3. Replacing all concrete names & numbers across structurally identical conversations yields 100% identical de-lexicalized `@wm.*` template attributes.
//   4. Policy-free `fact-reading-40.jsonl` stays >= 38/40 (target 40/40).
//   5. Principled Reading -> Retrieval/Deduction & Execution fixes:
//      - CLUTRR-style embedded NP possessive & appositive kinship,
//      - Conjunctive rule antecedents (`"All green, cold things are red."`, `"If someone is big and furry then they are nice."`),
//      - Review 79 framing & relational-noun resolution in `reason-query` / `reason-assert` with recorded receipts,
//      - Refusal of declarative single-number self-addition (`"$12" + "12"` on `"Weng earns $12 an hour."`),
//      - Clean `render.mjs` parenthetical provenance formatting.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {encodePartForDecision, createCognitiveSession} from '../src/cognitive/loop.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {
  createKnowledgeBase,
  loadCommonsense,
  isEntityDesignator,
  parseEntityDesignator,
  parseQuantityPhrase
} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {get} from '../src/vsa/wires.mjs'
import {scoreFactReadingCases} from '../scripts/check-fact-reading.mjs'
import {generateAndVerifyV3Augmentation} from '../training/gen-vsallm-v3-aug.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const FACT_READING_40_PATH = resolve(
  SOPWORLDS,
  'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/fact-reading-40.jsonl'
)

let envCache = null
async function getEnv() {
  if (envCache) return envCache
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = existsSync(CATALOG_DIR) ? openNodeCatalog(CATALOG_DIR) : null
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  envCache = {config, reader, kb}
  return envCache
}

function makeScriptedPolicy(planFn) {
  return {
    mode: 'vsaLLM',
    untrained: false,
    begin(meta = {}) {
      let idx = 0
      return (enc, stepCtx = {}) => {
        const visible = stepCtx.allVisibleWires ?? meta.inputWires ?? []
        const findLit = text => {
          const low = String(text).toLowerCase()
          const hit = visible.find(w => w.type === 'vm.value' && String(get(w, 'text')).toLowerCase() === low)
          assert(hit, `Expected vm.value wire for "${text}" in [${visible.filter(w => w.type === 'vm.value').map(w => get(w, 'text')).join(', ')}]`)
          return hit.id
        }
        const plan = planFn({meta, stepCtx, visible, findLit})
        if (idx >= plan.length) return {call: null, stop: true}
        return {call: plan[idx++], stop: false}
      }
    }
  }
}

// Project a `@wm.*` or `@v*` wire to its pure de-lexicalized template representation
// (replacing concrete `literal.<handle>` target IDs with `'@matched_chunk'` while keeping `'arg.none'` and public constants intact).
function delexicalizedWireProjection(w) {
  assert(w && Array.isArray(w.slots), 'Expected valid VSA wire')
  const projSlots = w.slots.map(([key, kind, val]) => {
    assert.notEqual(kind, 'str', `De-lexicalized wire ${w.id} (${w.type}) must contain ZERO str() slots, found ${key}=${val}`)
    if (kind === 'ref') {
      const normRef = val.startsWith('literal.') ? '@matched_chunk' : val
      return [key, 'ref', normRef]
    }
    return [key, kind, val]
  })
  return {type: w.type, slots: projSlots}
}

test('V3 Task A.1: Entity designators vs measured quantities, @part.meta sentenceAct, and zero concrete text/digits on @wm.* and @v* wires', async () => {
  const {config, reader, kb} = await getEnv()

  // 1. Entity designators vs measured quantities in `units.mjs`
  for (const desig of ['Node 0', 'node 1', 'Agent 2', 'Room 3', 'Team 1', 'Unit B', 'Station 7']) {
    assert.equal(isEntityDesignator(desig), true, `Expected "${desig}" to be recognized as an entity designator`)
    assert.equal(parseEntityDesignator(desig)?.unitDim, 'designator')
    assert.equal(parseQuantityPhrase(desig), null, `Entity designator "${desig}" must NOT parse as a measured quantity`)
  }
  for (const [qtyText, expectedVal, expectedScale] of [
    ['12 dollars', 12, 'money'],
    ['$12', 12, 'money'],
    ['50 minutes', 50, 'duration'],
    ['14 km', 14, 'length'],
    ['3 apples', 3, 'amount']
  ]) {
    assert.equal(isEntityDesignator(qtyText), false, `Measured quantity "${qtyText}" must NOT be an entity designator`)
    const pq = parseQuantityPhrase(qtyText)
    assert.equal(pq?.value, expectedVal)
    assert.equal(pq?.scale, expectedScale)
  }

  // 2. Reading on `"Node 0 is connected to node 1. Node 0 is connected to node 7."`:
  //    Emits full designator literals (`Node 0`, `node 1`, `node 7`), `sentenceAct=declarative`, `hasDesignator=true`,
  //    and ZERO detached bare-digit literals (`0`, `1`, `7`)!
  const desigRead = readVisitorMessage('Node 0 is connected to node 1. Node 0 is connected to node 7.', reader)
  const part0 = desigRead.parts[0]
  const partInput0 = buildPartInputWires(part0)
  const literalTexts = partInput0.wires.filter(w => w.type === 'vm.value').map(w => get(w, 'text'))
  assert(literalTexts.includes('Node 0'))
  assert(literalTexts.includes('node 1'))
  assert(literalTexts.includes('node 7'))
  for (const rawDigit of ['0', '1', '7']) {
    assert.equal(
      literalTexts.includes(rawDigit),
      false,
      `Detached designator index "${rawDigit}" must NOT be emitted as a standalone numeric literal wire`
    )
  }

  const wmDesig = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: createEmptyHistory(),
    partReading: part0,
    kb
  })
  const partMeta = wmDesig.summaryWires.find(w => w.id === 'part.meta')
  assert(partMeta, 'Expected @part.meta summary wire')
  assert.equal(get(partMeta, 'sentenceAct'), 'declarative')
  assert.equal(get(partMeta, 'hasDesignator'), 'true')

  // Check interrogative & imperative `sentenceAct`
  const qPart = readVisitorMessage('Is there a path between Node 1 and Node 7?', reader).parts[0]
  const qWm = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: qPart, kb})
  assert.equal(get(qWm.summaryWires.find(w => w.id === 'part.meta'), 'sentenceAct'), 'interrogative')

  const impPart = readVisitorMessage('Tell me the arrival time.', reader).parts[0]
  const impWm = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: impPart, kb})
  assert.equal(get(impWm.summaryWires.find(w => w.id === 'part.meta'), 'sentenceAct'), 'imperative')

  // 3. Verify `@v*` (`value.quantity`) and `@wm.*` wires strip 100% of open-class prose & raw digits from VSA slots
  let stage = 'seed'
  let capturedVisible = []
  const policy = makeScriptedPolicy(({findLit, visible}) => {
    capturedVisible = visible
    if (stage === 'seed') {
      return [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findLit('12 people'), role: findLit('Team Iris'), unit: 'arg.none'}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findLit('8'), role: findLit('Team Nuc'), unit: 'arg.none'}}
      ]
    }
    return [
      {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findLit('Iris')}},
      {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: findLit('Nuc')}},
      {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: 'v1', b: 'v2'}},
      {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'v3', focus: 'arg.none'}}
    ]
  })
  const session = createCognitiveSession({policy, reader, kb, config})
  await session.send('Team Iris has 12 people. Team Nuc has 8.')
  stage = 'query'
  const ans = await session.send('How many more people are in Iris than Nuc?')
  assert.equal(ans.replyText, '4 people.')

  const wmAndQuantityWires = capturedVisible.filter(w => w.type?.startsWith('wm.') || w.type === 'value.quantity')
  assert(wmAndQuantityWires.length >= 5, 'Expected selectable @wm.* and @v* wires')
  const forbiddenConcreteTokens = ['iris', 'nuc', '12', '8', '4']
  for (const w of wmAndQuantityWires) {
    for (const [key, kind, val] of w.slots) {
      assert.notEqual(kind, 'str', `Wire ${w.id} (${w.type}) slot ${key} must not be open-class str`)
      if (kind === 'atom') {
        const lowVal = String(val).toLowerCase()
        for (const bad of forbiddenConcreteTokens) {
          assert.notEqual(lowVal, bad, `Wire ${w.id} (${w.type}) leaked concrete atom ${key}=${val}`)
        }
      }
    }
  }
})

test('V3 Task A.2 & A.3: Competing candidates ("Iris" vs "Nuc", "Node 1" vs "Node 7") are 100% distinguishable and structurally invariant across unseen names/numbers', async () => {
  const {config, reader, kb} = await getEnv()

  // Helper to seed a 3-team conversation and inspect Turn 2 workingMemory + VSA encoding
  async function runTeamPairScenario(teamA, countA, teamB, countB, distractorTeam, countD) {
    const seedPolicy = makeScriptedPolicy(({findLit}) => [
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findLit(`${countA} people`), role: findLit(`Team ${teamA}`), unit: 'arg.none'}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findLit(String(countB)), role: findLit(`Team ${teamB}`), unit: 'arg.none'}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: findLit(String(countD)), role: findLit(`Team ${distractorTeam}`), unit: 'arg.none'}}
    ])
    const sess = createCognitiveSession({policy: seedPolicy, reader, kb, config})
    await sess.send(`Team ${teamA} has ${countA} people. Team ${teamB} has ${countB}. Team ${distractorTeam} has ${countD}.`)

    const qText = `How many more people are in ${teamA} than ${teamB}?`
    const qPart = readVisitorMessage(qText, reader).parts[0]
    const wm = await buildWorkingMemory({
      sessionState: sess.getState(),
      history: sess.getHistory(),
      partReading: qPart,
      kb
    })
    const encoded = encodePartForDecision(config, sess.getState(), sess.getHistory(), qPart, wm)
    return {wm, encoded}
  }

  // 1. Disambiguation check on ("Iris" vs "Nuc" + distractor "Pine")
  const scen1 = await runTeamPairScenario('Iris', 12, 'Nuc', 8, 'Pine', 15)
  const factWires1 = scen1.wm.selectableWires.filter(w => w.type === 'wm.fact')
  const irisWire = factWires1.find(w => w.payload?.owner === 'Team Iris')
  const nucWire = factWires1.find(w => w.payload?.owner === 'Team Nuc')
  const pineWire = factWires1.find(w => w.payload?.owner === 'Team Pine')
  assert(irisWire && nucWire && pineWire)

  assert.equal(get(irisWire, 'subjRef'), 'literal.Iris')
  assert.equal(get(irisWire, 'qRole'), 'target_a')
  assert.equal(get(nucWire, 'subjRef'), 'literal.Nuc')
  assert.equal(get(nucWire, 'qRole'), 'target_b')
  assert.equal(get(pineWire, 'subjRef'), 'arg.none')
  assert.equal(get(pineWire, 'qRole'), 'distractor')
  assert.notEqual(get(irisWire, 'subjRef'), get(nucWire, 'subjRef'))

  // Verify their encoded VSA circuit cells in `enc.features` are distinct
  const firstDyn = scen1.encoded.enc.handles.length - scen1.encoded.enc.features.length
  const irisCellIdx = scen1.encoded.enc.handles.indexOf(irisWire.id) - firstDyn
  const nucCellIdx = scen1.encoded.enc.handles.indexOf(nucWire.id) - firstDyn
  assert.notDeepEqual(scen1.encoded.enc.features[irisCellIdx], scen1.encoded.enc.features[nucCellIdx])

  // 2. Structural invariance check: replace ("Iris", 12, "Nuc", 8, "Pine", 15) with ("Orion", 35, "Vega", 19, "Lyra", 42)
  const scen2 = await runTeamPairScenario('Orion', 35, 'Vega', 19, 'Lyra', 42)
  const sortKey = p => JSON.stringify([p.type, p.slots])
  const proj1 = scen1.wm.selectableWires.map(delexicalizedWireProjection).sort((a, b) => sortKey(a).localeCompare(sortKey(b)))
  const proj2 = scen2.wm.selectableWires.map(delexicalizedWireProjection).sort((a, b) => sortKey(a).localeCompare(sortKey(b)))
  assert.deepEqual(proj1, proj2, 'De-lexicalized @wm.* template attributes must be 100% identical across replaced names/numbers')
  assert.deepEqual(scen1.wm.summaryWires, scen2.wm.summaryWires)

  // 3. Disambiguation & structural invariance check on indexed entity designators ("Node 1" vs "Node 7" vs "Station 2" vs "Station 9")
  async function runDesignatorGraphScenario(noun, idx0, idxA, idxB, idxD) {
    const lowNoun = noun.toLowerCase()
    const seedPolicy = makeScriptedPolicy(({findLit}) => [
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(`${noun} ${idx0}`), object: findLit(`${lowNoun} ${idxA}`), prop: 'arg.none'}},
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(`${noun} ${idx0}`), object: findLit(`${lowNoun} ${idxB}`), prop: 'arg.none'}},
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(`${noun} ${idxD}`), object: findLit(`${lowNoun} 99`), prop: 'arg.none'}}
    ])
    const sess = createCognitiveSession({policy: seedPolicy, reader, kb, config})
    await sess.send(`${noun} ${idx0} is connected to ${lowNoun} ${idxA}. ${noun} ${idx0} is connected to ${lowNoun} ${idxB}. ${noun} ${idxD} is connected to ${lowNoun} 99.`)

    const qPart = readVisitorMessage(`Is there a path between ${noun} ${idxA} and ${noun} ${idxB}?`, reader).parts[0]
    const wm = await buildWorkingMemory({
      sessionState: sess.getState(),
      history: sess.getHistory(),
      partReading: qPart,
      kb
    })
    return wm
  }

  const wmNodes = await runDesignatorGraphScenario('Node', 0, 1, 7, 4)
  const nodeFacts = wmNodes.selectableWires.filter(w => w.type === 'wm.fact')
  const edge1 = nodeFacts.find(w => w.payload?.value === 'node 1')
  const edge7 = nodeFacts.find(w => w.payload?.value === 'node 7')
  const edgeDistractor = nodeFacts.find(w => w.payload?.value === 'node 99')
  assert(edge1 && edge7 && edgeDistractor)

  assert.equal(get(edge1, 'objRef'), 'literal.Node_201')
  assert.equal(get(edge1, 'qRole'), 'target_a')
  assert.equal(get(edge1, 'unitDim'), 'designator')
  assert.equal(get(edge7, 'objRef'), 'literal.Node_207')
  assert.equal(get(edge7, 'qRole'), 'target_b')
  assert.equal(get(edge7, 'unitDim'), 'designator')
  assert.equal(get(edgeDistractor, 'subjRef'), 'arg.none')
  assert.equal(get(edgeDistractor, 'objRef'), 'arg.none')
  assert.equal(get(edgeDistractor, 'qRole'), 'distractor')

  const wmStations = await runDesignatorGraphScenario('Station', 4, 2, 9, 6)
  const projNodes = wmNodes.selectableWires.map(delexicalizedWireProjection).sort((a, b) => sortKey(a).localeCompare(sortKey(b)))
  const projStations = wmStations.selectableWires.map(delexicalizedWireProjection).sort((a, b) => sortKey(a).localeCompare(sortKey(b)))
  assert.deepEqual(projNodes, projStations, 'Indexed entity designator graphs must produce identical de-lexicalized @wm.* templates')
})

test('V3 Task A.4: Policy-free fact-reading-40.jsonl stays >= 38 / 40 (95%+)', async () => {
  const {reader, kb} = await getEnv()
  assert(existsSync(FACT_READING_40_PATH), `Missing fact-reading-40.jsonl at ${FACT_READING_40_PATH}`)
  const cases = readFileSync(FACT_READING_40_PATH, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))
  const report = await scoreFactReadingCases(cases, {reader, kb})
  assert(
    report.counts.exact >= 38,
    `Expected >= 38/40 on fact-reading-40.jsonl, got ${report.counts.exact}/40: ${JSON.stringify(report.failures)}`
  )
  assert.equal(report.counts.exact, 40, `Target 40/40 exact on fact-reading-40.jsonl: ${JSON.stringify(report.failures)}`)
})

test('V3 Task B.1: Embedded NP possessive & appositive kinship (CLUTRR style) and conjunctive rule antecedents', async () => {
  const {config, reader, kb} = await getEnv()

  // 1. Embedded NP kinship in Retrieval, Deduction, and Execution (`"<X>'s <kin>, <Y>, asked..."`)
  const kinTurn1 = readVisitorMessage("Ashley's daughter, Lillian, asked her mom to read her a story.", reader).parts[0]
  const wmKin1 = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    partReading: kinTurn1,
    kb
  })
  assert.equal(wmKin1.embeddedKinshipPremises.length, 1)
  assert.equal(wmKin1.embeddedKinshipPremises[0].subject, 'Lillian')
  assert.equal(wmKin1.embeddedKinshipPremises[0].object, 'Ashley')
  assert.equal(wmKin1.embeddedKinshipPremises[0].kinTerm, 'daughter')
  assert(wmKin1.selectableWires.some(w => w.type === 'wm.fact' && get(w, 'semCat') === 'kinship' && get(w, 'isCandidate') === 'true'))

  // Multi-turn CLUTRR story with noisy reversed assert args corrected by Review 79 `resolveReasonAssertFromClause`
  let kinStage = 1
  const kinPolicy = makeScriptedPolicy(({findLit}) => {
    if (kinStage === 1) {
      // Deliberately reversed possessor/appositive order (Ashley, Lillian, daughter) -> Execution normalizes to (Lillian, Ashley, daughter)!
      return [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Ashley'), object: findLit('Lillian'), prop: findLit('daughter')}}
      ]
    }
    if (kinStage === 2) {
      return [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Noah'), object: findLit('Lillian'), prop: findLit('brother')}}
      ]
    }
    return [
      {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: findLit('Noah'), object: findLit('Ashley'), prop: 'arg.none'}},
      {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1', focus: 'arg.none'}}
    ]
  })
  const kinSession = createCognitiveSession({policy: kinPolicy, reader, kb, config})
  const kt1 = await kinSession.send("Ashley's daughter, Lillian, asked her mom to read her a story.")
  assert(kt1.exchange.outcomes[0].resolutions?.length >= 1, 'Expected Review 79 embedded-kinship resolution receipt')
  kinStage = 2
  await kinSession.send('Lillian went shopping with her brother, Noah.')
  kinStage = 3
  const kt3 = await kinSession.send('How is Noah related to Ashley?')
  assert(kt3.replyText.toLowerCase().includes('son'), `Expected Noah to be Ashley's son, got "${kt3.replyText}"`)

  // 2. Conjunctive rule antecedents: `"All green, cold things are red."`
  //    - If Gary is ONLY `cold` (not `green`), `"Gary is red"` MUST stay `unknown` (first antecedent `"green"` NOT dropped!).
  //    - Once Gary is ALSO `green`, `"Gary is red"` becomes `yes`!
  let ruleStage = 'setup-partial'
  const rulePolicy = makeScriptedPolicy(({findLit}) => {
    if (ruleStage === 'setup-partial') {
      // Simulate V1's noisy binding where Decision only bound `subject: "cold things"` on `"All green, cold things are red."`!
      return [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('cold things'), object: findLit('red'), prop: 'arg.none'}}
      ]
    }
    if (ruleStage === 'gary-cold') {
      return [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Gary'), object: findLit('cold'), prop: 'arg.none'}}
      ]
    }
    if (ruleStage === 'gary-green') {
      return [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Gary'), object: findLit('green'), prop: 'arg.none'}}
      ]
    }
    return [
      {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: findLit('Gary'), object: findLit('red'), prop: 'arg.none'}},
      {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1', focus: 'arg.none'}}
    ]
  })
  const ruleSession = createCognitiveSession({policy: rulePolicy, reader, kb, config})
  const rt1 = await ruleSession.send('All green, cold things are red.')
  assert(rt1.exchange.outcomes[0].resolutions?.some(r => r.evidence === 'strong:conjunctive-rule-antecedents'))

  ruleStage = 'gary-cold'
  await ruleSession.send('Gary is cold.')
  ruleStage = 'query'
  const rPartial = await ruleSession.send('Is Gary red?')
  assert.equal(rPartial.exchange.outcomes[0].status, 'miss', 'Single antecedent "cold" without "green" must NOT fire conjunctive rule')

  ruleStage = 'gary-green'
  await ruleSession.send('Gary is green.')
  ruleStage = 'query'
  const rBoth = await ruleSession.send('Is Gary red?')
  assert.equal(rBoth.exchange.outcomes[0].status, 'found')
  assert(rBoth.replyText.startsWith('Yes'), `Expected Yes when both green & cold hold, got "${rBoth.replyText}"`)

  // Also check `If someone is big and furry then they are nice.` inline in workingMemory Deduction
  const condRead = readVisitorMessage('If someone is big and furry then they are nice. Bruno is big. Bruno is furry. Is Bruno nice?', reader).parts[0]
  const wmCond = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: condRead, kb})
  assert.equal(wmCond.conclusions[0]?.verdict, 'yes')
})

test('V3 Task B.2–B.4: Review 79 framing/relational-noun resolution, declarative single-number self-calc refusal, and clean render parentheticals', async () => {
  const {config, reader, kb} = await getEnv()

  // 1. Relational noun `"path"` in `reason-query(connected_to, subject="path")` on `"Is there a path between Granite and Estuary?"`
  let stage = 'edges'
  const graphPolicy = makeScriptedPolicy(({findLit}) => {
    if (stage === 'edges') {
      return [
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Granite'), object: findLit('Harbor'), prop: 'arg.none'}},
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Harbor'), object: findLit('Estuary'), prop: 'arg.none'}}
      ]
    }
    // Deliberately bind noisy `subject: "path"` and `object: "arg.none"` (exact V1 failure mode!)
    return [
      {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: findLit('path'), object: 'arg.none', prop: 'arg.none'}},
      {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'verdict.1', focus: 'arg.none'}}
    ]
  })
  const gSess = createCognitiveSession({policy: graphPolicy, reader, kb, config})
  await gSess.send('Direct cables link Granite to Harbor. Direct cables link Harbor to Estuary.')
  stage = 'ask-path'
  const gAns = await gSess.send('Is there a path between Granite and Estuary?')
  assert(gAns.replyText.startsWith('Yes'), `Expected Yes on Granite -> Harbor -> Estuary path, got "${gAns.replyText}"`)
  assert(gAns.replyText.includes('Granite') && gAns.replyText.includes('Estuary'))
  assert.equal(
    /\)\s*\(/.test(gAns.replyText),
    false,
    `render.mjs must merge parentheticals cleanly without stacked "(...) (...)": "${gAns.replyText}"`
  )
  assert.equal(
    /\.\s*\(/.test(gAns.replyText),
    false,
    `render.mjs must never leave a stray period before trailing parenthetical: "${gAns.replyText}"`
  )
  const qReceipt = gAns.exchange.outcomes[0]
  assert.equal(qReceipt.originalHints?.subject, 'path')
  assert(qReceipt.resolutions?.some(r => r.slot === 'subject' && r.to === 'Granite'))
  assert(qReceipt.resolutions?.some(r => r.slot === 'object' && r.to === 'Estuary'))

  // 2. Meta-framing `"Based only on those facts and rules, is it true, false, or unknown that: Gary is red."`
  //    with noisy `subject: "facts"` (exact V1 failure mode!) + negated claim `"...that: Gary is not red."`
  let fStage = 'facts'
  const framePolicy = makeScriptedPolicy(({findLit}) => {
    if (fStage === 'facts') {
      return [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('green'), object: findLit('red'), prop: findLit('cold')}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Gary'), object: findLit('green'), prop: 'arg.none'}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit('Gary'), object: findLit('cold'), prop: 'arg.none'}}
      ]
    }
    return [
      {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: findLit('facts'), object: findLit('rules'), prop: 'arg.none'}},
      {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1', focus: 'arg.none'}}
    ]
  })
  const fSess = createCognitiveSession({policy: framePolicy, reader, kb, config})
  await fSess.send('All green, cold things are red. Gary is green. Gary is cold.')

  fStage = 'ask-pos'
  const posFrame = await fSess.send('Based only on those facts and rules, is it true, false, or unknown that: Gary is red.')
  assert(posFrame.replyText.startsWith('Yes'), `Expected Yes on positive framed claim, got "${posFrame.replyText}"`)
  assert.equal(posFrame.exchange.outcomes[0].originalHints?.subject, 'facts')
  assert(posFrame.exchange.outcomes[0].resolutions?.some(r => r.slot === 'subject' && r.to === 'Gary'))
  assert(posFrame.exchange.outcomes[0].resolutions?.some(r => r.slot === 'object' && r.to === 'red'))

  fStage = 'ask-neg'
  const negFrame = await fSess.send('Based only on those facts and rules, is it true, false, or unknown that: Gary is not red.')
  assert(negFrame.replyText.startsWith('No'), `Expected No on false negated framed claim, got "${negFrame.replyText}"`)

  // 3. Prevent declarative single-number self-addition (`"Weng earns $12 an hour for babysitting."`)
  const wengRead = readVisitorMessage('Weng earns $12 an hour for babysitting.', reader).parts[0]
  const wengInput = buildPartInputWires(wengRead)
  const dollarWire = wengInput.wires.find(w => w.type === 'vm.value' && get(w, 'text').includes('$') && get(w, 'text').includes('12'))
  const bare12Wire = wengInput.wires.find(w => w.type === 'vm.value' && get(w, 'text') === '12')
  assert(dollarWire && bare12Wire)

  const badSelfAdd = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.add', a: dollarWire.id, b: bare12Wire.id}},
    {
      stepNumber: 1,
      sessionState: createEmptySessionState(),
      inputWires: wengInput.wires,
      reading: wengRead,
      kb
    }
  )
  assert.equal(badSelfAdd.outcome.status, 'rejected')
  assert.equal(badSelfAdd.outcome.reason, 'single-mention-self-calc-rejected')

  // Genuine two-mention question `"What is 12 plus 12?"` MUST still succeed!
  const twoTwelveRead = readVisitorMessage('What is 12 plus 12?', reader).parts[0]
  const twoTwelveInput = buildPartInputWires(twoTwelveRead)
  const lit12 = twoTwelveInput.wires.find(w => w.type === 'vm.value' && get(w, 'text') === '12')
  const validTwoTwelve = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.add', a: lit12.id, b: lit12.id}},
    {
      stepNumber: 1,
      sessionState: createEmptySessionState(),
      inputWires: twoTwelveInput.wires,
      reading: twoTwelveRead,
      kb
    }
  )
  assert.equal(validTwoTwelve.outcome.status, 'found')
  assert.equal(validTwoTwelve.outcome.reply, '24.')

  // Explicit doubling request `"What is 12 doubled?"` MUST also succeed!
  const doubleRead = readVisitorMessage('What is 12 doubled?', reader).parts[0]
  const doubleInput = buildPartInputWires(doubleRead)
  const dLit12 = doubleInput.wires.find(w => w.type === 'vm.value' && get(w, 'text') === '12')
  const validDouble = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.add', a: dLit12.id, b: dLit12.id}},
    {
      stepNumber: 1,
      sessionState: createEmptySessionState(),
      inputWires: doubleInput.wires,
      reading: doubleRead,
      kb
    }
  )
  assert.equal(validDouble.outcome.status, 'found')
  assert.equal(validDouble.outcome.reply, '24.')
})

test('V3 Task C: gen-vsallm-v3-aug.mjs produces oracle-verified conversations across all 6 slices with 0 5-word overlaps', async () => {
  const rep = await generateAndVerifyV3Augmentation({perSlice: 5, outPath: null})
  assert.equal(rep.totalConversations, 30)
  assert.equal(rep.overlaps.vsallmDev5WordOverlaps, 0)
  assert.equal(rep.overlaps.independentEverydayVal5WordOverlaps, 0)
  assert.equal(rep.overlaps.allBenchmarkCases5WordOverlaps, 0)
  assert(rep.forbiddenFiveGramsIndexed.vsallmDev > 1000)
})

