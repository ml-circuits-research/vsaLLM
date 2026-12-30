// Stage 2 (Commit 2A) Test Suite: Pure Typed-Atom Replaceable `Deduction` Strategy + Zero-Dependency Datalog Engine
// (`tests/stage2-datalog.test.mjs` — `Opus §3.1, §3.3, §3.6, §3.7, §4` & `Astra §5`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {
  createDeductionEngine,
  legacyStrategy,
  getActiveDeductionEngine,
  setActiveDeductionEngine
} from '../src/cognitive/deduction-strategy.mjs'
import {datalogStrategy} from '../src/cognitive/datalog-strategy.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {applyReasonAssert, solveReasonQuery, emptyReasonState} from '../src/tools/reasoning.mjs'
import {executeReasonRender} from '../src/tools/render.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const ROOT = resolve(import.meta.dirname, '..')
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

test('Commit 2A (1): Pure typed-atom boundary enforcement, <= 450-line budget & Replaceability Parity Test (`Opus §4`)', () => {
  const datalogLines = readFileSync(resolve(ROOT, 'src/cognitive/datalog-strategy.mjs'), 'utf8').split('\n').length
  assert(datalogLines <= 450, `Expected datalog-strategy.mjs <= 450 lines, got ${datalogLines}`)

  const legacyEngine = createDeductionEngine(legacyStrategy)
  const datalogEngine = createDeductionEngine(datalogStrategy)

  // Boundary purity: passing `kb` or `partProjection` must throw immediately in BOTH engines
  assert.throws(() => datalogEngine.deriveConclusions({facts: [], rules: [], kb: {}}), /Deduction boundary violation/)
  assert.throws(() => datalogEngine.deriveConclusions({facts: [], rules: [], partProjection: {}}), /Deduction boundary violation/)
  assert.throws(() => legacyEngine.deriveConclusions({facts: [], rules: [], kb: {}}), /Deduction boundary violation/)

  // 1. Shared baseline fixtures: `legacyStrategy` and `datalogStrategy` must agree 100% (`4/4`)
  const baselineFixtures = [
    {
      name: 'unary_barbara_yes',
      input: {
        facts: [{id: 'f1', pred: 'is_a', args: ['zorla', 'frib'], displayArgs: ['Zorla', 'frib'], negated: false, origin: 'said'}],
        rules: [
          {id: 'r1', kind: 'universal', body: [{pred: 'is_a', args: ['?X', 'frib'], negated: false}], head: {pred: 'is_a', args: ['?X', 'stell'], negated: false}},
          {id: 'r2', kind: 'universal', body: [{pred: 'is_a', args: ['?X', 'stell'], negated: false}], head: {pred: 'has_prop', args: ['?X', 'luminous'], negated: false}}
        ],
        query: {pred: 'has_prop', args: ['zorla', 'luminous']}
      },
      expectTruth: 'true',
      expectUnknown: false
    },
    {
      name: 'unary_direct_disjoint_no',
      input: {
        facts: [{id: 'f1', pred: 'is_a', args: ['zorla', 'frib'], negated: false, origin: 'said'}],
        rules: [
          {id: 'r1', kind: 'universal', body: [{pred: 'is_a', args: ['?X', 'frib'], negated: false}], head: {pred: 'is_a', args: ['?X', 'stell'], negated: false}},
          {id: 'r2', kind: 'disjoint', quantifier: 'no', body: [{pred: 'is_a', args: ['?X', 'stell'], negated: false}], head: {pred: 'is_a', args: ['?X', 'wump'], negated: true}}
        ],
        query: {pred: 'is_a', args: ['zorla', 'wump']}
      },
      expectTruth: 'false',
      expectUnknown: false
    },
    {
      name: 'open_wh_value',
      input: {
        facts: [{id: 'f1', pred: 'is_a', args: ['zorla', 'frib'], displayArgs: ['Zorla', 'frib'], negated: false, origin: 'said'}],
        rules: [{id: 'r1', kind: 'universal', body: [{pred: 'is_a', args: ['?X', 'frib'], negated: false}], head: {pred: 'has_prop', args: ['?X', 'cobalt'], negated: false}}],
        query: {pred: 'has_prop', args: ['zorla', '?Y'], openVarIndex: 1}
      },
      expectTruth: 'true',
      expectValue: 'cobalt',
      expectUnknown: false
    },
    {
      name: 'open_world_unknown',
      input: {
        facts: [{id: 'f1', pred: 'is_a', args: ['zorla', 'frib'], negated: false, origin: 'said'}],
        rules: [{id: 'r1', kind: 'universal', body: [{pred: 'is_a', args: ['?X', 'frib'], negated: false}], head: {pred: 'is_a', args: ['?X', 'stell'], negated: false}}],
        query: {pred: 'is_a', args: ['zorla', 'plonk']}
      },
      expectTruth: null,
      expectUnknown: true
    }
  ]

  for (const fx of baselineFixtures) {
    const lOut = legacyEngine.deriveConclusions(fx.input)
    const dOut = datalogEngine.deriveConclusions(fx.input)
    assert.equal(lOut.unknown, fx.expectUnknown, `legacy unknown mismatch on ${fx.name}`)
    assert.equal(dOut.unknown, fx.expectUnknown, `datalog unknown mismatch on ${fx.name}`)
    assert.equal(lOut.conclusions[0]?.truth ?? null, fx.expectTruth)
    assert.equal(dOut.conclusions[0]?.truth ?? null, fx.expectTruth)
    if (fx.expectValue) {
      assert.equal(lOut.conclusions[0]?.value, fx.expectValue)
      assert.equal(dOut.conclusions[0]?.value, fx.expectValue)
    }
  }

  // 2. Stage-2 Datalog capability delta fixtures (`legacy` vs `datalog` on identical typed atoms)
  // (a) Contrapositive Modus Tollens: Every wump is a stell + No frib is a stell + Zorla is a frib -> Zorla is NOT a wump
  const contraInput = {
    facts: [{id: 'f1', pred: 'is_a', args: ['zorla', 'frib'], negated: false, origin: 'said'}],
    rules: [
      {id: 'r1', kind: 'universal', body: [{pred: 'is_a', args: ['?X', 'wump'], negated: false}], head: {pred: 'is_a', args: ['?X', 'stell'], negated: false}},
      {id: 'r2', kind: 'disjoint', quantifier: 'no', body: [{pred: 'is_a', args: ['?X', 'frib'], negated: false}], head: {pred: 'is_a', args: ['?X', 'stell'], negated: true}}
    ],
    query: {pred: 'is_a', args: ['zorla', 'wump']}
  }
  assert.equal(legacyEngine.deriveConclusions(contraInput).unknown, true)
  assert.equal(datalogEngine.deriveConclusions(contraInput).conclusions[0]?.truth, 'false')

  // (b) Binary relational Horn join: Every cat that chases a mouse sees a dog
  const binaryHornInput = {
    facts: [
      {id: 'f1', pred: 'is_a', args: ['tom', 'cat'], negated: false, origin: 'said'},
      {id: 'f2', pred: 'chase', args: ['tom', 'jerry'], negated: false, origin: 'said'},
      {id: 'f3', pred: 'is_a', args: ['jerry', 'mouse'], negated: false, origin: 'said'}
    ],
    rules: [{
      id: 'r_horn',
      kind: 'binary_horn',
      body: [
        {pred: 'is_a', args: ['?X', 'cat'], negated: false},
        {pred: 'chase', args: ['?X', '?Y'], negated: false},
        {pred: 'is_a', args: ['?Y', 'mouse'], negated: false}
      ],
      head: {pred: 'see', args: ['?X', '?W'], negated: false, existentialClass: 'dog'}
    }],
    query: {pred: 'see', args: ['tom', 'dog'], qualifiers: {existentialObject: true}}
  }
  assert.equal(legacyEngine.deriveConclusions(binaryHornInput).unknown, true)
  assert.equal(datalogEngine.deriveConclusions(binaryHornInput).conclusions[0]?.truth, 'true')
  assert.equal(
    datalogEngine.deriveConclusions({...binaryHornInput, query: {pred: 'see', args: ['tom', 'dog']}}).unknown,
    true,
    'Without existentialObject qualifier (e.g. named entity lookup), class witness substitution must not fire'
  )

  // (c) Unqualified indirect connectivity -> Datalog separates open-world `connected_to` (`unknown`) vs `closedWorld: true` (`false`) from `reachable` (`true`) with `two_readings` doubt (`Astra §2, §3`)
  const twoReadingsInput = {
    facts: [
      {id: 'e1', pred: 'connected_to', args: ['kessel', 'dorsk'], displayArgs: ['Kessel', 'Dorsk'], negated: false, origin: 'said'},
      {id: 'e2', pred: 'connected_to', args: ['dorsk', 'ostrow'], displayArgs: ['Dorsk', 'Ostrow'], negated: false, origin: 'said'}
    ],
    rules: [],
    query: {pred: 'connected_to', args: ['kessel', 'ostrow'], displayArgs: ['Kessel', 'Ostrow']}
  }
  const legGraph = legacyEngine.deriveConclusions(twoReadingsInput)
  const dlGraph = datalogEngine.deriveConclusions(twoReadingsInput)
  const dlGraphClosed = datalogEngine.deriveConclusions({...twoReadingsInput, options: {closedWorld: true}})
  assert.equal(legGraph.doubts.length, 0)
  assert.equal(dlGraph.conclusions.length, 2)
  assert.equal(dlGraph.doubts[0]?.kind, 'two_readings')
  assert.equal(dlGraph.doubts[0]?.directTruth, 'unknown', 'Open-world unstated direct edge must be unknown, NOT false')
  assert.equal(dlGraph.doubts[0]?.reachableTruth, 'true')
  assert.equal(dlGraphClosed.doubts[0]?.directTruth, 'false', 'Explicit closedWorld: true makes unstated direct edge false')

  // Runtime engine swap (`setActiveDeductionEngine`) is a 1-line reversible swap
  try {
    setActiveDeductionEngine(legacyEngine)
    assert.equal(getActiveDeductionEngine().name, 'legacy')
  } finally {
    setActiveDeductionEngine(datalogEngine)
    assert.equal(getActiveDeductionEngine().name, 'datalog')
  }
})

test('Commit 2A (2): Negated syllogisms, symmetric disjointness & contrapositives (`Opus §3.6`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. "Every frib is a stell. No stell is a wump. Zorla is a frib. Is Zorla a wump?" -> 'no' with honest said vs derived proof
  const read1 = readVisitorMessage('Every frib is a stell. No stell is a wump. Zorla is a frib. Is Zorla a wump?', reader).parts[0]
  const wm1 = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: read1, kb, enableDeduction: true})
  assert.equal(wm1.conclusions[0]?.verdict, 'no')
  assert(wm1.conclusions[0]?.explanation.startsWith('No'))
  assert(wm1.conclusions[0]?.premises.length >= 2)

  // 2. Direct negative rule: "No X is a Y. Z is an X. Is Z a Y?" -> 'no' (NEVER 'yes'!)
  const read2 = readVisitorMessage('No glorp is a snark. Bramble is a glorp. Is Bramble a snark?', reader).parts[0]
  const wm2 = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: read2, kb, enableDeduction: true})
  assert.equal(wm2.conclusions[0]?.verdict, 'no')

  // 3. Symmetric disjointness contrapositive: "No snark is a glorp. Bramble is a glorp. Is Bramble a snark?" -> 'no'
  const read3 = readVisitorMessage('No snark is a glorp. Bramble is a glorp. Is Bramble a snark?', reader).parts[0]
  const wm3 = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: read3, kb, enableDeduction: true})
  assert.equal(wm3.conclusions[0]?.verdict, 'no')

  // 4. Full contrapositive Modus Tollens: "Every wump is a stell. No frib is a stell. Zorla is a frib. Is Zorla a wump?" -> 'no'
  const read4 = readVisitorMessage('Every wump is a stell. No frib is a stell. Zorla is a frib. Is Zorla a wump?', reader).parts[0]
  const wm4 = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: read4, kb, enableDeduction: true})
  assert.equal(wm4.conclusions[0]?.verdict, 'no')

  // 5. Denying the antecedent fallacy must remain `unknown` (open world!):
  //    "Every wump is a stell. Zorla is not a wump. Is Zorla a stell?" -> unknown!
  const engine = createDeductionEngine(datalogStrategy)
  const denyAnt = engine.deriveConclusions({
    facts: [{id: 'f1', pred: 'is_a', args: ['zorla', 'wump'], negated: true, origin: 'said'}],
    rules: [{id: 'r1', kind: 'universal', body: [{pred: 'is_a', args: ['?X', 'wump'], negated: false}], head: {pred: 'is_a', args: ['?X', 'stell'], negated: false}}],
    query: {pred: 'is_a', args: ['zorla', 'stell'], negated: false}
  })
  assert.equal(denyAnt.unknown, true)
  assert.equal(denyAnt.conclusions.length, 0)
})

test('Commit 2A (3): Binary relational Horn chains & argument-order asymmetry (`Every cat that chases a mouse sees a dog`, `Astra §5`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. Automatic Step-3 workingMemory Deduction on full binary Horn chain
  const msgPos = 'Every cat that chases a mouse sees a dog. Tom is a cat. Tom chases Jerry. Jerry is a mouse. Does Tom see a dog?'
  const pPos = readVisitorMessage(msgPos, reader).parts[0]
  const wmPos = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pPos, kb, enableDeduction: true})
  assert.equal(wmPos.conclusions[0]?.verdict, 'yes')

  // 2. Asymmetry check: if Jerry chases Tom (instead of Tom chasing Jerry), Tom does NOT satisfy `cat that chases a mouse`!
  const msgRev = 'Every cat that chases a mouse sees a dog. Tom is a cat. Jerry chases Tom. Jerry is a mouse. Does Tom see a dog?'
  const pRev = readVisitorMessage(msgRev, reader).parts[0]
  const wmRev = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pRev, kb, enableDeduction: true})
  assert.equal(wmRev.conclusions.length, 0, 'chases(Jerry, Tom) must NOT match chases(Tom, Jerry)')

  // 3. Step-5 `tool.reason-assert` + `tool.reason-query` shared DeductionEngine path (even when `enableDeduction: false`!)
  let rs = emptyReasonState()
  for (const [sent, sHint, oHint, rel] of [
    ['Every cat that chases a mouse sees a dog.', 'cat', 'dog', 'rel.has_prop'],
    ['Tom is a cat.', 'Tom', 'cat', 'rel.is_a'],
    ['Tom chases Jerry.', 'Tom', 'Jerry', 'rel.has_prop'],
    ['Jerry is a mouse.', 'Jerry', 'mouse', 'rel.is_a']
  ]) {
    const rPart = readVisitorMessage(sent, reader).parts[0]
    const inW = buildPartInputWires(rPart)
    const step = await executeSelectedTool(
      {type: 'tool.reason-assert', args: {rel, polarity: 'mod.pos', weight: 'wt.all', subject: sHint, object: oHint, prop: 'arg.none'}},
      {reasonState: rs, inputWires: inW.wires, reading: rPart, kb}
    )
    rs = step.reasonState
  }
  const qPart = readVisitorMessage('Does Tom see a dog?', reader).parts[0]
  const wmOff = await buildWorkingMemory({sessionState: {...createEmptySessionState(), reasonState: rs}, partReading: qPart, kb, enableDeduction: false})
  assert.equal(wmOff.conclusions.length, 0, 'Deduction OFF disables automatic Step-3 workingMemory conclusions')

  const qInW = buildPartInputWires(qPart)
  const qStep = await executeSelectedTool(
    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: 'Tom', object: 'dog', prop: 'arg.none'}},
    {stepNumber: 1, reasonState: rs, workingMemory: wmOff, inputWires: qInW.wires, reading: qPart, kb}
  )
  assert.equal(qStep.outcome.verdict, 'yes', 'Step-5 tool.reason-query stays active on shared Datalog engine when Deduction is OFF')
  const rendered = executeReasonRender(
    {args: {verdict: '@verdict.1', format: 'rout.answer', focus: 'arg.none'}},
    {reasonState: qStep.reasonState, workingMemory: wmOff, resolveWireText: () => ''}
  )
  assert.equal(rendered.reply, 'Yes.')
})

test('Commit 2A (4): Graph schema — symmetric non-transitive `connected_to`, open-world vs closed-world `two_readings`, `neighbor_count` & `min_hops` vs `min_weight`', async () => {
  const {reader, kb} = await getEnv()

  // 1. Unqualified connectivity -> `two_readings` (`Astra §2`):
  //    - Open world (`directTruth === 'unknown'`): "I know a path through Dorsk, though I don't know whether Kessel and Ostrow are directly connected."
  //    - Closed world (`closedWorld: true`) or explicit `!connected_to`: "Not directly; through Dorsk, yes."
  let rs = emptyReasonState()
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Kessel', object: 'Dorsk'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Dorsk', object: 'Ostrow'}).reason
  const stateK = {...createEmptySessionState(), reasonState: rs}

  const qUnqual = readVisitorMessage('Is Kessel connected to Ostrow?', reader).parts[0]
  const wmUnqual = await buildWorkingMemory({sessionState: stateK, partReading: qUnqual, kb, enableDeduction: true})
  assert.equal(wmUnqual.conclusions.length, 2, 'Must emit BOTH reachable=yes and connected_to=unknown conclusions')
  assert.equal(wmUnqual.doubts.some(d => d.kind === 'two_readings'), true, 'Must emit two_readings doubt')

  const expectedOpenWorldTwoReadings =
    "I know a path through Dorsk, though I don't know whether Kessel and Ostrow are directly connected."
  for (const refId of ['@wm.c1', '@wm.c2', '@wm.d1']) {
    const out = executeReasonRender(
      {args: {verdict: refId, format: 'rout.answer', focus: 'arg.none'}},
      {reasonState: rs, workingMemory: wmUnqual, resolveWireText: () => ''}
    )
    assert.equal(out.reply, expectedOpenWorldTwoReadings)
  }

  // Direct `tool.reason-query` + `tool.reason-render` in open world vs closed world
  const qSolved = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Kessel', object: 'Ostrow'})
  assert.equal(qSolved.twoReadings, true)
  const outVerdict = executeReasonRender(
    {args: {verdict: '@verdict.1', format: 'rout.answer', focus: 'arg.none'}},
    {reasonState: {...rs, verdicts: {'verdict.1': qSolved}}, workingMemory: wmUnqual, resolveWireText: () => ''}
  )
  assert.equal(outVerdict.reply, expectedOpenWorldTwoReadings)

  const qSolvedClosed = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Kessel', object: 'Ostrow'},
    {closedWorld: true}
  )
  assert.equal(qSolvedClosed.twoReadings, true)
  assert.equal(qSolvedClosed.directTruth, 'false')
  const outVerdictClosed = executeReasonRender(
    {args: {verdict: '@verdict.1', format: 'rout.answer', focus: 'arg.none'}},
    {reasonState: {...rs, verdicts: {'verdict.1': qSolvedClosed}}, workingMemory: null, resolveWireText: () => ''}
  )
  assert.equal(outVerdictClosed.reply, 'Not directly; through Dorsk, yes.')

  // Explicit direct edge question (`Astra §3`):
  //   - Open world (`stateK` without `!connected_to` and without `closedWorld: true`) -> `unknown`!
  //   - Closed world (`closedWorld: true`) or explicit `!connected_to` -> `'no'`!
  const qDir = readVisitorMessage('Is Kessel directly connected to Ostrow?', reader).parts[0]
  const wmDir = await buildWorkingMemory({sessionState: stateK, partReading: qDir, kb, enableDeduction: true})
  assert.equal(wmDir.conclusions.length, 1)
  assert.equal(wmDir.conclusions[0].verdict, 'unknown')
  assert.equal(wmDir.doubts.length, 0)
  const qDirClosed = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Kessel', object: 'Ostrow'},
    {graphObjective: 'direct_edge', closedWorld: true}
  )
  assert.equal(qDirClosed.verdict, 'no')
  const rsNegDir = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.neg', weight: 'wt.all', subject: 'Kessel', object: 'Ostrow'}).reason
  const qDirExplicitNeg = solveReasonQuery(
    rsNegDir,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Kessel', object: 'Ostrow'},
    {graphObjective: 'direct_edge'}
  )
  assert.equal(qDirExplicitNeg.verdict, 'no')

  // `min_weight` query when `!hasAnyWeights` returns `unknown` + `missing_edge_weights` doubt (`Astra §3`)
  const unweightedMinW = solveReasonQuery(
    rs,
    {op: 'rop.check', rel: 'rel.connected_to', subject: 'Kessel', object: 'Ostrow'},
    {graphObjective: 'min_weight', isWhQuestion: true}
  )
  assert.equal(unweightedMinW.verdict, 'unknown')
  assert.equal(unweightedMinW.missingWeights, true)
  assert.equal(unweightedMinW.doubts?.[0]?.kind, 'missing_edge_weights')

  // Symmetric direct edge (`Dorsk` -> `Kessel` when `Kessel -> Dorsk` was stated) -> strict `yes` with 0 doubts!
  const qSym = readVisitorMessage('Is Dorsk connected to Kessel?', reader).parts[0]
  const wmSym = await buildWorkingMemory({sessionState: stateK, partReading: qSym, kb, enableDeduction: true})
  assert.equal(wmSym.conclusions.length, 1)
  assert.equal(wmSym.conclusions[0].verdict, 'yes')
  assert.equal(wmSym.doubts.length, 0)

  // Motion verb path question ("Can you travel from Kessel to Ostrow?", `Opus §3.3`) -> `reachable_path` `yes`, NEVER `used_for`!
  const qTravel = readVisitorMessage('Can you travel from Kessel to Ostrow?', reader).parts[0]
  const travelWires = buildPartInputWires(qTravel)
  const travelStep = await executeSelectedTool(
    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.used_for', subject: 'Kessel', object: 'Ostrow', prop: 'arg.none'}},
    {stepNumber: 1, reasonState: rs, sessionState: stateK, inputWires: travelWires.wires, reading: qTravel, kb}
  )
  assert.equal(travelStep.outcome.verdict, 'yes')
  assert.equal(travelStep.reasonState.verdicts['verdict.1'].rel, 'connected_to')
  assert.equal(travelStep.reasonState.verdicts['verdict.1'].graphMode, 'reachable_path')

  // 2. `min_hops` vs `min_weight` separation: `A-B:9, A-C:1, C-B:1` -> min_hops = 1 ([A,B]), min_weight = 2 ([A,C,B])
  let wRs = emptyReasonState()
  wRs = applyReasonAssert(wRs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'A', object: 'B', prop: 'weight 9'}).reason
  wRs = applyReasonAssert(wRs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'A', object: 'C', prop: 'weight 1'}).reason
  wRs = applyReasonAssert(wRs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'C', object: 'B', prop: 'weight 1'}).reason

  const minHops = solveReasonQuery(wRs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'A', object: 'B'}, {graphObjective: 'min_hops', isWhQuestion: true})
  const minWeight = solveReasonQuery(wRs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'A', object: 'B'}, {graphObjective: 'min_weight', isWhQuestion: true})
  assert.equal(minHops.shortestDistance, 1)
  assert.deepEqual(minHops.pathNodes, ['A', 'B'])
  assert.equal(minWeight.shortestDistance, 2)
  assert.deepEqual(minWeight.pathNodes, ['A', 'C', 'B'])

  // 3. `neighbor_count` over explicit `declaredEntities` (isolated declared node = 0; undeclared node = unknown)
  const degA = solveReasonQuery(wRs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'A', object: ''}, {graphObjective: 'neighbor_degree', declaredNodes: ['A', 'B', 'C', 'D']})
  const degIso = solveReasonQuery(wRs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'D', object: ''}, {graphObjective: 'neighbor_degree', declaredNodes: ['A', 'B', 'C', 'D']})
  const degUnk = solveReasonQuery(wRs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Z', object: ''}, {graphObjective: 'neighbor_degree', declaredNodes: ['A', 'B', 'C', 'D']})
  assert.equal(degA.degree, 2)
  assert.equal(degIso.degree, 0)
  assert.equal(degUnk.verdict, 'unknown')
})

test('Commit 2A (5): Cycle termination, open-world `unknown` vs derived `false`, `needs`-driven Retrieval<->Deduction & Multi-Holder KB ambiguity', async () => {
  const {reader, kb} = await getEnv()
  const engine = createDeductionEngine(datalogStrategy)

  // 1. Cyclic Horn rules (`p(?X) <-> q(?X)`) + cyclic `is_a` terminate cleanly with bounded facts
  const cyc = engine.deriveConclusions({
    facts: [{id: 'f1', pred: 'p', args: ['alpha'], negated: false, origin: 'said'}],
    rules: [
      {id: 'r1', kind: 'universal', body: [{pred: 'p', args: ['?X'], negated: false}], head: {pred: 'q', args: ['?X'], negated: false}},
      {id: 'r2', kind: 'universal', body: [{pred: 'q', args: ['?X'], negated: false}], head: {pred: 'p', args: ['?X'], negated: false}}
    ],
    query: {pred: 'r', args: ['alpha']}
  })
  assert.equal(cyc.unknown, true)
  assert(cyc.trace.iterations <= 4, `Expected cycle to converge in <= 4 iterations, got ${cyc.trace.iterations}`)

  // 2. Open-world `unknown` vs `closedWorld: true` negation (`Opus §4`)
  const cwa = engine.deriveConclusions({
    facts: [{id: 'f1', pred: 'p', args: ['alpha'], negated: false, origin: 'said'}],
    rules: [],
    query: {pred: 'r', args: ['alpha']},
    options: {closedWorld: true}
  })
  assert.equal(cwa.unknown, false)
  assert.equal(cwa.conclusions[0]?.truth, 'false')

  // 3. `needs`-driven iterative `Retrieval ↔ Deduction` fixed point (`Opus §4`):
  //    "Milo is a beagle. No dog is a reptile. Is Milo a reptile?" -> Datalog asks `needs: is_a(beagle)`,
  //    Retrieval supplies WordNet `beagle -> ... -> dog` as typed `origin: 'kb'` atoms without passing `kb` into Datalog!
  const qNeed = readVisitorMessage('Milo is a beagle. No dog is a reptile. Is Milo a reptile?', reader).parts[0]
  const wmNeed = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: qNeed, kb, enableDeduction: true})
  assert.equal(wmNeed.conclusions[0]?.verdict, 'no')

  // 4. Multi-holder KB ambiguity:
  //    (a) Typed-atom multi-holder role query across periods (`mayor` -> `Alice (2020)` and `Bob (2024)`)
  const multi = engine.deriveConclusions({
    facts: [
      {id: 'kb1', pred: 'holder_of', args: ['riverton_mayor', 'alice_2020'], displayArgs: ['Mayor of Riverton', 'Alice (2020)'], negated: false, origin: 'kb', source: 'civic.records'},
      {id: 'kb2', pred: 'holder_of', args: ['riverton_mayor', 'bob_2024'], displayArgs: ['Mayor of Riverton', 'Bob (2024)'], negated: false, origin: 'kb', source: 'civic.records'}
    ],
    rules: [],
    query: {pred: 'holder_of', args: ['riverton_mayor', '?X'], displayArgs: ['Mayor of Riverton', '?X'], openVarIndex: 1}
  })
  assert.equal(multi.conclusions[0]?.multiHolder, true)
  assert.deepEqual(multi.conclusions[0]?.values, ['Alice (2020)', 'Bob (2024)'])
  assert.equal(multi.doubts[0]?.kind, 'multi_holder')

  //    (b) Live `knowledge.biography` catalog lookup on `Alexandre Dumas` (`1802 CE, Villers-Cotterêts` vs `1824 CE, Paris`)
  const qDumas = readVisitorMessage('Where was Alexandre Dumas born?', reader).parts[0]
  const wmDumas = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: qDumas, kb, enableDeduction: true})
  const dumasDoubt = wmDumas.doubts.find(d => d.kind === 'multi_holder')
  assert.ok(dumasDoubt, 'Expected multi_holder doubt for two Alexandre Dumas biography records')
  assert(dumasDoubt.candidates.length >= 2)
  const renderedDumas = executeReasonRender(
    {args: {verdict: `@${dumasDoubt.id}`, format: 'rout.answer', focus: 'arg.none'}},
    {reasonState: emptyReasonState(), workingMemory: wmDumas, resolveWireText: () => ''}
  )
  assert.match(renderedDumas.reply, /Multiple historical figures match Alexandre Dumas/)
  assert.match(renderedDumas.reply, /1802/)
  assert.match(renderedDumas.reply, /1824/)

  // 5. Commit 2D-2 Soundness checks (`Astra §3`):
  //    (a) Single Skolem witness: open query `see(tom, ?Y)` emits 1 witness (never 2!) while polar `see(tom, dog)` holds
  const skOpen = engine.deriveConclusions({
    facts: [
      {id: 'f1', pred: 'is_a', args: ['tom', 'cat'], negated: false, origin: 'said'},
      {id: 'f2', pred: 'chase', args: ['tom', 'jerry'], negated: false, origin: 'said'},
      {id: 'f3', pred: 'is_a', args: ['jerry', 'mouse'], negated: false, origin: 'said'}
    ],
    rules: [{
      id: 'r_horn',
      kind: 'binary_horn',
      body: [
        {pred: 'is_a', args: ['?X', 'cat'], negated: false},
        {pred: 'chase', args: ['?X', '?Y'], negated: false},
        {pred: 'is_a', args: ['?Y', 'mouse'], negated: false}
      ],
      head: {pred: 'see', args: ['?X', '?W'], negated: false, existentialClass: 'dog', displayExistential: 'dog'}
    }],
    query: {pred: 'see', args: ['tom', '?Y'], openVarIndex: 1}
  })
  assert.equal(skOpen.conclusions[0]?.values?.length, 1, 'Skolem witness must count as 1 object, never 2')
  assert.equal(skOpen.conclusions[0]?.multiHolder, false)

  //    (b) Contradiction emits distinct `truth: 'contradiction'` (NOT `'false'`)
  const contraRes = engine.deriveConclusions({
    facts: [
      {id: 'c1', pred: 'has_prop', args: ['alpha', 'bright'], negated: false, origin: 'said'},
      {id: 'c2', pred: 'has_prop', args: ['alpha', 'bright'], negated: true, origin: 'said'}
    ],
    rules: [],
    query: {pred: 'has_prop', args: ['alpha', 'bright']}
  })
  assert.equal(contraRes.conclusions[0]?.verdict, 'contradiction')
  assert.equal(contraRes.conclusions[0]?.truth, 'contradiction')

  //    (c) `capped: true` when `iterations === maxIterations` while derivation is still progressing
  const capRes = engine.deriveConclusions({
    facts: [{id: 's0', pred: 'p0', args: ['a'], negated: false, origin: 'said'}],
    rules: [
      {id: 'cr1', kind: 'universal', body: [{pred: 'p0', args: ['?X'], negated: false}], head: {pred: 'p1', args: ['?X'], negated: false}},
      {id: 'cr2', kind: 'universal', body: [{pred: 'p1', args: ['?X'], negated: false}], head: {pred: 'p2', args: ['?X'], negated: false}}
    ],
    options: {maxIterations: 1}
  })
  assert.equal(capRes.trace.capped, true)

  //    (d) Node named `"Cost"` or `"Path"` must NEVER hijack graph objective selection (`Astra §4`)
  const objWithCostNode = await kb.resolveGraphObjective({
    lemmas: ['how', 'many', 'hop', 'from', 'cost', 'to', 'ostrow'],
    nodeNames: ['Cost', 'Ostrow'],
    hasWhOrHowMany: true,
    hasHowMany: true,
    hasSingleEndpoint: false,
    hasMotionVerb: false
  })
  assert.equal(objWithCostNode.objective, 'min_hops', 'A node named "Cost" must not trigger min_weight')

  //    (e) Sentence-initial capitalized generic class shells (`"Round things are green"`) compile to universal class rules
  let rsRound = emptyReasonState()
  rsRound = applyReasonAssert(rsRound, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'rabbit', object: 'round'}).reason
  rsRound = applyReasonAssert(rsRound, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'Round things', object: 'green'}).reason
  const solvedRound = solveReasonQuery(rsRound, {op: 'rop.check', rel: 'rel.has_prop', subject: 'rabbit', object: 'green'})
  assert.equal(solvedRound.verdict, 'yes', 'Sentence-initial "Round things are green" must chain with "rabbit is round"')
})
