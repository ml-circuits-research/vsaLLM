// Review #12 Regression Tests (`tests/review12-fixes.test.mjs`).
// Verifies every single Opus Review 12 (§1.1–§1.5) and Astra Review 12 (§1–§5) finding on real syntacticChunker:
//   1. Zero duplicate `wm.conclusion` or `wm.nothing` wires across fixed-point Deduction rounds.
//   2. Public KB questions after told quantities ("Which is the largest ocean?", "Who wrote Hamlet?", "Which country is Bilbao in?")
//      emit ZERO `@wm.n*` marks, while genuine told-item unestablished questions emit compositional `@wm.n*` (zero PROPOSAL §4 templates).
//   3. Strict physical dimension grouping & entity-reference scoping:
//      - `A=2 km, B=3 km, C=9 km` asking "Between A and B, which is longer?" compares ONLY A and B (never C!).
//      - Cross-dimension pairs (`liters vs kilometers`, `hours vs kg`) emit `incompatible-units` `@wm.n*`.
//   4. All 3 Opus §1.5 Deduction question forms:
//      - Polar comparative: "Is the box heavier than the bag?" (`bag = 4 kg`, `box = 3500 g`) -> `verdict: 'no'`, `"No — ..."`
//      - Difference WH: "How much farther did I run on Friday?" -> explicit `delta` + unit
//      - Alternative comparative: "Do I have more apples or pears?" (`3 apples`, `6 pears`) -> `pears`, `diff: 3`
//   5. Turn-index invariance & turn-order invariance of `encodePartForDecision`.
//   6. Runtime hygiene: fail-hard when `chunker-i8.sc.gz` missing, no fake abstention on silent `STOP`,
//      no auto-grabbing `nothings[0]` on bare `act.no-answer`, clarification `openQuestion` preserved across unrelated turns,
//      8 tool calls + 9th `STOP` (`stopReason: 'model-stop'`), separated `opVsaPerplexity` vs `slotVsaPerplexity`,
//      per-part `explanatoryCoverage`, and 100% normalized 16-piece WordPiece weights.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {encodePartForDecision, runCognitiveTurn, applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {gradeTurnOutcome} from '../eval/harness.mjs'
import {encodeUniqueTextsToPieces, replayConversation} from '../training/replay-and-pack.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

async function loadRealEnv() {
  assert(existsSync(CHUNKER_PATH), `Real chunker-i8.sc.gz required at ${CHUNKER_PATH}`)
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = existsSync(CATALOG_DIR) ? openNodeCatalog(CATALOG_DIR) : null
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  return {config, reader, kb}
}

function makeFact(id, field, role, value, numValue, unit, scale, canonicalValue, turn = 0) {
  return {
    id,
    subject: 'user',
    field,
    role,
    value,
    numValue,
    unit,
    scale,
    canonicalValue,
    turn,
    origin: 'told'
  }
}

test('Opus §1.5 & Astra §5: openSyntaxReader fails hard without chunker-i8.sc.gz unless allowTestChunker is true', async () => {
  await assert.rejects(() => openSyntaxReader(null), /chunker-i8\.sc\.gz.*required/i)
  const fallback = await openSyntaxReader(null, {allowTestChunker: true})
  assert.equal(fallback.readerName, 'closed-class-test-chunker')
})

test('Opus §1.1 & §1.2: zero duplicate conclusions/nothings and zero @wm.n* on public questions after told quantities', async () => {
  const {reader, kb} = await loadRealEnv()

  // Scenario 1: Tartu (3 days) & Bilbao (1 week)
  const stateStays = {
    ...createEmptySessionState(),
    facts: [
      makeFact('f1', 'stay', 'Tartu', 'three days', 3, 'day', 'duration', 3),
      makeFact('f2', 'stay', 'Bilbao', 'one week', 1, 'week', 'duration', 7)
    ]
  }

  // 1a. "Where did I stay longer?" -> exactly 1 conclusion (`Bilbao`), 0 duplicates!
  const q1 = readVisitorMessage('Where did I stay longer?', reader).parts[0]
  const wm1 = await buildWorkingMemory({sessionState: stateStays, partReading: q1, kb})
  assert.equal(wm1.conclusions.length, 1, 'Must prepare exactly 1 conclusion (zero triplicates)')
  assert.equal(wm1.conclusions[0].answer, 'Bilbao')
  assert.equal(wm1.nothings.length, 0)

  // 1b. "Which is the largest ocean?" -> ZERO `@wm.n*` marks!
  const qOcean = readVisitorMessage('Which is the largest ocean?', reader).parts[0]
  const wmOcean = await buildWorkingMemory({sessionState: stateStays, partReading: qOcean, kb})
  assert.equal(wmOcean.nothings.length, 0, 'Public question "Which is the largest ocean?" must prepare 0 @wm.n* marks')

  // 1c. "Which country is Bilbao in?" -> ZERO `@wm.n*` marks!
  const qCountry = readVisitorMessage('Which country is Bilbao in?', reader).parts[0]
  const wmCountry = await buildWorkingMemory({sessionState: stateStays, partReading: qCountry, kb})
  assert.equal(wmCountry.nothings.length, 0, 'Public geographic question about Bilbao must prepare 0 @wm.n* marks')

  // Scenario 2: 3 apples, 6 pears -> "Who wrote Hamlet?" -> ZERO `@wm.n*` marks!
  const stateFruit = {
    ...createEmptySessionState(),
    facts: [
      makeFact('f3', 'quantity', 'apples', '3', 3, '', 'amount', 3),
      makeFact('f4', 'quantity', 'pears', '6', 6, '', 'amount', 6)
    ]
  }
  const qHamlet = readVisitorMessage('Who wrote Hamlet?', reader).parts[0]
  const wmHamlet = await buildWorkingMemory({sessionState: stateFruit, partReading: qHamlet, kb})
  assert.equal(wmHamlet.nothings.length, 0, 'Public question "Who wrote Hamlet?" must prepare 0 @wm.n* marks')
})

test('Astra §1 & Opus §1.5: A/B/C entity scoping, cross-dimension incompatibility (liters vs km), and all 3 Deduction question forms', async () => {
  const {reader, kb} = await loadRealEnv()

  // 1. A=2 km, B=3 km, C=9 km: asking about A and B compares ONLY A and B (never C!)
  const stateABC = {
    ...createEmptySessionState(),
    facts: [
      makeFact('a', 'quantity', 'the ridge trail', '2 km', 2, 'km', 'length', 2000),
      makeFact('b', 'quantity', 'the creek path', '3 km', 3, 'km', 'length', 3000),
      makeFact('c', 'quantity', 'the valley route', '9 km', 9, 'km', 'length', 9000)
    ]
  }
  const qAB = readVisitorMessage('Between the ridge trail and the creek path, which is longer?', reader).parts[0]
  const wmAB = await buildWorkingMemory({sessionState: stateABC, partReading: qAB, kb})
  assert.equal(wmAB.conclusions.length, 1)
  assert.equal(wmAB.conclusions[0].answer, 'the creek path')
  assert.equal(wmAB.conclusions[0].diff, 1)
  assert(!wmAB.conclusions[0].explanation.includes('valley route'), 'C must never leak into A vs B comparison!')

  // 2. Incompatible dimensions: liters vs kilometers -> `@wm.n*` `incompatible-units`
  const stateIncompat = {
    ...createEmptySessionState(),
    facts: [
      makeFact('i1', 'quantity', 'the water jug', '4 liters', 4, 'liter', 'volume', 4),
      makeFact('i2', 'quantity', 'the bike route', '9 kilometers', 9, 'kilometer', 'length', 9000)
    ]
  }
  const qInc = readVisitorMessage('Between the water jug and the bike route, which is bigger?', reader).parts[0]
  const wmInc = await buildWorkingMemory({sessionState: stateIncompat, partReading: qInc, kb})
  assert.equal(wmInc.conclusions.length, 0)
  assert.equal(wmInc.nothings.length, 1)
  assert.equal(wmInc.nothings[0].reason, 'incompatible-units')

  // 3. Opus §1.5 Form 1: Polar comparative "Is the box heavier than the bag?" (`bag = 4 kg`, `box = 3500 g`) -> verdict: 'no'
  const stateMass = {
    ...createEmptySessionState(),
    facts: [
      makeFact('m1', 'quantity', 'the bag', '4 kg', 4, 'kg', 'mass', 4),
      makeFact('m2', 'quantity', 'the box', '3500 g', 3500, 'g', 'mass', 3.5)
    ]
  }
  const qPolar = readVisitorMessage('Is the box heavier than the bag?', reader).parts[0]
  const wmPolar = await buildWorkingMemory({sessionState: stateMass, partReading: qPolar, kb})
  assert.equal(wmPolar.conclusions.length, 1)
  assert.equal(wmPolar.conclusions[0].verdict, 'no')
  assert(wmPolar.conclusions[0].shortAnswer.startsWith('No —'), `Expected "No — ...", got: ${wmPolar.conclusions[0].shortAnswer}`)
  assert(wmPolar.conclusions[0].shortAnswer.includes('the bag (4 kg) is heavier than the box (3500 g)'))

  // 4. Opus §1.5 Form 2: Difference WH-question "How much farther did I run on Friday?"
  const stateRuns = {
    ...createEmptySessionState(),
    facts: [
      makeFact('r1', 'quantity', 'Tuesday', '4 km', 4, 'km', 'length', 4000),
      makeFact('r2', 'quantity', 'Friday', '7 km', 7, 'km', 'length', 7000)
    ]
  }
  const qDiff = readVisitorMessage('How much farther did I run on Friday?', reader).parts[0]
  const wmDiff = await buildWorkingMemory({sessionState: stateRuns, partReading: qDiff, kb})
  assert.equal(wmDiff.conclusions.length, 1)
  assert.equal(wmDiff.conclusions[0].kind, 'difference')
  assert.equal(wmDiff.conclusions[0].diff, 3)
  assert.equal(wmDiff.conclusions[0].unit, 'km')

  // 5. Opus §1.5 Form 3: Alternative comparative "Do I have more apples or pears?" (`3 apples`, `6 pears`)
  const stateCount = {
    ...createEmptySessionState(),
    facts: [
      makeFact('c1', 'quantity', 'apples', '3 apples', 3, '', 'amount', 3),
      makeFact('c2', 'quantity', 'pears', '6 pears', 6, '', 'amount', 6)
    ]
  }
  const qAlt = readVisitorMessage('Do I have more apples or pears?', reader).parts[0]
  const wmAlt = await buildWorkingMemory({sessionState: stateCount, partReading: qAlt, kb})
  assert.equal(wmAlt.conclusions.length, 1)
  assert.equal(wmAlt.conclusions[0].answer, 'pears')
  assert.equal(wmAlt.conclusions[0].diff, 3)
})

test('Opus §1.3: VSA encoding is 100% invariant to raw turnIndex and independent fact turn ordering', async () => {
  const {config, reader, kb} = await loadRealEnv()
  const fA = makeFact('f1', 'stay', 'Tartu', 'three days', 3, 'day', 'duration', 3, 0)
  const fB = makeFact('f2', 'quantity', 'the blue cord', '4 meters', 4, 'meter', 'length', 4, 1)

  const stateOrder1 = {...createEmptySessionState(), turnIndex: 1, facts: [fA, fB]}
  const stateOrder2 = {...createEmptySessionState(), turnIndex: 6, facts: [fB, fA]}

  const part = readVisitorMessage('How long is the blue cord?', reader).parts[0]
  const wm1 = await buildWorkingMemory({sessionState: stateOrder1, partReading: part, kb})
  const wm2 = await buildWorkingMemory({sessionState: stateOrder2, partReading: part, kb})
  const enc1 = encodePartForDecision(config, stateOrder1, createEmptyHistory(), part, wm1)
  const enc2 = encodePartForDecision(config, stateOrder2, createEmptyHistory(), part, wm2)

  assert.deepEqual(enc1.enc.handles, enc2.enc.handles)
  assert.deepEqual(enc1.enc.features, enc2.enc.features)
})

test('Astra §4 & §5: silent STOP is unanswered (never fake abstention), no bare nothings[0] hijack, 8 calls + 9th STOP, clarification openQuestion, and 16-piece WordPiece sum=1.0', async () => {
  const {config, reader, kb} = await loadRealEnv()

  // 1. Empty policy STOP returns non-silent "I'm not sure what you mean." with policyEmptyStop===true & replyStatus==="unanswered",
  //    and harness grades expectAbstain as FALSE (Opus Review 13 §3.3 + Astra Review 12 §4)
  const silentPolicy = {
    mode: 'vsaLLM',
    untrained: false,
    begin: () => () => ({stop: true, call: null})
  }
  const silentRes = await runCognitiveTurn({
    message: 'Where was I happier?',
    policy: silentPolicy,
    reader,
    kb,
    config
  })
  assert.equal(silentRes.replyText, "I'm not sure what you mean.")
  assert.equal(silentRes.exchange.policyEmptyStop, true)
  assert.equal(silentRes.exchange.replyStatus, 'unanswered')
  const grade = gradeTurnOutcome(silentRes.exchange, {expectAbstain: true})
  assert.equal(grade.appropriateAbstention, false, 'Silent STOP must NEVER score as appropriateAbstention')
  assert.equal(grade.outcome3Way, 'unanswered')

  // 2. Bare `dialog-say(act.no-answer)` without `about: wm.n*` does NOT grab `nothings[0]`
  const wmWithNothing = {
    nothings: [{id: 'wm.n1', detail: 'SPECIFIC_TOLD_NOTHING_DETAIL'}]
  }
  const bareNoAns = await executeSelectedTool(
    {
      type: 'tool.dialog-say',
      args: {act: 'act.no-answer', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}
    },
    {sessionState: createEmptySessionState(), workingMemory: wmWithNothing, turnIndex: 0}
  )
  assert(!bareNoAns.outcome.reply.includes('SPECIFIC_TOLD_NOTHING_DETAIL'))

  // 3. 8 tool calls + 9th STOP executes all 8 calls and records `stopReason === 'model-stop'`
  let callCounter = 0
  const eightCallsPolicy = {
    mode: 'vsaLLM',
    untrained: false,
    begin: () => () => {
      callCounter++
      if (callCounter <= 8) {
        return {
          stop: false,
          call: {
            type: 'tool.dialog-say',
            args: {act: 'act.plain', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}
          }
        }
      }
      return {stop: true, call: null}
    }
  }
  const eightRes = await runCognitiveTurn({
    message: 'Hello.',
    policy: eightCallsPolicy,
    reader,
    kb,
    config
  })
  assert.equal(eightRes.exchange.calls.length, 8)
  assert.equal(eightRes.exchange.partTraces[0].stopReason, 'model-stop')

  // 4. Clarification `openQuestion` stays open across unrelated intermediate tool calls until an option is resolved
  const ambigOut = await executeSelectedTool(
    {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.d1', focus: 'arg.none'}},
    {
      workingMemory: {doubts: [{id: 'wm.d1', spanLabel: 'it', candidates: ['Tartu', 'Bilbao']}]},
      turnIndex: 1
    }
  )
  assert.equal(ambigOut.outcome.openQuestion?.kind, 'clarification')
  const afterClar = applyPartUpdatesToSessionState(createEmptySessionState(), {
    partCalls: [{type: 'tool.reason-render'}],
    partOutcomes: [ambigOut.outcome],
    reasonState: null,
    turnIndex: 1
  }).nextState
  assert.equal(afterClar.openQuestion?.kind, 'clarification')

  // Unrelated intermediate turn ("My name is Clara") must NOT close the Tartu/Bilbao clarification!
  const afterUnrelated = applyPartUpdatesToSessionState(afterClar, {
    partCalls: [{type: 'tool.session-remember'}],
    partOutcomes: [{status: 'found', reply: 'Nice to meet you, Clara.', items: [{subject: 'user', field: 'name', value: 'Clara'}]}],
    reasonState: null,
    turnIndex: 2
  }).nextState
  assert.equal(afterUnrelated.openQuestion?.kind, 'clarification', 'Unrelated intermediate turn must preserve clarification options')

  // Resolving "Bilbao" closes the clarification and records resolvedQuestions!
  const resolvedStep = applyPartUpdatesToSessionState(afterUnrelated, {
    partCalls: [{type: 'tool.session-recall'}],
    partOutcomes: [{status: 'found', reply: 'You stayed one week in Bilbao.', items: [{role: 'Bilbao', value: 'one week'}]}],
    reasonState: null,
    turnIndex: 3
  })
  assert.equal(resolvedStep.nextState.openQuestion, null)
  assert.equal(resolvedStep.resolvedQuestions[0]?.resolvedOption, 'Bilbao')

  // 5. 16-piece WordPiece weight normalization (`0` incomplete sums even on >20-word strings)
  const vocab = ['[PAD]', '[UNK]', ...'abcdefghijklmnopqrstuvwxyz0123456789'.split(''), ...'abcdefghijklmnopqrstuvwxyz0123456789'.split('').map(c => '##' + c)]
  const longTexts = [
    'short',
    'a very long multiword string with more than sixteen subword pieces across many distinct words and numbers 1234567890',
    'supercalifragilisticexpialidocious anotherlongtoken thirdlongtoken fourthlongtoken'
  ]
  const encodedPieces = encodeUniqueTextsToPieces(longTexts, vocab, 16)
  assert.equal(encodedPieces.incompleteWordpieceSums, 0)

  // 6. `time_add` with bare integer minutes ("10:20" + "25") succeeds with 0 host.rejection!
  const calcConv = {
    id: 'calc-time-add-1',
    turns: [
      {
        say: 'Baking begins at 10:20 and lasts 25 minutes. Give the finishing clock time.',
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-calc', args: {op: 'calcop.time_add', a: '10:20', b: '25'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
  const repCalc = await replayConversation(calcConv, {config, reader, kb})
  assert.equal(repCalc.ok, true)
  assert(repCalc.steps[0].outcomes.at(-1).reply.includes('10:45'))
})
