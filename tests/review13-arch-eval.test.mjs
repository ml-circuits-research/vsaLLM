// Round-2 Architecture, Deduction, Graph Connectivity, Clean Rendering & Honest Evaluator Tests
// (`tests/review13-arch-eval.test.mjs`).
// Exercises every Opus Review 13 (§3.2–§3.8) and Astra Review 13 (§1–§5) fix on real `chunker-i8.sc.gz`!

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createCognitiveSession, runCognitiveTurn} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {applyReasonAssert, solveReasonQuery, computeReasonCalc} from '../src/tools/reasoning.mjs'
import {FIELD_QUESTIONS, MOVE_FOLLOWUPS} from '../src/tools/converse-book.mjs'
import {
  gradeTurnOutcome,
  evaluateConversationSuite,
  matchesExpectedSubstring
} from '../eval/harness.mjs'
import {wire, str, get} from '../src/vsa/wires.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

let cachedEnv = null
async function getRealEnv() {
  if (cachedEnv) return cachedEnv
  assert(existsSync(CHUNKER_PATH), `Real chunker-i8.sc.gz required at ${CHUNKER_PATH}`)
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = existsSync(CATALOG_DIR) ? openNodeCatalog(CATALOG_DIR) : null
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  cachedEnv = {config, reader, kb, cs}
  return cachedEnv
}

test('Astra §4: Real reasonState wired into Deduction + observed physical-dimension guard (lengths never compared as mass)', async () => {
  const {reader, kb} = await getRealEnv()

  // 1. Multi-hop `is_a` + `has_prop` + universal negation + non-universal quantifier guard in `sessionState.reasonState`
  let rs = createEmptySessionState().reasonState
  rs = applyReasonAssert(rs, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'Koda', object: 'malamute'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'malamute', object: 'sled dog'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.neg', weight: 'wt.all', subject: 'sled dog', object: 'hairless'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.some', subject: 'sled dog', object: 'stubborn'}).reason

  const stWithPremises = {...createEmptySessionState(), reasonState: rs}

  const qDog = readVisitorMessage('Is Koda a sled dog?', reader).parts[0]
  const wmDog = await buildWorkingMemory({sessionState: stWithPremises, partReading: qDog, kb, enableDeduction: true})
  assert.equal(wmDog.conclusions.length, 1)
  assert.equal(wmDog.conclusions[0].verdict, 'yes')

  const qNeg = readVisitorMessage('Is Koda hairless?', reader).parts[0]
  const wmNeg = await buildWorkingMemory({sessionState: stWithPremises, partReading: qNeg, kb, enableDeduction: true})
  assert.equal(wmNeg.conclusions.length, 1)
  assert.equal(wmNeg.conclusions[0].verdict, 'no')

  const qSome = readVisitorMessage('Is Koda stubborn?', reader).parts[0]
  const wmSome = await buildWorkingMemory({sessionState: stWithPremises, partReading: qSome, kb, enableDeduction: true})
  assert.equal(wmSome.conclusions.length, 1)
  assert.equal(wmSome.conclusions[0].verdict, 'unknown', 'Non-universal "some" premise must guard Deduction as unknown')

  // 2. Astra §4 physical-dimension guard: two lengths ("4 meters" vs "6 meters") asked "which is heavier?"
  //    MUST NEVER compare lengths as weights!
  const stLengthsOnly = {
    ...createEmptySessionState(),
    facts: [
      {id: 'l1', subject: 'user', field: 'quantity', role: 'the green cable', value: '4 meters', numValue: 4, unit: 'meter', scale: 'length', canonicalValue: 4, turn: 0, origin: 'told'},
      {id: 'l2', subject: 'user', field: 'quantity', role: 'the white cable', value: '6 meters', numValue: 6, unit: 'meter', scale: 'length', canonicalValue: 6, turn: 0, origin: 'told'}
    ]
  }
  const qHeavier = readVisitorMessage('Between the green cable and the white cable, which is heavier?', reader).parts[0]
  const wmHeavier = await buildWorkingMemory({sessionState: stLengthsOnly, partReading: qHeavier, kb, enableDeduction: true})
  assert.equal(wmHeavier.conclusions.length, 0, 'Must NEVER compare two lengths when asked which is heavier')
  assert.equal(wmHeavier.nothings.length, 1)
  assert.equal(wmHeavier.nothings[0].reason, 'unestablished-by-quantity')
})

test('Opus §3.4: Clock-time + compound duration arithmetic & story delta arithmetic (calc + Deduction)', async () => {
  const {reader, kb} = await getRealEnv()

  // 1. Direct calculator: HH:MM + duration & compound duration & currency subtraction
  const c1 = computeReasonCalc('calcop.time_add', '8:35', '45 minutes')
  assert.equal(c1.ok, true)
  assert.equal(c1.text, '9:20')

  const c2 = computeReasonCalc('calcop.time_add', '14:20', '1 hour 15 minutes')
  assert.equal(c2.ok, true)
  assert.equal(c2.text, '15:35')

  const c3 = computeReasonCalc('calcop.sub', '25 dollars', '8')
  assert.equal(c3.ok, true)
  assert.equal(c3.text, '17 dollars')

  // 2. Multi-turn clock + compound duration in workingMemory Deduction
  const stTransit = {
    ...createEmptySessionState(),
    facts: [
      {id: 't1', subject: 'user', field: 'time', role: 'regional train', value: '14:20', turn: 0, origin: 'told'},
      {id: 't2', subject: 'user', field: 'duration', role: 'journey', value: '1 hour 15 minutes', numValue: 75, unit: 'minute', scale: 'duration', canonicalValue: 75 / 1440, turn: 0, origin: 'told'}
    ]
  }
  const qArrive = readVisitorMessage('What time do I arrive?', reader).parts[0]
  const wmArrive = await buildWorkingMemory({sessionState: stTransit, partReading: qArrive, kb, enableDeduction: true})
  assert.equal(wmArrive.conclusions.length, 1)
  assert.equal(wmArrive.conclusions[0].answer, '15:35')

  // 3. Story delta arithmetic in single-turn & multi-turn Deduction
  const qStory = readVisitorMessage('Mina bought nine apricots and ate four. How many apricots are left?', reader).parts[0]
  const wmStory = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: qStory, kb, enableDeduction: true})
  assert.equal(wmStory.conclusions.length, 1)
  assert.equal(wmStory.conclusions[0].answer, '5 apricots')
})

test('Opus §3.5 & §3.8: KB inverse comparatives, clean reason-render casing/articles, and clean converse-book', async () => {
  const {reader, kb, cs} = await getRealEnv()

  // 1. Clean converse-book: zero hardcoded two-trip comparison questions
  assert(!Object.values(FIELD_QUESTIONS).some(q => /trips compare|enjoy more/i.test(q)))
  assert(!Object.values(MOVE_FOLLOWUPS.more).some(q => /trips compare|enjoy more/i.test(q)))

  // 2. KB inverse comparative chain: "Darius is taller than Lukas. Lukas is taller than Soren." -> "Who is shorter?" / "Is Soren shorter than Darius?"
  let rs = createEmptySessionState().reasonState
  rs = applyReasonAssert(rs, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Darius', object: 'Lukas', prop: 'taller'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Lukas', object: 'Soren', prop: 'taller'}).reason

  // Also test polysemous `longer` <-> `shorter` axis compatibility!
  let rsLen = createEmptySessionState().reasonState
  rsLen = applyReasonAssert(rsLen, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Trail North', object: 'Trail East', prop: 'longer'}).reason
  rsLen = applyReasonAssert(rsLen, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Trail East', object: 'Trail South', prop: 'longer'}).reason
  const polLen = solveReasonQuery(rsLen, {op: 'rop.check', rel: 'rel.more_than', subject: 'Trail South', object: 'Trail North', prop: 'shorter'})
  assert.equal(polLen.verdict, 'yes')

  const whShorter = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.more_than', subject: '', object: '', prop: 'shorter'}, {isWhQuestion: true})
  assert.equal(whShorter.verdict, 'yes')
  assert.equal(whShorter.openQuery, true)
  assert.deepEqual(whShorter.values, ['Soren'], 'Must preserve exact capitalized "Soren"')

  const qWhoShorter = readVisitorMessage('Who is shorter?', reader).parts[0]
  const wmShorter = await buildWorkingMemory({sessionState: {...createEmptySessionState(), reasonState: rs}, partReading: qWhoShorter, kb, enableDeduction: true})
  assert.equal(wmShorter.conclusions.length, 1)
  assert.equal(wmShorter.conclusions[0].answer, 'Soren')

  const qPolarInv = readVisitorMessage('Is Soren shorter than Darius?', reader).parts[0]
  const wmPolarInv = await buildWorkingMemory({sessionState: {...createEmptySessionState(), reasonState: rs}, partReading: qPolarInv, kb, enableDeduction: true})
  assert.equal(wmPolarInv.conclusions.length, 1)
  assert.equal(wmPolarInv.conclusions[0].verdict, 'yes')

  // 3. Clean `reason-render`: preserves casing ("Nadia", never "nadia") and never emits raw "has prop" / "has_prop"
  const unkVerdict = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.has_prop', subject: 'Nadia', object: 'left-handed'})
  const renderedUnk = await executeSelectedTool(
    {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}},
    {reasonState: {...rs, verdicts: {'verdict.1': unkVerdict}}}
  )
  assert(renderedUnk.outcome.reply.includes('Nadia'), `Expected cased "Nadia" in "${renderedUnk.outcome.reply}"`)
  assert(!/\bhas[_ ]prop\b/i.test(renderedUnk.outcome.reply), `Must never leak internal token in "${renderedUnk.outcome.reply}"`)

  // 4. Singular count noun indefinite article in KB (`"A beetle has 6 legs."` / `"An ant has 6 legs."`)
  const cat = createBrowserCatalog({
    recordsByDomain: {
      general: [
        {id: 'g1', fields: {name: 'beetle', legs: 6}, source: 'test-bio'},
        {id: 'g2', fields: {name: 'ant', legs: 6}, source: 'test-bio'}
      ]
    },
    commonsense: cs
  })
  const customKb = createKnowledgeBase({commonsense: cs, catalog: cat})
  const bBeetle = await customKb.find('beetle', 'knowledge.general')
  assert.equal(customKb.get({...bBeetle, query: 'beetle'}, 'kb.legs').body, 'A beetle has 6 legs.')
  const bAnt = await customKb.find('ant', 'knowledge.general')
  assert.equal(customKb.get({...bAnt, query: 'ant'}, 'kb.legs').body, 'An ant has 6 legs.')
})

test('Opus §3.6, §3.7 & §3.3: Graph connectivity + coordinated endpoints, knowledge-get Relation Guard, and non-silent turns', async () => {
  const {config, reader, kb} = await getRealEnv()

  // 1. Coordinated endpoints ("Oulu is connected to Vaasa and Pori.") + transitive reachability (yes / no / unknown)
  const rCoord = readVisitorMessage('Oulu is connected to Vaasa and Pori.', reader).parts[0]
  const wires = [
    wire('lit.oulu', 'vm.value', str('text', 'Oulu')),
    wire('lit.vp', 'vm.value', str('text', 'Vaasa and Pori')),
    wire('lit.pori', 'vm.value', str('text', 'Pori')),
    wire('lit.rauma', 'vm.value', str('text', 'Rauma')),
    wire('lit.brno', 'vm.value', str('text', 'Brno')),
    wire('lit.graz', 'vm.value', str('text', 'Graz'))
  ]
  const step1 = await executeSelectedTool(
    {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'lit.oulu', object: 'lit.vp'}},
    {reasonState: createEmptySessionState().reasonState, inputWires: wires, reading: rCoord, kb}
  )
  assert.equal(step1.outcome.count, 2, 'Coordinated second endpoints must assert BOTH (Oulu, Vaasa) and (Oulu, Pori)')

  let rs = step1.reasonState
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Pori', object: 'Rauma'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Brno', object: 'Graz'}).reason

  // Yes: Oulu -> Pori -> Rauma
  const qYes = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Vaasa', object: 'Rauma'})
  assert.equal(qYes.verdict, 'yes')
  assert.deepEqual(qYes.pathNodes, ['Vaasa', 'Oulu', 'Pori', 'Rauma'])

  // Open world: Vaasa and Graz are in separate stated edges without a complete graph declaration -> unknown; closedWorld: true -> no (`Astra §2`)
  const qNoOpen = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Vaasa', object: 'Graz'})
  assert.equal(qNoOpen.verdict, 'unknown')
  const qNo = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Vaasa', object: 'Graz'}, {closedWorld: true})
  assert.equal(qNo.verdict, 'no')

  // Unknown: Split was never mentioned in the graph
  const qUnk = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Vaasa', object: 'Split'})
  assert.equal(qUnk.verdict, 'unknown')

  // Also check workingMemory Deduction on path question
  const qPathPart = readVisitorMessage('Can I get from Vaasa to Rauma?', reader).parts[0]
  const wmPath = await buildWorkingMemory({sessionState: {...createEmptySessionState(), reasonState: rs}, partReading: qPathPart, kb, enableDeduction: true})
  assert.equal(wmPath.conclusions.length, 1)
  assert.equal(wmPath.conclusions[0].verdict, 'yes')

  // 2. `knowledge-get` Relation Guard: "What did I bake yesterday?" never names "currency"
  const qEpisodic = readVisitorMessage('What did I bake yesterday?', reader).parts[0]
  const batchStore = new Map()
  const epWires = [wire('lit.yest', 'vm.value', str('text', 'yesterday'))]
  await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'lit.yest', source: 'knowledge.places'}},
    {kb, inputWires: epWires, batchStore, stepNumber: 1, reading: qEpisodic}
  )
  const getGuard = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.currency', direction: 'direction.out'}},
    {kb, batchStore, stepNumber: 2, reading: qEpisodic}
  )
  assert.equal(getGuard.outcome.status, 'miss')
  assert.equal(getGuard.outcome.reply, "I don't know — I don't have information about that.")
  assert(!/currency/i.test(getGuard.outcome.reply))

  // 3. Non-silent turns: `reason-assert` without speech tool replies `"Noted."`
  const assertOnlyPolicy = {
    mode: 'vsaLLM',
    untrained: false,
    begin(ctx) {
      let done = false
      return (_enc, meta) => {
        if (done) return {stop: true, call: null}
        done = true
        const ws = meta.allVisibleWires ?? ctx.inputWires ?? []
        const sId = ws.find(w => w.type === 'vm.value' && get(w, 'text') === 'Rex')?.id
        const oId = ws.find(w => w.type === 'vm.value' && get(w, 'text') === 'collie')?.id
        return {
          stop: false,
          call: {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: sId, object: oId}}
        }
      }
    }
  }
  const notedRes = await runCognitiveTurn({message: 'Rex is a collie.', policy: assertOnlyPolicy, reader, kb, config})
  assert.equal(notedRes.replyText, 'Noted.')
  assert.equal(notedRes.exchange.policyEmptyStop, false)
})

test('Astra §1–§3 & §5: Stable multi-offer IDs, partial offer rejection/acceptance, multi-@wm scoring, ungraded social separation, and word/number boundary grading', async () => {
  const {config, reader, kb} = await getRealEnv()

  // 1. Word- & numeric-boundary matcher checks
  assert.equal(matchesExpectedSubstring('Noted.', 'no'), false, '"no" must NEVER match "Noted."')
  assert.equal(matchesExpectedSubstring("I don't know.", 'no'), false, '"no" must NEVER match "know"')
  assert.equal(matchesExpectedSubstring('No — the bag is heavier.', 'no'), true)
  assert.equal(matchesExpectedSubstring('The difference is 3.5 km.', '3'), false, '"3" must NEVER match "3.5"')
  assert.equal(matchesExpectedSubstring('The difference is 3 km.', '3'), true)

  // 2. Multi-offer stable IDs: open 2 offers (Krakow & Gdansk), reject ONLY Gdansk -> Krakow stays open & its openQuestion is promoted!
  let turnStage = 0
  const multiOfferPolicy = {
    mode: 'oracle-multi-offer',
    untrained: false,
    begin(ctx) {
      let step = 0
      return (_enc, meta) => {
        step++
        const ws = meta.allVisibleWires ?? ctx.inputWires ?? []
        const wm = meta.workingMemory ?? ctx.workingMemory
        const findLit = t => {
          const h = ws.find(w => w.type === 'vm.value' && get(w, 'text')?.toLowerCase() === t.toLowerCase())
          if (h) return h.id
          const id = 'lit.mo.' + t.replace(/\W+/g, '_')
          ws.push(wire(id, 'vm.value', str('text', t)))
          return id
        }
        if (turnStage === 0) {
          if (step === 1) return {stop: false, call: {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: findLit('2 nights'), role: findLit('Krakow'), unit: 'arg.none'}}}
          if (step === 2) return {stop: false, call: {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: findLit('5 nights'), role: findLit('Gdansk'), unit: 'arg.none'}}}
          return {stop: true, call: null}
        }
        if (turnStage === 1) {
          if (step === 1) return {stop: false, call: {type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: findLit('4 nights'), role: findLit('Krakow')}}}
          if (step === 2) return {stop: false, call: {type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: findLit('3 nights'), role: findLit('Gdansk')}}}
          return {stop: true, call: null}
        }
        if (turnStage === 2) {
          // Reject ONLY Gdansk; leave Krakow untouched!
          if (step === 1) {
            const gdanskOffer = (wm?.offers ?? []).find(o => o.summary.includes('Gdansk'))
            return {stop: false, call: {type: 'tool.session-apply-correction', args: {decision: 'confirm.reject', offer: gdanskOffer.id}}}
          }
          return {stop: true, call: null}
        }
        if (turnStage === 3) {
          // Accept the remaining Krakow offer, then in Part 2 render @wm.c*
          const words = (ctx.reading ?? []).flatMap(r => (r.sourceOrder ?? []).map(o => o.value.toLowerCase()))
          if (words.includes('yes') && step === 1) {
            const krakowOffer = (wm?.offers ?? [])[0]
            return {stop: false, call: {type: 'tool.session-apply-correction', args: {decision: 'confirm.accept', offer: krakowOffer.id}}}
          }
          if (words.includes('longer') && step === 1) {
            return {stop: false, call: {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: wm.conclusions[0].id}}}
          }
          return {stop: true, call: null}
        }
        return {stop: true, call: null}
      }
    }
  }

  const session = createCognitiveSession({policy: multiOfferPolicy, reader, kb, config})
  turnStage = 0
  await session.send('I spent 2 nights in Krakow and 5 nights in Gdansk.')
  turnStage = 1
  await session.send('Maybe update Krakow to 4 nights and Gdansk to 3 nights.')
  const stAfterTwoOffers = session.getState()
  assert.equal(stAfterTwoOffers.pendingOffers.length, 2)
  assert.notEqual(stAfterTwoOffers.pendingOffers[0].offerId, stAfterTwoOffers.pendingOffers[1].offerId)

  turnStage = 2
  const rejRes = await session.send('No, keep Gdansk as it was.')
  const stAfterPartialRej = session.getState()
  assert.equal(stAfterPartialRej.pendingOffers.length, 1, 'Untouched Krakow offer must remain open')
  assert(stAfterPartialRej.pendingOffers[0].summary.includes('Krakow'))
  assert.equal(
    stAfterPartialRej.openQuestion?.offerId,
    stAfterPartialRej.pendingOffers[0].offerId,
    'Closed Gdansk openQuestion must be replaced by untouched Krakow openQuestion'
  )

  // Honest evaluator grades partial multi-offer rejection as RIGHT (`expectedRemainingOffers: 1`)
  const partialRejGrade = gradeTurnOutcome(rejRes.exchange, {
    expectCorrectionRejected: true,
    expectedRemainingOffers: 1,
    expectUntouchedOffers: ['4 nights for Krakow'],
    rejectedOfferSummary: '3 nights for Gdansk'
  })
  assert.equal(partialRejGrade.correctionHandled, true)
  assert.equal(partialRejGrade.outcome3Way, 'right')

  // And verifies wrong offer target forces outcome3Way === 'wrong' even if "Do you mean" is in reply!
  const fakeWrongOfferGrade = gradeTurnOutcome(
    {
      replyText: 'Do you mean 4 nights for Split?',
      replyStatus: 'answered',
      policyEmptyStop: false,
      pendingOffersAfter: [{offerId: 'offer.9', summary: '4 nights for Split', targets: [{role: 'Split', after: '4 nights'}]}]
    },
    {
      expectCorrectionOffer: true,
      expectSubstrings: ['do you mean'],
      expectedOffer: {roles: ['Krakow'], values: ['4 nights']}
    }
  )
  assert.equal(fakeWrongOfferGrade.correctionHandled, false)
  assert.equal(fakeWrongOfferGrade.outcome3Way, 'wrong', 'Wrong offer target must NEVER pass as right')

  turnStage = 3
  const accRes = await session.send('Yes. So which was longer?')
  assert(accRes.replyText.includes('Gdansk'), `Expected Gdansk (5) > Krakow (4), got: ${accRes.replyText}`)

  // Multi-@wm.* scoring: BOTH `wm.offer1` and `wm.c1` in Turn 4 are scored (2 hits, zero last-write overwrite!)
  const multiWmGrade = gradeTurnOutcome(accRes.exchange, {
    expectCorrectionApplied: true,
    expectedRemainingOffers: 0,
    expectedTargets: [{role: 'Krakow', before: '2 nights', after: '4 nights'}],
    expectSubstrings: ['gdansk'],
    expectedWmChoices: [
      {op: 'tool.session-apply-correction', kindPrefix: 'wm.offer', targetIndex: 1},
      {op: 'tool.reason-render', kindPrefix: 'wm.c', targetIndex: 1}
    ]
  })
  assert.equal(multiWmGrade.wmPositionHits.length, 2, 'Both @wm.* choices in the turn must be scored')
  assert(multiWmGrade.wmPositionHits.every(h => h.correct))

  // 3. Ungraded 0-criterion social conversations & empty-policy statement turns in `evaluateConversationSuite`
  const emptyStopPolicy = {
    mode: 'vsaLLM',
    untrained: false,
    begin: () => () => ({stop: true, call: null})
  }
  const suite = [
    {id: 'social-only-1', turns: [{visitor: 'Hello there!'}]},
    {id: 'statement-1', turns: [{visitor: 'My uncle Dario is a carpenter.', expectStoredFacts: [{role: 'Dario', field: 'work', value: 'carpenter'}]}]}
  ]
  const evalRep = await evaluateConversationSuite({
    suite,
    systemName: 'empty-stop-check',
    kb,
    disclosure: {assetColdLoadMs: 42.5},
    createAdapter: () => createCognitiveSession({policy: emptyStopPolicy, reader, kb, config})
  })
  assert.equal(evalRep.counts.ungradedConversations, 1, '0-graded-turn social conversation must be counted in ungradedConversations')
  assert.equal(evalRep.counts.gradedConversations, 1)
  assert.equal(evalRep.counts.conversationsResolved, 0, 'Empty STOP must resolve 0 conversations!')
  assert.equal(evalRep.counts.emptyPolicyTurns, 2)
  assert.equal(evalRep.assetColdLoadMs, 42.5)
  assert(evalRep.sessionCreateMs < 50)
  assert.equal(evalRep.traces[1].policyEmptyStop, true)
  assert.equal(evalRep.traces[1].gradeReason, 'policy-empty-stop-on-statement')
})
