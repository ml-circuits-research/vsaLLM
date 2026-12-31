import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'

import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires, projectPartReading} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {farewellGuardStats} from '../src/tools/converse.mjs'
import {replayConversation, verifyReplayedTurnOutcome, createEpisodeFeatureExtractor} from '../training/replay-and-pack.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

let sharedEnvPromise = null
async function getEnv() {
  if (!sharedEnvPromise) {
    sharedEnvPromise = (async () => {
      const config = await compileVsaLlmMenu()
      const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
      const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBuf})
      const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
      const catalog = openNodeCatalog(CATALOG_DIR)
      const kb = createKnowledgeBase({commonsense: cs, catalog})
      return {config, reader, kb}
    })()
  }
  return sharedEnvPromise
}

async function solveMessageWm(prompt, reader, kb) {
  const m = readVisitorMessage(prompt, reader)
  const hist = m.parts.slice(0, -1).map((r, idx) => ({turn: 0, partIndex: idx, sameTurnPrefix: true, reading: r}))
  return buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: hist,
    partReading: m.parts.at(-1),
    kb,
    enableDeduction: true
  })
}

test('Commit 2E-2 (1): Typed story operations validated on 20 generated wordings EACH (`5 × 20 = 100` wordings — `Opus §2`, `Astra §3`)', async () => {
  const {reader, kb} = await getEnv()

  // (A) 20 generated `set` balance-vs-difference & multi-owner isolation wordings (`Astra §3`)
  const ownersA = ['Ana', 'Bram', 'Cleo', 'Doran', 'Elke']
  const ownersB = ['Finn', 'Greta', 'Hugo', 'Ines', 'Joris']
  const items = ['apples', 'pears', 'marbles', 'stamps']
  let countSet = 0
  for (let i = 0; i < 20; i++) {
    const o1 = ownersA[i % ownersA.length]
    const o2 = ownersB[i % ownersB.length]
    const it = items[Math.floor(i / 5) % items.length]
    const initN = 4 + i
    const nowN = initN + 3 + (i % 5)
    const otherN = 10 + i

    // Pair 1: Updated `set` balance ("How many does X have?") vs Difference ("How many more does X have?")
    const pBal = `${o1} had ${initN} ${it} and now has ${nowN} ${it}. How many ${it} does ${o1} have?`
    const wmBal = await solveMessageWm(pBal, reader, kb)
    assert.equal(wmBal.conclusions[0]?.diff, nowN, `[set-bal-${i}] "${pBal}" -> got ${wmBal.conclusions[0]?.answer}`)

    const pDiff = `${o1} had ${initN} ${it} and now has ${nowN} ${it}. How many more ${it} does ${o1} have?`
    const wmDiff = await solveMessageWm(pDiff, reader, kb)
    assert.equal(wmDiff.conclusions[0]?.diff, nowN - initN, `[set-diff-${i}] "${pDiff}" -> got ${wmDiff.conclusions[0]?.answer}`)

    // Pair 2: Same question after adding a second owner (`Astra §3`)
    const pTwo = `${o1} has ${nowN} ${it}. ${o2} has ${otherN} ${it}. How many ${it} does ${o1} have?`
    const wmTwo = await solveMessageWm(pTwo, reader, kb)
    assert.equal(wmTwo.conclusions[0]?.diff, nowN, `[set-2owner-${i}] "${pTwo}" -> got ${wmTwo.conclusions[0]?.answer}`)
    countSet++
  }
  assert.equal(countSet, 20)

  // Unit-vs-item separation (`"liters of milk"` !== `"liters of water"`, `Astra §3`)
  const wmMilk = await solveMessageWm(
    'Ana had 5 liters of milk and 3 liters of water. Ana drank 2 liters of milk. How many liters of milk does Ana have?',
    reader,
    kb
  )
  assert.equal(wmMilk.conclusions[0]?.diff, 3)

  // (B) 20 generated `multiply(groups, perGroup) - loss` wordings (`Opus §2`)
  const multTemplates = [
    (g, p, l, c, it, q) => `A farmer filled ${g} ${c} with ${p} ${it} each, then sold ${l} ${it}. ${q}`,
    (g, p, l, c, it, q) => `${g} ${c} hold ${p} ${it} each and ${l} ${it} broke. ${q}`,
    (g, p, l, c, it, q) => `Nora packed ${g} ${c} of ${p} ${it} and gave ${l} ${it} to Leo. ${q}`,
    (g, p, l, c, it, q) => `Ivo bought ${g} ${c} containing ${p} ${it} each and used ${l} ${it}. ${q}`,
    (g, p, l, c, it, q) => `There are ${g} ${c} with ${p} ${it} each, and ${l} ${it} went bad. ${q}`
  ]
  const containers = ['baskets', 'jars', 'crates', 'boxes']
  const goods = ['apricots', 'candles', 'lemons', 'muffins']
  const remainQs = [
    it => `How many ${it} are left?`,
    it => `How many ${it} remain?`,
    it => `How many good ${it} are there?`,
    it => `How many ${it} are still whole?`
  ]
  for (let i = 0; i < 20; i++) {
    const g = 3 + (i % 6)
    const p = 4 + (i % 7)
    const l = 2 + (i % 5)
    const c = containers[i % containers.length]
    const it = goods[Math.floor(i / 5) % goods.length]
    const tmpl = multTemplates[i % multTemplates.length]
    const qStr = remainQs[i % remainQs.length](it)
    const prompt = tmpl(g, p, l, c, it, qStr)
    const wmM = await solveMessageWm(prompt, reader, kb)
    assert.equal(wmM.conclusions[0]?.diff, g * p - l, `[mult-${i}] "${prompt}" -> got ${wmM.conclusions[0]?.answer}`)
  }

  // Also test spelled-out initial group count (`"Twelve jars hold 3 candles each and 5 candles broke. How many candles are still whole?"`)
  const wmTwelve = await solveMessageWm(
    'Twelve jars hold 3 candles each and 5 candles broke. How many candles are still whole?',
    reader,
    kb
  )
  assert.equal(wmTwelve.conclusions[0]?.diff, 31)

  // (C) 20 generated `add` / `remove` & two-person transfer wordings (`Opus §2`, `Astra §3`)
  const lossVerbs = ['sold', 'lost', 'ate', 'gave', 'donated']
  for (let i = 0; i < 20; i++) {
    const s = ownersA[i % ownersA.length]
    const r = ownersB[i % ownersB.length]
    const it = items[i % items.length]
    const startS = 20 + i
    const startR = 5 + (i % 6)
    const delta = 3 + (i % 7)
    const v = lossVerbs[i % lossVerbs.length]
    if (v === 'gave' || v === 'donated') {
      const pSender = `${s} had ${startS} ${it} and ${r} had ${startR} ${it}. ${s} ${v} ${delta} ${it} to ${r}. How many ${it} does ${s} have?`
      const pRecip = `${s} had ${startS} ${it} and ${r} had ${startR} ${it}. ${s} ${v} ${delta} ${it} to ${r}. How many ${it} does ${r} have?`
      assert.equal((await solveMessageWm(pSender, reader, kb)).conclusions[0]?.diff, startS - delta, `[xfer-s-${i}] ${pSender}`)
      assert.equal((await solveMessageWm(pRecip, reader, kb)).conclusions[0]?.diff, startR + delta, `[xfer-r-${i}] ${pRecip}`)
    } else {
      const pLoss = `${s} had ${startS} ${it}, found 4 ${it}, and ${v} ${delta} ${it}. How many ${it} does ${s} have left?`
      assert.equal((await solveMessageWm(pLoss, reader, kb)).conclusions[0]?.diff, startS + 4 - delta, `[add-rem-${i}] ${pLoss}`)
    }
  }

  // (D) 20 generated rational `fraction(k/n)` & fractional two-person transfer wordings (`Opus §2`, `Astra §3`)
  const fracSpecs = [
    {phrase: 'a half of them', num: 1, den: 2, mult: 12},
    {phrase: 'a third of them', num: 1, den: 3, mult: 24},
    {phrase: 'two thirds of them', num: 2, den: 3, mult: 27},
    {phrase: 'a quarter of them', num: 1, den: 4, mult: 40},
    {phrase: 'three quarters of them', num: 3, den: 4, mult: 36},
    {phrase: 'a fifth of them', num: 1, den: 5, mult: 35},
    {phrase: 'two fifths of them', num: 2, den: 5, mult: 30},
    {phrase: 'three eighths of them', num: 3, den: 8, mult: 32},
    {phrase: 'a sixth of them', num: 1, den: 6, mult: 30},
    {phrase: 'three tenths of them', num: 3, den: 10, mult: 50}
  ]
  for (let i = 0; i < 20; i++) {
    const fs = fracSpecs[i % fracSpecs.length]
    const stock = fs.mult * (1 + (i >= 10 ? 1 : 0))
    const s = ownersA[i % ownersA.length]
    const r = ownersB[i % ownersB.length]
    const it = items[i % items.length]
    const taken = (stock * fs.num) / fs.den
    if (i % 2 === 0) {
      const pFrac = `${s} had ${stock} ${it} and lost ${fs.phrase}. How many ${it} are left?`
      const wmF = await solveMessageWm(pFrac, reader, kb)
      assert.equal(wmF.conclusions[0]?.diff, stock - taken, `[frac-${i}] "${pFrac}" -> got ${wmF.conclusions[0]?.answer}`)
    } else {
      // Fractional two-person transfer updates BOTH sender AND recipient (`Astra §3`)!
      const rInit = 4 + i
      const pXferR = `${s} had ${stock} ${it} and ${r} had ${rInit} ${it}. ${s} gave ${fs.phrase} to ${r}. How many ${it} does ${r} have?`
      const pXferS = `${s} had ${stock} ${it} and ${r} had ${rInit} ${it}. ${s} gave ${fs.phrase} to ${r}. How many ${it} does ${s} have?`
      assert.equal((await solveMessageWm(pXferR, reader, kb)).conclusions[0]?.diff, rInit + taken, `[frac-xfer-r-${i}] ${pXferR}`)
      assert.equal((await solveMessageWm(pXferS, reader, kb)).conclusions[0]?.diff, stock - taken, `[frac-xfer-s-${i}] ${pXferS}`)
    }
  }

  // Also verify Step-5 `tool.reason-calc(calcop.sub, "24", "third")` on `"Nell had 24 stamps and lost a third of them"` returns `16` (NEVER `23.67`!)
  const nellRead = readVisitorMessage('Nell had 24 stamps and lost a third of them. How many stamps are left?', reader).parts.at(-1)
  const nellCalc = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: 'literal.24', b: 'literal.third'}},
    {stepNumber: 1, reasonState: createEmptySessionState().reasonState, inputWires: buildPartInputWires(nellRead).wires, reading: nellRead, kb}
  )
  assert.equal(nellCalc.outcome.status, 'found')
  assert.equal(nellCalc.outcome.items[0].value, 16)
  assert.equal(nellCalc.outcome.reply, '16.')

  // (E) 20 generated spoken clock `"X to Y"` / `"X past Y"` + duration wordings (`Opus §2`)
  const clockCases = [
    ['ten to eight', 95, '9:25'],
    ['twenty past five', 100, '7:00'],
    ['quarter to six', 50, '6:35'],
    ['half past four', 85, '5:55'],
    ['five past nine', 70, '10:15'],
    ['twenty-five to seven', 55, '7:30'],
    ['quarter past three', 90, '4:45'],
    ['ten past eleven', 65, '12:15'],
    ['five to ten', 40, '10:35'],
    ['twenty to nine', 75, '9:55'],
    ['twenty-five past two', 50, '3:15'],
    ['half past seven', 110, '9:20'],
    ['quarter to four', 45, '4:30'],
    ['ten to six', 80, '7:10'],
    ['five past one', 115, '3:00'],
    ['twenty past eight', 55, '9:15'],
    ['quarter past ten', 75, '11:30'],
    ['half past nine', 40, '10:10'],
    ['twenty to three', 60, '3:40'],
    ['eight o\'clock', 45, '8:45']
  ]
  for (let i = 0; i < clockCases.length; i++) {
    const [spoken, durMin, expectedEnd] = clockCases[i]
    const evNoun = ['film', 'concert', 'seminar', 'train'][i % 4]
    const prompt = `The ${evNoun} starts at ${spoken} and lasts ${durMin} minutes. When does it end?`
    const wmClk = await solveMessageWm(prompt, reader, kb)
    assert.equal(wmClk.conclusions[0]?.answer, expectedEnd, `[clock-${i}] "${prompt}" -> got ${wmClk.conclusions[0]?.answer}`)
  }

  // Also verify Step-5 `tool.reason-calc(calcop.time_add, a: "literal.ten", b: "literal.95")` on `"ten to eight"` + `"95 minutes"` -> `9:25`!
  const filmRead = readVisitorMessage('The film starts at ten to eight and lasts 95 minutes. When does it end?', reader).parts.at(-1)
  const filmCalc = await executeSelectedTool(
    {type: 'tool.reason-calc', args: {op: 'calcop.time_add', a: 'literal.ten', b: 'literal.95'}},
    {stepNumber: 1, reasonState: createEmptySessionState().reasonState, inputWires: buildPartInputWires(filmRead).wires, reading: filmRead, kb}
  )
  assert.equal(filmCalc.outcome.status, 'found')
  assert.equal(filmCalc.outcome.items[0].text, '9:25')
  assert.equal(filmCalc.outcome.reply, '9:25.')
})

test('Commit 2E-2 (2): Kinship grandfather, `"day following Sunday"`, Nairobi city dedup, `"name is plants"` guard & grammatical farewell guard (`Opus §1, §2`, `Astra §5`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. Kinship ("Oriel is the father of Pim. Pim is the mother of Sabe. Who is Sabe's grandfather?") -> Oriel on BOTH WM and tool.reason-query!
  const kinMsg = "Oriel is the father of Pim. Pim is the mother of Sabe. Who is Sabe's grandfather?"
  const wmKin = await solveMessageWm(kinMsg, reader, kb)
  assert.equal(wmKin.conclusions[0]?.answer, 'Oriel')

  const kinFull = readVisitorMessage(kinMsg, reader).fullReading
  const kinStep = await executeSelectedTool(
    {type: 'tool.reason-query', args: {op: 'rop.belief', rel: 'rel.has_prop', subject: 'Sabe', object: 'arg.none', prop: 'arg.none'}},
    {stepNumber: 1, reasonState: createEmptySessionState().reasonState, workingMemory: wmKin, inputWires: buildPartInputWires(kinFull).wires, reading: kinFull, kb}
  )
  assert.equal(kinStep.outcome.status, 'found')
  assert.deepEqual(kinStep.reasonState.verdicts['verdict.1'].values, ['Oriel'])

  // 2. Cycle lookup ("The day following Sunday is?" -> Monday; "The day preceding Monday is?" -> Sunday)
  const wmSun = await solveMessageWm('The day following Sunday is?', reader, kb)
  assert.equal(wmSun.conclusions[0]?.answer, 'Monday')
  const wmMonPrev = await solveMessageWm('The day preceding Monday is?', reader, kb)
  assert.equal(wmMonPrev.conclusions[0]?.answer, 'Sunday')

  // 3. Nairobi single-city cross-source deduplication (`k.geo.city` vs `k.city-records.city` for Nairobi, Kenya)
  const nairobiBatch = await kb.find('Nairobi', 'knowledge.places')
  const nairobiPop = kb.get({...nairobiBatch, query: 'Nairobi'}, 'kb.population')
  assert.equal(nairobiPop.status, 'found')
  assert.equal(Boolean(nairobiPop.multiHolder), false, `Same city Nairobi in Kenya must not emit multiHolder: ${nairobiPop.body}`)
  assert.match(nairobiPop.body, /^The population of Nairobi is 3,010,000\.$/)

  // 4. `"Your name is plants"` guard + `"So what is my name then?"` 1st-person recall subject resolution (`Opus §1`)
  const plantsRead = readVisitorMessage('I water plants.', reader).parts[0]
  const remPlants = await executeSelectedTool(
    {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', role: 'arg.none', value: 'literal.plants', unit: 'arg.none'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), inputWires: buildPartInputWires(plantsRead).wires, reading: plantsRead, kb}
  )
  assert.equal(remPlants.outcome.status, 'rejected', '"I water plants." must NEVER store "plants" into field.name')

  const myNameRead = readVisitorMessage('So what is my name then?', reader).parts[0]
  const recMyName = await executeSelectedTool(
    {type: 'tool.session-recall', args: {subject: 'party.assistant', field: 'field.name', role: 'arg.none'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), inputWires: buildPartInputWires(myNameRead).wires, reading: myNameRead, kb}
  )
  assert.equal(recMyName.outcome.status, 'miss')
  assert.equal(recMyName.outcome.subject, 'user')
  assert.match(recMyName.outcome.reply, /haven't told me your name/i)

  // 5. Grammatical farewell signal in `Reading` + `farewellGuardStats()` (`Astra §5`, `Opus §1`)
  farewellGuardStats().reset()
  const byeRead = readVisitorMessage('Bye!', reader).parts[0]
  assert.equal(projectPartReading(byeRead).sentences[0]?.sentenceAct, 'farewell')
  assert.equal(projectPartReading(byeRead).farewellCheck.isFarewellCompatible, true)
  const byeSay = await executeSelectedTool(
    {type: 'tool.dialog-say', args: {act: 'act.farewell', topic: 'topic.other', tone: 'tone.warm', move: 'move.close', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), workingMemory: {doubts: [], offers: [], nothings: []}, inputWires: buildPartInputWires(byeRead).wires, reading: byeRead, kb}
  )
  assert.equal(byeSay.outcome.talkUpdate.act, 'farewell', 'Genuine short farewell "Bye!" must NOT be suppressed')

  // Short 1-word non-farewell request ("Coffee.") MUST be caught by grammatical farewell incompatibility
  const shortReqRead = readVisitorMessage('Coffee.', reader).parts[0]
  assert.equal(projectPartReading(shortReqRead).farewellCheck.isFarewellCompatible, false)
  const shortSay = await executeSelectedTool(
    {type: 'tool.dialog-say', args: {act: 'act.farewell', topic: 'topic.other', tone: 'tone.neutral', move: 'move.close', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}},
    {stepNumber: 1, sessionState: createEmptySessionState(), workingMemory: {doubts: [], offers: [], nothings: []}, inputWires: buildPartInputWires(shortReqRead).wires, reading: shortReqRead, kb}
  )
  assert.notEqual(shortSay.outcome.talkUpdate.act, 'farewell')
  assert.equal(shortSay.outcome.farewellGuardActed, true)
  assert.equal(shortSay.outcome.originalHints?.act, 'act.farewell')
  assert.deepEqual(
    {checked: farewellGuardStats().checked, allowed: farewellGuardStats().allowed, rewritten: farewellGuardStats().rewritten},
    {checked: 2, allowed: 1, rewritten: 1}
  )
})

test('Commit 2E-2 (3): `replayConversation` outcome & state-delta verification gate (`Astra §6`)', async () => {
  const {config, reader, kb} = await getEnv()
  const helper = createEpisodeFeatureExtractor(config)

  // 1. Valid calculation matching `expectedAnswer: '187'` passes as `label_verified`
  const goodCalc = {
    id: 'pack-good-calc',
    turns: [
      {
        say: 'Starting with 90 packets, I receive 97 extra. Find the combined count.',
        drawn: 'nothing',
        expectedAnswer: '187',
        calls: [{type: 'tool.reason-calc', args: {op: 'calcop.add', a: 'literal.90', b: 'literal.97'}}]
      }
    ]
  }
  const repGood = await replayConversation(goodCalc, {config, reader, kb, featureHelper: helper})
  assert.equal(repGood.ok, true)
  assert.equal(repGood.steps[0].verificationKind, 'label_verified')
  assert.equal(repGood.steps[0].toolCorrected, false)

  // 2. Wrong non-rejected calculation (`90 - 97 = -7` when `expectedAnswer: '187'`) MUST be rejected from packing!
  const wrongCalc = {
    id: 'pack-wrong-calc',
    turns: [
      {
        say: 'Starting with 90 packets, I receive 97 extra. Find the combined count.',
        drawn: 'nothing',
        expectedAnswer: '187',
        calls: [{type: 'tool.reason-calc', args: {op: 'calcop.sub', a: 'literal.90', b: 'literal.97'}}]
      }
    ]
  }
  const repWrong = await replayConversation(wrongCalc, {config, reader, kb, featureHelper: helper})
  assert.equal(repWrong.ok, false)
  assert.equal(repWrong.droppedReasons['outcome-mismatch:expected-answer-missing'], 1)

  // 3. Unintended `knowledge-get` miss (when gold is NOT `unknown`/`abstain`) MUST be rejected from packing!
  const blockedKbConv = {
    id: 'pack-blocked-kb',
    turns: [
      {
        say: 'How many legs does a spider have?',
        drawn: 'nothing',
        calls: [
          {type: 'tool.knowledge-find', args: {query: 'literal.spider', source: 'knowledge.general'}},
          {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.capital', direction: 'direction.out'}}
        ]
      }
    ]
  }
  const repBlocked = await replayConversation(blockedKbConv, {config, reader, kb, featureHelper: helper})
  assert.equal(repBlocked.ok, false)
  assert.equal(repBlocked.droppedReasons['outcome-mismatch:kb-guard-blocked'], 1)

  // 4. Gold `unknown` / `abstain` target (`expectedVerdict: 'unknown'`) is explicitly ALLOWED when outcome abstains!
  const validUnknown = {
    id: 'pack-valid-unknown',
    expectedVerdict: 'unknown',
    turns: [
      {
        say: 'Every frib is a stell. Zorla is a stell. Is Zorla a frib?',
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.frib', object: 'literal.stell'}},
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'literal.Zorla', object: 'literal.stell'}},
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: 'literal.Zorla', object: 'literal.frib'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.3'}}
        ]
      }
    ]
  }
  const repUnk = await replayConversation(validUnknown, {config, reader, kb, featureHelper: helper})
  assert.equal(repUnk.ok, true)
  assert.equal(repUnk.steps[0].verificationKind, 'label_verified')
})

test('Commit 2E-3 (4): Adversarial auditor BLOCKER 1 + HIGH 1 + HIGH 2 + elliptical replay parity regression tests', async () => {
  const {config, reader, kb} = await getEnv()
  const helper = createEpisodeFeatureExtractor(config)

  // BLOCKER 1 — Repro 1: Possession story with distractor item ("5 liters of milk" vs "2 liters of water") -> 5 (NEVER 3!)
  const wmRepro1 = await solveMessageWm(
    'Ana had 5 liters of milk. Ana bought 2 liters of water. How many liters of milk are left?',
    reader,
    kb
  )
  assert.equal(wmRepro1.conclusions[0]?.diff, 5, `Repro 1 expected 5, got ${wmRepro1.conclusions[0]?.answer}`)

  // BLOCKER 1 — Repro 2: Two owners ("Ana had 10 apples. Dan had 3 apples. How many apples are left for Ana?") -> 10 (NEVER 7!)
  const wmRepro2 = await solveMessageWm(
    'Ana had 10 apples. Dan had 3 apples. How many apples are left for Ana?',
    reader,
    kb
  )
  assert.equal(wmRepro2.conclusions[0]?.diff, 10, `Repro 2 expected 10, got ${wmRepro2.conclusions[0]?.answer}`)

  // BLOCKER 1 — Repro 3: WH + unit subject ("How many liters of milk are left?") -> 2 (NEVER null / "liters" owner!)
  const wmRepro3 = await solveMessageWm(
    'Ana had 3 liters of milk and 5 liters of water. She drank 1 liter of milk. How many liters of milk are left?',
    reader,
    kb
  )
  assert.equal(wmRepro3.conclusions[0]?.diff, 2, `Repro 3 expected 2, got ${wmRepro3.conclusions[0]?.answer}`)

  // HIGH 1 — Repro 4: Synonym-bridged inverse comparatives ("harder" <-> "difficult" <-> "easier") with incomparable minima -> unknown (NEVER "Arithmetic"!)
  const repro4Msg = 'Algebra is harder than Calculus. Arithmetic is easier than Algebra. Who is easier?'
  const wmRepro4 = await solveMessageWm(repro4Msg, reader, kb)
  assert.equal(
    wmRepro4.conclusions.filter(c => c.kind === 'qualitative-comparative').length,
    0,
    `Repro 4 must abstain (incomparable minima), got ${JSON.stringify(wmRepro4.conclusions)}`
  )
  const r4Parts = readVisitorMessage(repro4Msg, reader)
  let rs4 = createEmptySessionState().reasonState
  const r4Assert = await executeSelectedTool(
    {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Algebra', object: 'Calculus', prop: 'harder'}},
    {stepNumber: 1, reasonState: rs4, inputWires: buildPartInputWires(r4Parts.parts[0]).wires, reading: r4Parts.parts[0], kb}
  )
  rs4 = r4Assert.reasonState
  assert.equal(rs4.premises.length, 1)
  const r4SecondAssert = await executeSelectedTool(
    {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Arithmetic', object: 'Algebra', prop: 'easier'}},
    {stepNumber: 2, reasonState: rs4, inputWires: buildPartInputWires(r4Parts.parts[0]).wires, reading: r4Parts.parts[0], kb}
  )
  rs4 = r4SecondAssert.reasonState
  assert.deepEqual(rs4.premises.map(p => [p.subject, p.object, p.prop]), [
    ['algebra', 'calculus', 'harder'], ['arithmetic', 'algebra', 'easier']
  ])
  const r4Query = await executeSelectedTool(
    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: 'arg.none', object: 'arg.none', prop: 'easier'}},
    {stepNumber: 3, reasonState: rs4, workingMemory: wmRepro4, inputWires: buildPartInputWires(r4Parts.parts.at(-1)).wires, reading: r4Parts.parts.at(-1), kb}
  )
  assert.equal(r4Query.outcome.status, 'miss', 'Repro 4 tool.reason-query WH extremum must return miss/unknown')
  assert.equal(r4Query.reasonState.verdicts['verdict.3'].verdict, 'unknown')

  // HIGH 1 — Repro 5: Transitive synonym-bridged chain ("Calculus > Algebra" & "Arithmetic < Algebra") -> Is Calculus harder than Arithmetic? -> yes!
  const repro5Msg = 'Calculus is harder than Algebra. Arithmetic is easier than Algebra. Is Calculus harder than Arithmetic?'
  const wmRepro5 = await solveMessageWm(repro5Msg, reader, kb)
  assert.equal(wmRepro5.conclusions[0]?.verdict, 'yes', `Repro 5 expected yes, got ${JSON.stringify(wmRepro5.conclusions)}`)

  // HIGH 2 — Reject ALL `miss` outcomes when `!expectsAbstainOrUnknown && !scriptedAbstentionCall`
  const recallMissConv = {
    id: 'pack-recall-miss',
    turns: [
      {
        say: 'Where do I live?',
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.city', role: 'arg.none'}}]
      }
    ]
  }
  const repRecallMiss = await replayConversation(recallMissConv, {config, reader, kb, featureHelper: helper})
  assert.equal(repRecallMiss.ok, false)
  assert.equal(repRecallMiss.droppedReasons['outcome-mismatch:session-recall-miss'], 1)

  const findMissCheck = verifyReplayedTurnOutcome({
    conv: {id: 'c-find-miss'},
    turn: {say: 'What is Xyzzyplugh?'},
    turnIndex: 0,
    isFinalTurn: true,
    prevState: createEmptySessionState(),
    nextState: createEmptySessionState(),
    calls: [{type: 'tool.knowledge-find', args: {query: 'literal.Xyzzyplugh', source: 'knowledge.general'}}],
    outcomes: [{status: 'miss', reply: "I don't know."}]
  })
  assert.equal(findMissCheck.ok, false)
  assert.equal(findMissCheck.reason, 'outcome-mismatch:knowledge-find-miss')

  const renderMissCheck = verifyReplayedTurnOutcome({
    conv: {id: 'c-render-miss', expectedVerdict: 'yes'},
    turn: {say: 'Is Zorla a frib?'},
    turnIndex: 0,
    isFinalTurn: true,
    prevState: createEmptySessionState(),
    nextState: createEmptySessionState(),
    calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}],
    outcomes: [{status: 'miss', reply: "I don't know — I don't have enough evidence."}]
  })
  assert.equal(renderMissCheck.ok, false)
  assert.equal(renderMissCheck.reason, 'outcome-mismatch:reason-render-miss')

  // HIGH 2 — Opposite-polarity rendered reply MUST NOT be masked by an intermediate `queryVerdicts` entry!
  const maskedYesCheck = verifyReplayedTurnOutcome({
    conv: {id: 'c-masked-yes', expectedVerdict: 'yes'},
    turn: {say: 'Is A B?'},
    turnIndex: 0,
    isFinalTurn: true,
    prevState: createEmptySessionState(),
    nextState: createEmptySessionState(),
    calls: [
      {type: 'tool.reason-query', args: {}},
      {type: 'tool.reason-render', args: {}}
    ],
    outcomes: [
      {status: 'found', verdict: 'yes'},
      {status: 'found', reply: 'No, A is not B.'}
    ]
  })
  assert.equal(maskedYesCheck.ok, false)
  assert.equal(maskedYesCheck.reason, 'outcome-mismatch:expected-yes')

  const maskedNoCheck = verifyReplayedTurnOutcome({
    conv: {id: 'c-masked-no', expectedVerdict: 'no'},
    turn: {say: 'Is A B?'},
    turnIndex: 0,
    isFinalTurn: true,
    prevState: createEmptySessionState(),
    nextState: createEmptySessionState(),
    calls: [
      {type: 'tool.reason-query', args: {}},
      {type: 'tool.reason-render', args: {}}
    ],
    outcomes: [
      {status: 'found', verdict: 'no'},
      {status: 'found', reply: 'Yes, A is B.'}
    ]
  })
  assert.equal(maskedNoCheck.ok, false)
  assert.equal(maskedNoCheck.reason, 'outcome-mismatch:expected-no')

  // Turn-2 elliptical KB follow-up (`history: partHistory` parity in `replayConversation`)
  const ellipticalConv = {
    id: 'pack-elliptical-kb',
    turns: [
      {
        say: 'What is the capital of Chile?',
        drawn: 'nothing',
        expectedAnswer: 'Santiago',
        calls: [
          {type: 'tool.knowledge-find', args: {query: 'literal.Chile', source: 'knowledge.places'}},
          {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.capital', direction: 'direction.out'}}
        ]
      },
      {
        say: 'And of Mongolia?',
        drawn: 'nothing',
        expectedAnswer: 'Ulaanbaatar',
        calls: [
          {type: 'tool.knowledge-find', args: {query: 'literal.Mongolia', source: 'knowledge.places'}},
          {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.other', direction: 'direction.out'}}
        ]
      }
    ]
  }
  const repElliptical = await replayConversation(ellipticalConv, {config, reader, kb, featureHelper: helper})
  assert.equal(repElliptical.ok, true, `Elliptical KB replay failed: ${JSON.stringify(repElliptical.droppedReasons)}`)
  assert.equal(repElliptical.steps.at(-1).verificationKind, 'label_verified')
})
