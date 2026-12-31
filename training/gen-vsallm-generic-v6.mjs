#!/usr/bin/env node
// Clean Public-`train` & Sourced SOPLang `knowledgeBase` Batch Generator, Independent Oracle Verifier,
// and Metamorphic Swap Auditor for `vsallm-generic-v6` (`training/gen-vsallm-generic-v6.mjs`).
//
// Builds `/home/salboaie/work/sopworlds/.worktrees/vsallm-v5-data/runs/batches/vsallm-generic-v6/`:
//   - `authored/train.jsonl` (`8,000` multi-turn & `3+`-premise single-turn conversations)
//   - `authored/val.jsonl`   (`800` disjoint whole-conversation validation conversations, `0` 5-gram overlap with train)
//   - `manifest.json`, `sources.json`, `README.md`, and `audit-report.json`

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {runCognitiveTurn} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, parseClockTime} from '../src/kb/index.mjs'
import {NUMBER_WORDS} from '../src/kb/grammar.mjs'
import {parseNumberToken} from '../src/kb/units.mjs'
import {indefiniteArticleFor} from '../src/kb/lexicon.mjs'
import {areFieldsCompatibleForRecall} from '../src/tools/session-facts.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'
import {
  createRng,
  normSentence,
  fiveGramsOf,
  buildV6CatalogAndPublicTrainPools,
  verifySpatial2DByCoordinateRealizations,
  verifyGraphByIndependentMatrix,
  verifyComparativeByPoset,
  verifyKinshipByIndependentTree,
  verifyDeductiveByTruthModels,
  verifyArithmeticAndClockIndependent,
  auditLegacyFarewellRows
} from './v6-catalog-and-oracles.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../sop-llm-dataset')) ? resolve(ROOT, '..') : resolve(ROOT, '../..')
const DEFAULT_BATCH_DIR = resolve(ROOT, 'runs/batches/vsallm-generic-v6')

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const CHECK_BATCH_PY = resolve(SOPWORLDS, 'wireVM-webmeet/tools/check-batch.py')
const CASES_ROOT = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')

const LETTER_DESIGNATORS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W']
const COMPASS_8 = ['north', 'south', 'east', 'west', 'northeast', 'northwest', 'southeast', 'southwest']
const TABLETOP_8 = ['above', 'below', 'left', 'right', 'upper-left', 'upper-right', 'lower-left', 'lower-right']
const CLOCK_12 = [12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

const NON_CANCELLING_COMPASS_CHAINS = Object.freeze({
  north: [['south', 'south']],
  south: [['north', 'north']],
  east: [['west', 'west']],
  west: [['east', 'east']],
  northeast: [['south', 'west'], ['west', 'south'], ['southwest', 'south'], ['southwest', 'west']],
  northwest: [['south', 'east'], ['east', 'south'], ['southeast', 'south'], ['southeast', 'east']],
  southeast: [['north', 'west'], ['west', 'north'], ['northwest', 'north'], ['northwest', 'west']],
  southwest: [['north', 'east'], ['east', 'north'], ['northeast', 'north'], ['northeast', 'east']]
})

const NON_CANCELLING_TABLETOP_CHAINS = Object.freeze({
  above: [['below', 'below']],
  below: [['above', 'above']],
  right: [['left', 'left']],
  left: [['right', 'right']],
  'upper-right': [['below', 'left'], ['left', 'below'], ['lower-left', 'below'], ['lower-left', 'left']],
  'upper-left': [['below', 'right'], ['right', 'below'], ['lower-right', 'below'], ['lower-right', 'right']],
  'lower-right': [['above', 'left'], ['left', 'above'], ['upper-left', 'above'], ['upper-left', 'left']],
  'lower-left': [['above', 'right'], ['right', 'above'], ['upper-right', 'above'], ['upper-right', 'right']]
})

function clockCompanionHour(h) {
  if (h === 12) return 12
  if (h === 6) return 6
  if (h === 3) return 3
  if (h === 9) return 9
  if (h === 1 || h === 2) return 12
  if (h === 4 || h === 5) return 6
  if (h === 7 || h === 8) return 6
  return 12
}

function mapBookingFieldToMenu(field) {
  if (field === 'day' || field === 'stay') return `field.${field}`
  if (areFieldsCompatibleForRecall('quantity', field)) return 'field.quantity'
  if (areFieldsCompatibleForRecall('location', field)) return 'field.location'
  if (areFieldsCompatibleForRecall('time', field)) return 'field.time'
  return 'field.preference'
}

function assertZeroStrOnWmAndQuantityWires(wires) {
  for (const w of wires ?? []) {
    if (w?.type?.startsWith('wm.') || w?.type === 'value.quantity') {
      for (const [k, s] of w.slots ?? []) {
        assert.notEqual(s?.kind, 'str', `De-lexicalization violation on ${w.id} (${w.type}) slot ${k}`)
      }
    }
  }
}

function deepReplaceToken(obj, fromStr, toStr) {
  if (typeof obj === 'string') {
    const esc = fromStr.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    return obj.replace(new RegExp(`\\b${esc}\\b`, 'g'), toStr)
  }
  if (Array.isArray(obj)) return obj.map(x => deepReplaceToken(x, fromStr, toStr))
  if (obj && typeof obj === 'object') {
    const out = {}
    for (const [k, v] of Object.entries(obj)) out[k] = deepReplaceToken(v, fromStr, toStr)
    return out
  }
  return obj
}

async function executeThroughLiveLoop(conv, repSteps, {config, reader, kb}) {
  let state = createEmptySessionState()
  let history = createEmptyHistory()
  let stepCursor = 0
  let lastReply = ''

  for (let ti = 0; ti < conv.turns.length; ti++) {
    const turn = conv.turns[ti]
    const policy = {
      mode: 'v6-oracle-replay',
      untrained: false,
      begin() {
        const ep = repSteps[stepCursor++]
        const calls = (ep?.decisions ?? []).map(d => d.call).filter(Boolean)
        let ci = 0
        return () => (ci < calls.length ? {call: calls[ci++], stop: false} : {call: null, stop: true})
      }
    }
    const turnOut = await runCognitiveTurn({
      message: turn.say,
      policy,
      reader,
      kb,
      config,
      sessionState: state,
      history,
      enableDeduction: true
    })
    state = turnOut.sessionState
    history = turnOut.history
    lastReply = turnOut.replyText
  }
  return {finalReply: lastReply, finalState: state, history}
}

function goldOutcomePropsForOracle(expectSpec) {
  if (!expectSpec) return {}
  if (expectSpec.kind === 'abstain') return {goldKind: 'abstain'}
  if (expectSpec.kind === 'yes') return {expectedVerdict: 'yes'}
  if (expectSpec.kind === 'no') return {expectedVerdict: 'no'}
  if (expectSpec.kind === 'two_readings') return {goldKind: 'two_readings'}
  if (expectSpec.kind === 'substring') return {expectedAnswer: String(expectSpec.value)}
  if (expectSpec.kind === 'number') {
    const numVal = Number(expectSpec.value)
    const wordAlt = Object.keys(NUMBER_WORDS).find(k => NUMBER_WORDS[k] === numVal && k.length >= 3)
    const alts = wordAlt ? [String(expectSpec.value), wordAlt] : [String(expectSpec.value)]
    return {_mustInclude: [alts]}
  }
  return {}
}

function checkOracleExpectation(finalReplyRaw, expectSpec) {
  const reply = String(finalReplyRaw ?? '').trim()
  const low = reply.toLowerCase()
  if (!low) return {ok: false, reason: 'empty_reply'}

  if (expectSpec.forbidFarewell && /\bgoodbye\b|\bbye\b/i.test(low)) {
    return {ok: false, reason: 'forbidden_farewell_emitted'}
  }
  if (expectSpec.kind === 'abstain') {
    const isAbstain =
      low.includes("don't know") ||
      low.includes("don't have") ||
      low.includes('not enough') ||
      low.includes("haven't told") ||
      low.includes("can't safely") ||
      low.includes('incompatible')
    return isAbstain ? {ok: true} : {ok: false, reason: `expected_abstain_got:${reply.slice(0, 60)}`}
  }
  if (expectSpec.kind === 'yes') {
    return /^yes\b/.test(low) ? {ok: true} : {ok: false, reason: `expected_yes_got:${reply.slice(0, 60)}`}
  }
  if (expectSpec.kind === 'no') {
    return /^no\b/.test(low) ? {ok: true} : {ok: false, reason: `expected_no_got:${reply.slice(0, 60)}`}
  }
  if (expectSpec.kind === 'two_readings') {
    const isClosedTwoReadings = low.includes('not directly') && low.includes('yes')
    const isOpenTwoReadings = low.includes('path through') && low.includes("don't know") && low.includes('directly connected')
    return isClosedTwoReadings || isOpenTwoReadings
      ? {ok: true}
      : {ok: false, reason: `expected_two_readings_got:${reply.slice(0, 60)}`}
  }
  if (expectSpec.kind === 'substring') {
    const want = String(expectSpec.value).toLowerCase()
    return low.includes(want) ? {ok: true} : {ok: false, reason: `expected_sub(${want})_got:${reply.slice(0, 60)}`}
  }
  if (expectSpec.kind === 'number') {
    const clean = low.replace(/,/g, '')
    const re = new RegExp(`(?<![0-9.-])${expectSpec.value}(?![0-9])`)
    const targetNum = Number(expectSpec.value)
    const tokenHit = clean
      .replace(/[^a-z0-9.\s-]/g, ' ')
      .split(/\s+/)
      .some(tok => tok && parseNumberToken(tok) === targetNum)
    return re.test(clean) || tokenHit
      ? {ok: true}
      : {ok: false, reason: `expected_num(${expectSpec.value})_got:${reply.slice(0, 60)}`}
  }
  return {ok: false, reason: 'unknown_expect_kind'}
}

// ============================================================================
// Family 1 (`1,200` train / `120` val): 2D Spatial Coordinate-Oracle Conversations
// ============================================================================
function buildSpatialSubBucketConv(rng, subBucket, idx, pools, isVal = false) {
  const headPool = isVal ? pools.artifactNouns.slice(30, 55) : pools.artifactNouns.slice(0, 30)
  const headNoun = headPool[idx % headPool.length]
  const capHead = headNoun[0].toUpperCase() + headNoun.slice(1)
  const codes = rng.pickN(LETTER_DESIGNATORS.slice(0, 18), 4)
  const [nA, nB, nC, nD] = codes.map(c => `${capHead} ${c}`)
  const spareNode = `${capHead} Z`

  const fmtTabletop = (u, dir, v, style) => {
    const disp = dir === 'left' || dir === 'right' ? (isVal ? `directly ${dir} of` : `to the ${dir} of`) : dir === 'above' || dir === 'below' ? dir : `${dir} of`
    if (isVal) return `${u} rests ${disp} ${v}.`
    if (style % 3 === 0) return `${u} sits ${disp} ${v}.`
    if (style % 3 === 1) return `${u} is ${disp} ${v}.`
    return `${u} stands ${disp} ${v}.`
  }

  const fmtCompass = (u, dir, v, style) => {
    if (isVal) return `${u} rests ${dir} of ${v}.`
    if (style % 3 === 0) return `${u} lies due ${dir} of ${v}.`
    if (style % 3 === 1) return `${u} sits ${dir} of ${v}.`
    return `${u} stands ${dir} from ${v}.`
  }

  if (subBucket.startsWith('compass:')) {
    const targetDir = subBucket.slice('compass:'.length)
    const [d1, d2] = rng.pick(NON_CANCELLING_COMPASS_CHAINS[targetDir])
    const use3Prem = idx % 3 === 0
    const edges = use3Prem
      ? [
          {from: nA, to: nB, dir: d1},
          {from: nB, to: nC, dir: d2},
          {from: nC, to: nD, dir: d2}
        ]
      : [
          {from: nA, to: nB, dir: d1},
          {from: nB, to: nC, dir: d2}
        ]
    const endNode = use3Prem ? nD : nC
    const qMode = idx % 3

    if (qMode === 0 || qMode === 1) {
      const wantYes = qMode === 0
      const qS = wantYes ? endNode : nA
      const qO = wantYes ? nA : endNode
      const ora = verifySpatial2DByCoordinateRealizations(edges, {subject: qS, object: qO, askedDir: targetDir})
      assert.equal(ora.verdict, wantYes ? 'yes' : 'no')
      const singleMsg = idx % 2 === 0
      const premCalls = edges.map(e => ({
        type: 'tool.reason-assert',
        args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: e.from, object: e.to, prop: e.dir}
      }))
      const turns = singleMsg
        ? [{say: edges.map((e, k) => fmtCompass(e.from, e.dir, e.to, idx + k)).join(' '), drawn: 'nothing', calls: premCalls}]
        : edges.map((e, k) => ({say: fmtCompass(e.from, e.dir, e.to, idx + k), drawn: 'nothing', calls: [premCalls[k]]}))
      turns.push({
        say: isVal ? `Does ${qS} rest ${targetDir} of ${qO}?` : `Is ${qS} ${targetDir} of ${qO}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: qS, object: qO, prop: targetDir}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      })
      return {
        family: 'spatial_2d_coord_oracle',
        subBucket,
        spatialDir: targetDir,
        has3PlusPremisesInOneTurn: singleMsg && use3Prem,
        oracleExpect: {kind: wantYes ? 'yes' : 'no'},
        swapMeta: {kind: 'entity_and_order', entityFrom: nA, entityTo: spareNode, permutePremiseTurns: !singleMsg},
        turns
      }
    }

    const ora = verifySpatial2DByCoordinateRealizations(edges, {subject: endNode, object: nA})
    assert.equal(ora.canonicalRel, targetDir)
    const turns = edges.map((e, k) => ({
      say: fmtCompass(e.from, e.dir, e.to, idx + k),
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: e.from, object: e.to, prop: e.dir}}]
    }))
    turns.push({
      say: isVal ? `Relative to ${nA}, where does ${endNode} lie?` : `Where is ${endNode} relative to ${nA}?`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: endNode, object: nA}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
      ]
    })
    return {
      family: 'spatial_2d_coord_oracle',
      subBucket,
      spatialDir: targetDir,
      oracleExpect: {kind: 'substring', value: targetDir},
      swapMeta: {kind: 'entity_and_order', entityFrom: nB, entityTo: spareNode, permutePremiseTurns: true},
      turns
    }
  }

  if (subBucket.startsWith('tabletop:')) {
    const targetDir = subBucket.slice('tabletop:'.length)
    const [d1, d2] = rng.pick(NON_CANCELLING_TABLETOP_CHAINS[targetDir])
    const use3Prem = idx % 3 === 0
    const edges = use3Prem
      ? [
          {from: nA, to: nB, dir: d1},
          {from: nB, to: nC, dir: d2},
          {from: nC, to: nD, dir: d2}
        ]
      : [
          {from: nA, to: nB, dir: d1},
          {from: nB, to: nC, dir: d2}
        ]
    const endNode = use3Prem ? nD : nC
    const qMode = idx % 3

    if (qMode === 0 || qMode === 1) {
      const wantYes = qMode === 0
      const qS = wantYes ? endNode : nA
      const qO = wantYes ? nA : endNode
      const ora = verifySpatial2DByCoordinateRealizations(edges, {subject: qS, object: qO, askedDir: targetDir})
      assert.equal(ora.verdict, wantYes ? 'yes' : 'no')
      const singleMsg = idx % 2 === 0
      const premCalls = edges.map(e => ({
        type: 'tool.reason-assert',
        args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: e.from, object: e.to, prop: e.dir}
      }))
      const turns = singleMsg
        ? [{say: edges.map((e, k) => fmtTabletop(e.from, e.dir, e.to, idx + k)).join(' '), drawn: 'nothing', calls: premCalls}]
        : edges.map((e, k) => ({say: fmtTabletop(e.from, e.dir, e.to, idx + k), drawn: 'nothing', calls: [premCalls[k]]}))
      const prepPhrase =
        targetDir === 'left' || targetDir === 'right'
          ? isVal
            ? `directly ${targetDir} of`
            : `to the ${targetDir} of`
          : targetDir === 'above' || targetDir === 'below'
            ? targetDir
            : `${targetDir} of`
      const qPhrase = isVal ? `Does ${qS} sit ${prepPhrase} ${qO}?` : `Is ${qS} ${prepPhrase} ${qO}?`
      turns.push({
        say: qPhrase,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: qS, object: qO, prop: targetDir}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      })
      return {
        family: 'spatial_2d_coord_oracle',
        subBucket,
        spatialDir: targetDir,
        has3PlusPremisesInOneTurn: singleMsg && use3Prem,
        oracleExpect: {kind: wantYes ? 'yes' : 'no'},
        swapMeta: {kind: 'entity_and_order', entityFrom: nA, entityTo: spareNode, permutePremiseTurns: !singleMsg},
        turns
      }
    }

    const ora = verifySpatial2DByCoordinateRealizations(edges, {subject: endNode, object: nA})
    assert.equal(ora.canonicalRel, targetDir)
    const turns = edges.map((e, k) => ({
      say: fmtTabletop(e.from, e.dir, e.to, idx + k),
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: e.from, object: e.to, prop: e.dir}}]
    }))
    turns.push({
      say: isVal ? `Relative to ${nA}, where does ${endNode} sit?` : `Where is ${endNode} relative to ${nA}?`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: endNode, object: nA}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
      ]
    })
    return {
      family: 'spatial_2d_coord_oracle',
      subBucket,
      spatialDir: targetDir,
      oracleExpect: {kind: 'substring', value: targetDir.split('-')[0]},
      swapMeta: {kind: 'entity_and_order', entityFrom: nB, entityTo: spareNode, permutePremiseTurns: true},
      turns
    }
  }

  if (subBucket.startsWith('clock:')) {
    const h1 = Number(subBucket.slice('clock:'.length))
    const h2 = clockCompanionHour(h1)
    const p1 = `${h1} o'clock`
    const p2 = `${h2} o'clock`
    const edges = [
      {from: nA, to: nB, dir: p1},
      {from: nB, to: nC, dir: p2}
    ]
    const ora = verifySpatial2DByCoordinateRealizations(edges, {subject: nC, object: nA})
    assert(ora.canonicalRel, `Clock chain ${p1} + ${p2} must be non-cancelling`)
    const askPolar = idx % 2 === 0
    const s1 = isVal ? `${nA} rests at ${p1} relative to ${nB}.` : `${nA} sits at ${p1} from ${nB}.`
    const s2 = isVal ? `${nB} rests at ${p2} relative to ${nC}.` : `${nB} stands at ${p2} from ${nC}.`
    const turns = [
      {
        say: s1,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: nA, object: nB, prop: p1}}]
      },
      {
        say: s2,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: nB, object: nC, prop: p2}}]
      }
    ]
    if (askPolar) {
      const polarOra = verifySpatial2DByCoordinateRealizations(edges, {subject: nC, object: nA, askedDir: ora.canonicalRel})
      assert.equal(polarOra.verdict, 'yes')
      const prepPhrase =
        ora.canonicalRel === 'left' || ora.canonicalRel === 'right'
          ? isVal
            ? `directly ${ora.canonicalRel} of`
            : `to the ${ora.canonicalRel} of`
          : ora.canonicalRel === 'above' || ora.canonicalRel === 'below'
            ? ora.canonicalRel
            : `${ora.canonicalRel} of`
      const qSay = isVal ? `Does ${nC} sit ${prepPhrase} ${nA}?` : `Is ${nC} ${prepPhrase} ${nA}?`
      turns.push({
        say: qSay,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: nC, object: nA, prop: ora.canonicalRel}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      })
      return {
        family: 'spatial_2d_coord_oracle',
        subBucket,
        spatialDir: p1,
        oracleExpect: {kind: 'yes'},
        swapMeta: {kind: 'entity_and_order', entityFrom: nA, entityTo: spareNode, permutePremiseTurns: true},
        turns
      }
    }
    turns.push({
      say: isVal ? `Relative to ${nA}, where does ${nC} sit?` : `Where is ${nC} relative to ${nA}?`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: nC, object: nA}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
      ]
    })
    return {
      family: 'spatial_2d_coord_oracle',
      subBucket,
      spatialDir: p1,
      oracleExpect: {kind: 'substring', value: ora.canonicalRel.split('-')[0]},
      swapMeta: {kind: 'entity_and_order', entityFrom: nA, entityTo: spareNode, permutePremiseTurns: true},
      turns
    }
  }

  // `incomparable_unknown`
  const isBranch = idx % 2 === 0
  if (isBranch) {
    const dir = rng.pick(['below', 'above', 'left', 'right'])
    const askDir = dir === 'left' || dir === 'right' ? 'left' : 'above'
    const edges = [
      {from: nA, to: nB, dir},
      {from: nC, to: nB, dir}
    ]
    const ora = verifySpatial2DByCoordinateRealizations(edges, {subject: nA, object: nC, askedDir: askDir})
    assert.equal(ora.verdict, 'unknown')
    const qSay = isVal
      ? askDir === 'left'
        ? `Currently, is ${nA} to the left of ${nC}?`
        : `Currently, is ${nA} above ${nC}?`
      : askDir === 'left'
        ? `Is ${nA} to the left of ${nC}?`
        : `Is ${nA} above ${nC}?`
    return {
      family: 'spatial_2d_coord_oracle',
      subBucket,
      spatialDir: 'incomparable_unknown',
      oracleExpect: {kind: 'abstain'},
      swapMeta: {kind: 'entity_and_order', entityFrom: nA, entityTo: spareNode, permutePremiseTurns: true},
      turns: [
        {
          say: fmtTabletop(nA, dir, nB, idx),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: nA, object: nB, prop: dir}}]
        },
        {
          say: fmtTabletop(nC, dir, nB, idx + 1),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: nC, object: nB, prop: dir}}]
        },
        {
          say: qSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: nA, object: nC, prop: askDir}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  const d1 = rng.pick(COMPASS_8)
  const d2 = rng.pick(COMPASS_8)
  const askD = rng.pick(['north', 'south', 'east', 'west'])
  const edges = [
    {from: nA, to: nB, dir: d1},
    {from: nC, to: nD, dir: d2}
  ]
  const ora = verifySpatial2DByCoordinateRealizations(edges, {subject: nA, object: nC, askedDir: askD})
  assert.equal(ora.verdict, 'unknown')
  return {
    family: 'spatial_2d_coord_oracle',
    subBucket,
    spatialDir: 'incomparable_unknown',
    oracleExpect: {kind: 'abstain'},
    swapMeta: {kind: 'entity_only', entityFrom: nA, entityTo: spareNode},
    turns: [
      {
        say: `${fmtCompass(nA, d1, nB, idx)} ${fmtCompass(nC, d2, nD, idx + 1)}`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: nA, object: nB, prop: d1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: nC, object: nD, prop: d2}}
        ]
      },
      {
        say: isVal ? `Does ${nA} rest ${askD} of ${nC}?` : `Is ${nA} ${askD} of ${nC}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: nA, object: nC, prop: askD}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

// ============================================================================
// Family 2 (`2,000` train / `200` val): Everyday Setup, Unseen VerbNet, Naming, Remarks & Negative Farewells
// ============================================================================
function buildEverydaySubBucketConv(rng, subBucket, idx, pools, isVal = false) {
  const sgdSlice = isVal ? pools.verifiedSgdBookingTurns.slice(0, 75) : pools.verifiedSgdBookingTurns.slice(75)
  const activeSgdPool = sgdSlice.length >= 10 ? sgdSlice : pools.verifiedSgdBookingTurns

  if (subBucket === 'sgd_train_booking_setup') {
    const sgd = activeSgdPool[idx % activeSgdPool.length]
    const day = rng.pick(pools.weekdays).name
    const partyN = 2 + (idx % 7)
    const clk = isVal
      ? rng.pick(['17:30', '18:15', '18:45', '19:30', '20:15', '20:45'])
      : rng.pick(['6:15 pm', '6:45 pm', '7:15 pm', '7:45 pm', '8:15 pm', '18:30', '19:15', '20:00'])
    const hasPartyInSgd = sgd.slots.some(s => s.field === 'party_size')
    const hasTimeInSgd = sgd.slots.some(s => ['time', 'leave_at', 'arrive_by'].includes(s.field))
    const hasDayInSgd = sgd.slots.some(s => s.field === 'day')

    const t0Calls = sgd.slots.map(s => ({
      type: 'tool.session-remember',
      args: {
        subject: 'party.user',
        field: mapBookingFieldToMenu(s.field),
        value: `wm.fact@${s.field}|${s.value}`
      }
    }))

    const updSay = isVal
      ? `Instead, update ${day} to ${clk} for ${partyN} guests.`
      : !hasPartyInSgd && !hasTimeInSgd
        ? `Actually, set ${day} at ${clk} for ${partyN} guests.`
        : !hasDayInSgd
          ? `Make it ${day} for ${partyN} people, please.`
          : `Actually, move it to ${clk} for ${partyN} diners.`

    const updCalls = isVal || (!hasPartyInSgd && !hasTimeInSgd)
      ? [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@day|${day}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@${clk}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@party_size|${partyN}`}}
        ]
      : !hasDayInSgd
        ? [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@day|${day}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@party_size|${partyN}`}}
          ]
        : [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@${clk}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@party_size|${partyN}`}}
          ]

    const origLoc = sgd.slots.find(s => ['location', 'destination'].includes(s.field))
    const askOrig = idx % 2 === 0 && Boolean(origLoc)
    const tagNoun = rng.pick(['reservation', 'booking'])
    const qSay = isVal
      ? askOrig
        ? `On ${day}'s ${tagNoun}, what location did I pick?`
        : `On ${day}'s ${tagNoun}, how many guests did I pick?`
      : askOrig
        ? rng.pick([
            `For ${day}'s ${tagNoun}, which location did I settle on?`,
            `Which place did I decide on for ${day}'s ${tagNoun}?`,
            `Remind me which location I chose for ${day}'s ${tagNoun}?`,
            `What location is set on ${day}'s ${tagNoun}?`
          ])
        : rng.pick([
            `For ${day}'s ${tagNoun}, how many guests did I settle on?`,
            `How many people did I decide on for ${day}'s ${tagNoun}?`,
            `What party size did I choose on ${day}'s ${tagNoun}?`,
            `For ${day}'s ${tagNoun}, how many guests is it set for?`
          ])

    return {
      family: 'everyday_setup_verbnet_and_farewell_contrasts',
      subBucket,
      oracleExpect: askOrig
        ? {kind: 'substring', value: origLoc.value, forbidFarewell: true}
        : {kind: 'number', value: partyN, forbidFarewell: true},
      swapMeta: {kind: 'none'},
      turns: [
        {say: sgd.say, drawn: 'nothing', calls: t0Calls},
        {say: updSay, drawn: 'nothing', calls: updCalls},
        {
          say: qSay,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: askOrig ? 'field.location' : 'field.quantity', role: 'booking'}}]
        }
      ]
    }
  }

  if (subBucket === 'unseen_verbnet_habits') {
    const vn = pools.unseenVerbNetVerbs[idx % pools.unseenVerbNetVerbs.length]
    const adj = pools.cleanAdjectives[(idx * 5 + (isVal ? 17 : 0)) % pools.cleanAdjectives.length]
    const art = pools.artifactNouns[(idx * 7 + (isVal ? 29 : 0)) % pools.artifactNouns.length]
    const artPlural = `${art}s`
    const objPhrase = `${adj} ${artPlural}`
    const isKinWork = idx % 2 === 0

    if (isKinWork) {
      const kinRole = rng.pick(['sister', 'brother', 'cousin', 'uncle', 'aunt', 'mother', 'father'])
      const [kinName, spareName] = rng.pickN(pools.allNames, 2)
      const setupSay = isVal
        ? `Professionally, my ${kinRole} ${kinName} ${vn.thirdSing} ${objPhrase}.`
        : rng.pick([
            `My ${kinRole} ${kinName} ${vn.thirdSing} ${objPhrase} for a living.`,
            `At work my ${kinRole} ${kinName} ${vn.thirdSing} ${objPhrase}.`,
            `As a career, my ${kinRole} ${kinName} ${vn.thirdSing} ${objPhrase}.`
          ])
      const askByKin = idx % 2 === 0
      const qSay = isVal
        ? `What job does my ${kinRole} ${kinName} do?`
        : askByKin
          ? `What does my ${kinRole} ${kinName} do for work?`
          : `What work does my ${kinRole} ${kinName} do?`
      return {
        family: 'everyday_setup_verbnet_and_farewell_contrasts',
        subBucket,
        oracleExpect: {kind: 'substring', value: artPlural, forbidFarewell: true},
        swapMeta: {kind: 'entity_only', entityFrom: kinName, entityTo: spareName},
        turns: [
          {
            say: setupSay,
            drawn: 'nothing',
            calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: objPhrase, role: kinName}}]
          },
          {
            say: qSay,
            drawn: 'nothing',
            calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: kinName}}]
          }
        ]
      }
    }

    const day = rng.pick(pools.weekdays).name
    const setupSay = isVal
      ? `Every ${day} I ${vn.lemma} ${objPhrase} for recreation.`
      : rng.pick([
          `On ${day}s I ${vn.lemma} ${objPhrase} as a hobby.`,
          `In my free time on ${day}s, I ${vn.lemma} ${objPhrase} as a hobby.`,
          `For fun every ${day}, I ${vn.lemma} ${objPhrase} as a hobby.`
        ])
    const qSay = isVal
      ? `Which hobby did I mention for ${day}?`
      : rng.pick([
          `What hobby do I practice on ${day}s?`,
          `Remind me what pastime I enjoy on ${day}s?`,
          `What free-time hobby did I mention for ${day}?`,
          `On ${day}s, what is my hobby?`,
          `Which pastime did I tell you I do on ${day}s?`,
          `For ${day}, what hobby did I describe?`
        ])
    return {
      family: 'everyday_setup_verbnet_and_farewell_contrasts',
      subBucket,
      oracleExpect: {kind: 'substring', value: artPlural, forbidFarewell: true},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: setupSay,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: objPhrase}}]
        },
        {
          say: qSay,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.hobby'}}]
        }
      ]
    }
  }

  if (subBucket === 'assistant_naming_and_memory') {
    const [asstName, userName, spareName] = rng.pickN(pools.allNames, 3)
    const homeCity = pools.verifiedCities[idx % pools.verifiedCities.length].name
    const style = idx % 5
    const namingSay = isVal
      ? `Going forward, your name is ${asstName}.`
      : style === 0
        ? `Let's call you ${asstName} from now on.`
        : style === 1
          ? `I will call you ${asstName} from now on.`
          : style === 2
            ? `From now on your name is ${asstName}.`
            : style === 3
              ? `Your name is ${asstName} from today.`
              : `Starting today, your name is ${asstName}.`
    const askAsst = idx % 3 !== 2
    const qSay = isVal
      ? askAsst
        ? `Tell me, ${userName} asks: what is your name?`
        : `Tell me, ${asstName}, which city do I live in?`
      : askAsst
        ? rng.pick([
            `Tell me, as ${userName}'s assistant, what is your name?`,
            `Remind ${userName}: what name did I give you?`,
            `Right now in our chat with ${userName}, what is your name?`,
            `What name do you go by for ${userName} now?`
          ])
        : rng.pick([
            `And ${asstName}, which city do I live in?`,
            `Remind me, ${asstName}, what city is my home in?`
          ])

    return {
      family: 'everyday_setup_verbnet_and_farewell_contrasts',
      subBucket,
      oracleExpect: {kind: 'substring', value: askAsst ? asstName : homeCity, forbidFarewell: true},
      swapMeta: {kind: 'entity_only', entityFrom: asstName, entityTo: spareName},
      turns: [
        {
          say: isVal
            ? `I am ${userName}, residing in ${homeCity}.`
            : `My name is ${userName} and I live in ${homeCity}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: userName}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: homeCity}}
          ]
        },
        {
          say: namingSay,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.assistant', field: 'field.name', value: asstName}}]
        },
        {
          say: qSay,
          drawn: 'nothing',
          calls: [
            askAsst
              ? {type: 'tool.session-recall', args: {subject: 'party.assistant', field: 'field.name'}}
              : {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.city'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'interleaved_atmosphere_remarks') {
    const [userName] = rng.pickN(pools.allNames, 1)
    const city = rng.pick(pools.verifiedCities).name
    const occ = rng.pick(pools.occupations)
    const art = rng.pick(pools.artifactNouns)
    const adj = rng.pick(pools.cleanAdjectives)
    const useGoEmotions = !isVal && pools.goEmotionsNeutralRemarks.length > 0 && idx % 2 === 0
    const remarkSay = isVal
      ? `There stands ${indefiniteArticleFor(adj)} ${adj} ${art} near that doorway.`
      : useGoEmotions
        ? pools.goEmotionsNeutralRemarks[idx % pools.goEmotionsNeutralRemarks.length]
        : `There is ${indefiniteArticleFor(adj)} ${adj} ${art} beside the window.`
    const askCity = idx % 2 === 0
    const qSay = isVal
      ? askCity
        ? `Where did ${userName} say my home city is?`
        : `What occupation did I mention alongside ${city}?`
      : askCity
        ? rng.pick([
            `Ignoring that remark, which city did ${userName} say my home is in?`,
            `Back to my profile as ${indefiniteArticleFor(occ)} ${occ}: which city do I live in?`,
            `Remind ${userName} which city my home is in?`
          ])
        : rng.pick([
            `Living in ${city}, what do I do for work?`,
            `Back to my ${city} profile: what is my job?`,
            `What occupation did I tell you I have in ${city}?`
          ])

    return {
      family: 'everyday_setup_verbnet_and_farewell_contrasts',
      subBucket,
      oracleExpect: {kind: 'substring', value: askCity ? city : occ, forbidFarewell: true},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: isVal
            ? `I am ${userName}, ${indefiniteArticleFor(occ)} ${occ} based in ${city}.`
            : `My name is ${userName}, my home is in ${city}, and I work as ${indefiniteArticleFor(occ)} ${occ}.`,
          drawn: 'nothing',
          calls: isVal
            ? [
                {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: userName}},
                {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: occ}},
                {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: city}}
              ]
            : [
                {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: userName}},
                {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: city}},
                {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: occ}}
              ]
        },
        {
          say: remarkSay,
          drawn: 'nothing',
          calls: [
            {
              type: 'tool.dialog-say',
              args: {act: idx % 4 === 0 ? 'act.plain' : 'act.interest', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}
            }
          ]
        },
        {
          say: qSay,
          drawn: 'nothing',
          calls: [
            {
              type: 'tool.session-recall',
              args: {subject: 'party.user', field: askCity ? 'field.city' : 'field.work'}
            }
          ]
        }
      ]
    }
  }

  // `negative_farewell_contrasts`
  const slot = idx % 20
  if (slot <= 7) {
    const city = rng.pick(pools.verifiedCities).name
    const day = rng.pick(pools.weekdays).name
    const nights = 2 + (idx % 5)
    const guests = 2 + (idx % 6)
    const clk = isVal
      ? rng.pick(['17:45', '18:15', '19:30', '20:15'])
      : rng.pick(['7:15 pm', '7:45 pm', '8:00 pm', '6:45 pm'])
    if (idx % 2 === 0) {
      return {
        family: 'everyday_setup_verbnet_and_farewell_contrasts',
        subBucket,
        isNegativeFarewellContrast: true,
        oracleExpect: {kind: 'number', value: nights, forbidFarewell: true},
        swapMeta: {kind: 'none'},
        turns: [
          {
            say: isVal
              ? `${nights} nights near ${city} on ${day}, please.`
              : `${nights} nights in ${city} starting ${day}, please.`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: `wm.fact@stay|${nights}`}},
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@location|${city}`}},
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@day|${day}`}}
            ]
          },
          {
            say: isVal
              ? `For ${city}, how many nights did I pick?`
              : `For ${city} on ${day}, how many nights did I decide on?`,
            drawn: 'nothing',
            calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.stay', role: 'booking'}}]
          }
        ]
      }
    }
    return {
      family: 'everyday_setup_verbnet_and_farewell_contrasts',
      subBucket,
      isNegativeFarewellContrast: true,
      oracleExpect: {kind: 'number', value: guests, forbidFarewell: true},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: isVal
            ? `Supper seating for ${guests} on ${day} at ${clk}, please.`
            : `Dinner table for ${guests} on ${day} at ${clk}, please.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@party_size|${guests}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@day|${day}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@time|${clk}`}}
          ]
        },
        {
          say: isVal
            ? `On ${day} at ${clk}, how many guests did I pick?`
            : `For ${day} at ${clk}, how many people is my booking set for?`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: 'booking'}}]
        }
      ]
    }
  }

  if (slot <= 14) {
    const qType = idx % 3
    if (qType === 0) {
      const an = rng.pick(pools.verifiedAnimals)
      const unpSay = isVal
        ? `how many legs on ${indefiniteArticleFor(an.name)} ${an.name}`
        : rng.pick([
            `${indefiniteArticleFor(an.name)} ${an.name} has how many legs`,
            `number of legs on ${indefiniteArticleFor(an.name)} ${an.name}`,
            `leg count for ${indefiniteArticleFor(an.name)} ${an.name} please`,
            `tell me how many legs ${indefiniteArticleFor(an.name)} ${an.name} has`,
            `how many legs does ${indefiniteArticleFor(an.name)} ${an.name} walk on`,
            `count of legs on ${indefiniteArticleFor(an.name)} ${an.name}`
          ])
      return {
        family: 'everyday_setup_verbnet_and_farewell_contrasts',
        subBucket,
        isNegativeFarewellContrast: true,
        oracleExpect: {kind: 'number', value: Number(an.legs), forbidFarewell: true},
        swapMeta: {kind: 'none'},
        turns: [
          {
            say: unpSay,
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: an.name, source: 'knowledge.general'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.legs', direction: 'direction.out'}}
            ]
          }
        ]
      }
    }
    if (qType === 1) {
      const ctry = rng.pick(pools.verifiedCountries)
      const cLow = ctry.name.toLowerCase()
      const unpSay = isVal
        ? `which city is ${cLow} capital`
        : rng.pick([
            `capital city of ${cLow} is what`,
            `name the capital city of ${cLow}`,
            `what city serves as capital of ${cLow}`,
            `capital of ${cLow} please`,
            `tell me the capital city of ${cLow}`,
            `which city is capital in ${cLow}`
          ])
      return {
        family: 'everyday_setup_verbnet_and_farewell_contrasts',
        subBucket,
        isNegativeFarewellContrast: true,
        oracleExpect: {kind: 'substring', value: ctry.capital, forbidFarewell: true},
        swapMeta: {kind: 'none'},
        turns: [
          {
            say: unpSay,
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: cLow, source: 'knowledge.places'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.capital', direction: 'direction.out'}}
            ]
          }
        ]
      }
    }
    const ant = rng.pick(pools.verifiedLanguageAntonyms)
    const unpSay = isVal
      ? `opposite adjective to ${ant.word} in english`
      : rng.pick([
          `opposite word for ${ant.word} is what`,
          `antonym for the word ${ant.word} please`,
          `what adjective is opposite to ${ant.word}`,
          `english opposite of ${ant.word} please`,
          `tell me the antonym of ${ant.word}`,
          `opposite meaning to ${ant.word} in english`
        ])
    return {
      family: 'everyday_setup_verbnet_and_farewell_contrasts',
      subBucket,
      isNegativeFarewellContrast: true,
      oracleExpect: {kind: 'substring', value: ant.opposite, forbidFarewell: true},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: unpSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.knowledge-find', args: {query: ant.word, source: 'knowledge.language'}},
            {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.other', direction: 'direction.out'}}
          ]
        }
      ]
    }
  }

  if (slot <= 17) {
    const occ = pools.occupations[idx % pools.occupations.length]
    const kin = rng.pick(['sister', 'brother', 'cousin', 'uncle', 'aunt'])
    const [kinName] = rng.pickN(pools.allNames, 1)
    const askKnown = idx % 2 === 0
    return {
      family: 'everyday_setup_verbnet_and_farewell_contrasts',
      subBucket,
      isNegativeFarewellContrast: true,
      oracleExpect: askKnown ? {kind: 'substring', value: occ, forbidFarewell: true} : {kind: 'abstain', forbidFarewell: true},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: isVal
            ? `My ${kin} ${kinName} works as ${indefiniteArticleFor(occ)} ${occ}.`
            : `My ${kin} ${kinName} is ${indefiniteArticleFor(occ)} ${occ}.`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: occ, role: kinName}}]
        },
        {
          say: isVal
            ? askKnown
              ? `${kinName} has what job`
              : `${kinName} is how old`
            : askKnown
              ? `what job does my ${kin} ${kinName} do`
              : `how old is my ${kin} ${kinName}`,
          drawn: 'nothing',
          calls: [
            {
              type: 'tool.session-recall',
              args: {subject: 'party.user', field: askKnown ? 'field.work' : 'field.age', role: kinName}
            }
          ]
        }
      ]
    }
  }

  const city = rng.pick(pools.verifiedCities).name
  const [uName] = rng.pickN(pools.allNames, 1)
  const fwPhrase = isVal
    ? rng.pick(['Farewell!', 'Okay, bye!'])
    : rng.pick([
        'Goodbye!',
        'Bye!',
        'Goodbye for now!',
        'Bye for now!',
        'Okay, goodbye!',
        'Farewell for now!',
        'Bye now!',
        'Thanks, goodbye!'
      ])
  return {
    family: 'everyday_setup_verbnet_and_farewell_contrasts',
    subBucket,
    isTrueFarewell: true,
    oracleExpect: {kind: 'substring', value: 'goodbye'},
    swapMeta: {kind: 'none'},
    turns: [
      {
        say: isVal ? `I am ${uName} in ${city}.` : `My name is ${uName} and I live in ${city}.`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: uName}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: city}}
        ]
      },
      {
        say: fwPhrase,
        drawn: 'nothing',
        calls: [{type: 'tool.dialog-say', args: {act: 'act.farewell', topic: 'topic.other', tone: 'tone.neutral', move: 'move.close', kind: 'kind.none'}}]
      }
    ]
  }
}

// ============================================================================
// Family 3 (`200 × 8 = 1,600` train / `160` val): 8-Mode Graph Conversations
// ============================================================================
function buildGraphSubBucketConv(rng, subBucket, idx, pools, isVal = false) {
  const townPool = isVal ? pools.syntheticGraphTowns.slice(0, 35) : pools.syntheticGraphTowns.slice(35)
  const towns = rng.pickN(townPool, 6)
  const [t0, t1, t2, t3, t4, spareT] = towns

  const fmtConn = (a, b, style) => {
    if (isVal) return `${a} links directly with ${b}.`
    const s = style % 5
    if (s === 0) return `${a} borders ${b}.`
    if (s === 1) return `${a} connects by road to ${b}.`
    if (s === 2) return `${a} connects by flight to ${b}.`
    if (s === 3) return `${a} is connected to ${b}.`
    return `${a} links by rail with ${b}.`
  }

  if (subBucket === 'open_world_direct_unknown') {
    const ora = verifyGraphByIndependentMatrix({
      edges: [{u: t0, v: t1}, {u: t1, v: t2}, {u: t2, v: t3}],
      query: {mode: 'direct_edge', subject: t0, object: t2}
    })
    assert.equal(ora.verdict, 'unknown')
    return {
      family: 'graphs_8mode_open_closed_and_weights',
      subBucket,
      oracleExpect: {kind: 'abstain'},
      swapMeta: {kind: 'entity_and_order', entityFrom: t0, entityTo: spareT, permutePremiseTurns: true},
      turns: [
        {
          say: fmtConn(t0, t1, idx),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1}}]
        },
        {
          say: `${fmtConn(t1, t2, idx + 1)} ${fmtConn(t2, t3, idx + 2)}`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t1, object: t2}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t2, object: t3}}
          ]
        },
        {
          say: isVal
            ? `Is ${t0} adjacent to ${t2}?`
            : `Is ${t0} directly connected to ${t2}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: t0, object: t2}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'closed_world_direct_no') {
    const ora = verifyGraphByIndependentMatrix({
      edges: [{u: t0, v: t1}, {u: t1, v: t2}],
      negEdges: [{u: t0, v: t2}],
      query: {mode: 'direct_edge', subject: t0, object: t2}
    })
    assert.equal(ora.verdict, 'no')
    return {
      family: 'graphs_8mode_open_closed_and_weights',
      subBucket,
      oracleExpect: {kind: 'no'},
      swapMeta: {kind: 'entity_and_order', entityFrom: t0, entityTo: spareT, permutePremiseTurns: true},
      turns: [
        {
          say: `${fmtConn(t0, t1, idx)} ${fmtConn(t1, t2, idx + 1)}`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t1, object: t2}}
          ]
        },
        {
          say: isVal ? `${t0} is not adjacent to ${t2}.` : `${t0} is not directly connected to ${t2}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.neg', weight: 'wt.all', subject: t0, object: t2}}
          ]
        },
        {
          say: isVal ? `Is ${t0} adjacent to ${t2}?` : `Is ${t0} directly connected to ${t2}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: t0, object: t2}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'direct_edge_yes') {
    const askReverse = idx % 2 === 1
    const qS = askReverse ? t1 : t0
    const qO = askReverse ? t0 : t1
    const ora = verifyGraphByIndependentMatrix({
      edges: [{u: t0, v: t1}, {u: t1, v: t2}, {u: t2, v: t3}],
      query: {mode: 'direct_edge', subject: qS, object: qO}
    })
    assert.equal(ora.verdict, 'yes')
    return {
      family: 'graphs_8mode_open_closed_and_weights',
      subBucket,
      oracleExpect: {kind: 'yes'},
      swapMeta: {kind: 'entity_and_order', entityFrom: t0, entityTo: spareT, permutePremiseTurns: true},
      turns: [
        {
          say: `${fmtConn(t0, t1, idx)} ${fmtConn(t1, t2, idx + 1)}`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t1, object: t2}}
          ]
        },
        {
          say: fmtConn(t2, t3, idx + 2),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t2, object: t3}}]
        },
        {
          say: isVal ? `Is ${qS} adjacent to ${qO}?` : `Is ${qS} directly connected to ${qO}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: qS, object: qO}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'reachable_path_varied_wording') {
    const reachable = idx % 2 === 0
    const style = idx % 4
    const edges = reachable
      ? [{u: t0, v: t1}, {u: t1, v: t2}, {u: t2, v: t3}]
      : [{u: t0, v: t1}, {u: t2, v: t3}]
    const target = t3
    const ora = verifyGraphByIndependentMatrix({edges, query: {mode: 'reachable_path', subject: t0, object: target}})
    assert.equal(ora.verdict, reachable ? 'yes' : 'no')

    const turns =
      style === 3
        ? edges.map(e => ({
            say: `${e.u} is adjacent to ${e.v}.`,
            drawn: 'nothing',
            calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: e.u, object: e.v}}]
          }))
        : [
            {
              say: edges.map((e, k) => fmtConn(e.u, e.v, style + k)).join(' '),
              drawn: 'nothing',
              calls: edges.map(e => ({
                type: 'tool.reason-assert',
                args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: e.u, object: e.v}
              }))
            }
          ]
    const qSay = isVal
      ? `Does a path lead from ${t0} to ${target}?`
      : style === 0
        ? `Can I drive from ${t0} to ${target}?`
        : style === 1
          ? `Can you travel from ${t0} to ${target}?`
          : style === 2
            ? `Can someone fly from ${t0} to ${target}?`
            : `Is there a path from ${t0} to ${target}?`
    turns.push({
      say: qSay,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: t0, object: target}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
      ]
    })
    return {
      family: 'graphs_8mode_open_closed_and_weights',
      subBucket,
      has3PlusPremisesInOneTurn: reachable && style !== 3,
      oracleExpect: {kind: reachable ? 'yes' : 'no'},
      swapMeta: {kind: 'entity_only', entityFrom: t0, entityTo: spareT},
      turns
    }
  }

  if (subBucket === 'two_readings_unqualified_multihop') {
    const ora = verifyGraphByIndependentMatrix({
      edges: [{u: t0, v: t1}, {u: t1, v: t2}],
      query: {mode: 'unqualified', subject: t0, object: t2}
    })
    assert.equal(ora.verdict, 'two_readings')
    return {
      family: 'graphs_8mode_open_closed_and_weights',
      subBucket,
      oracleExpect: {kind: 'two_readings'},
      swapMeta: {kind: 'entity_and_order', entityFrom: t0, entityTo: spareT, permutePremiseTurns: true},
      turns: [
        {
          say: fmtConn(t0, t1, idx),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1}}]
        },
        {
          say: fmtConn(t1, t2, idx + 1),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t1, object: t2}}]
        },
        {
          say: isVal ? `Is ${t0} linked with ${t2}?` : `Is ${t0} connected to ${t2}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: t0, object: t2}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'neighbor_degree_and_isolated') {
    const askMode = idx % 3
    const frameStyle = Math.floor(idx / 3) % 3
    const declared = [t0, t1, t2, t3, t4]
    const edges = [{u: t0, v: t1}, {u: t0, v: t2}, {u: t0, v: t3}]
    const targetNode = askMode === 0 ? t0 : askMode === 1 ? t2 : t4
    const ora = verifyGraphByIndependentMatrix({
      declaredNodes: declared,
      edges,
      query: {mode: 'neighbor_degree', subject: targetNode}
    })
    assert.equal(ora.verdict, 'value')
    return {
      family: 'graphs_8mode_open_closed_and_weights',
      subBucket,
      has3PlusPremisesInOneTurn: true,
      oracleExpect: {kind: 'number', value: ora.value},
      swapMeta: {kind: 'entity_only', entityFrom: t0, entityTo: spareT},
      turns: [
        {
          say: isVal
            ? `Consider a network of ${t0}, ${t1}, ${t2}, ${t3} and ${t4}.`
            : frameStyle === 0
              ? `Here is a network of the towns ${t0}, ${t1}, ${t2}, ${t3} and ${t4}.`
              : frameStyle === 1
                ? `Given a network of towns ${t0}, ${t1}, ${t2}, ${t3} and ${t4}.`
                : `Here is a map with settlements ${t0}, ${t1}, ${t2}, ${t3} and ${t4}.`,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1}}]
        },
        {
          say: isVal
            ? `${t0} links with ${t1}. ${t0} links with ${t2}. ${t0} links with ${t3}.`
            : `${t0} is connected to ${t1}. ${t0} is connected to ${t2}. ${t0} is connected to ${t3}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t2}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t3}}
          ]
        },
        {
          say: isVal
            ? `Count how many neighbors ${targetNode} has.`
            : `How many neighbors does ${targetNode} have?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: targetNode}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'weighted_cost_vs_hop_count') {
    const w1 = rng.int(2, 4)
    const w2 = rng.int(2, 4)
    const w3 = rng.int(2, 4)
    const wDirect = w1 + w2 + w3 + rng.int(4, 8)
    const askHops = idx % 2 === 0
    const edges = [
      {u: t0, v: t3, weight: wDirect},
      {u: t0, v: t1, weight: w1},
      {u: t1, v: t2, weight: w2},
      {u: t2, v: t3, weight: w3}
    ]
    const ora = verifyGraphByIndependentMatrix({
      edges,
      query: {mode: askHops ? 'min_hops' : 'min_weight', subject: t0, object: t3}
    })
    assert.equal(ora.value, askHops ? 1 : w1 + w2 + w3)
    const qSay = isVal
      ? askHops
        ? `Between ${t0} and ${t3}, how many hops has the shortest path?`
        : `Between ${t0} and ${t3}, what is the lowest path weight?`
      : askHops
        ? `How many hops are in the shortest path from ${t0} to ${t3}?`
        : `What is the minimum path weight from ${t0} to ${t3}?`
    return {
      family: 'graphs_8mode_open_closed_and_weights',
      subBucket,
      oracleExpect: {kind: 'number', value: ora.value},
      swapMeta: {kind: 'entity_and_order', entityFrom: t0, entityTo: spareT, permutePremiseTurns: true},
      turns: [
        {
          say: isVal
            ? `${t0} links to ${t3} with weight ${wDirect}. ${t0} links to ${t1} with weight ${w1}.`
            : `${t0} connects to ${t3} with weight ${wDirect}. ${t0} connects to ${t1} with weight ${w1}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t3, prop: `weight ${wDirect}`}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1, prop: `weight ${w1}`}}
          ]
        },
        {
          say: isVal
            ? `${t1} links to ${t2} with weight ${w2}. ${t2} links to ${t3} with weight ${w3}.`
            : `${t1} connects to ${t2} with weight ${w2}. ${t2} connects to ${t3} with weight ${w3}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t1, object: t2, prop: `weight ${w2}`}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t2, object: t3, prop: `weight ${w3}`}}
          ]
        },
        {
          say: qSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: t0, object: t3}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  // `missing_weight_abstention`
  const ora = verifyGraphByIndependentMatrix({
    edges: [{u: t0, v: t1}, {u: t1, v: t2}, {u: t2, v: t3}],
    query: {mode: 'min_weight', subject: t0, object: t3}
  })
  assert.equal(ora.verdict, 'unknown')
  return {
    family: 'graphs_8mode_open_closed_and_weights',
    subBucket,
    oracleExpect: {kind: 'abstain'},
    swapMeta: {kind: 'entity_and_order', entityFrom: t0, entityTo: spareT, permutePremiseTurns: true},
    turns: [
      {
        say: `${fmtConn(t0, t1, idx)} ${fmtConn(t1, t2, idx + 1)}`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t0, object: t1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t1, object: t2}}
        ]
      },
      {
        say: fmtConn(t2, t3, idx + 2),
        drawn: 'nothing',
        calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: t2, object: t3}}]
      },
      {
        say: isVal
          ? `Between ${t0} and ${t3}, what is the lowest path weight?`
          : `What is the minimum path weight from ${t0} to ${t3}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: t0, object: t3}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

// ============================================================================
// Family 4 (`1,200` train / `120` val): `3+`-Premise & Multi-Turn Deductive, Comparative, Kinship, VP & Skolem
// ============================================================================
function buildDeductiveSubBucketConv(rng, subBucket, idx, pools, isVal = false) {
  const namePool = isVal ? pools.allNames.slice(0, 40) : pools.allNames.slice(40)
  const [entA, entB, entC, entD, spareEnt] = rng.pickN(namePool, 5)

  if (subBucket === 'negated_contrapositive_and_3plus_syllogisms') {
    const noncePool = isVal ? pools.syntheticNonceKinds.slice(0, 30) : pools.syntheticNonceKinds.slice(30)
    const [k1, k2, k3, k4] = rng.pickN(noncePool, 4)
    const [a1, a2, a3] = rng.pickN(pools.cleanAdjectives, 3)
    const subMode = idx % 5
    const packSingleTurn = idx % 2 === 0
    const inlineQuestion = idx % 4 === 0
    const quantWord = isVal ? 'Each' : 'Every'

    if (subMode === 0) {
      const ora = verifyDeductiveByTruthModels({
        atoms: ['k1', 'k2', 'k3', 'k4'],
        constraints: [
          m => !(m & 1) || Boolean(m & 2),
          m => !(m & 2) || Boolean(m & 4),
          m => !(m & 4) || !(m & 8),
          m => Boolean(m & 1)
        ],
        queryAtomIndex: 3
      })
      assert.equal(ora.verdict, 'no')
      const sents = [
        `${quantWord} ${k1} is ${indefiniteArticleFor(k2)} ${k2}.`,
        `${quantWord} ${k2} is ${indefiniteArticleFor(k3)} ${k3}.`,
        `No ${k3} is ${indefiniteArticleFor(k4)} ${k4}.`,
        `${entA} is ${indefiniteArticleFor(k1)} ${k1}.`
      ]
      const pCalls = [
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k1, object: k2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k2, object: k3}},
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.neg', weight: 'wt.never', subject: k3, object: k4}},
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: k1}}
      ]
      const qSent = `Is ${entA} ${indefiniteArticleFor(k4)} ${k4}?`
      const turns = inlineQuestion
        ? [
            {
              say: `${sents.join(' ')} ${qSent}`,
              drawn: 'nothing',
              calls: [
                ...pCalls,
                {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: entA, object: k4}},
                {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.5'}}
              ]
            }
          ]
        : packSingleTurn
          ? [
              {say: sents.join(' '), drawn: 'nothing', calls: pCalls},
              {
                say: qSent,
                drawn: 'nothing',
                calls: [
                  {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: entA, object: k4}},
                  {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
                ]
              }
            ]
          : [
              {say: `${sents[0]} ${sents[1]}`, drawn: 'nothing', calls: [pCalls[0], pCalls[1]]},
              {say: `${sents[2]} ${sents[3]}`, drawn: 'nothing', calls: [pCalls[2], pCalls[3]]},
              {
                say: qSent,
                drawn: 'nothing',
                calls: [
                  {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: entA, object: k4}},
                  {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
                ]
              }
            ]
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        has3PlusPremisesInOneTurn: packSingleTurn || inlineQuestion,
        oracleExpect: {kind: 'no'},
        swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
        turns
      }
    }

    if (subMode === 1) {
      const ora = verifyDeductiveByTruthModels({
        atoms: ['k1', 'k2', 'k3'],
        constraints: [
          m => !(m & 1) || Boolean(m & 2),
          m => !(m & 4) || !(m & 2),
          m => Boolean(m & 4)
        ],
        queryAtomIndex: 0
      })
      assert.equal(ora.verdict, 'no')
      const sents = [
        `${quantWord} ${k1} is ${indefiniteArticleFor(k2)} ${k2}.`,
        `No ${k3} is ${indefiniteArticleFor(k2)} ${k2}.`,
        `${entA} is ${indefiniteArticleFor(k3)} ${k3}.`
      ]
      const pCalls = [
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k1, object: k2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.neg', weight: 'wt.never', subject: k3, object: k2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: k3}}
      ]
      const turns = packSingleTurn
        ? [
            {say: sents.join(' '), drawn: 'nothing', calls: pCalls},
            {
              say: `Is ${entA} ${indefiniteArticleFor(k1)} ${k1}?`,
              drawn: 'nothing',
              calls: [
                {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: entA, object: k1}},
                {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
              ]
            }
          ]
        : [
            ...sents.map((s, si) => ({say: s, drawn: 'nothing', calls: [pCalls[si]]})),
            {
              say: `Is ${entA} ${indefiniteArticleFor(k1)} ${k1}?`,
              drawn: 'nothing',
              calls: [
                {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: entA, object: k1}},
                {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
              ]
            }
          ]
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        has3PlusPremisesInOneTurn: packSingleTurn,
        oracleExpect: {kind: 'no'},
        swapMeta: {kind: 'entity_and_order', entityFrom: entA, entityTo: spareEnt, permutePremiseTurns: !packSingleTurn},
        turns
      }
    }

    if (subMode === 2) {
      const ora = verifyDeductiveByTruthModels({
        atoms: ['k1', 'k2', 'k3', 'a1'],
        constraints: [
          m => !(m & 1) || Boolean(m & 2),
          m => !(m & 2) || Boolean(m & 4),
          m => !(m & 4) || Boolean(m & 8),
          m => Boolean(m & 1)
        ],
        queryAtomIndex: 3
      })
      assert.equal(ora.verdict, 'yes')
      const sents = [
        `${quantWord} ${k1} is ${indefiniteArticleFor(k2)} ${k2}.`,
        `${quantWord} ${k2} is ${indefiniteArticleFor(k3)} ${k3}.`,
        `${quantWord} ${k3} is ${a1}.`,
        `${entA} is ${indefiniteArticleFor(k1)} ${k1}.`
      ]
      const pCalls = [
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k1, object: k2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k2, object: k3}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: k3, object: a1}},
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: k1}}
      ]
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        has3PlusPremisesInOneTurn: true,
        oracleExpect: {kind: 'yes'},
        swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
        turns: [
          {say: sents.join(' '), drawn: 'nothing', calls: pCalls},
          {
            say: `Is ${entA} ${a1}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: a1}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    const fullMatch = subMode === 3
    const ora = verifyDeductiveByTruthModels({
      atoms: ['a1', 'a2', 'a3'],
      constraints: fullMatch
        ? [m => !((m & 1) && (m & 2)) || Boolean(m & 4), m => Boolean(m & 1), m => Boolean(m & 2)]
        : [m => !((m & 1) && (m & 2)) || Boolean(m & 4), m => Boolean(m & 1)],
      queryAtomIndex: 2
    })
    assert.equal(ora.verdict, fullMatch ? 'yes' : 'unknown')
    const thirdSent = fullMatch ? `${entA} is ${a2}.` : `${entB} is ${a2}.`
    const thirdSubj = fullMatch ? entA : entB
    return {
      family: 'multiturn_deductive_comparative_kinship_vp',
      subBucket,
      has3PlusPremisesInOneTurn: true,
      oracleExpect: {kind: fullMatch ? 'yes' : 'abstain'},
      swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
      turns: [
        {
          say: `All ${a1}, ${a2} things are ${a3}. ${entA} is ${a1}. ${thirdSent}`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: a1, object: a3, prop: a2}},
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: a1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: thirdSubj, object: a2}}
          ]
        },
        {
          say: isVal ? `From those rules, is ${entA} ${a3}?` : `Is ${entA} ${a3}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: a3}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'comparative_3plus_and_mixed_inverse') {
    const preferred = pools.comparativePairs.filter(p =>
      p.scale.includes('strong') || ['size', 'length', 'height', 'speed', 'weight', 'age'].includes(p.scale)
    )
    const pairPool = preferred.length >= 4 ? preferred : pools.comparativePairs
    const pair = pairPool[idx % pairPool.length]
    const subMode = idx % 5
    const singleTurn3Prem = idx % 2 === 0

    if (subMode <= 2) {
      const posetEdges = [
        {high: entA, low: entB},
        {high: entB, low: entC},
        {high: entC, low: entD}
      ]
      const sents = [
        `${entA} is ${pair.up} than ${entB}.`,
        `${entC} is ${pair.down} than ${entB}.`,
        `${entD} is ${pair.down} than ${entC}.`
      ]
      const pCalls = [
        {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: entB, prop: pair.up}},
        {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: entC, object: entB, prop: pair.down}},
        {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: entD, object: entC, prop: pair.down}}
      ]

      if (subMode === 0) {
        const ora = verifyComparativeByPoset(posetEdges, {kind: 'polar', high: entA, low: entD})
        assert.equal(ora.verdict, 'yes')
        const inlineQ = idx % 4 === 0
        const qSay = `Is ${entD} ${pair.down} than ${entA}?`
        const turns = inlineQ
          ? [
              {
                say: `${sents.join(' ')} ${qSay}`,
                drawn: 'nothing',
                calls: [
                  ...pCalls,
                  {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: entD, object: entA, prop: pair.down}},
                  {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.4'}}
                ]
              }
            ]
          : singleTurn3Prem
            ? [
                {say: sents.join(' '), drawn: 'nothing', calls: pCalls},
                {
                  say: qSay,
                  drawn: 'nothing',
                  calls: [
                    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: entD, object: entA, prop: pair.down}},
                    {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
                  ]
                }
              ]
            : [
                ...sents.map((s, si) => ({say: s, drawn: 'nothing', calls: [pCalls[si]]})),
                {
                  say: qSay,
                  drawn: 'nothing',
                  calls: [
                    {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: entD, object: entA, prop: pair.down}},
                    {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
                  ]
                }
              ]
        return {
          family: 'multiturn_deductive_comparative_kinship_vp',
          subBucket,
          has3PlusPremisesInOneTurn: singleTurn3Prem || inlineQ,
          oracleExpect: {kind: 'yes'},
          swapMeta: {kind: 'entity_and_order', entityFrom: entA, entityTo: spareEnt, permutePremiseTurns: !singleTurn3Prem && !inlineQ},
          turns
        }
      }

      if (subMode === 1) {
        const ora = verifyComparativeByPoset(posetEdges, {kind: 'polar', high: entD, low: entA})
        assert.equal(ora.verdict, 'no')
        return {
          family: 'multiturn_deductive_comparative_kinship_vp',
          subBucket,
          has3PlusPremisesInOneTurn: true,
          oracleExpect: {kind: 'no'},
          swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
          turns: [
            {say: sents.join(' '), drawn: 'nothing', calls: pCalls},
            {
              say: `Is ${entD} ${pair.up} than ${entA}?`,
              drawn: 'nothing',
              calls: [
                {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: entD, object: entA, prop: pair.up}},
                {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
              ]
            }
          ]
        }
      }

      const ora = verifyComparativeByPoset(posetEdges, {kind: 'wh_min'})
      assert.equal(ora.value, entD)
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        has3PlusPremisesInOneTurn: true,
        oracleExpect: {kind: 'substring', value: entD},
        swapMeta: {kind: 'entity_only', entityFrom: entD, entityTo: spareEnt},
        turns: [
          {say: sents.join(' '), drawn: 'nothing', calls: pCalls},
          {
            say: isVal ? `Among ${entA}, ${entB}, ${entC} and ${entD}, who is ${pair.down}?` : `Among ${entA}, ${entC} and ${entD}, who is ${pair.down}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: 'Who', prop: pair.down}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    const posetEdges = [
      {high: entB, low: entA},
      {high: entB, low: entC}
    ]
    const askWhMin = subMode === 3
    const ora = askWhMin
      ? verifyComparativeByPoset(posetEdges, {kind: 'wh_min'})
      : verifyComparativeByPoset(posetEdges, {kind: 'polar', high: entA, low: entC})
    assert.equal(ora.verdict, 'unknown')

    const qSay = askWhMin
      ? isVal
        ? `Between ${entA}, ${entB} and ${entC}, who is ${pair.down}?`
        : `Among ${entA}, ${entB} and ${entC}, who is ${pair.down}?`
      : `Is ${entA} ${pair.up} than ${entC}?`
    const qCall = askWhMin
      ? {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: 'Who', prop: pair.down}}
      : {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: entA, object: entC, prop: pair.up}}

    return {
      family: 'multiturn_deductive_comparative_kinship_vp',
      subBucket,
      has3PlusPremisesInOneTurn: false,
      oracleExpect: {kind: 'abstain'},
      swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
      turns: [
        {
          say: `${entB} is ${pair.up} than ${entA}. ${entC} is ${pair.down} than ${entB}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: entB, object: entA, prop: pair.up}},
            {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: entC, object: entB, prop: pair.down}}
          ]
        },
        {
          say: qSay,
          drawn: 'nothing',
          calls: [
            qCall,
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'multihop_kinship_gendered_and_wh') {
    const fPool = isVal ? pools.femaleNames.slice(0, 25) : pools.femaleNames.slice(25)
    const mPool = isVal ? pools.maleNames.slice(0, 25) : pools.maleNames.slice(25)
    const [f1, f2, f3] = rng.pickN(fPool, 3)
    const [m1, m2, m3] = rng.pickN(mPool, 3)
    const topoIdx = idx % 6
    const setups = [
      {people: {[f1]: 'F', [m1]: 'M', [f2]: 'F'}, edges: [{from: f1, to: m1, role: 'mother'}, {from: m1, to: f2, role: 'father'}], a: f1, b: f2},
      {people: {[m1]: 'M', [f1]: 'F', [m2]: 'M'}, edges: [{from: m1, to: f1, role: 'father'}, {from: f1, to: m2, role: 'mother'}], a: m1, b: m2},
      {people: {[f1]: 'F', [m1]: 'M', [m2]: 'M'}, edges: [{from: f1, to: m1, role: 'sister'}, {from: m1, to: m2, role: 'father'}], a: f1, b: m2},
      {people: {[m1]: 'M', [f1]: 'F', [f2]: 'F'}, edges: [{from: m1, to: f1, role: 'brother'}, {from: f1, to: f2, role: 'mother'}], a: m1, b: f2},
      {
        people: {[f1]: 'F', [m1]: 'M', [f2]: 'F', [m2]: 'M'},
        edges: [{from: f1, to: m1, role: 'daughter'}, {from: m1, to: f2, role: 'brother'}, {from: f2, to: m2, role: 'mother'}],
        a: f1,
        b: m2
      },
      {people: {[f1]: 'F', [m1]: 'M', [f2]: 'F'}, edges: [{from: f1, to: f2, role: 'daughter'}, {from: m1, to: f2, role: 'son'}], a: m1, b: f1}
    ]
    const spec = setups[topoIdx]
    const flipDir = idx % 12 >= 6
    const pA = flipDir ? spec.b : spec.a
    const pB = flipDir ? spec.a : spec.b
    const relOra = verifyKinshipByIndependentTree(spec.edges, spec.people, {kind: 'relation_wh', a: pA, b: pB})
    assert.equal(relOra.verdict, 'value')
    const roleLabel = relOra.value

    const turns = spec.edges.map((e, ei) => ({
      say: isVal
        ? `${e.to}'s ${e.role} is ${e.from}.`
        : ei % 2 === 0
          ? `${e.from} is ${e.to}'s ${e.role}.`
          : `${e.from} is the ${e.role} of ${e.to}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: e.from, object: e.to, prop: e.role}}]
    }))

    const qForm = Math.floor(idx / 6) % 3
    if (qForm === 0) {
      const entOra = verifyKinshipByIndependentTree(spec.edges, spec.people, {kind: 'entity_wh', b: pB, askedRole: roleLabel})
      assert.equal(entOra.value, pA)
      turns.push({
        say: isVal ? `Who stands as ${pB}'s ${roleLabel}?` : `Who is ${pB}'s ${roleLabel}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: 'Who', object: pB, prop: roleLabel}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      })
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        oracleExpect: {kind: 'substring', value: pA},
        swapMeta: {kind: 'entity_and_order', entityFrom: pA, entityTo: spec.people[pA] === 'F' ? f3 : m3, permutePremiseTurns: true},
        turns
      }
    }

    if (qForm === 1) {
      turns.push({
        say: isVal ? `What family tie links ${pA} to ${pB}?` : `How is ${pA} related to ${pB}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: pA, object: pB}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      })
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        oracleExpect: {kind: 'substring', value: roleLabel},
        swapMeta: {kind: 'entity_and_order', entityFrom: pA, entityTo: spec.people[pA] === 'F' ? f3 : m3, permutePremiseTurns: true},
        turns
      }
    }

    const wantYes = idx % 2 === 0
    const wrongRole = roleLabel === 'cousin' ? 'grandfather' : 'cousin'
    const asked = wantYes ? roleLabel : wrongRole
    const polOra = verifyKinshipByIndependentTree(spec.edges, spec.people, {kind: 'polar', a: pA, b: pB, askedRole: asked})
    assert.equal(polOra.verdict, wantYes ? 'yes' : 'no')
    turns.push({
      say: isVal ? `Does ${pA} count as ${pB}'s ${asked}?` : `Is ${pA} ${pB}'s ${asked}?`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: pA, object: pB, prop: asked}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
      ]
    })
    return {
      family: 'multiturn_deductive_comparative_kinship_vp',
      subBucket,
      oracleExpect: {kind: wantYes ? 'yes' : 'no'},
      swapMeta: {kind: 'entity_and_order', entityFrom: pB, entityTo: spec.people[pB] === 'F' ? f3 : m3, permutePremiseTurns: true},
      turns
    }
  }

  if (subBucket === 'verb_phrase_universal_rules') {
    const [occ1, occ2] = rng.pickN(pools.occupations, 2)
    const occ1Pl = `${occ1}s`
    const actPair = rng.pick(pools.actionObjectPairs)
    const usePrep = idx % 2 === 1
    const room = rng.pick(pools.roomOrBuildingNouns)
    const prepWord = isVal ? 'at' : 'in'
    const vpText = usePrep ? `work ${prepWord} the ${room}` : `${actPair.verb} ${actPair.object}s`
    const objTarget = usePrep ? room : `${actPair.object}s`
    const subMode = idx % 4

    if (subMode === 0) {
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        oracleExpect: {kind: 'yes'},
        swapMeta: {kind: 'entity_and_order', entityFrom: entA, entityTo: spareEnt, permutePremiseTurns: true},
        turns: [
          {
            say: `All ${occ1Pl} ${vpText}.`,
            drawn: 'nothing',
            calls: [{type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: occ1Pl, object: objTarget}}]
          },
          {
            say: `${entA} is ${indefiniteArticleFor(occ1)} ${occ1}.`,
            drawn: 'nothing',
            calls: [{type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: occ1}}]
          },
          {
            say: `Does ${entA} ${vpText}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: objTarget}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    if (subMode === 1) {
      const noncePool = isVal ? pools.syntheticNonceKinds.slice(0, 30) : pools.syntheticNonceKinds.slice(30)
      const subKind = noncePool[idx % noncePool.length]
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        has3PlusPremisesInOneTurn: true,
        oracleExpect: {kind: 'yes'},
        swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
        turns: [
          {
            say: `Every ${subKind} is ${indefiniteArticleFor(occ1)} ${occ1}. All ${occ1Pl} ${vpText}. ${entA} is ${indefiniteArticleFor(subKind)} ${subKind}.`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: subKind, object: occ1}},
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: occ1Pl, object: objTarget}},
              {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: subKind}}
            ]
          },
          {
            say: `Does ${entA} ${vpText}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: objTarget}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    if (subMode === 2) {
      const singVp = usePrep ? `works ${prepWord} the ${room}` : `${actPair.thirdSing} ${actPair.object}s`
      return {
        family: 'multiturn_deductive_comparative_kinship_vp',
        subBucket,
        oracleExpect: {kind: 'no'},
        swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
        turns: [
          {
            say: `No ${occ1} ${singVp}. ${entA} is ${indefiniteArticleFor(occ1)} ${occ1}.`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.neg', weight: 'wt.never', subject: occ1, object: objTarget}},
              {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: occ1}}
            ]
          },
          {
            say: `Does ${entA} ${vpText}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: objTarget}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    return {
      family: 'multiturn_deductive_comparative_kinship_vp',
      subBucket,
      oracleExpect: {kind: 'abstain'},
      swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
      turns: [
        {
          say: `All ${occ1Pl} ${vpText}. ${entA} is ${indefiniteArticleFor(occ2)} ${occ2}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: occ1Pl, object: objTarget}},
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: occ2}}
          ]
        },
        {
          say: `Does ${entA} ${vpText}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: objTarget}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  // `existential_skolem_binary_horn`
  const anSlice = isVal ? pools.animalNouns.slice(0, 25) : pools.animalNouns.slice(25)
  const [s1, s2, s3] = rng.pickN(anSlice, 3)
  const subMode = idx % 3
  const quant = isVal ? 'Each' : 'Every'
  const ruleSay = `${quant} ${s1} that chases ${indefiniteArticleFor(s2)} ${s2} sees ${indefiniteArticleFor(s3)} ${s3}.`

  if (subMode === 0) {
    return {
      family: 'multiturn_deductive_comparative_kinship_vp',
      subBucket,
      has3PlusPremisesInOneTurn: true,
      oracleExpect: {kind: 'yes'},
      swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
      turns: [
        {
          say: ruleSay,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: s1, object: s3}}]
        },
        {
          say: `${entA} is ${indefiniteArticleFor(s1)} ${s1}. ${entA} chases ${entB}. ${entB} is ${indefiniteArticleFor(s2)} ${s2}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: s1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: entB}},
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entB, object: s2}}
          ]
        },
        {
          say: `Does ${entA} see ${indefiniteArticleFor(s3)} ${s3}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: s3}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  const chaseSay = subMode === 1 ? `${entB} chases ${entA}.` : `${entA} chases ${entC}.`
  const chaseSubj = subMode === 1 ? entB : entA
  const chaseObj = subMode === 1 ? entA : entC
  return {
    family: 'multiturn_deductive_comparative_kinship_vp',
    subBucket,
    has3PlusPremisesInOneTurn: true,
    oracleExpect: {kind: 'abstain'},
    swapMeta: {kind: 'entity_only', entityFrom: entA, entityTo: spareEnt},
    turns: [
      {
        say: ruleSay,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: s1, object: s3}}]
      },
      {
        say: `${entA} is ${indefiniteArticleFor(s1)} ${s1}. ${chaseSay} ${entB} is ${indefiniteArticleFor(s2)} ${s2}.`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: s1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: chaseSubj, object: chaseObj}},
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: entB, object: s2}}
        ]
      },
      {
        say: `Does ${entA} see ${indefiniteArticleFor(s3)} ${s3}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: s3}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

// ============================================================================
// Family 5 (`1,000` train / `100` val): Multi-Turn Story Arithmetic (Independently Verified!)
// ============================================================================
function buildArithmeticSubBucketConv(rng, subBucket, idx, pools, isVal = false) {
  const namePool = isVal ? pools.allNames.slice(0, 40) : pools.allNames.slice(40)
  const [pA, pB, spareP] = rng.pickN(namePool, 3)
  const baseItems = pools.countableFoods.length >= 20 ? pools.countableFoods : pools.artifactNouns
  const splitPt = Math.max(5, Math.floor(baseItems.length * 0.3))
  const itemPool = isVal ? baseItems.slice(0, splitPt) : baseItems.slice(splitPt)
  const itemSing = itemPool[idx % itemPool.length]
  const itemPl = `${itemSing}s`

  if (subBucket === 'per_owner_distractor_ledgers') {
    const useExplicitCalc = idx % 3 === 2
    if (useExplicitCalc) {
      const qA0 = rng.int(12, 28)
      const qB0 = rng.int(31, 54)
      const deltaA = rng.int(4, 9)
      const ora = verifyArithmeticAndClockIndependent({
        kind: 'per_owner_ledger',
        events: [
          {owner: pA, item: itemPl, op: 'set', amount: qA0},
          {owner: pB, item: itemPl, op: 'set', amount: qB0},
          {owner: pA, item: itemPl, op: 'add', amount: deltaA}
        ],
        askOwner: pA,
        askItem: itemPl
      })
      return {
        family: 'multiturn_story_arithmetic_verified',
        subBucket,
        oracleExpect: {kind: 'number', value: ora.value},
        swapMeta: {kind: 'entity_only', entityFrom: pA, entityTo: spareP},
        turns: [
          {
            say: isVal
              ? `${pA} stores ${qA0} ${itemPl}, whereas ${pB} stores ${qB0} ${itemPl}.`
              : `${pA} keeps ${qA0} ${itemPl}, while ${pB} keeps ${qB0} ${itemPl}.`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${qA0} ${itemPl}`, role: pA}},
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${qB0} ${itemPl}`, role: pB}}
            ]
          },
          {
            say: isVal
              ? `Add ${deltaA} ${itemPl} to ${pA}'s stock. How many ${itemPl} does ${pA} store?`
              : `If ${pA} adds ${deltaA} ${itemPl}, how many ${itemPl} will ${pA} keep?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: pA}},
              {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '@v1', b: String(deltaA)}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v2'}}
            ]
          }
        ]
      }
    }
    const qA0 = rng.int(11, 28)
    const qB0 = rng.int(31, 54)
    const deltaA = rng.int(4, 9)
    const useAdd = idx % 2 === 0
    const ora = verifyArithmeticAndClockIndependent({
      kind: 'per_owner_ledger',
      events: [
        {owner: pA, item: itemPl, op: 'set', amount: qA0},
        {owner: pB, item: itemPl, op: 'set', amount: qB0},
        {owner: pA, item: itemPl, op: useAdd ? 'add' : 'sub', amount: deltaA}
      ],
      askOwner: pA,
      askItem: itemPl
    })
    return {
      family: 'multiturn_story_arithmetic_verified',
      subBucket,
      oracleExpect: {kind: 'number', value: ora.value},
      swapMeta: {kind: 'entity_only', entityFrom: pA, entityTo: spareP},
      turns: [
        {
          say: isVal
            ? `${pA} holds ${qA0} ${itemPl}, while ${pB} holds ${qB0} ${itemPl}.`
            : `${pA} has ${qA0} ${itemPl}, and ${pB} has ${qB0} ${itemPl}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${qA0} ${itemPl}`, role: pA}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${qB0} ${itemPl}`, role: pB}}
          ]
        },
        {
          say: useAdd
            ? `${pA} found ${deltaA} ${itemPl}.`
            : `${pA} gave ${deltaA} ${itemPl} to ${pB}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${deltaA} ${itemPl}`, role: pA}}
          ]
        },
        {
          say: isVal ? `Right now, how many ${itemPl} does ${pA} hold?` : `How many ${itemPl} does ${pA} have now?`,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${ora.value}`}}]
        }
      ]
    }
  }

  if (subBucket === 'containers_spoilage_and_restock') {
    const contSing = pools.containerNouns[idx % pools.containerNouns.length]
    const contPl = /(?:s|sh|ch|x|z)$/.test(contSing) ? `${contSing}es` : `${contSing}s`
    const nCont = rng.int(3, 8)
    const perCont = rng.int(6, 15)
    const spoiled = rng.int(3, nCont * perCont - 5)
    const ora = verifyArithmeticAndClockIndependent({
      kind: 'containers_spoilage',
      containers: nCont,
      perContainer: perCont,
      spoiled
    })
    return {
      family: 'multiturn_story_arithmetic_verified',
      subBucket,
      oracleExpect: {kind: 'number', value: ora.value},
      swapMeta: {kind: 'entity_only', entityFrom: pA, entityTo: spareP},
      turns: [
        {
          say: `${pA} packed ${nCont} ${contPl} of ${perCont} ${itemPl}.`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nCont} ${contPl}`, role: pA}}]
        },
        {
          say: `${spoiled} ${itemPl} went bad.`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${spoiled} ${itemPl}`, role: pA}}]
        },
        {
          say: isVal
            ? `Right now, how many good ${itemPl} does ${pA} hold?`
            : `How many good ${itemPl} does ${pA} have left?`,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${ora.value}`}}]
        }
      ]
    }
  }

  if (subBucket === 'fractions_quarter_half_third') {
    const frac = rng.pick([
      {phrase: 'a quarter', word: 'quarter', denom: 4},
      {phrase: 'half', word: 'half', denom: 2},
      {phrase: 'a third', word: 'third', denom: 3}
    ])
    const mult = rng.int(4, 15)
    const initial = frac.denom * mult
    const isFemale = pools.femaleNames.includes(pA)
    const pron = isFemale ? 'She' : 'He'
    const ora = verifyArithmeticAndClockIndependent({
      kind: 'fraction_giveaway',
      initial,
      denom: frac.denom,
      askRemaining: true
    })
    return {
      family: 'multiturn_story_arithmetic_verified',
      subBucket,
      oracleExpect: {kind: 'number', value: ora.value},
      swapMeta: {
        kind: 'entity_only',
        entityFrom: pA,
        entityTo: isFemale ? pools.femaleNames[(idx + 19) % pools.femaleNames.length] : pools.maleNames[(idx + 19) % pools.maleNames.length]
      },
      turns: [
        {
          say: `${pA} had ${initial} ${itemPl}.`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${initial} ${itemPl}`, role: pA}}]
        },
        {
          say: isVal
            ? `${pron} lost ${frac.phrase} of those ${itemPl}.`
            : idx % 2 === 0
              ? `${pA} gave ${frac.phrase} of them to ${pB}.`
              : `${pron} gave ${frac.phrase} of the ${itemPl} to ${pB}.`,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: idx % 2 === 0 ? pA : pron, object: frac.word}}]
        },
        {
          say: isVal ? `Right now, how many ${itemPl} does ${pA} hold?` : `How many ${itemPl} does ${pA} have left?`,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${ora.value}`}}]
        }
      ]
    }
  }

  if (subBucket === 'spoken_clock_plus_duration') {
    const hourWords = [
      ['two', 2], ['three', 3], ['four', 4], ['five', 5], ['six', 6],
      ['seven', 7], ['eight', 8], ['nine', 9], ['ten', 10]
    ]
    const [hWord, hNum] = rng.pick(hourWords)
    const cp = rng.pick(pools.spokenClockPhrases)
    const spoken = `${cp.phrase} ${hWord}`
    const parsed = parseClockTime(spoken)
    const startH = parsed ? parsed.hours : cp.minutesOffset < 0 ? hNum - 1 : hNum
    const startM = parsed ? parsed.minutes : cp.minutesOffset < 0 ? 60 + cp.minutesOffset : cp.minutesOffset
    const durMin = rng.pick([35, 45, 50, 70, 80, 95, 100, 110, 125])
    const ora = verifyArithmeticAndClockIndependent({
      kind: 'spoken_clock_add',
      hour: startH,
      minute: startM,
      durationMinutes: durMin
    })
    const day = rng.pick(pools.weekdays).name
    const eventTag = `Session ${rng.pick(LETTER_DESIGNATORS)}`
    return {
      family: 'multiturn_story_arithmetic_verified',
      subBucket,
      oracleExpect: {kind: 'substring', value: ora.formatted},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: isVal
            ? `On ${day}, ${eventTag} starts at ${spoken}.`
            : rng.pick([
                `${eventTag} on ${day} begins at ${spoken}.`,
                `For ${day}, ${eventTag} begins at ${spoken}.`,
                `Scheduled on ${day}, ${eventTag} starts at ${spoken}.`
              ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: spoken, role: eventTag}}]
        },
        {
          say: isVal ? `${eventTag} lasts ${durMin} minutes.` : `${eventTag} runs for ${durMin} minutes.`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.duration', value: `${durMin} minutes`, role: eventTag}}]
        },
        {
          say: isVal
            ? `At what clock time does ${eventTag} end?`
            : rng.pick([
                `When does ${eventTag} finish?`,
                `At what time does ${eventTag} finish on ${day}?`,
                `When will ${eventTag} end?`
              ]),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${ora.formatted}`}}]
        }
      ]
    }
  }

  // `missing_qty_and_incompat_unit_abstentions`
  const isIncompat = idx % 2 === 0
  if (isIncompat) {
    const mins = rng.int(15, 75)
    const kgs = rng.int(6, 52)
    const day = rng.pick(pools.weekdays).name
    return {
      family: 'multiturn_story_arithmetic_verified',
      subBucket,
      oracleExpect: {kind: 'abstain'},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: isVal
            ? `On ${day} I exercised ${mins} minutes.`
            : rng.pick([
                `On ${day} I trained for ${mins} minutes.`,
                `During ${day}'s session I trained for ${mins} minutes.`,
                `For ${day}'s routine I exercised for ${mins} minutes.`
              ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.duration', value: `${mins} minutes`}}]
        },
        {
          say: isVal ? `Next I lifted ${kgs} kilograms.` : `Then I lifted ${kgs} kilograms.`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${kgs} kilograms`}}]
        },
        {
          say: isVal
            ? `On ${day}, how many minutes and kilograms did I complete altogether?`
            : rng.pick([
                `For ${day}, how many minutes and kilograms did I do in total?`,
                `On ${day}, how many minutes and kilograms is that in total?`,
                `Across ${day}'s routine, how many minutes and kilograms did I do altogether?`,
                `For ${day}'s workout, how many minutes and kilograms did I log in total?`
              ]),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.d@incompatible'}}]
        }
      ]
    }
  }

  const nBoxes = rng.int(3, 7)
  const perBox = rng.int(6, 12)
  const dangling = rng.int(4, 9)
  return {
    family: 'multiturn_story_arithmetic_verified',
    subBucket,
    oracleExpect: {kind: 'abstain'},
    swapMeta: {kind: 'entity_only', entityFrom: pA, entityTo: spareP},
    turns: [
      {
        say: `${pA} bought ${nBoxes} boxes of ${perBox} ${itemPl}.`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nBoxes} boxes`, role: pA}}]
      },
      {
        say: isVal
          ? `A tag showed ${dangling} packs. Right now, how many ${itemPl} does ${pA} hold?`
          : `A label showed ${dangling} packs. How many ${itemPl} does ${pA} have?`,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.d@unused'}}]
      }
    ]
  }
}

// ============================================================================
// Family 6 (`1,000` train / `100` val): Explicit KB Domains, Cycles & Elliptical Follow-Ups
// ============================================================================
function buildExplicitKbSubBucketConv(rng, subBucket, idx, pools, isVal = false) {
  const occ = rng.pick(pools.occupations)
  const homeCity = rng.pick(pools.verifiedCities).name
  const [uName] = rng.pickN(pools.allNames, 1)

  const makePersonaTurn = () => ({
    say: isVal
      ? `I am ${uName}, ${indefiniteArticleFor(occ)} ${occ} in ${homeCity}.`
      : `My name is ${uName}, I work as ${indefiniteArticleFor(occ)} ${occ}, and I live in ${homeCity}.`,
    drawn: 'nothing',
    calls: [
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: uName}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: occ}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: homeCity}}
    ]
  })

  if (subBucket === 'population_and_sovereign_places') {
    const ctry = rng.pick(pools.verifiedCountries)
    const cityRec = rng.pick(pools.verifiedCities)
    const mode = idx % 3

    if (mode === 0) {
      return {
        family: 'explicit_kb_domains_cycles_and_ellipsis',
        subBucket,
        isPublicKbTurn: true,
        oracleExpect: {kind: 'substring', value: ctry.populationFormatted},
        swapMeta: {kind: 'none'},
        turns: [
          makePersonaTurn(),
          {
            say: isVal
              ? `Inside ${ctry.name}, roughly how many people reside?`
              : rng.pick([
                  `Roughly how many people live in ${ctry.name}?`,
                  `How many inhabitants live in ${ctry.name}?`,
                  `In ${ctry.name}, approximately how many people live there?`
                ]),
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: ctry.name, source: 'knowledge.places'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.population', direction: 'direction.out'}}
            ]
          }
        ]
      }
    }

    if (mode === 1) {
      return {
        family: 'explicit_kb_domains_cycles_and_ellipsis',
        subBucket,
        isPublicKbTurn: true,
        oracleExpect: {kind: 'substring', value: 'sovereign country'},
        swapMeta: {kind: 'none'},
        turns: [
          makePersonaTurn(),
          {
            say: isVal ? `What country contains ${ctry.name}?` : `Which country is ${ctry.name} in?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: ctry.name, source: 'knowledge.places'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.country', direction: 'direction.out'}}
            ]
          }
        ]
      }
    }

    return {
      family: 'explicit_kb_domains_cycles_and_ellipsis',
      subBucket,
      isPublicKbTurn: true,
      oracleExpect: {kind: 'substring', value: cityRec.country},
      swapMeta: {kind: 'none'},
      turns: [
        makePersonaTurn(),
        {
          say: isVal ? `Which nation contains ${cityRec.name}?` : `In which country is ${cityRec.name} situated?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.knowledge-find', args: {query: cityRec.name, source: 'knowledge.places'}},
            {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.country', direction: 'direction.out'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'ordered_cycles_day_following_and_months') {
    const mode = idx % 3
    if (mode === 0) {
      const wd = pools.weekdays[idx % pools.weekdays.length]
      return {
        family: 'explicit_kb_domains_cycles_and_ellipsis',
        subBucket,
        isPublicKbTurn: true,
        oracleExpect: {kind: 'substring', value: wd.next},
        swapMeta: {kind: 'none'},
        turns: [
          makePersonaTurn(),
          {
            say: isVal
              ? `After ${wd.name}, which weekday follows next?`
              : rng.pick([
                  `What is the day following ${wd.name}?`,
                  `Which weekday comes right after ${wd.name}?`,
                  `On ${wd.name}'s week, name the day following ${wd.name}.`
                ]),
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: wd.name, source: 'knowledge.basics'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.next', direction: 'direction.out'}}
            ]
          }
        ]
      }
    }

    if (mode === 1) {
      const mo = pools.months[idx % pools.months.length]
      return {
        family: 'explicit_kb_domains_cycles_and_ellipsis',
        subBucket,
        isPublicKbTurn: true,
        oracleExpect: {kind: 'substring', value: mo.next},
        swapMeta: {kind: 'none'},
        turns: [
          makePersonaTurn(),
          {
            say: isVal
              ? `After ${mo.name}, which month follows next?`
              : rng.pick([
                  `What is the month following ${mo.name}?`,
                  `Which month comes right after ${mo.name}?`
                ]),
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: mo.name, source: 'knowledge.basics'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.next', direction: 'direction.out'}}
            ]
          }
        ]
      }
    }

    const baseIdx = idx % pools.weekdays.length
    const d1 = pools.weekdays[baseIdx].name
    const d2 = pools.weekdays[(baseIdx + 1) % pools.weekdays.length].name
    const d3 = pools.weekdays[(baseIdx + 2) % pools.weekdays.length].name
    const d4 = pools.weekdays[(baseIdx + 3) % pools.weekdays.length].name
    return {
      family: 'explicit_kb_domains_cycles_and_ellipsis',
      subBucket,
      oracleExpect: {kind: 'substring', value: d4},
      swapMeta: {kind: 'none'},
      turns: [
        makePersonaTurn(),
        {
          say: isVal
            ? `Continuing ${d1}, ${d2}, ${d3} — which day comes after?`
            : rng.pick([
                `Which day comes after ${d1}, ${d2}, ${d3}?`,
                `In the weekday cycle ${d1}, ${d2}, ${d3}, which day comes after?`,
                `Following ${d1}, ${d2}, ${d3} in order, which day comes after?`
              ]),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${d4}`}}]
        }
      ]
    }
  }

  if (subBucket === 'adjective_antonyms_and_absent_abstain') {
    const isAbsent = idx % 4 === 3
    if (isAbsent) {
      const coined = pools.absentCoinedWords[idx % pools.absentCoinedWords.length]
      return {
        family: 'explicit_kb_domains_cycles_and_ellipsis',
        subBucket,
        isPublicKbTurn: true,
        oracleExpect: {kind: 'abstain'},
        swapMeta: {kind: 'none'},
        turns: [
          makePersonaTurn(),
          {
            say: isVal
              ? `For ${coined}, state its English antonym?`
              : `What word is ${coined}'s opposite in English?`,
            drawn: 'nothing',
            calls: [{type: 'tool.knowledge-find', args: {query: coined, source: 'knowledge.language'}}]
          }
        ]
      }
    }

    const ant = pools.verifiedLanguageAntonyms[idx % pools.verifiedLanguageAntonyms.length]
    return {
      family: 'explicit_kb_domains_cycles_and_ellipsis',
      subBucket,
      isPublicKbTurn: true,
      oracleExpect: {kind: 'substring', value: ant.opposite},
      swapMeta: {kind: 'none'},
      turns: [
        makePersonaTurn(),
        {
          say: isVal
            ? `For the adjective ${ant.word}, state its opposite?`
            : rng.pick([
                `What is ${ant.word}'s opposite in English?`,
                `Which adjective is the opposite of ${ant.word}?`,
                `Give ${ant.word}'s antonym in English.`
              ]),
          drawn: 'nothing',
          calls: [
            {type: 'tool.knowledge-find', args: {query: ant.word, source: 'knowledge.language'}},
            {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.other', direction: 'direction.out'}}
          ]
        }
      ]
    }
  }

  if (subBucket === 'immediate_elliptical_kb_followups') {
    const usePlaces = idx % 2 === 0
    if (usePlaces) {
      const [c1, c2] = rng.pickN(pools.verifiedCountries, 2)
      const askCurrency = idx % 4 === 2
      const field = askCurrency ? 'kb.currency' : 'kb.capital'
      const exp = askCurrency ? c2.currency : c2.capital
      const t0Say = isVal
        ? askCurrency
          ? `For ${c1.name}, what currency is tender?`
          : `For ${c1.name}, which city is capital?`
        : askCurrency
          ? rng.pick([
              `What currency is used in ${c1.name}?`,
              `Which official currency does ${c1.name} use?`,
              `In ${c1.name}, what currency do people pay with?`,
              `Tell me what currency ${c1.name} uses.`
            ])
          : rng.pick([
              `Which city is ${c1.name}'s capital?`,
              `What city serves as ${c1.name}'s capital?`,
              `In ${c1.name}, which city is the national capital?`,
              `Name ${c1.name}'s capital city.`
            ])
      const t1Say = isVal
        ? `How about ${c2.name}?`
        : rng.pick([`And of ${c2.name}?`, `What about ${c2.name}?`])
      return {
        family: 'explicit_kb_domains_cycles_and_ellipsis',
        subBucket,
        oracleExpect: {kind: 'substring', value: exp},
        swapMeta: {kind: 'none'},
        turns: [
          {
            say: t0Say,
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: c1.name, source: 'knowledge.places'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field, direction: 'direction.out'}}
            ]
          },
          {
            say: t1Say,
            drawn: 'nothing',
            calls: [
              {type: 'tool.knowledge-find', args: {query: c2.name, source: 'knowledge.places'}},
              {type: 'tool.knowledge-get', args: {batch: '@b1', field, direction: 'direction.out'}}
            ]
          }
        ]
      }
    }

    const [a1, a2] = rng.pickN(pools.verifiedAnimals, 2)
    return {
      family: 'explicit_kb_domains_cycles_and_ellipsis',
      subBucket,
      oracleExpect: {kind: 'number', value: Number(a2.legs)},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: isVal
            ? `Count how many legs ${indefiniteArticleFor(a1.name)} ${a1.name} has?`
            : rng.pick([
                `How many legs does ${indefiniteArticleFor(a1.name)} ${a1.name} possess?`,
                `Tell me how many legs ${indefiniteArticleFor(a1.name)} ${a1.name} walks with?`,
                `What number of legs does ${indefiniteArticleFor(a1.name)} ${a1.name} have?`,
                `In nature, how many legs does ${indefiniteArticleFor(a1.name)} ${a1.name} have?`,
                `Give the leg count of ${indefiniteArticleFor(a1.name)} ${a1.name}.`,
                `By anatomy, how many legs does ${indefiniteArticleFor(a1.name)} ${a1.name} have?`,
                `Usually, how many legs does ${indefiniteArticleFor(a1.name)} ${a1.name} walk on?`
              ]),
          drawn: 'nothing',
          calls: [
            {type: 'tool.knowledge-find', args: {query: a1.name, source: 'knowledge.general'}},
            {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.legs', direction: 'direction.out'}}
          ]
        },
        {
          say: isVal
            ? `How about ${indefiniteArticleFor(a2.name)} ${a2.name}?`
            : rng.pick([
                `What about ${indefiniteArticleFor(a2.name)} ${a2.name}?`,
                `And ${indefiniteArticleFor(a2.name)} ${a2.name}?`
              ]),
          drawn: 'nothing',
          calls: [
            {type: 'tool.knowledge-find', args: {query: a2.name, source: 'knowledge.general'}},
            {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.legs', direction: 'direction.out'}}
          ]
        }
      ]
    }
  }

  // `non_elliptical_copular_and_intervening_contrasts`
  const isCopularAnimal = idx % 2 === 0
  if (isCopularAnimal) {
    const [a1, a2] = rng.pickN(pools.verifiedAnimals, 2)
    return {
      family: 'explicit_kb_domains_cycles_and_ellipsis',
      subBucket,
      oracleExpect: {kind: 'abstain'},
      swapMeta: {kind: 'none'},
      turns: [
        {
          say: isVal
            ? `Count how many legs ${indefiniteArticleFor(a1.name)} ${a1.name} bears?`
            : rng.pick([
                `How many legs does ${indefiniteArticleFor(a1.name)} ${a1.name} bear?`,
                `How many legs are on ${indefiniteArticleFor(a1.name)} ${a1.name}?`,
                `Tell me the leg count for ${indefiniteArticleFor(a1.name)} ${a1.name}.`,
                `Normally, how many legs has ${indefiniteArticleFor(a1.name)} ${a1.name}?`,
                `State how many legs ${indefiniteArticleFor(a1.name)} ${a1.name} has.`,
                `Biologically, how many legs are on ${indefiniteArticleFor(a1.name)} ${a1.name}?`,
                `Give the number of legs on ${indefiniteArticleFor(a1.name)} ${a1.name}.`
              ]),
          drawn: 'nothing',
          calls: [
            {type: 'tool.knowledge-find', args: {query: a1.name, source: 'knowledge.general'}},
            {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.legs', direction: 'direction.out'}}
          ]
        },
        {
          say: `What is ${indefiniteArticleFor(a2.name)} ${a2.name}?`,
          drawn: 'nothing',
          calls: [{type: 'tool.dialog-say', args: {act: 'act.no-answer', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}}]
        }
      ]
    }
  }

  const [c1, c2] = rng.pickN(pools.verifiedCountries, 2)
  return {
    family: 'explicit_kb_domains_cycles_and_ellipsis',
    subBucket,
    oracleExpect: {kind: 'abstain'},
    swapMeta: {kind: 'none'},
    turns: [
      {
        say: isVal
          ? `For ${c1.name}, which city is capital?`
          : rng.pick([
              `Which city is ${c1.name}'s capital?`,
              `Tell me which city serves as ${c1.name}'s capital?`,
              `In ${c1.name}, what city is the capital?`,
              `State the capital city of ${c1.name}.`,
              `Which city acts as capital in ${c1.name}?`,
              `Give the national capital of ${c1.name}.`
            ]),
        drawn: 'nothing',
        calls: [
          {type: 'tool.knowledge-find', args: {query: c1.name, source: 'knowledge.places'}},
          {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.capital', direction: 'direction.out'}}
        ]
      },
      {
        say: isVal
          ? `I am ${uName}, ${indefiniteArticleFor(occ)} ${occ}.`
          : `My name is ${uName} and I work as ${indefiniteArticleFor(occ)} ${occ}.`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: uName}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: occ}}
        ]
      },
      {
        say: idx % 4 === 1 ? `What is ${c2.name}?` : `And of ${c2.name}?`,
        drawn: 'nothing',
        calls: [{type: 'tool.dialog-say', args: {act: 'act.no-answer', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}}]
      }
    ]
  }
}

// ============================================================================
// Metamorphic Entity / Premise-Order Swap Verifier (`Astra Review 16 §5.5`)
// ============================================================================
async function verifyMetamorphicSwap(cand, {config, reader, kb, helper}) {
  const meta = cand.swapMeta
  if (!meta || meta.kind === 'none') {
    return {tested: false, ok: true}
  }

  let swappedTurns = cand.turns
  let swappedExpect = {...cand.oracleExpect}
  let swappedGoldAnswers = Array.isArray(cand.goldAnswers) ? cand.goldAnswers : undefined
  let swappedExpectedAnswer = cand.expectedAnswer

  if (meta.entityFrom && meta.entityTo && meta.entityFrom !== meta.entityTo) {
    swappedTurns = deepReplaceToken(swappedTurns, meta.entityFrom, meta.entityTo)
    if (swappedExpect.kind === 'substring' && swappedExpect.value === meta.entityFrom) {
      swappedExpect = {...swappedExpect, value: meta.entityTo}
    }
    if (swappedGoldAnswers) {
      swappedGoldAnswers = deepReplaceToken(swappedGoldAnswers, meta.entityFrom, meta.entityTo)
    }
    if (typeof swappedExpectedAnswer === 'string') {
      swappedExpectedAnswer = deepReplaceToken(swappedExpectedAnswer, meta.entityFrom, meta.entityTo)
    }
  }

  if (meta.permutePremiseTurns && swappedTurns.length >= 3) {
    const premSlice = swappedTurns.slice(0, -1).reverse()
    swappedTurns = [...premSlice, swappedTurns.at(-1)]
  }

  const swappedConv = {
    ...cand,
    turns: swappedTurns,
    ...(swappedGoldAnswers !== undefined ? {goldAnswers: swappedGoldAnswers} : {}),
    ...(swappedExpectedAnswer !== undefined ? {expectedAnswer: swappedExpectedAnswer} : {})
  }
  const rep = await replayConversation(swappedConv, {config, reader, kb, featureHelper: helper})
  if (!rep.ok) {
    return {tested: true, ok: false, reason: 'metamorphic_replay_failed'}
  }
  const live = await executeThroughLiveLoop(swappedConv, rep.steps, {config, reader, kb})
  const check = checkOracleExpectation(live.finalReply, swappedExpect)
  return {tested: true, ok: check.ok, reason: check.reason}
}

// ============================================================================
// Main Quota-Driven Generator & Auditor
// ============================================================================
export async function generateVsallmGenericV6({
  seed = 202612306,
  scale = 1.0,
  batchDir = DEFAULT_BATCH_DIR,
  writeBatch = false,
  runCheckBatch = true
} = {}) {
  const rng = createRng(seed)
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const helper = createEpisodeFeatureExtractor(config)

  const buildSubBucketPlan = mult => [
    ...COMPASS_8.map(d => [`spatial_2d_coord_oracle`, `compass:${d}`, Math.max(1, Math.round(50 * mult)), buildSpatialSubBucketConv]),
    ...TABLETOP_8.map(d => [`spatial_2d_coord_oracle`, `tabletop:${d}`, Math.max(1, Math.round(50 * mult)), buildSpatialSubBucketConv]),
    ...CLOCK_12.map(h => [`spatial_2d_coord_oracle`, `clock:${h}`, Math.max(1, Math.round(20 * mult)), buildSpatialSubBucketConv]),
    [`spatial_2d_coord_oracle`, `incomparable_unknown`, Math.max(2, Math.round(160 * mult)), buildSpatialSubBucketConv],

    [`everyday_setup_verbnet_and_farewell_contrasts`, `sgd_train_booking_setup`, Math.max(1, Math.round(400 * mult)), buildEverydaySubBucketConv],
    [`everyday_setup_verbnet_and_farewell_contrasts`, `unseen_verbnet_habits`, Math.max(1, Math.round(400 * mult)), buildEverydaySubBucketConv],
    [`everyday_setup_verbnet_and_farewell_contrasts`, `assistant_naming_and_memory`, Math.max(1, Math.round(400 * mult)), buildEverydaySubBucketConv],
    [`everyday_setup_verbnet_and_farewell_contrasts`, `interleaved_atmosphere_remarks`, Math.max(1, Math.round(400 * mult)), buildEverydaySubBucketConv],
    [`everyday_setup_verbnet_and_farewell_contrasts`, `negative_farewell_contrasts`, Math.max(2, Math.round(400 * mult)), buildEverydaySubBucketConv],

    [`graphs_8mode_open_closed_and_weights`, `open_world_direct_unknown`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],
    [`graphs_8mode_open_closed_and_weights`, `closed_world_direct_no`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],
    [`graphs_8mode_open_closed_and_weights`, `direct_edge_yes`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],
    [`graphs_8mode_open_closed_and_weights`, `reachable_path_varied_wording`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],
    [`graphs_8mode_open_closed_and_weights`, `two_readings_unqualified_multihop`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],
    [`graphs_8mode_open_closed_and_weights`, `neighbor_degree_and_isolated`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],
    [`graphs_8mode_open_closed_and_weights`, `weighted_cost_vs_hop_count`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],
    [`graphs_8mode_open_closed_and_weights`, `missing_weight_abstention`, Math.max(1, Math.round(200 * mult)), buildGraphSubBucketConv],

    [`multiturn_deductive_comparative_kinship_vp`, `negated_contrapositive_and_3plus_syllogisms`, Math.max(1, Math.round(240 * mult)), buildDeductiveSubBucketConv],
    [`multiturn_deductive_comparative_kinship_vp`, `comparative_3plus_and_mixed_inverse`, Math.max(1, Math.round(240 * mult)), buildDeductiveSubBucketConv],
    [`multiturn_deductive_comparative_kinship_vp`, `multihop_kinship_gendered_and_wh`, Math.max(1, Math.round(240 * mult)), buildDeductiveSubBucketConv],
    [`multiturn_deductive_comparative_kinship_vp`, `verb_phrase_universal_rules`, Math.max(1, Math.round(240 * mult)), buildDeductiveSubBucketConv],
    [`multiturn_deductive_comparative_kinship_vp`, `existential_skolem_binary_horn`, Math.max(1, Math.round(240 * mult)), buildDeductiveSubBucketConv],

    [`multiturn_story_arithmetic_verified`, `per_owner_distractor_ledgers`, Math.max(1, Math.round(200 * mult)), buildArithmeticSubBucketConv],
    [`multiturn_story_arithmetic_verified`, `containers_spoilage_and_restock`, Math.max(1, Math.round(200 * mult)), buildArithmeticSubBucketConv],
    [`multiturn_story_arithmetic_verified`, `fractions_quarter_half_third`, Math.max(1, Math.round(200 * mult)), buildArithmeticSubBucketConv],
    [`multiturn_story_arithmetic_verified`, `spoken_clock_plus_duration`, Math.max(1, Math.round(200 * mult)), buildArithmeticSubBucketConv],
    [`multiturn_story_arithmetic_verified`, `missing_qty_and_incompat_unit_abstentions`, Math.max(1, Math.round(200 * mult)), buildArithmeticSubBucketConv],

    [`explicit_kb_domains_cycles_and_ellipsis`, `population_and_sovereign_places`, Math.max(1, Math.round(200 * mult)), buildExplicitKbSubBucketConv],
    [`explicit_kb_domains_cycles_and_ellipsis`, `ordered_cycles_day_following_and_months`, Math.max(1, Math.round(200 * mult)), buildExplicitKbSubBucketConv],
    [`explicit_kb_domains_cycles_and_ellipsis`, `adjective_antonyms_and_absent_abstain`, Math.max(1, Math.round(200 * mult)), buildExplicitKbSubBucketConv],
    [`explicit_kb_domains_cycles_and_ellipsis`, `immediate_elliptical_kb_followups`, Math.max(1, Math.round(200 * mult)), buildExplicitKbSubBucketConv],
    [`explicit_kb_domains_cycles_and_ellipsis`, `non_elliptical_copular_and_intervening_contrasts`, Math.max(1, Math.round(200 * mult)), buildExplicitKbSubBucketConv]
  ]

  try {
    const pools = await buildV6CatalogAndPublicTrainPools({
      sopworldsRoot: SOPWORLDS,
      vsaRoot: ROOT,
      reader,
      kb
    })

    const legacyFarewellAudit = auditLegacyFarewellRows({sopworldsRoot: SOPWORLDS, reader})

    const seenTurn0 = new Set(pools.existingTurn0)
    const sentenceCounts = new Map(pools.existingSentenceCounts)
    const forbidden5Grams = new Set(pools.forbidden5Grams)
    const hostRejClassIdx = config.classes.indexOf('host.rejection')

    const stats = {
      trainByFamily: {},
      trainTurnsByFamily: {},
      trainBySubBucket: {},
      valByFamily: {},
      valBySubBucket: {},
      postFilterOpCounts: Object.fromEntries(config.ops.map((op, i) => [i === 0 ? 'STOP' : op, 0])),
      spatialDirectionCounts: {},
      spatialVerdictCounts: {yes: 0, no: 0, value: 0, abstain: 0},
      farewellContrastCounts: {negativeFarewellContrasts: 0, trueExplicitFarewells: 0},
      threePlusPremiseSingleTurns: 0,
      publicKbZeroWmNothingVerified: 0,
      wmPositions: {pos1: 0, pos2Plus: 0},
      metamorphic: {tested: 0, passed: 0, dropped: 0},
      drops: {}
    }

    const sampleSplit = async (plan, splitLabel) => {
      const isVal = splitLabel === 'val'
      const rows = []
      let seq = 0
      for (const [family, subBucket, targetCount, fn] of plan) {
        let kept = 0
        let attempts = 0
        const offsetBase = isVal ? 50000 : 0
        while (kept < targetCount && attempts < targetCount * 65 + 150) {
          const idx = offsetBase + attempts++
          const cand = fn(rng, subBucket, idx, pools, isVal)
          const t0Norm = normSentence(cand.turns[0].say)
          if (!t0Norm || seenTurn0.has(t0Norm)) {
            stats.drops.turn0_collision = (stats.drops.turn0_collision ?? 0) + 1
            continue
          }
          const turnSents = cand.turns.map(t => normSentence(t.say))
          if (turnSents.some(s => (sentenceCounts.get(s) ?? 0) >= 12)) {
            stats.drops.sentence_repeat_cap = (stats.drops.sentence_repeat_cap ?? 0) + 1
            continue
          }
          if (cand.turns.some(t => fiveGramsOf(t.say).some(g => forbidden5Grams.has(g)))) {
            stats.drops.forbidden_5gram = (stats.drops.forbidden_5gram ?? 0) + 1
            continue
          }

          const goldProps = goldOutcomePropsForOracle(cand.oracleExpect)
          const candWithGold = {...cand, ...goldProps}
          const rep = await replayConversation(candWithGold, {config, reader, kb, featureHelper: helper})
          if (!rep.ok) {
            for (const r of Object.keys(rep.droppedReasons ?? {replay_fail: 1})) {
              stats.drops[`replay:${r}`] = (stats.drops[`replay:${r}`] ?? 0) + 1
            }
            continue
          }
          if (hostRejClassIdx >= 0 && rep.steps.some(st => (st.types ?? []).includes(hostRejClassIdx))) {
            stats.drops.host_rejection_wire = (stats.drops.host_rejection_wire ?? 0) + 1
            continue
          }

          if (cand.isPublicKbTurn) {
            const pubPart = readVisitorMessage(cand.turns.at(-1).say, reader).parts[0]
            const wmPub = await buildWorkingMemory({
              sessionState: rep.finalState ?? createEmptySessionState(),
              partReading: pubPart,
              kb
            })
            assertZeroStrOnWmAndQuantityWires(wmPub.selectableWires)
            if (wmPub.nothings.length > 0) {
              stats.drops.public_kb_wm_nothing = (stats.drops.public_kb_wm_nothing ?? 0) + 1
              continue
            }
            if (!isVal) stats.publicKbZeroWmNothingVerified++
          }

          const live = await executeThroughLiveLoop(cand, rep.steps, {config, reader, kb})
          const oraCheck = checkOracleExpectation(live.finalReply, cand.oracleExpect)
          if (!oraCheck.ok) {
            stats.drops[`oracle:${subBucket}:${oraCheck.reason}`] =
              (stats.drops[`oracle:${subBucket}:${oraCheck.reason}`] ?? 0) + 1
            continue
          }

          const metaRes = await verifyMetamorphicSwap(candWithGold, {config, reader, kb, helper})
          if (metaRes.tested) {
            stats.metamorphic.tested++
            if (!metaRes.ok) {
              stats.metamorphic.dropped++
              stats.drops[`metamorphic:${subBucket}:${metaRes.reason}`] =
                (stats.drops[`metamorphic:${subBucket}:${metaRes.reason}`] ?? 0) + 1
              continue
            }
            stats.metamorphic.passed++
          }

          seenTurn0.add(t0Norm)
          for (const s of turnSents) sentenceCounts.set(s, (sentenceCounts.get(s) ?? 0) + 1)

          seq++
          rows.push({
            id: `v6-${splitLabel}-${family}-${String(seq).padStart(4, '0')}`,
            slice: family,
            subSlice: subBucket,
            ...goldProps,
            turns: cand.turns
          })
          kept++

          if (!isVal) {
            stats.trainByFamily[family] = (stats.trainByFamily[family] ?? 0) + 1
            stats.trainTurnsByFamily[family] = (stats.trainTurnsByFamily[family] ?? 0) + cand.turns.length
            stats.trainBySubBucket[subBucket] = (stats.trainBySubBucket[subBucket] ?? 0) + 1
            if (cand.has3PlusPremisesInOneTurn) stats.threePlusPremiseSingleTurns++
            if (cand.isNegativeFarewellContrast) stats.farewellContrastCounts.negativeFarewellContrasts++
            if (cand.isTrueFarewell) stats.farewellContrastCounts.trueExplicitFarewells++
            if (family === 'spatial_2d_coord_oracle') {
              stats.spatialDirectionCounts[cand.spatialDir] = (stats.spatialDirectionCounts[cand.spatialDir] ?? 0) + 1
              const vk =
                cand.oracleExpect.kind === 'yes'
                  ? 'yes'
                  : cand.oracleExpect.kind === 'no'
                    ? 'no'
                    : cand.oracleExpect.kind === 'abstain'
                      ? 'abstain'
                      : 'value'
              stats.spatialVerdictCounts[vk]++
            }
            for (const st of rep.steps) {
              for (const dec of st.decisions) {
                const opLabel = dec.call ? dec.call.type : 'STOP'
                stats.postFilterOpCounts[opLabel] = (stats.postFilterOpCounts[opLabel] ?? 0) + 1
                for (const argVal of Object.values(dec.call?.args ?? {})) {
                  const m = String(argVal ?? '').replace(/^@/, '').match(/^wm\.(?:f|c|n|d|offer)(\d+)$/)
                  if (m) {
                    if (Number(m[1]) === 1) stats.wmPositions.pos1++
                    else stats.wmPositions.pos2Plus++
                  }
                }
              }
            }
          } else {
            stats.valByFamily[family] = (stats.valByFamily[family] ?? 0) + 1
            stats.valBySubBucket[subBucket] = (stats.valBySubBucket[subBucket] ?? 0) + 1
          }
        }

        assert.equal(
          kept,
          targetCount,
          `[${splitLabel}] Sub-bucket ${family}/${subBucket} only produced ${kept}/${targetCount}. Drops: ${JSON.stringify(stats.drops)}`
        )
      }
      return rows
    }

    const valPlan = buildSubBucketPlan(0.1 * scale)
    const valRows = await sampleSplit(valPlan, 'val')
    for (const c of valRows) {
      for (const t of c.turns) {
        for (const g of fiveGramsOf(t.say)) forbidden5Grams.add(g)
      }
    }
    console.error(`[gen-v6] val split verified: ${valRows.length} conversations`)

    const trainPlan = buildSubBucketPlan(1.0 * scale)
    const trainRows = await sampleSplit(trainPlan, 'train')
    console.error(`[gen-v6] train split verified: ${trainRows.length} conversations`)

    const val5 = new Set()
    for (const c of valRows) for (const t of c.turns) for (const g of fiveGramsOf(t.say)) val5.add(g)
    let trainVal5Overlaps = 0
    for (const c of trainRows) {
      for (const t of c.turns) {
        for (const g of fiveGramsOf(t.say)) if (val5.has(g)) trainVal5Overlaps++
      }
    }
    assert.equal(trainVal5Overlaps, 0, `Train-vs-val 5-gram overlap detected: ${trainVal5Overlaps}`)

    let trainSha256 = null
    let valSha256 = null
    const checkBatchSuites = {}

    if (writeBatch) {
      const authoredDir = join(batchDir, 'authored')
      mkdirSync(authoredDir, {recursive: true})
      const trainText = trainRows.map(r => JSON.stringify(r)).join('\n') + '\n'
      const valText = valRows.map(r => JSON.stringify(r)).join('\n') + '\n'
      writeFileSync(join(authoredDir, 'train.jsonl'), trainText, 'utf8')
      writeFileSync(join(authoredDir, 'val.jsonl'), valText, 'utf8')
      trainSha256 = createHash('sha256').update(trainText).digest('hex')
      valSha256 = createHash('sha256').update(valText).digest('hex')

      const manifest = {
        batch: 'vsallm-generic-v6',
        writer:
          'vsaLLM/training/gen-vsallm-generic-v6.mjs (Public-train + SOPLang knowledgeBase batch with independent 2D coordinate/graph/poset/kinship/truth-model/BigInt oracles & metamorphic swap verification)',
        files: {
          'authored/train.jsonl': {sha256: trainSha256, rows: trainRows.length},
          'authored/val.jsonl': {sha256: valSha256, rows: valRows.length}
        }
      }
      writeFileSync(join(batchDir, 'manifest.json'), JSON.stringify(manifest, null, 1) + '\n', 'utf8')
      writeFileSync(join(batchDir, 'sources.json'), JSON.stringify(pools.sourcesMetadata, null, 2) + '\n', 'utf8')

      if (runCheckBatch && existsSync(CHECK_BATCH_PY)) {
        for (const suite of 'vsallm-dev,reasoning,dialogue,context'.split(',')) {
          const suiteDir = join(CASES_ROOT, suite)
          const out = execFileSync('python3', [CHECK_BATCH_PY, batchDir, suiteDir], {encoding: 'utf8'}).trim()
          assert(out.endsWith('ok'), `check-batch.py failed on ${suite}:\n${out}`)
          checkBatchSuites[suite] = {exitCode: 0, status: 'ok', output: out}
        }
      }

      const totalTrainTurns = Object.values(stats.trainTurnsByFamily).reduce((a, b) => a + b, 0)
      const wmTotal = stats.wmPositions.pos1 + stats.wmPositions.pos2Plus
      const wmPos1Share = wmTotal > 0 ? Number((stats.wmPositions.pos1 / wmTotal).toFixed(4)) : 0

      const readme = `# \`vsallm-generic-v6\`

Clean public-\`train\` and sourced SOPLang \`knowledgeBase\` multi-turn training & validation batch for standalone \`vsaLLM\` (**V5 Track 1 — Review #15, Review #16 & Review #17**).

- **Generator:** \`vsaLLM/training/gen-vsallm-generic-v6.mjs\` + \`vsaLLM/training/v6-catalog-and-oracles.mjs\` (seed \`${seed}\`, zero hardcoded open-class word lists, zero reads of \`nlu-demo/benchmarks/webmeet/cases/\`).
- **Files & Hashes (\`manifest.json\`):**
  - \`authored/train.jsonl\`: **\`${trainRows.length}\` conversations** (\`${totalTrainTurns}\` turns), SHA-256 \`${trainSha256}\`
  - \`authored/val.jsonl\`: **\`${valRows.length}\` conversations** (disjoint whole-conversation validation split, \`0\` 5-word overlap with \`train.jsonl\`), SHA-256 \`${valSha256}\`
  - \`sources.json\`: exact SHA-256 hashes & licenses for \`DSTC8 SGD train/\`, \`GoEmotions train.tsv\`, \`WordNet 3.1\`, \`VerbNet 3.4\`, and \`GeoNames/Wikidata\` SOPLang catalog shards (\`0\` BATS, \`0\` Google analogy, \`0\` SAT analogies, \`0\` BIG-bench).

## Per-Family Post-Filter Counts (\`train.jsonl\` / \`val.jsonl\`)

| Family | \`train\` Convs | \`train\` Turns | \`val\` Convs | Independent Oracle |
| --- | ---: | ---: | ---: | --- |
| \`spatial_2d_coord_oracle\` | \`${stats.trainByFamily.spatial_2d_coord_oracle}\` | \`${stats.trainTurnsByFamily.spatial_2d_coord_oracle}\` | \`${stats.valByFamily.spatial_2d_coord_oracle}\` | 6-realization non-unit 2D coordinate delta cone check |
| \`everyday_setup_verbnet_and_farewell_contrasts\` | \`${stats.trainByFamily.everyday_setup_verbnet_and_farewell_contrasts}\` | \`${stats.trainTurnsByFamily.everyday_setup_verbnet_and_farewell_contrasts}\` | \`${stats.valByFamily.everyday_setup_verbnet_and_farewell_contrasts}\` | \`SGD train\` slot check, VerbNet 3.4 recall & farewell guard |
| \`graphs_8mode_open_closed_and_weights\` | \`${stats.trainByFamily.graphs_8mode_open_closed_and_weights}\` | \`${stats.trainTurnsByFamily.graphs_8mode_open_closed_and_weights}\` | \`${stats.valByFamily.graphs_8mode_open_closed_and_weights}\` | Standalone adjacency / BFS / Dijkstra / degree matrix |
| \`multiturn_deductive_comparative_kinship_vp\` | \`${stats.trainByFamily.multiturn_deductive_comparative_kinship_vp}\` | \`${stats.trainTurnsByFamily.multiturn_deductive_comparative_kinship_vp}\` | \`${stats.valByFamily.multiturn_deductive_comparative_kinship_vp}\` | \`2^N\` truth-model enumeration, strict poset & lineage tree |
| \`multiturn_story_arithmetic_verified\` | \`${stats.trainByFamily.multiturn_story_arithmetic_verified}\` | \`${stats.trainTurnsByFamily.multiturn_story_arithmetic_verified}\` | \`${stats.valByFamily.multiturn_story_arithmetic_verified}\` | Exact \`BigInt\` per-owner ledger & \`mod 720\` clock arithmetic |
| \`explicit_kb_domains_cycles_and_ellipsis\` | \`${stats.trainByFamily.explicit_kb_domains_cycles_and_ellipsis}\` | \`${stats.trainTurnsByFamily.explicit_kb_domains_cycles_and_ellipsis}\` | \`${stats.valByFamily.explicit_kb_domains_cycles_and_ellipsis}\` | Live \`knowledgeBase\` record & focus-expiry verification |
| **Total** | **\`${trainRows.length}\`** | **\`${totalTrainTurns}\`** | **\`${valRows.length}\`** | **100% live executor + \`runCognitiveTurn\` verified** |

## Verification & Hygiene Summary
- **Metamorphic entity & premise-order swaps (\`Astra §5.5\`):** \`${stats.metamorphic.tested}\` tested, \`${stats.metamorphic.passed}\` passed, \`${stats.metamorphic.dropped}\` inconsistent candidates dropped before acceptance.
- **\`3+\`-premise single-message deductive/comparative/spatial/graph turns (\`Review #17\`):** \`${stats.threePlusPremiseSingleTurns}\` conversations.
- **Negative farewell contrasts vs true explicit farewells:** \`${stats.farewellContrastCounts.negativeFarewellContrasts}\` negative contrasts (\`0\` \`act.farewell\`) vs \`${stats.farewellContrastCounts.trueExplicitFarewells}\` explicit-particle end-of-conversation farewells.
- **\`@wm.*\` target rank distribution:** \`pos1 = ${stats.wmPositions.pos1}\`, \`pos2+ = ${stats.wmPositions.pos2Plus}\` (\`pos1Share = ${wmPos1Share}\`).
- **\`check-batch.py\` across \`vsallm-dev\`, \`reasoning\`, \`dialogue\`, \`context\`:** \`${Object.keys(checkBatchSuites).map(k => `${k}=ok (exit 0)`).join(', ')}\`.
`
      writeFileSync(join(batchDir, 'README.md'), readme, 'utf8')
    }

    const report = {
      batchDir: writeBatch ? batchDir : null,
      trainSha256,
      valSha256,
      trainConversations: trainRows.length,
      valConversations: valRows.length,
      trainTurns: Object.values(stats.trainTurnsByFamily).reduce((a, b) => a + b, 0),
      trainVal5WordOverlaps: trainVal5Overlaps,
      stats,
      checkBatchSuites,
      legacyFarewellAudit: {
        totalNoisyConversationsFlagged: legacyFarewellAudit.totalNoisyConversationsFlagged,
        perBatch: legacyFarewellAudit.perBatch
      }
    }
    if (writeBatch) {
      writeFileSync(join(batchDir, 'audit-report.json'), JSON.stringify(report, null, 2) + '\n', 'utf8')
    }
    return report
  } finally {
    catalog.close()
  }
}

if (import.meta.url === `file://${resolve(process.argv[1])}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const seed = Number(opt('--seed', '202612306'))
  const scale = Number(opt('--scale', '1.0'))
  const batchDir = resolve(opt('--batch-dir', DEFAULT_BATCH_DIR))
  const writeBatch = args.includes('--write-batch')
  const runCheckBatch = !args.includes('--skip-check-batch')
  const summary = await generateVsallmGenericV6({seed, scale, batchDir, writeBatch, runCheckBatch})
  console.log(JSON.stringify(summary, null, 2))
}
