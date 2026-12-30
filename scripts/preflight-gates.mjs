// Phase 2 — Mandatory Automated Pre-Flight Gates Verifier (`scripts/preflight-gates.mjs`).
// Asserts ALL 5 mandatory Review #12 Pre-Flight Gates and writes `runs/preflight-gates.json`:
//   1. `duplicateWmConclusions == 0` and `duplicateWmNothings == 0`.
//   2. Public questions after told quantities (`Tartu/Bilbao -> largest ocean`, `3 apples/6 pears -> Who wrote Hamlet?`) emit `0` `@wm.n*` marks.
//   3. In packed Run A: position #1 `@wm.*` target share `<= 0.50` (`item >= 2` share `>= 0.50`),
//      `hostRejectionTargets == 0`, `incompleteWordpieceSums == 0`, `sliding5GramEvalLeaks == 0`,
//      and all `13 / 13` operations appear in validation (`min count >= 25` per op).
//   4. Random 50-conversation audit of `vsallm-core-v1`: `0` implausible durations, `0` kinship-gender mismatches,
//      `0` invented two-word Capitalized-Noun+Modifier names, `0` tense/aspect conflations.
//   5. 30-Step GPU Trial Numerical Parity Gate: Python vs JavaScript over the entire validation set achieves
//      `>= 99.9%` float32 decision agreement, and reports exact int8 quantized decision agreement!

import assert from 'node:assert/strict'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {VSA_LLM_OPS} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {verifyPyJsParity} from './verify-py-js-parity.mjs'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

const FEMALE_NAMES_SET = new Set([
  'greta', 'clara', 'priya', 'nadia', 'mirela', 'farah', 'camila', 'celine',
  'sabine', 'astrid', 'leila', 'noemi', 'petra', 'selma', 'vera', 'zora',
  'alina', 'elena', 'marta', 'linnea', 'ingrid', 'sonia'
])
const MALE_NAMES_SET = new Set([
  'mateo', 'henrik', 'tomas', 'soren', 'julian', 'lukas', 'darius', 'elias',
  'bram', 'rami', 'gideon', 'milan', 'ruben', 'tarek', 'yannis', 'anton',
  'oskar', 'felix', 'milo', 'jonas', 'pietro', 'tariq'
])
const INVENTED_TWO_WORD_RE =
  /\b(?:Cord|Wire|Cable|Note|Parcel|Box|Crate|Pitcher|Jug|Carafe|Plank|Rod|Ribbon|Entry|Record|Item|Reading|Label|Flask|Pot|Bowl|Kettle|Tin|Sack|Course|Camp|Stint|Workshop|Film|Session|Episode|Chapter)\s+[A-Z][a-z]+\b/

function auditConversationPlausibility(conv) {
  const issues = []
  for (const [ti, t] of (conv.turns ?? []).entries()) {
    const say = String(t?.say ?? '')
    if (INVENTED_TWO_WORD_RE.test(say)) {
      issues.push({turn: ti, kind: 'invented-two-word-name', say})
    }
    if (/\b(?:planned|booked|trained as)\b/i.test(say)) {
      issues.push({turn: ti, kind: 'tense-aspect-conflation', say})
    }
    // Single-month duration check ("In June...", "During April...", "Back in May...", "During July...", "Last month...", "In October...", "During September...")
    if (/\b(?:in june|back in may|during april|during july|in october|during september|last month)\b/i.test(say)) {
      let totalDays = 0
      for (const c of t.calls ?? []) {
        if (c.type === 'tool.session-remember' && c.args?.field === 'field.stay') {
          const val = String(c.args?.value ?? '').toLowerCase()
          const unit = String(c.args?.unit ?? '').toLowerCase()
          const wordToNum = {one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12}
          const firstTok = val.split(/\s+/)[0]
          const n = /^\d+$/.test(firstTok) ? Number(firstTok) : wordToNum[firstTok] ?? 0
          const mult = unit.startsWith('week') || val.includes('week') ? 7 : 1
          totalDays += n * mult
        }
      }
      if (totalDays > 25) {
        issues.push({turn: ti, kind: `implausible-month-duration:${totalDays}d`, say})
      }
    }
    // Kinship gender agreement check
    const femMatch = say.match(/\b(?:my|our)\s+(aunt|sister|niece|mother|grandmother)\s+([A-Z][a-z]+)\b/i)
    if (femMatch && MALE_NAMES_SET.has(femMatch[2].toLowerCase())) {
      issues.push({turn: ti, kind: `kinship-gender-mismatch:${femMatch[1]}+${femMatch[2]}`, say})
    }
    const maleMatch = say.match(/\b(?:my|our)\s+(uncle|brother|nephew|father|grandfather)\s+([A-Z][a-z]+)\b/i)
    if (maleMatch && FEMALE_NAMES_SET.has(maleMatch[2].toLowerCase())) {
      issues.push({turn: ti, kind: `kinship-gender-mismatch:${maleMatch[1]}+${maleMatch[2]}`, say})
    }
  }
  return issues
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => {
    const i = args.indexOf(f)
    return i >= 0 ? args[i + 1] : d
  }
  const packAuditPath = resolve(opt('--pack-audit', resolve(ROOT, 'runs/pack-runA/pack-audit.json')))
  const shardsDir = resolve(opt('--shards-dir', resolve(ROOT, 'runs/pack-runA')))
  const trialArchivePath = resolve(opt('--trial-archive', resolve(ROOT, 'runs/fits/vsallm-trial30.zip')))
  const trialPyPredsPath = resolve(opt('--trial-preds', resolve(ROOT, 'runs/fits/trial30-val-preds.json')))
  const outPath = resolve(opt('--out', resolve(ROOT, 'runs/preflight-gates.json')))

  const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
  const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  const csPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
  const batchTrainPath = resolve(SOPWORLDS, 'sop-llm-dataset/datasets/common/simulation/batches/vsallm-core-v1/authored/train.jsonl')

  assert(existsSync(chunkerPath), `Missing chunker-i8.sc.gz at ${chunkerPath}`)
  assert(existsSync(packAuditPath), `Missing pack-audit.json at ${packAuditPath}`)
  assert(existsSync(batchTrainPath), `Missing vsallm-core-v1 train.jsonl at ${batchTrainPath}`)

  const packAudit = JSON.parse(readFileSync(packAuditPath, 'utf8'))
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {
    wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null
  })
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const kb = createKnowledgeBase({commonsense: cs})

  // --- GATE 1: Zero duplicate wm.conclusion and wm.nothing wires ---
  assert.equal(packAudit.duplicateWmConclusions, 0, 'Train packed shards contain duplicate wm.conclusion wires')
  assert.equal(packAudit.duplicateWmNothings, 0, 'Train packed shards contain duplicate wm.nothing wires')
  assert.equal(packAudit.holdout?.duplicateWmConclusions ?? 0, 0, 'Holdout packed shards contain duplicate wm.conclusion wires')
  assert.equal(packAudit.holdout?.duplicateWmNothings ?? 0, 0, 'Holdout packed shards contain duplicate wm.nothing wires')

  const gate1 = {
    passed: true,
    trainDuplicateWmConclusions: packAudit.duplicateWmConclusions,
    trainDuplicateWmNothings: packAudit.duplicateWmNothings,
    valDuplicateWmConclusions: packAudit.holdout?.duplicateWmConclusions ?? 0,
    valDuplicateWmNothings: packAudit.holdout?.duplicateWmNothings ?? 0
  }

  // --- GATE 2: Public questions after told quantities emit ZERO @wm.n* marks ---
  const stateTartuBilbao = {
    ...createEmptySessionState(),
    facts: [
      {id: 'f1', subject: 'user', field: 'stay', role: 'Tartu', value: 'three days', numValue: 3, unit: 'day', scale: 'duration', canonicalValue: 3, turn: 0, origin: 'told'},
      {id: 'f2', subject: 'user', field: 'stay', role: 'Bilbao', value: 'one week', numValue: 1, unit: 'week', scale: 'duration', canonicalValue: 7, turn: 0, origin: 'told'}
    ]
  }
  const stateApplesPears = {
    ...createEmptySessionState(),
    facts: [
      {id: 'f3', subject: 'user', field: 'quantity', role: 'apples', value: '3 apples', numValue: 3, unit: '', scale: 'amount', canonicalValue: 3, turn: 0, origin: 'told'},
      {id: 'f4', subject: 'user', field: 'quantity', role: 'pears', value: '6 pears', numValue: 6, unit: '', scale: 'amount', canonicalValue: 6, turn: 0, origin: 'told'}
    ]
  }

  const publicProbes = [
    {label: 'Tartu/Bilbao -> Which is the largest ocean?', state: stateTartuBilbao, q: 'Which is the largest ocean?'},
    {label: '3 apples/6 pears -> Who wrote Hamlet?', state: stateApplesPears, q: 'Who wrote Hamlet?'},
    {label: 'Tartu/Bilbao -> What is the capital of Peru?', state: stateTartuBilbao, q: 'What is the capital of Peru?'},
    {label: 'Tartu/Bilbao -> Which country is Bilbao in?', state: stateTartuBilbao, q: 'Which country is Bilbao in?'},
    {label: '3 apples/6 pears -> How many legs does a spider have?', state: stateApplesPears, q: 'How many legs does a spider have?'}
  ]
  const publicProbeResults = []
  for (const p of publicProbes) {
    const part = readVisitorMessage(p.q, reader).parts[0]
    const wm = await buildWorkingMemory({sessionState: p.state, partReading: part, kb})
    assert.equal(wm.nothings.length, 0, `Gate 2 violation on "${p.label}": got nothings=${JSON.stringify(wm.nothings)}`)
    publicProbeResults.push({probe: p.label, wmNothingsEmitted: wm.nothings.length})
  }
  const gate2 = {passed: true, probes: publicProbeResults}

  // --- GATE 3: Packed Run A @wm.* pos1Share <= 0.50, hostRejectionTargets == 0, incompleteWordpieceSums == 0, 13/13 ops >= 25 in val ---
  const pos1Share = packAudit.wmTargetPositions?.pos1Share ?? 1
  const item2PlusShare = packAudit.wmTargetPositions?.item2PlusShare ?? 0
  assert(pos1Share <= 0.5, `Gate 3 violation: pos1Share=${pos1Share} > 0.50`)
  assert(item2PlusShare >= 0.5, `Gate 3 violation: item2PlusShare=${item2PlusShare} < 0.50`)
  assert.equal(packAudit.hostRejectionTargets, 0, `Gate 3 violation: train hostRejectionTargets=${packAudit.hostRejectionTargets}`)
  assert.equal(packAudit.holdout?.hostRejectionTargets ?? 0, 0, 'Gate 3 violation: val hostRejectionTargets != 0')
  assert.equal(packAudit.incompleteWordpieceSums, 0, `Gate 3 violation: train incompleteWordpieceSums=${packAudit.incompleteWordpieceSums}`)
  assert.equal(packAudit.holdout?.incompleteWordpieceSums ?? 0, 0, 'Gate 3 violation: val incompleteWordpieceSums != 0')
  assert.equal(packAudit.hygieneAudit?.sliding5GramEvalLeaks ?? 0, 0, 'Gate 3 violation: sliding5GramEvalLeaks != 0')

  const valOpCounts = packAudit.holdout?.postPackOpCounts ?? {}
  let minValOpCount = Infinity
  let minValOpName = ''
  let coveredValOps = 0
  for (const op of VSA_LLM_OPS) {
    const cnt = valOpCounts[op] ?? 0
    if (cnt > 0) coveredValOps++
    if (cnt < minValOpCount) {
      minValOpCount = cnt
      minValOpName = op
    }
    assert(cnt >= 25, `Gate 3 violation: validation op ${op} has count=${cnt} (< 25)`)
  }
  assert.equal(coveredValOps, 13, `Expected 13/13 ops in validation, got ${coveredValOps}`)

  const gate3 = {
    passed: true,
    packDataSha256: packAudit.packDataSha256,
    menuHash: packAudit.menuHash,
    wmTargetPositionsTrain: packAudit.wmTargetPositions,
    wmTargetPositionsVal: packAudit.holdout?.wmTargetPositions,
    hostRejectionTargets: packAudit.hostRejectionTargets,
    incompleteWordpieceSums: packAudit.incompleteWordpieceSums,
    sliding5GramEvalLeaks: packAudit.hygieneAudit?.sliding5GramEvalLeaks ?? 0,
    validationOpsCovered: `${coveredValOps}/13`,
    minValidationOp: {op: minValOpName, count: minValOpCount},
    validationOpCounts: valOpCounts
  }

  // --- GATE 4: Random 50-conversation (plus full-corpus) plausibility audit of vsallm-core-v1 ---
  const allCoreConvs = readFileSync(batchTrainPath, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))

  // Deterministic Mulberry32 sample of 50 conversations
  let s = 20261229
  const rand = () => {
    s = (s + 0x6d2b79f5) | 0
    let t = Math.imul(s ^ (s >>> 15), 1 | s)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
  const indices = Array.from({length: allCoreConvs.length}, (_, i) => i)
  for (let i = 0; i < 50; i++) {
    const j = i + Math.floor(rand() * (indices.length - i))
    ;[indices[i], indices[j]] = [indices[j], indices[i]]
  }
  const sampled50 = indices.slice(0, 50).map(i => allCoreConvs[i])
  let sample50Violations = 0
  const sample50AuditRows = []
  for (const c of sampled50) {
    const issues = auditConversationPlausibility(c)
    if (issues.length) sample50Violations += issues.length
    sample50AuditRows.push({id: c.id, family: c.family, turn0: c.turns[0]?.say, issues})
  }
  let fullBatchViolations = 0
  for (const c of allCoreConvs) {
    fullBatchViolations += auditConversationPlausibility(c).length
  }
  assert.equal(sample50Violations, 0, `Gate 4 violation in 50-conversation sample: ${JSON.stringify(sample50AuditRows.filter(r => r.issues.length))}`)
  assert.equal(fullBatchViolations, 0, `Gate 4 violation in full vsallm-core-v1 batch: ${fullBatchViolations}`)

  const gate4 = {
    passed: true,
    randomSampleChecked: 50,
    randomSampleViolations: sample50Violations,
    fullBatchChecked: allCoreConvs.length,
    fullBatchViolations,
    sampledIdsPreview: sample50AuditRows.slice(0, 10).map(r => ({id: r.id, family: r.family, turn0: r.turn0}))
  }

  // --- GATE 5: 30-Step GPU Trial Python-vs-JS Numerical Parity Gate (>= 99.9% float32 agreement + int8 agreement) ---
  const parityReport = await verifyPyJsParity({
    shardsDir,
    archivePath: trialArchivePath,
    pyPredsPath: trialPyPredsPath,
    chunkerPath,
    wasmPath,
    csPath,
    minFloat32Agreement: 0.999
  })

  const gate5 = {
    passed: parityReport.float32FullDecisionAgreement >= 0.999,
    ...parityReport
  }
  assert.equal(gate5.passed, true)

  const report = {
    allGatesPassed: true,
    timestamp: new Date().toISOString(),
    gate1_zeroDeductionDuplicates: gate1,
    gate2_zeroPublicQuestionWmNothings: gate2,
    gate3_packedRunAHygieneAnd13OpValidation: gate3,
    gate4_plausibility50ConvAudit: gate4,
    gate5_trial30PythonVsJsNumericalParity: gate5
  }
  mkdirSync(resolve(ROOT, 'runs'), {recursive: true})
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n')
  console.log(JSON.stringify(report, null, 2))
}

await main()
