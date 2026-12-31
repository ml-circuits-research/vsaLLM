#!/usr/bin/env node
// Checkpoint Selector Strictly on `vsallm-dev/conversations.jsonl` (`scripts/select-on-vsallm-dev.mjs`).
//
// Evaluates candidate policy archives via free multi-turn browser-parity rollouts (`chunker-i8.sc.gz` +
// `kernels.wasm` + `commonsense.json.gz` + lazy `.json.gz` KB shards + `createCognitiveSession`) under
// BOTH Deduction ON and Deduction OFF, scores them with the official conclusion-span scorer
// (`nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs`), and promotes the winner
// to `--promote` (NEVER selecting on `coreVal400`!).

import assert from 'node:assert/strict'
import {cpSync, existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {dirname, join, resolve, basename} from 'node:path'
import {pathToFileURL} from 'node:url'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog} from '../src/kb/index.mjs'
import {farewellGuardStats} from '../src/tools/converse.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../wireVM-webmeet'))
  ? resolve(ROOT, '..')
  : resolve(ROOT, '../..')

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')

const readJsonl = p =>
  readFileSync(p, 'utf8')
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean)
    .map(JSON.parse)

const sha256File = p => createHash('sha256').update(readFileSync(p)).digest('hex')

function medianOf(nums) {
  if (!nums.length) return 0
  const s = [...nums].sort((a, b) => a - b)
  const mid = Math.floor(s.length / 2)
  return s.length % 2 === 1 ? Number(s[mid].toFixed(2)) : Number(((s[mid - 1] + s[mid]) / 2).toFixed(2))
}

// Classify an empty/rejected turn's exact policy/execution stop symptom into 4 mutually exclusive buckets:
//   - `explicit_stop_before_call`
//   - `all_calls_rejected`
//   - `missing_arg_ref`
//   - `step_limit_reached`
function classifyExchangeStopSymptom(ex) {
  if (!ex) return 'explicit_stop_before_call'
  const parts = ex.partTraces ?? []
  const calls = ex.calls ?? []
  const outcomes = ex.outcomes ?? []

  const hasMissingArgRef =
    parts.some(pt => pt?.stopReason === 'missing-slot') ||
    outcomes.some(o => /^missing-slot:|^missing-|^unresolved-ref/i.test(String(o?.reason ?? '')))
  if (hasMissingArgRef) return 'missing_arg_ref'

  if (calls.length === 0) return 'explicit_stop_before_call'

  const hitStepLimit = parts.some(pt => pt?.stopReason === 'max-calls-reached')
  if (hitStepLimit && (ex.policyEmptyStop || ex.replyStatus === 'unanswered')) {
    return 'step_limit_reached'
  }

  if (outcomes.length > 0 && outcomes.every(o => o?.status === 'rejected')) {
    return 'all_calls_rejected'
  }

  if (ex.policyEmptyStop) {
    return hitStepLimit ? 'step_limit_reached' : 'explicit_stop_before_call'
  }
  return null
}

function extractTypedVerdictAndAbstention(ex) {
  const calls = ex?.calls ?? []
  const outcomes = ex?.outcomes ?? []
  const parts = ex?.partTraces ?? []
  if (!calls.length) {
    return {
      rawDeductionVerdict: 'empty_stop',
      rawVerdictBeforeRender: 'empty_stop',
      abstentionReason: 'explicit_stop_before_call',
      finalTurnGuardBlocked: false
    }
  }

  let rawDeductionVerdict = null
  let rawVerdict = null
  let abstReason = null
  let finalTurnGuardBlocked = false

  // 1. Capture the raw pre-render Deduction / Solver / KB verdict strictly BEFORE `tool.reason-render` (`Astra §4`)!
  for (let i = outcomes.length - 1; i >= 0; i--) {
    const out = outcomes[i]
    const call = calls[i]
    if (!out || !call) continue
    if (call.type === 'tool.knowledge-get' && out.guardrailBlocked) {
      finalTurnGuardBlocked = true
      if (!abstReason) abstReason = 'kb_field_guard_blocked'
    }
    if (call.type === 'tool.reason-query' || call.type === 'tool.reason-calc') {
      if (!rawDeductionVerdict) {
        const item0 = out.items?.[0]
        if (item0?.twoReadings) rawDeductionVerdict = `two_readings:${item0.directTruth || 'unknown'}`
        else if (item0?.multiHolder) rawDeductionVerdict = 'multi_holder'
        else if (item0?.missingWeights) rawDeductionVerdict = 'missing_edge_weights'
        else rawDeductionVerdict = String(out.verdict || out.status || 'unknown')
      }
    } else if (call.type === 'tool.reason-render' && !rawDeductionVerdict) {
      const refArg = String(call.args?.verdict ?? '').replace(/^@/, '')
      if (refArg.startsWith('wm.')) {
        const item0 = out.items?.[0]
        if (item0?.twoReadings || item0?.kind === 'two_readings') rawDeductionVerdict = `wm:two_readings:${item0.directTruth || 'unknown'}`
        else if (item0?.multiHolder || item0?.kind === 'multi_holder') rawDeductionVerdict = 'wm:multi_holder'
        else if (item0?.kind === 'unused_quantity' || item0?.kind === 'missing_edge_weights') rawDeductionVerdict = `wm:${item0.kind}`
        else if (item0?.verdict) rawDeductionVerdict = `wm:${item0.verdict}`
      }
    }
  }

  for (let i = outcomes.length - 1; i >= 0; i--) {
    const out = outcomes[i]
    const call = calls[i]
    if (!out || !call) continue
    if (!abstReason && out.reason) abstReason = String(out.reason)

    if (call.type === 'tool.reason-render') {
      const item0 = out.items?.[0]
      if (!rawVerdict) {
        if (item0?.twoReadings || item0?.kind === 'two_readings') rawVerdict = 'two_readings'
        else if (item0?.multiHolder || item0?.kind === 'multi_holder') rawVerdict = 'multi_holder'
        else if (item0?.kind === 'unused_quantity' || item0?.kind === 'missing_edge_weights') rawVerdict = item0.kind
        else if (item0?.verdict) rawVerdict = String(item0.verdict)
        else if (out.status === 'miss') rawVerdict = 'unknown'
        else rawVerdict = String(out.status || 'rendered')
      }
      if (!abstReason && out.status === 'miss') {
        abstReason = item0?.kind || item0?.reason || (item0?.partial ? 'non_universal_quantifier' : 'open_world_unknown')
      }
    } else if (call.type === 'tool.reason-query' || call.type === 'tool.reason-calc') {
      if (!rawVerdict) rawVerdict = String(out.verdict || out.status || 'unknown')
      if (!abstReason && (out.status === 'miss' || out.status === 'rejected')) {
        abstReason = out.reason || (out.items?.[0]?.missingWeights ? 'missing_edge_weights' : out.items?.[0]?.partial ? 'non_universal_quantifier' : 'open_world_unknown')
      }
    } else if (call.type === 'tool.knowledge-get' || call.type === 'tool.session-recall') {
      if (!rawVerdict) rawVerdict = `${call.type.slice(5)}:${out.status}`
      if (!abstReason && out.status === 'miss') abstReason = out.guardrailBlocked ? 'kb_field_guard_blocked' : (out.reason || `${call.type.slice(5)}_miss`)
    } else if (call.type === 'tool.dialog-say') {
      const act = out.items?.[0]?.act || String(call.args?.act ?? 'plain').replace(/^act\./, '')
      if (!rawVerdict) rawVerdict = `dialog:${act}`
      if (!abstReason && (act === 'no-answer' || out.status === 'miss')) {
        abstReason = out.items?.[0]?.reason || 'dialog_no_answer'
      }
    }
  }

  if (!rawVerdict) {
    const lastOut = outcomes.at(-1)
    rawVerdict = String(lastOut?.verdict || lastOut?.status || (parts.at(-1)?.stopReason ?? 'completed'))
  }
  return {
    rawDeductionVerdict: rawDeductionVerdict || rawVerdict,
    rawVerdictBeforeRender: rawVerdict,
    abstentionReason: abstReason,
    finalTurnGuardBlocked
  }
}

function gitHeadSha(repoDir) {
  try {
    return execFileSync('git', ['-C', repoDir, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim()
  } catch {
    return null
  }
}

function buildTransitionMatrix(cases, basePreds, newPreds, scoreOneFn) {
  const buckets = ['right', 'wrong', 'no_answer']
  const matrix = Object.fromEntries(buckets.map(r => [r, Object.fromEntries(buckets.map(c => [c, 0]))]))
  const baseById = new Map(basePreds.map(p => [p.id, p]))
  const newById = new Map(newPreds.map(p => [p.id, p]))
  const normBucket = b => (b === 'empty' ? 'no_answer' : b)

  let prefixOnlyDiffs = 0
  let prefixOnlyReclassifiedWrongToNoAnswer = 0
  const lostToWrong = []
  const lostToNoAnswer = []
  const gainedFromWrong = []
  const gainedFromNoAnswer = []

  const stripIdkPrefix = s => String(s ?? '').trim().replace(/^I don't know\s*[—–-]\s*/i, '').trim()

  for (const c of cases) {
    const bp = baseById.get(c.id)
    const np = newById.get(c.id)
    const bOut = normBucket(bp?.scorerOutcome || (bp ? scoreOneFn(c, bp) : 'no_answer'))
    const nOut = normBucket(np?.scorerOutcome || (np ? scoreOneFn(c, np) : 'no_answer'))
    matrix[bOut][nOut]++

    const bReply = String(bp?.replyText ?? bp?.reply ?? '').trim()
    const nReply = String(np?.replyText ?? np?.reply ?? '').trim()
    const isIdkPrefixOnly =
      bReply !== nReply &&
      /^I don't know\s*[—–-]/i.test(nReply) &&
      stripIdkPrefix(nReply).toLowerCase() === stripIdkPrefix(bReply).toLowerCase()
    if (isIdkPrefixOnly) {
      prefixOnlyDiffs++
      if (bOut === 'wrong' && nOut === 'no_answer') prefixOnlyReclassifiedWrongToNoAnswer++
    }

    if (bOut === 'right' && nOut === 'wrong') {
      lostToWrong.push({id: c.id, kind: c.kind, baseReply: bReply, newReply: nReply, rawVerdictBeforeRender: np?.rawVerdictBeforeRender ?? null, abstentionReason: np?.abstentionReason ?? null, isIdkPrefixOnly})
    } else if (bOut === 'right' && nOut === 'no_answer') {
      lostToNoAnswer.push({id: c.id, kind: c.kind, baseReply: bReply, newReply: nReply, rawVerdictBeforeRender: np?.rawVerdictBeforeRender ?? null, abstentionReason: np?.abstentionReason ?? null, isIdkPrefixOnly})
    } else if (bOut === 'wrong' && nOut === 'right') {
      gainedFromWrong.push(c.id)
    } else if (bOut === 'no_answer' && nOut === 'right') {
      gainedFromNoAnswer.push(c.id)
    }
  }

  return {
    matrix,
    prefixOnlyIdkDiffs: prefixOnlyDiffs,
    prefixOnlyReclassifiedWrongToNoAnswer,
    counts: {
      wrongToRight: matrix.wrong.right,
      noAnswerToRight: matrix.no_answer.right,
      wrongToNoAnswer: matrix.wrong.no_answer,
      rightToWrong: matrix.right.wrong,
      rightToNoAnswer: matrix.right.no_answer
    },
    gainedFromWrongIds: gainedFromWrong,
    gainedFromNoAnswerIds: gainedFromNoAnswer,
    lostRightToWrong: lostToWrong,
    lostRightToNoAnswer: lostToNoAnswer
  }
}

function diagnoseVsallmDevChain(conv, exchanges) {
  const n = exchanges.length
  const policyChosenActions = exchanges.map(ex => {
    const calls = ex?.calls ?? []
    return calls.length ? calls.map(c => c?.type || 'unknown') : ['STOP']
  })
  let firstUnstoredSetupTurn = -1
  let firstUnstoredSetupKind = null
  let firstStopSymptom = null
  let firstStopTurn = -1

  for (let ti = 0; ti < n - 1; ti++) {
    const ex = exchanges[ti]
    const sym = classifyExchangeStopSymptom(ex)
    if (sym && firstStopTurn < 0) {
      firstStopSymptom = sym
      firstStopTurn = ti
    }
    const calls = ex?.calls ?? []
    const outcomes = ex?.outcomes ?? []
    const committedAnyState = outcomes.some(
      (o, oi) =>
        o?.status === 'found' &&
        ['tool.session-remember', 'tool.reason-assert', 'tool.session-apply-correction'].includes(calls[oi]?.type)
    )
    const turnStr = String(conv.turns?.[ti] ?? '').trim()
    // Astra Review 18 §2: Only match a PURE whole-turn greeting, never `"Hi, my name is..."`!
    const isPureGreeting = /^(?:hi|hello|hey|thanks|thank you)[.!,\s]*$/i.test(turnStr)
    if (!committedAnyState && !isPureGreeting && firstUnstoredSetupTurn < 0) {
      firstUnstoredSetupTurn = ti
      firstUnstoredSetupKind =
        calls.length > 0 && calls.every(cl => cl?.type === 'tool.dialog-say')
          ? 'setup_social_dialog_only'
          : 'setup_other_nonwrite_op'
    }
  }

  if (firstStopTurn >= 0) {
    return {
      firstErrorStage: `setup_${firstStopSymptom}`,
      firstObservedSymptom: firstStopSymptom,
      firstErrorTurn: firstStopTurn,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  if (firstUnstoredSetupTurn >= 0) {
    const stageLabel = firstUnstoredSetupKind || 'setup_other_nonwrite_op'
    return {
      firstErrorStage: stageLabel,
      firstObservedSymptom: stageLabel,
      firstErrorTurn: firstUnstoredSetupTurn,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }

  const lastIdx = Math.max(0, n - 1)
  const lastEx = exchanges[lastIdx]
  const lastSym = classifyExchangeStopSymptom(lastEx)
  if (lastSym) {
    return {
      firstErrorStage: `query_${lastSym}`,
      firstObservedSymptom: lastSym,
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  const lastCalls = lastEx?.calls ?? []
  const lastOutcomes = lastEx?.outcomes ?? []
  if (
    lastCalls.every(
      c =>
        c?.type === 'tool.dialog-say' &&
        c?.args?.act !== 'act.no-answer' &&
        !String(c?.args?.about ?? '').startsWith('wm.n')
    )
  ) {
    return {
      firstErrorStage: 'query_social_courtesy_only',
      firstObservedSymptom: 'query_social_courtesy_only',
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  if (lastCalls.every(c => c?.type === 'tool.session-remember' || c?.type === 'tool.reason-assert')) {
    return {
      firstErrorStage: 'query_treated_as_statement',
      firstObservedSymptom: 'query_treated_as_statement',
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  if (
    conv.goldKind === 'answer' &&
    lastOutcomes.some(o => o?.status === 'miss') &&
    !lastOutcomes.some(o => o?.status === 'found')
  ) {
    return {
      firstErrorStage: 'query_lookup_or_deduction_miss',
      firstObservedSymptom: 'query_lookup_or_deduction_miss',
      firstErrorTurn: lastIdx,
      firstUnstoredSetupTurn,
      policyChosenActions
    }
  }
  return {
    firstErrorStage: 'query_wrong_value_or_verdict',
    firstObservedSymptom: 'query_wrong_value_or_verdict',
    firstErrorTurn: lastIdx,
    firstUnstoredSetupTurn,
    policyChosenActions
  }
}

async function loadEnv({catalogDirOverride = null, shardsDirOverride = null} = {}) {
  assert(existsSync(CHUNKER_PATH), `Missing chunker at ${CHUNKER_PATH}`)
  const config = await compileVsaLlmMenu()
  const chunkerBuf = readFileSync(CHUNKER_PATH)
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const csBuf = existsSync(CS_PATH) ? readFileSync(CS_PATH) : null
  const reader = await openSyntaxReader(chunkerBuf, {wasm: wasmBuf, allowTestChunker: false})
  const cs = csBuf ? await loadCommonsense(csBuf) : null

  const catalogDir = catalogDirOverride ? resolve(catalogDirOverride) : resolveDefaultCatalogDir()
  const catalogJsonSha = `v2-langv1-bucket64-max64-typeslots:${catalogDir}:${sha256File(join(catalogDir, 'catalog.json'))}`
  const kbShardsDir = shardsDirOverride ? resolve(shardsDirOverride) : resolve(ROOT, 'runs/eval-kb-shards')
  const indexPath = join(kbShardsDir, 'index.json')
  const stampPath = join(kbShardsDir, '.catalog-sha256')
  const currentStamp = existsSync(stampPath) ? readFileSync(stampPath, 'utf8').trim() : ''
  if (
    !existsSync(indexPath) ||
    currentStamp !== catalogJsonSha
  ) {
    mkdirSync(kbShardsDir, {recursive: true})
    exportKbShards({catalogDir, outDir: kbShardsDir})
    writeFileSync(stampPath, catalogJsonSha + '\n')
  }
  const shardManifest = JSON.parse(readFileSync(indexPath, 'utf8'))
  const readGzipJson = async p => {
    if (!existsSync(p)) return null
    const gz = readFileSync(p)
    const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))
    const payload = JSON.parse(await new Response(stream).text())
    return {payload, bytes: gz.length}
  }
  const makeKb = () => {
    const browserCat = createBrowserCatalog({
      commonsense: cs,
      manifest: shardManifest,
      loadDomainIndex: async domain => readGzipJson(join(kbShardsDir, `${domain}.index.json.gz`)),
      loadDomainBucket: async (domain, bucket) =>
        readGzipJson(join(kbShardsDir, `${domain}-b${String(bucket).padStart(2, '0')}.json.gz`)),
      loadDomainShard: async domain => readGzipJson(join(kbShardsDir, `${domain}.json.gz`))
    })
    return createKnowledgeBase({commonsense: cs, catalog: browserCat})
  }
  return {config, reader, wasmBuf, makeKb, catalogDir, kbShardsDir}
}

async function rolloutCases(cases, model, env, enableDeduction, scoreOneFn = null) {
  const kb = env.makeKb()
  kb.guardStats?.().reset?.()
  farewellGuardStats().reset()
  const preds = []
  let emptyTurns = 0
  let totalTurns = 0
  const blockedCallAudit = {
    blockedCallsTotal: 0,
    blockedCallsOnFinalTurn: 0,
    blockedWithFoundUnblockedRecord: 0,
    blockedWithoutUnblockedRecord: 0,
    blockedWouldHaveMatchedGold: 0,
    blockedPreventedWrongOrIrrelevant: 0,
    precisionPct: null,
    precisionStatus: 'unmeasured-no-unblocked-records',
    wouldHaveMatchedGoldSamples: [],
    preventedWrongSamples: []
  }
  const turnStopReasons = {
    explicit_stop_before_call: 0,
    all_calls_rejected: 0,
    missing_arg_ref: 0,
    step_limit_reached: 0
  }
  const firstObservedSymptomCounts = {
    explicit_stop_before_call: 0,
    all_calls_rejected: 0,
    missing_arg_ref: 0,
    step_limit_reached: 0
  }
  const finalTurnLatencies = []
  const convTotalLatencies = []
  const warmTurnLatencies = []

  for (const c of cases) {
    const guardBefore = kb.guardStats ? kb.guardStats() : {blocked: 0}
    const session = createCognitiveSession({
      policy: model,
      reader: env.reader,
      kb,
      config: env.config,
      enableDeduction
    })
    const exchanges = []
    let lastRes = null
    let convMs = 0
    for (const msg of c.turns ?? []) {
      totalTurns++
      lastRes = await session.send(msg)
      const ex = lastRes.exchange
      exchanges.push(ex)
      const tMs = ex?.timings?.totalMs ?? 0
      convMs += tMs
      if (totalTurns > 25) warmTurnLatencies.push(tMs)
      if (ex?.policyEmptyStop) emptyTurns++
      const sym = classifyExchangeStopSymptom(ex)
      if (sym && Object.hasOwn(turnStopReasons, sym)) {
        turnStopReasons[sym]++
      }
    }
    const finalTurnMs = Number((lastRes?.exchange?.timings?.totalMs ?? convMs).toFixed(2))
    const convTotalMs = Number(convMs.toFixed(2))
    finalTurnLatencies.push(finalTurnMs)
    convTotalLatencies.push(convTotalMs)

    const guardAfter = kb.guardStats ? kb.guardStats() : {blocked: 0}
    const anyTurnGuardBlocked = (guardAfter.blocked - guardBefore.blocked) > 0
    const replyText = String(lastRes?.replyText ?? '')
    const typedMeta = extractTypedVerdictAndAbstention(lastRes?.exchange)
    const guardrailBlocked = typedMeta.finalTurnGuardBlocked

    // Per-call `questionMatchesKbField` attribution & unblocked counterfactual gold-match check (`Opus §4`, `Astra §4`)
    for (let ti = 0; ti < exchanges.length; ti++) {
      const ex = exchanges[ti]
      const isLastTurn = ti === exchanges.length - 1
      for (let oi = 0; oi < (ex?.outcomes ?? []).length; oi++) {
        const out = ex.outcomes[oi]
        const call = ex.calls?.[oi]
        if (call?.type !== 'tool.knowledge-get' || !out?.guardrailBlocked) continue
        blockedCallAudit.blockedCallsTotal++
        if (isLastTurn) {
          blockedCallAudit.blockedCallsOnFinalTurn++
          const unbBody = String(out.guardDiagnostic?.unblockedBody ?? '').trim()
          if (unbBody) {
            blockedCallAudit.blockedWithFoundUnblockedRecord++
            const unbScore = scoreOneFn ? scoreOneFn(c, {id: c.id, reply: unbBody, replyText: unbBody}) : 'unknown'
            if (unbScore === 'right') {
              blockedCallAudit.blockedWouldHaveMatchedGold++
              if (blockedCallAudit.wouldHaveMatchedGoldSamples.length < 15) {
                blockedCallAudit.wouldHaveMatchedGoldSamples.push({id: c.id, field: out.field, subject: out.subject, unblockedBody: unbBody})
              }
            } else {
              blockedCallAudit.blockedPreventedWrongOrIrrelevant++
              if (blockedCallAudit.preventedWrongSamples.length < 15) {
                blockedCallAudit.preventedWrongSamples.push({id: c.id, field: out.field, subject: out.subject, unblockedBody: unbBody})
              }
            }
          } else {
            // Astra Review 18 §3: Absence of an unblocked record is NOT a proven prevented wrong answer!
            blockedCallAudit.blockedWithoutUnblockedRecord++
          }
        }
      }
    }

    const diag = diagnoseVsallmDevChain(c, exchanges)
    const prelimEntry = {id: c.id, reply: replyText, replyText}
    const scorerOutcome = scoreOneFn ? scoreOneFn(c, prelimEntry) : null
    // Astra §4: Compute `firstErrorStage` ONLY on non-`right` cases (`scorerOutcome !== 'right'`)
    // so solved conversations are NEVER tagged with a failure stage (keeping `intermediateSymptom` separate)!
    const isFailure = scorerOutcome !== 'right'
    if (isFailure && Object.hasOwn(firstObservedSymptomCounts, diag.firstObservedSymptom)) {
      firstObservedSymptomCounts[diag.firstObservedSymptom]++
    }
    const predEntry = {
      id: c.id,
      reply: replyText,
      replyText,
      rawDeductionVerdict: typedMeta.rawDeductionVerdict,
      rawVerdictBeforeRender: typedMeta.rawVerdictBeforeRender,
      abstentionReason: isFailure ? typedMeta.abstentionReason : null,
      guardrailBlocked,
      anyTurnGuardBlocked,
      scorerOutcome,
      ms: finalTurnMs,
      finalTurnMs,
      convTotalMs,
      policyEmptyStop: Boolean(lastRes?.exchange?.policyEmptyStop),
      firstErrorStage: isFailure ? diag.firstErrorStage : null,
      firstObservedSymptom: isFailure ? diag.firstObservedSymptom : null,
      intermediateSymptom: diag.firstObservedSymptom,
      firstErrorTurn: isFailure ? diag.firstErrorTurn : -1,
      firstUnstoredSetupTurn: diag.firstUnstoredSetupTurn,
      policyChosenActions: diag.policyChosenActions
    }
    preds.push(predEntry)
  }
  const finalGuard = kb.guardStats ? kb.guardStats() : {checked: 0, passed: 0, blocked: 0, focusInherited: 0}
  const fwGuard = farewellGuardStats()
  if (blockedCallAudit.blockedWithFoundUnblockedRecord > 0) {
    blockedCallAudit.precisionPct = Number(
      ((100 * blockedCallAudit.blockedPreventedWrongOrIrrelevant) / blockedCallAudit.blockedWithFoundUnblockedRecord).toFixed(1)
    )
    blockedCallAudit.precisionStatus = 'measured'
  }
  return {
    preds,
    guardStats: {
      checked: finalGuard.checked,
      passed: finalGuard.passed,
      blocked: finalGuard.blocked,
      focusInherited: finalGuard.focusInherited,
      blockedCallAudit
    },
    farewellGuardStats: {
      checked: fwGuard.checked,
      allowed: fwGuard.allowed,
      rewritten: fwGuard.rewritten
    },
    timingSummary: {
      finalTurnMedianMs: medianOf(finalTurnLatencies),
      convTotalMedianMs: medianOf(convTotalLatencies),
      warmTurnMedianMs: medianOf(warmTurnLatencies)
    },
    turnStats: {
      totalTurns,
      emptyTurns,
      emptyTurnPct: Number(((100 * emptyTurns) / Math.max(1, totalTurns)).toFixed(1)),
      stopReasons: turnStopReasons,
      firstObservedSymptomCounts
    }
  }
}

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => {
    const i = args.indexOf(f)
    return i >= 0 ? args[i + 1] : d
  }
  const candSpec = opt('--candidates', '')
  const promotePath = opt('--promote', null)
  const outDir = resolve(opt('--out-dir', resolve(ROOT, 'runs/vsallm-dev-select')))
  const outJson = opt('--out', join(outDir, 'selection.json'))
  const casesPath = resolve(
    opt('--vsallm-dev', resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl'))
  )
  const scorerPath = join(dirname(casesPath), 'score-vsallm-dev.mjs')

  assert(candSpec, 'Requires --candidates label1=path1,label2=path2 (or path)')
  assert(existsSync(casesPath), `Missing vsallm-dev conversations at ${casesPath}`)
  assert(existsSync(scorerPath), `Missing official scorer at ${scorerPath}`)
  mkdirSync(outDir, {recursive: true})

  const env = await loadEnv({
    catalogDirOverride: opt('--catalog-dir', null),
    shardsDirOverride: opt('--shards-dir', null)
  })
  const cases = readJsonl(casesPath)
  const scorerMod = await import(pathToFileURL(scorerPath).href)
  const scoreOneFn = (c, p) => {
    const ev = scorerMod.evaluatePredictions([c], [p]).overall
    if (ev.right === 1) return 'right'
    if (ev.wrong === 1) return 'wrong'
    if (ev.empty === 1) return 'empty'
    return 'no_answer'
  }
  const stage1PredsPath = resolve(opt('--baseline-stage1', resolve(ROOT, 'runs/eval-stage1-clean-v4/v4_stage1_clean-preds-on.jsonl')))
  const stage2cPredsPath = resolve(opt('--baseline-stage2c', resolve(ROOT, 'runs/eval-stage2c-datalog-v4/v4_stage2c-preds-on.jsonl')))
  const stage2dPredsPath = resolve(
    opt('--baseline-stage2d', resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/results/vsallm-dev/vsallm-stage2d-v4.predictions.jsonl'))
  )
  const stage1Preds = existsSync(stage1PredsPath) ? readJsonl(stage1PredsPath) : null
  const stage2cPreds = existsSync(stage2cPredsPath) ? readJsonl(stage2cPredsPath) : null
  const stage2dPreds = existsSync(stage2dPredsPath) ? readJsonl(stage2dPredsPath) : null
  const provenance = {
    vsaLLM: gitHeadSha(ROOT),
    sopLlmDataset: gitHeadSha(resolve(SOPWORLDS, 'sop-llm-dataset')),
    soplangNlu: gitHeadSha(resolve(SOPWORLDS, 'soplang-nlu')),
    wireVmWebmeet: gitHeadSha(resolve(SOPWORLDS, 'wireVM-webmeet'))
  }
  const results = []

  for (const pair of candSpec.split(',').filter(Boolean)) {
    const eqIdx = pair.indexOf('=')
    const relP = eqIdx >= 0 ? pair.slice(eqIdx + 1) : pair
    const label = eqIdx >= 0 ? pair.slice(0, eqIdx) : basename(relP, '.zip')
    const fullP = resolve(relP)
    if (!existsSync(fullP)) continue
    const buf = readFileSync(fullP)
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
    const model = await createVsaModel({archiveBytes: ab, wasmBytes: env.wasmBuf, config: env.config})

    const devOn = await rolloutCases(cases, model, env, true, scoreOneFn)
    const devOff = await rolloutCases(cases, model, env, false, scoreOneFn)

    const predsOnPath = join(outDir, `${label}-preds-on.jsonl`)
    const predsOffPath = join(outDir, `${label}-preds-off.jsonl`)
    const repPath = join(outDir, `${label}-report.json`)
    writeFileSync(predsOnPath, devOn.preds.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8')
    writeFileSync(predsOffPath, devOff.preds.map(r => JSON.stringify(r)).join('\n') + '\n', 'utf8')

    execFileSync(
      process.execPath,
      [scorerPath, casesPath, predsOnPath, '--deduction-off', predsOffPath, '--out', repPath],
      {encoding: 'utf8'}
    )
    const transitions = {
      ...(stage1Preds ? {vsStage1: buildTransitionMatrix(cases, stage1Preds, devOn.preds, scoreOneFn)} : {}),
      ...(stage2cPreds ? {vsStage2C: buildTransitionMatrix(cases, stage2cPreds, devOn.preds, scoreOneFn)} : {}),
      ...(stage2dPreds ? {vsStage2D: buildTransitionMatrix(cases, stage2dPreds, devOn.preds, scoreOneFn)} : {})
    }
    const rawScored = JSON.parse(readFileSync(repPath, 'utf8'))
    const scored = {
      ...rawScored,
      provenance: {
        ...provenance,
        weightsSha256: sha256File(fullP),
        weightsBytes: buf.length,
        kbCatalogCap: 64
      },
      guardStats: {
        deductionOn: devOn.guardStats,
        deductionOff: devOff.guardStats
      },
      farewellGuardStats: {
        deductionOn: devOn.farewellGuardStats,
        deductionOff: devOff.farewellGuardStats
      },
      transitionsDeductionOn: transitions
    }
    writeFileSync(repPath, JSON.stringify(scored, null, 2) + '\n', 'utf8')
    const onOverall = {
      ...scored.deductionOn.overall,
      finalTurnMedianMs: devOn.timingSummary.finalTurnMedianMs,
      convTotalMedianMs: devOn.timingSummary.convTotalMedianMs,
      warmTurnMedianMs: devOn.timingSummary.warmTurnMedianMs
    }
    const offOverall = {
      ...scored.deductionOff.overall,
      finalTurnMedianMs: devOff.timingSummary.finalTurnMedianMs,
      convTotalMedianMs: devOff.timingSummary.convTotalMedianMs,
      warmTurnMedianMs: devOff.timingSummary.warmTurnMedianMs
    }
    results.push({
      label,
      archivePath: fullP,
      sha256: sha256File(fullP),
      bytes: buf.length,
      argConditioning: model.manifest?.argConditioning ?? 'none',
      parameters: model.parameterCount,
      deductionOnOverall: onOverall,
      deductionOffOverall: offOverall,
      finalTurnMedianMs: {deductionOn: devOn.timingSummary.finalTurnMedianMs, deductionOff: devOff.timingSummary.finalTurnMedianMs},
      convTotalMedianMs: {deductionOn: devOn.timingSummary.convTotalMedianMs, deductionOff: devOff.timingSummary.convTotalMedianMs},
      warmTurnMedianMs: {deductionOn: devOn.timingSummary.warmTurnMedianMs, deductionOff: devOff.timingSummary.warmTurnMedianMs},
      deltaRightPct: scored.deltaOnMinusOff?.overallDeltaRightPct ?? 0,
      guardStats: {deductionOn: devOn.guardStats, deductionOff: devOff.guardStats},
      transitionsDeductionOn: transitions,
      turnEmptyStopStats: {deductionOn: devOn.turnStats, deductionOff: devOff.turnStats},
      byKindOn: scored.deductionOn.byKind,
      byKindOff: scored.deductionOff.byKind,
      firstErrorInChainOn: scored.deductionOn.firstErrorInChain ?? null,
      firstErrorInChainOff: scored.deductionOff.firstErrorInChain ?? null
    })
    console.error(
      `[select-vsallm-dev] ${label}: ON=${onOverall.rightPct}% (${onOverall.right}/${onOverall.total}, wrong=${onOverall.wrongPct}%), OFF=${offOverall.rightPct}%, finalTurnMedianMs=${onOverall.finalTurnMedianMs}, convTotalMedianMs=${onOverall.convTotalMedianMs}, emptyTurns=${devOn.turnStats.emptyTurnPct}%`
    )
  }

  assert(results.length > 0, 'No candidate archives found to evaluate')
  // Stage 1 hygiene: break ties on `Deduction ON` `right` by FEWER `wrong` ON before `Deduction OFF`!
  results.sort(
    (a, b) =>
      b.deductionOnOverall.right - a.deductionOnOverall.right ||
      a.deductionOnOverall.wrong - b.deductionOnOverall.wrong ||
      b.deductionOffOverall.right - a.deductionOffOverall.right ||
      a.turnEmptyStopStats.deductionOn.emptyTurns - b.turnEmptyStopStats.deductionOn.emptyTurns
  )
  const winner = results[0]

  if (promotePath) {
    const dst = resolve(promotePath)
    mkdirSync(dirname(dst), {recursive: true})
    cpSync(winner.archivePath, dst)
  }

  const summary = {
    selectionDataset: 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl (NEVER coreVal400)',
    scorer: 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs',
    provenance,
    selectedWinner: winner.label,
    promotedTo: promotePath ? resolve(promotePath) : null,
    winnerSha256: winner.sha256,
    winnerBytes: winner.bytes,
    winnerDeductionOn: winner.deductionOnOverall,
    winnerDeductionOff: winner.deductionOffOverall,
    candidates: results
  }
  writeFileSync(resolve(outJson), JSON.stringify(summary, null, 2) + '\n', 'utf8')
  console.log(JSON.stringify(summary, null, 2))
}

await main()
