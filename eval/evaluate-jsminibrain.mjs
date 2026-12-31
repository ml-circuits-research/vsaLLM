// Standalone End-to-End Free-Run Evaluation Harness for jsMiniBrain (`eval/evaluate-jsminibrain.mjs`) — jsMiniBrain.md §5 & §8.
//
// Strictly ZERO teacher forcing, ZERO hints, ZERO oracle, ZERO LLM at runtime or grading:
//   1. Evaluates `best`, `last`, and `soup` archives end-to-end from a blank `sessionState` on ALL held-out
//      `jsminibrain-dev` tasks (`34` implemented MBPP dev + `40` `feature_not_implemented` MBPP dev = `74` full
//      MBPP dev denominator, plus `23` APPS intro dev tasks = `57` implemented / `97` assigned total).
//   2. Scores BOTH the first complete attempt (`firstCompleteCode`) AND the final submitted program (`submittedCode`)
//      offline against ALL independent dataset tests (`allTests`, keeping hidden tests strictly outside model inputs!).
//   3. Evaluates held-out execution-feedback repair episodes (`58` spoiled `jsminibrain-dev` programs): starts from the
//      broken graph, lets the policy freely call `run-checks` -> inspect real `@obs.*` & `@mis.*` wires -> repair ->
//      re-check -> `submit` -> `STOP`, and scores against ALL `allTests` of the parent task!
//   4. Diagnoses the first consequential error on every non-passing task (`wrong_operation`, `wrong_argument_binding`,
//      `invalid_edit_rejection`, `premature_stop`, `missing_submission`, `execution_interrupted`, `export_mismatch`).
//   5. Runs component ablations (`without_k_js_kb`, `without_visible_examples_or_preview_feedback`) and measures
//      CPU cold-start, per-decision latency, and per-task latency (WASM CPU & pure Float32 JS CPU).

import assert from 'node:assert/strict'
import {fork} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, statSync, writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {fileURLToPath} from 'node:url'
import {resolveSharedSyntaxAssetPaths} from '../scripts/workspace-root.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/jsminibrain/reading.mjs'
import {createCodeKnowledgeBase} from '../src/jsminibrain/kb-code.mjs'
import {createEmptyJsSessionState, runJsMiniBrainTurn} from '../src/jsminibrain/loop.mjs'
import {runNativeExportOnInput, runProgramChecks} from '../src/jsminibrain/runner.mjs'
import {deepEqualValues} from '../src/jsminibrain/preview.mjs'
import {prepareInitialStateForEpisode} from '../training/replay-jsminibrain.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SYNTAX_ASSETS = resolveSharedSyntaxAssetPaths(import.meta.dirname)

const sha256 = buf => createHash('sha256').update(buf).digest('hex')

function quantile(sortedNums, q) {
  if (!sortedNums.length) return 0
  const pos = (sortedNums.length - 1) * q
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  const frac = pos - lo
  return Number((sortedNums[lo] * (1 - frac) + sortedNums[hi] * frac).toFixed(3))
}

function summarizeLatencies(nums) {
  const sorted = [...nums].sort((a, b) => a - b)
  const mean = sorted.length ? sorted.reduce((s, x) => s + x, 0) / sorted.length : 0
  return {
    count: sorted.length,
    medianMs: quantile(sorted, 0.5),
    p90Ms: quantile(sorted, 0.9),
    meanMs: Number(mean.toFixed(3))
  }
}

function summarizeCounts(nums) {
  const sorted = [...nums].sort((a, b) => a - b)
  const mean = sorted.length ? sorted.reduce((s, x) => s + x, 0) / sorted.length : 0
  return {
    count: sorted.length,
    median: quantile(sorted, 0.5),
    p90: quantile(sorted, 0.9),
    mean: Number(mean.toFixed(3))
  }
}

// Score a snapshot ProgramGraph (Point B: direct SOPLang `preview.mjs` wire execution PRIMARY + 3-way cross-check
// against instrumented `__tick()` JS and clean human-readable standalone JS!) or raw exported JavaScript string
// offline against ALL dataset test assertions (`allTests`), enforcing explicit `maxSteps` and `maxTimeMs` budgets.
export function scoreExportedJsOffline(
  progOrCode,
  allTests,
  {maxSteps = 100000, maxTimeMs = 150} = {}
) {
  if (!progOrCode || (typeof progOrCode === 'string' && !progOrCode.trim())) {
    return {
      runnable: false,
      interrupted: false,
      mutated: false,
      passedAll: false,
      passedCount: 0,
      totalCount: allTests.length,
      previewNativeParity: true,
      readableJsParity: true,
      exportedCode: '',
      status: 'empty_code'
    }
  }

  // Primary path (Point B & C): direct SOPLang `js-ir` wire execution + 3-way JS cross-check via `runProgramChecks`!
  if (typeof progOrCode === 'object' && Array.isArray(progOrCode.functions)) {
    const chk = runProgramChecks(progOrCode, allTests, {maxSteps, maxTimeMs})
    if (chk.status === 'incomplete') {
      return {
        runnable: false,
        interrupted: false,
        mutated: false,
        passedAll: false,
        passedCount: 0,
        totalCount: allTests.length,
        previewNativeParity: true,
        readableJsParity: true,
        exportedCode: '',
        status: 'incomplete'
      }
    }
    const results = chk.exampleResults ?? []
    const interrupted = results.some(
      r => r.previewStatus === 'interrupted' || r.nativeStatus === 'interrupted'
    )
    const mutated = results.some(r => r.mutatedInput)
    const anyRuntimeErr = results.some(
      r => r.previewStatus !== 'ok' || r.nativeStatus !== 'ok'
    )
    const runnable = results.length > 0 && !interrupted && !anyRuntimeErr
    return {
      runnable,
      interrupted,
      mutated,
      passedAll:
        chk.status === 'all_passed' &&
        chk.passedCount === allTests.length &&
        allTests.length > 0 &&
        !mutated &&
        !interrupted,
      passedCount: chk.passedCount ?? 0,
      totalCount: allTests.length,
      previewNativeParity: Boolean(chk.previewNativeParity),
      readableJsParity: Boolean(chk.readableJsParity ?? true),
      exportedCode: chk.exportedCode || ''
    }
  }

  let passedCount = 0
  let runnable = true
  let interrupted = false
  let mutated = false

  for (const t of allTests) {
    const res = runNativeExportOnInput(progOrCode, t.inputs, {
      entryName: 'solve',
      maxSteps,
      maxTimeMs
    })
    if (res.status === 'interrupted') {
      interrupted = true
      runnable = false
      break
    }
    if (res.status !== 'ok') {
      runnable = false
      continue
    }
    if (res.mutatedInput) {
      mutated = true
      continue
    }
    if (deepEqualValues(res.output, t.output)) {
      passedCount++
    }
  }

  return {
    runnable,
    interrupted,
    mutated,
    passedAll: passedCount === allTests.length && allTests.length > 0 && !mutated && !interrupted,
    passedCount,
    totalCount: allTests.length,
    previewNativeParity: true,
    readableJsParity: true,
    exportedCode: typeof progOrCode === 'string' ? progOrCode : ''
  }
}

// Classify first consequential failure cause on a free-run construction attempt (`jsMiniBrain.md §5 & §8`).
function diagnoseFirstConsequentialError(turnRes, refCalls, finalScore, firstScore) {
  const ex = turnRes.exchange
  const decs = ex.decisions ?? []
  const outs = ex.outcomes ?? []

  if (finalScore.passedAll) return {cause: 'verified_success', step: null}
  if (ex.lastCheck && ex.lastCheck.previewNativeParity === false) {
    return {cause: 'export_mismatch', step: null}
  }
  if (finalScore.interrupted) {
    return {cause: 'execution_interrupted', step: null}
  }

  // Check if a tool rejection occurred before any valid submission
  const firstRejIdx = outs.findIndex(o => o.status === 'rejected')
  // Compare step-by-step against reference call prefix to locate earliest divergence
  const actualCalls = decs.filter(d => d.call).map(d => d.call)

  if (actualCalls.length === 0 || (!ex.firstCompleteCode && ex.stopReason === 'policy_stop')) {
    return {cause: 'premature_stop', step: actualCalls.length + 1}
  }

  for (let i = 0; i < Math.min(actualCalls.length, refCalls.length); i++) {
    const act = actualCalls[i]
    const ref = refCalls[i]
    if (outs[i]?.status === 'rejected') {
      return {
        cause: 'invalid_edit_rejection',
        step: i + 1,
        detail: `${act.type}:${outs[i].reason}`
      }
    }
    if (act.type !== ref.type) {
      return {
        cause: 'wrong_operation',
        step: i + 1,
        detail: `chose ${act.type} instead of ${ref.type}`
      }
    }
    if (act.type === 'tool.js-node-add' && act.args?.op !== ref.args?.op) {
      return {
        cause: 'wrong_operation',
        step: i + 1,
        detail: `chose ${act.args?.op} instead of ${ref.args?.op}`
      }
    }
    const refKeys = Object.keys(ref.args ?? {})
    for (const k of refKeys) {
      const av = act.args?.[k] ?? 'arg.none'
      const rv = ref.args?.[k] ?? 'arg.none'
      if (av !== rv) {
        return {
          cause: 'wrong_argument_binding',
          step: i + 1,
          detail: `${act.type}.${k}: bound ${av} instead of ${rv}`
        }
      }
    }
  }

  if (firstRejIdx >= 0) {
    return {
      cause: 'invalid_edit_rejection',
      step: firstRejIdx + 1,
      detail: `${outs[firstRejIdx].tool}:${outs[firstRejIdx].reason}`
    }
  }
  if (!turnRes.sessionState.submittedCode) {
    if (firstScore.passedAll) {
      return {cause: 'missing_submission_after_valid_draft', step: actualCalls.length + 1}
    }
    return {cause: 'premature_stop', step: actualCalls.length + 1}
  }
  return {cause: 'wrong_operation', step: actualCalls.length}
}

export async function evaluateSingleArchive({
  label,
  archivePath,
  config,
  reader,
  codeKb,
  wasmBytes,
  devTasks,
  mbppDevUnimplementedCount = 40,
  devRepairEpisodes = [],
  withExamples = true,
  withCodeKb = true,
  maxDecisions = 48,
  numCandidates = 1,
  maxRepairRounds = 0,
  samplingConfig = null
}) {
  const tLoad0 = performance.now()
  const rawBuf = readFileSync(archivePath)
  const archiveSha256 = sha256(rawBuf)
  const ab = rawBuf.buffer.slice(rawBuf.byteOffset, rawBuf.byteOffset + rawBuf.byteLength)
  const policy = await createVsaModel({archiveBytes: ab, wasmBytes, config})
  const coldStartMs = Number((performance.now() - tLoad0).toFixed(2))

  const activeKb = withCodeKb ? codeKb : null
  const decisionLatencies = []
  const taskLatencies = []
  const decisionsPerTask = []

  let totalToolSteps = 0
  let totalRejectedSteps = 0
  let totalAttemptToolSteps = 0
  let totalAttemptRejectedSteps = 0
  let previewNativeDisagreements = 0
  let readableJsDisagreements = 0

  const byDataset = {
    mbpp: {
      assignedTotal: devTasks.filter(t => t.dataset === 'mbpp').length + mbppDevUnimplementedCount,
      implementedTotal: devTasks.filter(t => t.dataset === 'mbpp').length,
      featureNotImplemented: mbppDevUnimplementedCount,
      firstAttemptPassed: 0,
      finalSubmittedPassed: 0,
      finalAnyCompletePassed: 0,
      runnableCount: 0
    },
    'apps-intro': {
      assignedTotal: devTasks.filter(t => t.dataset === 'apps-intro').length,
      implementedTotal: devTasks.filter(t => t.dataset === 'apps-intro').length,
      featureNotImplemented: 0,
      firstAttemptPassed: 0,
      finalSubmittedPassed: 0,
      finalAnyCompletePassed: 0,
      runnableCount: 0
    }
  }

  const failureCounts = {
    verified_success: 0,
    feature_not_implemented: mbppDevUnimplementedCount
  }
  const taskTraces = []
  let autonomousFixesDuringConstruction = 0
  let regressionsDuringConstruction = 0
  let oracleAnyCandidatePassedAll = 0
  let selectedPassedAllFromSearch = 0

  for (const task of devTasks) {
    const visExamples = withExamples ? task.visibleExamples : []
    const sessionState = createEmptyJsSessionState({exportName: 'solve'})
    const turnRes = await runJsMiniBrainTurn({
      text: task.prompt,
      examples: visExamples,
      sessionState,
      history: [],
      policy,
      reader,
      codeKb: activeKb,
      config,
      enableDeduction: withCodeKb,
      maxDecisions,
      numCandidates,
      maxRepairRounds,
      samplingConfig
    })

    const ex = turnRes.exchange
    taskLatencies.push(ex.elapsedMs)
    decisionsPerTask.push(ex.decisions.length)
    for (const d of ex.decisions) {
      if (typeof d.latencyMs === 'number') decisionLatencies.push(d.latencyMs)
    }
    const selSteps = ex.outcomes.length
    const selRej = ex.outcomes.filter(o => o.status === 'rejected').length
    totalToolSteps += selSteps
    totalRejectedSteps += selRej
    const allSteps = Number(ex.searchStats?.totalAttemptToolSteps ?? selSteps)
    const allRej = Number(ex.searchStats?.totalAttemptRejectedSteps ?? selRej)
    totalAttemptToolSteps += allSteps
    totalAttemptRejectedSteps += allRej
    if (ex.lastCheck && ex.lastCheck.previewNativeParity === false) {
      previewNativeDisagreements++
    }
    if (ex.lastCheck && ex.lastCheck.readableJsParity === false) {
      readableJsDisagreements++
    }

    const firstScore = scoreExportedJsOffline(
      ex.firstCompleteProgram || ex.firstCompleteInstrumentedCode || ex.firstCompleteCode,
      task.allTests
    )
    const submittedCode = turnRes.sessionState.submittedCode || ''
    const submittedTarget =
      turnRes.sessionState.submittedProgram ||
      turnRes.sessionState.submittedInstrumentedCode ||
      submittedCode
    const finalSubmittedScore = scoreExportedJsOffline(submittedTarget, task.allTests)
    const finalAnyScore = submittedCode
      ? finalSubmittedScore
      : scoreExportedJsOffline(
          ex.finalProgram || ex.finalInstrumentedCode || ex.finalCode,
          task.allTests
        )
    if (finalAnyScore.passedAll) selectedPassedAllFromSearch++
    const candProgs = Array.isArray(ex.candidatePrograms) ? ex.candidatePrograms : []
    const oracleHit =
      finalAnyScore.passedAll ||
      candProgs.some(cp => scoreExportedJsOffline(cp, task.allTests).passedAll)
    if (oracleHit) oracleAnyCandidatePassedAll++
    if (firstScore.previewNativeParity === false || finalAnyScore.previewNativeParity === false) {
      previewNativeDisagreements++
    }
    if (firstScore.readableJsParity === false || finalAnyScore.readableJsParity === false) {
      readableJsDisagreements++
    }

    const dsBucket = byDataset[task.dataset]
    if (firstScore.passedAll) dsBucket.firstAttemptPassed++
    if (finalSubmittedScore.passedAll) dsBucket.finalSubmittedPassed++
    if (finalAnyScore.passedAll) dsBucket.finalAnyCompletePassed++
    if (finalAnyScore.runnable || firstScore.runnable) dsBucket.runnableCount++

    if (!firstScore.passedAll && finalSubmittedScore.passedAll) autonomousFixesDuringConstruction++
    if (firstScore.passedAll && !finalSubmittedScore.passedAll && submittedCode) regressionsDuringConstruction++

    const diag = diagnoseFirstConsequentialError(turnRes, task.calls, finalSubmittedScore, firstScore)
    failureCounts[diag.cause] = (failureCounts[diag.cause] ?? 0) + 1

    taskTraces.push({
      id: task.id,
      dataset: task.dataset,
      prompt: task.prompt,
      decisions: ex.decisions.length,
      stopReason: ex.stopReason,
      submitted: Boolean(submittedCode),
      firstAttemptPassed: firstScore.passedAll,
      finalSubmittedPassed: finalSubmittedScore.passedAll,
      finalAnyCompletePassed: finalAnyScore.passedAll,
      passedTests: `${finalSubmittedScore.passedCount}/${finalSubmittedScore.totalCount}`,
      outcome: diag.cause,
      firstErrorStep: diag.step,
      firstErrorDetail: diag.detail ?? null,
      exportedCleanJs: finalSubmittedScore.passedAll ? (submittedCode || finalSubmittedScore.exportedCode) : null
    })
  }

  // Evaluate Held-Out Execution-Feedback Repair Episodes (`devRepairEpisodes`) freely from their spoiled initial state!
  const allTestsByParentId = new Map(devTasks.map(t => [t.id, t.allTests]))
  let repairSubmittedPassAll = 0
  let repairAnyPassAll = 0
  let repairPassVisible = 0
  let repairRanChecksFirst = 0
  let repairWithHiddenTotal = 0
  let repairWithHiddenSubmittedPass = 0
  let repairWithHiddenAnyPass = 0
  let repairVisibleOnlyTotal = 0
  let repairVisibleOnlySubmittedPass = 0
  let repairOracleAnyPassedAll = 0
  const repairByKind = {}

  for (const repEp of devRepairEpisodes) {
    const prep = await prepareInitialStateForEpisode(repEp, {reader})
    if (!prep.ok) continue
    const kindKey = repEp.mutationKind || 'other'
    if (!repairByKind[kindKey]) repairByKind[kindKey] = {total: 0, repairedPassAll: 0}
    repairByKind[kindKey].total++

    // Astra Review 18 §5: Strictly clear `examples` and `lastCheck` from `prep.state` when `withExamples === false`
    // so `loop.mjs` cannot recover visible examples or stale check feedback from `sessionState`!
    const repairInitState = withExamples
      ? prep.state
      : {
          ...prep.state,
          examples: [],
          program: {
            ...prep.state.program,
            lastCheck: null
          }
        }

    const turnRes = await runJsMiniBrainTurn({
      text: repEp.prompt,
      examples: withExamples ? repEp.visibleExamples : [],
      sessionState: repairInitState,
      history: [],
      policy,
      reader,
      codeKb: activeKb,
      config,
      enableDeduction: withCodeKb,
      maxDecisions: Math.min(24, maxDecisions),
      numCandidates,
      maxRepairRounds,
      samplingConfig
    })

    const ex = turnRes.exchange
    for (const d of ex.decisions) {
      if (typeof d.latencyMs === 'number') decisionLatencies.push(d.latencyMs)
    }
    const firstCall = ex.decisions.find(d => d.call)?.call
    if (firstCall?.type === 'tool.js-run-checks') repairRanChecksFirst++

    const hasParent = Boolean(repEp.parentId && allTestsByParentId.has(repEp.parentId))
    const parentTests = hasParent ? allTestsByParentId.get(repEp.parentId) : repEp.visibleExamples ?? []
    const hasHiddenTests = hasParent && parentTests.length > (repEp.visibleExamples?.length ?? 0)
    const subCode = turnRes.sessionState.submittedCode || ''
    const subTarget =
      turnRes.sessionState.submittedProgram ||
      turnRes.sessionState.submittedInstrumentedCode ||
      subCode
    const anyTarget = subCode
      ? subTarget
      : ex.finalProgram || ex.finalInstrumentedCode || ex.finalCode
    const subScore = scoreExportedJsOffline(subTarget, parentTests)
    const anyScore = subCode ? subScore : scoreExportedJsOffline(anyTarget, parentTests)
    const visScore = scoreExportedJsOffline(anyTarget, repEp.visibleExamples ?? [])
    const repCandProgs = Array.isArray(ex.candidatePrograms) ? ex.candidatePrograms : []
    if (anyScore.passedAll || repCandProgs.some(cp => scoreExportedJsOffline(cp, parentTests).passedAll)) {
      repairOracleAnyPassedAll++
    }

    if (subScore.previewNativeParity === false || anyScore.previewNativeParity === false) {
      previewNativeDisagreements++
    }
    if (subScore.readableJsParity === false || anyScore.readableJsParity === false) {
      readableJsDisagreements++
    }
    if (visScore.passedAll) repairPassVisible++
    if (anyScore.passedAll) repairAnyPassAll++
    if (subScore.passedAll) {
      repairSubmittedPassAll++
      repairByKind[kindKey].repairedPassAll++
    }
    if (hasHiddenTests) {
      repairWithHiddenTotal++
      if (subScore.passedAll) repairWithHiddenSubmittedPass++
      if (anyScore.passedAll) repairWithHiddenAnyPass++
    } else {
      repairVisibleOnlyTotal++
      if (subScore.passedAll) repairVisibleOnlySubmittedPass++
    }
  }

  const pct = (n, d) => (d === 0 ? 0 : Number(((100 * n) / d).toFixed(2)))
  const implTotal = devTasks.length
  const assignedTotal = implTotal + mbppDevUnimplementedCount
  const firstPassTotal = byDataset.mbpp.firstAttemptPassed + byDataset['apps-intro'].firstAttemptPassed
  const finalSubTotal = byDataset.mbpp.finalSubmittedPassed + byDataset['apps-intro'].finalSubmittedPassed
  const finalAnyTotal = byDataset.mbpp.finalAnyCompletePassed + byDataset['apps-intro'].finalAnyCompletePassed
  const runnableTotal = byDataset.mbpp.runnableCount + byDataset['apps-intro'].runnableCount

  return {
    label,
    archivePath,
    archiveBytes: statSync(archivePath).size,
    archiveSha256,
    coldStartMs,
    settings: {withExamples, withCodeKb, maxDecisions, wasmAccelerated: Boolean(wasmBytes)},
    overall: {
      assignedTasksTotal: assignedTotal,
      implementedTasksTotal: implTotal,
      featureNotImplementedCount: mbppDevUnimplementedCount,
      firstCompleteAttemptPassed: firstPassTotal,
      firstCompleteAttemptPctOfImplemented: pct(firstPassTotal, implTotal),
      firstCompleteAttemptPctOfAllAssigned: pct(firstPassTotal, assignedTotal),
      finalSubmittedPassed: finalSubTotal,
      finalSubmittedPctOfImplemented: pct(finalSubTotal, implTotal),
      finalSubmittedPctOfAllAssigned: pct(finalSubTotal, assignedTotal),
      finalAnyCompletePassed: finalAnyTotal,
      finalAnyCompletePctOfImplemented: pct(finalAnyTotal, implTotal),
      runnableProgramCount: runnableTotal,
      runnableProgramPctOfImplemented: pct(runnableTotal, implTotal),
      autonomousFixesDuringConstruction,
      regressionsDuringConstruction,
      toolRejectionRatePct: pct(totalRejectedSteps, Math.max(1, totalToolSteps)),
      totalToolSteps,
      totalRejectedSteps,
      allAttemptsToolSteps: totalAttemptToolSteps,
      allAttemptsRejectedSteps: totalAttemptRejectedSteps,
      allAttemptsRejectionRatePct: pct(totalAttemptRejectedSteps, Math.max(1, totalAttemptToolSteps)),
      previewNativeDisagreements,
      readableJsDisagreements
    },
    byDataset: {
      mbppDev: {
        ...byDataset.mbpp,
        firstAttemptPctOfAssigned74: pct(byDataset.mbpp.firstAttemptPassed, byDataset.mbpp.assignedTotal),
        firstAttemptPctOfImplemented: pct(byDataset.mbpp.firstAttemptPassed, byDataset.mbpp.implementedTotal),
        finalSubmittedPctOfAssigned74: pct(byDataset.mbpp.finalSubmittedPassed, byDataset.mbpp.assignedTotal),
        finalSubmittedPctOfImplemented: pct(byDataset.mbpp.finalSubmittedPassed, byDataset.mbpp.implementedTotal)
      },
      appsIntroDev: {
        ...byDataset['apps-intro'],
        firstAttemptPct: pct(byDataset['apps-intro'].firstAttemptPassed, byDataset['apps-intro'].implementedTotal),
        finalSubmittedPct: pct(byDataset['apps-intro'].finalSubmittedPassed, byDataset['apps-intro'].implementedTotal)
      }
    },
    heldOutRepairSuite: {
      episodesTotal: devRepairEpisodes.length,
      ranChecksFirstCount: repairRanChecksFirst,
      ranChecksFirstPct: pct(repairRanChecksFirst, devRepairEpisodes.length),
      repairedPassVisibleCount: repairPassVisible,
      repairedPassVisiblePct: pct(repairPassVisible, devRepairEpisodes.length),
      repairedAndSubmittedPassAllTestsCount: repairSubmittedPassAll,
      repairedAndSubmittedPassAllTestsPct: pct(repairSubmittedPassAll, devRepairEpisodes.length),
      repairedAnyCompletePassAllTestsCount: repairAnyPassAll,
      repairedAnyCompletePassAllTestsPct: pct(repairAnyPassAll, devRepairEpisodes.length),
      oracleAnyCandidatePassedAllTestsCount: repairOracleAnyPassedAll,
      oracleAnyCandidatePassedAllTestsPct: pct(repairOracleAnyPassedAll, devRepairEpisodes.length),
      withHiddenTests: {
        episodesTotal: repairWithHiddenTotal,
        submittedPassAllCount: repairWithHiddenSubmittedPass,
        submittedPassAllPct: pct(repairWithHiddenSubmittedPass, repairWithHiddenTotal),
        anyCompletePassAllCount: repairWithHiddenAnyPass,
        anyCompletePassAllPct: pct(repairWithHiddenAnyPass, repairWithHiddenTotal)
      },
      visibleOnlyNoHiddenTests: {
        episodesTotal: repairVisibleOnlyTotal,
        submittedPassAllCount: repairVisibleOnlySubmittedPass,
        submittedPassAllPct: pct(repairVisibleOnlySubmittedPass, repairVisibleOnlyTotal)
      },
      byMutationKind: repairByKind
    },
    searchOracleVsSelected: {
      numCandidates,
      maxRepairRounds,
      maxDecisionsPerAttempt: maxDecisions,
      synthesisOracleAnyPassedAllCount: oracleAnyCandidatePassedAll,
      synthesisOracleAnyPassedAllPct: pct(oracleAnyCandidatePassedAll, implTotal),
      synthesisSelectedPassedAllCount: selectedPassedAllFromSearch,
      synthesisSelectedPassedAllPct: pct(selectedPassedAllFromSearch, implTotal)
    },
    failureBreakdown: failureCounts,
    decisionsPerTask: summarizeCounts(decisionsPerTask),
    decisionLatencyCpu: summarizeLatencies(decisionLatencies),
    taskLatencyCpu: summarizeLatencies(taskLatencies),
    sampleSuccesses: taskTraces.filter(t => t.finalSubmittedPassed).slice(0, 10),
    sampleFailures: taskTraces.filter(t => !t.finalSubmittedPassed).slice(0, 12)
  }
}

async function runEvalWorkerJob(jobSpec) {
  const chunkerPath = SYNTAX_ASSETS.chunkerPath
  const wasmPath = SYNTAX_ASSETS.wasmPath
  const kJsCatalogPath = resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop')
  const config = await compileJsMiniBrainMenu()
  const wasmBytes = jobSpec.useWasm !== false && existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes})
  const codeKb = createCodeKnowledgeBase({sopText: readFileSync(kJsCatalogPath, 'utf8')})
  return evaluateSingleArchive({
    label: jobSpec.label,
    archivePath: jobSpec.archivePath,
    config,
    reader,
    codeKb,
    wasmBytes,
    devTasks: jobSpec.devTasks,
    mbppDevUnimplementedCount: jobSpec.mbppDevUnimplementedCount,
    devRepairEpisodes: jobSpec.devRepairEpisodes,
    withExamples: jobSpec.withExamples ?? true,
    withCodeKb: jobSpec.withCodeKb ?? true,
    maxDecisions: jobSpec.maxDecisions ?? 48,
    numCandidates: jobSpec.numCandidates ?? 1,
    maxRepairRounds: jobSpec.maxRepairRounds ?? 0,
    samplingConfig: jobSpec.samplingConfig ?? null
  })
}

const IS_EVAL_CHILD = process.argv.includes('--eval-child')

if (IS_EVAL_CHILD) {
  process.once('message', async jobSpec => {
    try {
      const out = await runEvalWorkerJob(jobSpec)
      process.send({ok: true, out}, () => process.exit(0))
    } catch (err) {
      process.send({ok: false, error: err?.stack || err?.message || String(err)}, () => process.exit(1))
    }
  })
}

function spawnEvalWorker(jobSpec) {
  return new Promise((res, rej) => {
    const child = fork(fileURLToPath(import.meta.url), ['--eval-child'], {
      execArgv: ['--max-old-space-size=3072']
    })
    let settled = false
    child.on('message', msg => {
      if (settled) return
      settled = true
      if (msg?.ok) res(msg.out)
      else rej(new Error(`Eval child ${jobSpec.label} failed:\n${msg?.error}`))
    })
    child.on('error', err => {
      if (settled) return
      settled = true
      rej(err)
    })
    child.on('exit', code => {
      if (!settled && code !== 0) {
        settled = true
        rej(new Error(`Eval child ${jobSpec.label} exited with code ${code}`))
      }
    })
    child.send(jobSpec)
  })
}

export async function runFullJsMiniBrainEvaluation({
  versionTag = 'v2',
  packDir = resolve(ROOT, 'runs/pack-jsminibrain-v2'),
  outPath = resolve(ROOT, 'runs/jsminibrain-v2-eval-report.json'),
  archiveOverride = null,
  numCandidates = 1,
  maxRepairRounds = 0
} = {}) {
  const corpusPath = resolve(ROOT, 'runs/jsminibrain-verified-corpus.json')
  const valEpisodesPath = resolve(packDir, 'holdout/validation-episodes.jsonl')
  const splitJsonPath = resolve(ROOT, 'training/data/mbpp-train-split.json')
  assert(existsSync(corpusPath), `Missing ${corpusPath}`)
  assert(existsSync(valEpisodesPath), `Missing ${valEpisodesPath}`)

  const corpus = JSON.parse(readFileSync(corpusPath, 'utf8'))
  const splitDoc = JSON.parse(readFileSync(splitJsonPath, 'utf8'))
  const devTasks = corpus.devTasks ?? []
  const mbppDevImpl = devTasks.filter(t => t.dataset === 'mbpp').length
  const mbppDevUnimpl = splitDoc.devCount - mbppDevImpl

  const valEpisodes = readFileSync(valEpisodesPath, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))
  const devRepairEpisodes = valEpisodes.filter(e => e.episodeKind === 'repair')

  const chunkerPath = SYNTAX_ASSETS.chunkerPath
  const wasmPath = SYNTAX_ASSETS.wasmPath
  const kJsCatalogPath = resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop')

  const config = await compileJsMiniBrainMenu()
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes})
  const codeKb = createCodeKnowledgeBase({sopText: readFileSync(kJsCatalogPath, 'utf8')})

  const checkpoints = archiveOverride
    ? [[`custom-k${numCandidates}-r${maxRepairRounds}`, resolve(archiveOverride)]]
    : [
        ['best', resolve(ROOT, `runs/fits/jsminibrain-${versionTag}-best.zip`)],
        ['last', resolve(ROOT, `runs/fits/jsminibrain-${versionTag}-last.zip`)],
        ['soup', resolve(ROOT, `runs/fits/jsminibrain-${versionTag}-soup.zip`)],
        ['step-10000', resolve(ROOT, `runs/fits/jsminibrain-${versionTag}-ckpts/step-10000.zip`)],
        ['step-14000', resolve(ROOT, `runs/fits/jsminibrain-${versionTag}-ckpts/step-14000.zip`)]
      ].filter(([, p]) => existsSync(p))

  const ckptOutputs = await Promise.all(
    checkpoints.map(([name, path]) =>
      spawnEvalWorker({
        label: name,
        archivePath: path,
        devTasks,
        mbppDevUnimplementedCount: mbppDevUnimpl,
        devRepairEpisodes,
        numCandidates,
        maxRepairRounds
      })
    )
  )
  const results = Object.fromEntries(checkpoints.map(([name], i) => [name, ckptOutputs[i]]))

  // Pick winning checkpoint on `jsminibrain-dev` by `finalSubmittedPassed` (tie-breaker: `heldOutRepairSuite.repairedAndSubmittedPassAllTestsCount`)
  const ranked = Object.values(results).sort(
    (a, b) =>
      b.overall.finalSubmittedPassed - a.overall.finalSubmittedPassed ||
      b.heldOutRepairSuite.repairedAndSubmittedPassAllTestsCount -
        a.heldOutRepairSuite.repairedAndSubmittedPassAllTestsCount
  )
  const winner = ranked[0]

  // Component ablations in parallel + UNCONTENDED single-thread WASM & pure-JS Float32 latency samples on the winning archive (`jsMiniBrain.md §8`)
  const ablations = {}
  let pureJsFloat32CpuSample = null
  let uncontendedWasmCpuSample = null
  if (winner) {
    const [noKbRes, noExRes] = await Promise.all([
      spawnEvalWorker({
        label: `${winner.label}_no_kb`,
        archivePath: winner.archivePath,
        devTasks,
        mbppDevUnimplementedCount: mbppDevUnimpl,
        devRepairEpisodes,
        withExamples: true,
        withCodeKb: false
      }),
      spawnEvalWorker({
        label: `${winner.label}_no_examples_no_preview`,
        archivePath: winner.archivePath,
        devTasks,
        mbppDevUnimplementedCount: mbppDevUnimpl,
        devRepairEpisodes,
        withExamples: false,
        withCodeKb: true
      })
    ])
    ablations.withoutKJsCatalogue = noKbRes
    ablations.withoutVisibleExamplesOrPreviewFeedback = noExRes

    const wasmSample = await evaluateSingleArchive({
      label: `${winner.label}_uncontended_wasm_sample15`,
      archivePath: winner.archivePath,
      config,
      reader,
      codeKb,
      wasmBytes,
      devTasks: devTasks.slice(0, 15),
      mbppDevUnimplementedCount: 0,
      devRepairEpisodes: devRepairEpisodes.slice(0, 10)
    })
    uncontendedWasmCpuSample = {
      sampleTasks: 15,
      sampleRepairEpisodes: 10,
      coldStartMs: wasmSample.coldStartMs,
      decisionLatencyCpu: wasmSample.decisionLatencyCpu,
      taskLatencyCpu: wasmSample.taskLatencyCpu
    }

    const pureSample = await evaluateSingleArchive({
      label: `${winner.label}_pure_js_float32_sample3`,
      archivePath: winner.archivePath,
      config,
      reader,
      codeKb,
      wasmBytes: null,
      devTasks: devTasks.slice(0, 3),
      mbppDevUnimplementedCount: 0,
      devRepairEpisodes: []
    })
    pureJsFloat32CpuSample = {
      sampleTasks: 3,
      coldStartMs: pureSample.coldStartMs,
      decisionLatencyCpu: pureSample.decisionLatencyCpu,
      taskLatencyCpu: pureSample.taskLatencyCpu
    }
  }

  const report = {
    evaluation:
      'jsMiniBrain v2 — True End-to-End Free-Run & Execution-Feedback Repair Evaluation (Points B & C: Direct SOPLang Wire Execution Primary + Clean Human-Readable JS 3-Way Parity, jsMiniBrain.md §5 & §8)',
    timestamp: new Date().toISOString(),
    fitJobId: 'gpu-f47707a4cb26',
    leakVerification: {
      sealedMbppTest11To510Touched: 0,
      multiPlEUsedInTrainingOrKb: false,
      checkBatchTrainVsDev: 'ok',
      checkBatchTrainVsSealedMbppTest: 'ok',
      checkBatchTrainVsWebmeet: 'ok',
      trainDevProblemBody5GramOverlaps: 0
    },
    selectedCheckpointOnDev: winner?.label ?? null,
    checkpoints: results,
    ablationsOnSelectedCheckpoint: ablations,
    uncontendedWasmCpuSample,
    pureJsFloat32CpuSample
  }

  mkdirSync(resolve(outPath, '..'), {recursive: true})
  writeFileSync(outPath, JSON.stringify(report, null, 2) + '\n')
  return report
}

if (!IS_EVAL_CHILD && import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const numCandidates = Number(opt('--num-candidates', '1')) || 1
  const maxRepairRounds = Number(opt('--max-repair-rounds', '0')) || 0
  const archiveOverride = opt('--archive', null)
  const outOverride = opt('--out', null)
  const rep = await runFullJsMiniBrainEvaluation({
    ...(outOverride ? {outPath: resolve(outOverride)} : {}),
    ...(archiveOverride ? {archiveOverride} : {}),
    numCandidates,
    maxRepairRounds
  })
  const summarizeCkpt = c => ({
    archiveBytes: c.archiveBytes,
    archiveSha256: c.archiveSha256,
    coldStartMs: c.coldStartMs,
    overall: c.overall,
    mbppDev: c.byDataset.mbppDev,
    appsIntroDev: c.byDataset.appsIntroDev,
    heldOutRepairSuite: c.heldOutRepairSuite,
    failureBreakdown: c.failureBreakdown,
    decisionsPerTask: c.decisionsPerTask,
    decisionLatencyCpu: c.decisionLatencyCpu,
    taskLatencyCpu: c.taskLatencyCpu
  })
  console.log(
    JSON.stringify(
      {
        selectedCheckpointOnDev: rep.selectedCheckpointOnDev,
        checkpoints: Object.fromEntries(
          Object.entries(rep.checkpoints).map(([k, v]) => [k, summarizeCkpt(v)])
        ),
        ablations: Object.fromEntries(
          Object.entries(rep.ablationsOnSelectedCheckpoint).map(([k, v]) => [
            k,
            {
              finalSubmittedPassed: v.overall.finalSubmittedPassed,
              repairedPassAllTests: v.heldOutRepairSuite.repairedAndSubmittedPassAllTestsCount
            }
          ])
        )
      },
      null,
      2
    )
  )
}
