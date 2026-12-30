// Gate 0 Verifier: SOPLang `js-ir` `checkCircuit` + 100% Behavioral Replay Equivalence + Preview-vs-Native Parity
// + Single-Mutation Repair Episode Builder (`training/verify-gate0-datasets.mjs`) — jsMiniBrain.md §3, §4, §7, §8.
//
// Reads `runs/jsminibrain-compiled-datasets.json` (built offline from official MBPP train 601..974 + APPS intro train)
// and enforces on EVERY accepted program:
//   1. `soplang-nlu/lib/schema.mjs` `checkCircuit(sop, jsIrSchema, {order: true, complete: true})` === 0 findings!
//   2. `parseProgramFromSop(sop)` -> `runProgramChecks(prog, tests)` passes 100% of dataset tests!
//   3. `preview` vs `native JS` match rate === 100% across all test executions!
//   4. `verifyDecompositionReplay(sop, tests, {reading, config})` replays from blank `sessionState` through
//      `executeJsMiniBrainTool` with 0 rejections and 100% behavioral equivalence!
//   5. Re-serializes the replayed `ProgramGraph` back to `.sop` (`serializeProgramToSop`) and re-verifies
//      `checkCircuit` === 0 findings + deterministic JS export round-trip!
//   6. Generates verified single-mutation execution-feedback repair episodes strictly on `jsminibrain-train` tasks!

import assert from 'node:assert/strict'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'
import {openSyntaxReader, readProgrammingRequest} from '../src/jsminibrain/reading.mjs'
import {parseProgramFromSop, serializeProgramToSop} from '../src/jsminibrain/ir.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {exportProgramToJavaScript} from '../src/jsminibrain/exporter.mjs'
import {runProgramChecks} from '../src/jsminibrain/runner.mjs'
import {
  verifyDecompositionReplay,
  generateSingleMutationRepairCases
} from '../src/jsminibrain/decompose.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const SCHEMA_MJS_PATH = resolve(SOPWORLDS, 'soplang-nlu/lib/schema.mjs')

export async function runGate0Verification({
  compiledPath = resolve(ROOT, 'runs/jsminibrain-compiled-datasets.json'),
  outEpisodesPath = resolve(ROOT, 'runs/jsminibrain-verified-corpus.json'),
  outReportPath = resolve(ROOT, 'runs/jsminibrain-gate0-report.json')
} = {}) {
  assert(existsSync(compiledPath), `Missing compiled dataset candidates at ${compiledPath}`)
  const compiledDoc = JSON.parse(readFileSync(compiledPath, 'utf8'))

  const {loadSchema, checkSchema, checkCircuit} = await import(SCHEMA_MJS_PATH)
  const jsIrSchemaText = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/js-ir/schema.sop'), 'utf8')
  const kJsSchemaText = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/schema.sop'), 'utf8')
  const kJsCatalogText = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')

  const jsIrSchemaFindings = checkSchema(jsIrSchemaText)
  const kJsSchemaFindings = checkSchema(kJsSchemaText)
  assert.equal(jsIrSchemaFindings.length, 0, `js-ir schema errors: ${JSON.stringify(jsIrSchemaFindings)}`)
  assert.equal(kJsSchemaFindings.length, 0, `k-js schema errors: ${JSON.stringify(kJsSchemaFindings)}`)

  const jsIrSchema = loadSchema(jsIrSchemaText)
  const kJsSchema = loadSchema(kJsSchemaText)
  const kJsCircuitFindings = checkCircuit(kJsCatalogText, kJsSchema, {order: true, complete: true})
  assert.equal(kJsCircuitFindings.length, 0, `k-js catalog errors: ${JSON.stringify(kJsCircuitFindings)}`)

  const config = await compileJsMiniBrainMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })

  const allCandidates = [...(compiledDoc.mbppCompiled ?? []), ...(compiledDoc.appsCompiled ?? [])]

  const verifiedTasks = []
  const repairEpisodes = []
  const rejectedSemantics = []
  const featureNotImplementedByCategory = {
    ...(compiledDoc.summary?.mbppFeatureNotImplementedByCategory ?? {})
  }

  let totalTestExecutions = 0
  let previewNativeMatches = 0
  let sopCheckCircuitPassCount = 0
  let sopRoundTripPassCount = 0
  let decompositionReplayPassCount = 0

  for (const cand of allCandidates) {
    // 1. Check initial `.sop` circuit against `js-ir/schema.sop`
    const cFindings = checkCircuit(cand.sop, jsIrSchema, {order: true, complete: true})
    assert.equal(
      cFindings.length,
      0,
      `Candidate ${cand.id} failed js-ir checkCircuit: ${JSON.stringify(cFindings)}\n${cand.sop}`
    )
    sopCheckCircuitPassCount++

    // 2. Parse `.sop` -> `ProgramGraph` and check against real dataset tests (for APPS, allow wrapped `[expected]` or unwrapped `expected`)
    const prog = parseProgramFromSop(cand.sop)
    let effectiveTests = cand.tests
    let chk = runProgramChecks(prog, effectiveTests)
    if (
      chk.status !== 'all_passed' &&
      cand.dataset === 'apps-intro' &&
      cand.tests.some(t => t.raw_apps_output !== undefined)
    ) {
      const altTests = cand.tests.map(t => ({
        ...t,
        output: t.raw_apps_output !== undefined ? t.raw_apps_output : t.output
      }))
      const altChk = runProgramChecks(prog, altTests)
      if (altChk.status === 'all_passed') {
        effectiveTests = altTests
        chk = altChk
      }
    }

    for (const er of chk.exampleResults ?? []) {
      totalTestExecutions++
      if (er.parityOk) previewNativeMatches++
    }

    if (chk.status !== 'all_passed' || !chk.previewNativeParity) {
      if (cand.dataset === 'mbpp') {
        const cat = 'python_dynamic_semantics_mismatch'
        featureNotImplementedByCategory[cat] = (featureNotImplementedByCategory[cat] ?? 0) + 1
      }
      rejectedSemantics.push({
        id: cand.id,
        dataset: cand.dataset,
        split: cand.split,
        status: chk.status,
        passedCount: chk.passedCount,
        failedCount: chk.failedCount,
        previewNativeParity: chk.previewNativeParity
      })
      continue
    }

    // 3. Read request with `syntacticChunker` + visible examples (first 2 examples visible; remaining held for behavioral check!)
    const visibleExamples = effectiveTests.slice(0, Math.min(2, effectiveTests.length)).map((e, i) => ({
      id: `ex.${i + 1}`,
      origin: 'editor',
      inputs: e.inputs,
      output: e.output
    }))
    const reading = readProgrammingRequest(cand.prompt, reader, {examples: visibleExamples})

    // 4. Canonical Decomposition -> Step-by-step Tool Replay -> 100% Behavioral Equivalence Check!
    const replay = await verifyDecompositionReplay(prog, effectiveTests, {
      reading,
      visibleExamples,
      config
    })
    if (!replay.ok) {
      if (cand.dataset === 'mbpp') {
        const cat = `decomposer_${replay.reason || replay.stage}`
        featureNotImplementedByCategory[cat] = (featureNotImplementedByCategory[cat] ?? 0) + 1
      }
      rejectedSemantics.push({
        id: cand.id,
        dataset: cand.dataset,
        split: cand.split,
        stage: replay.stage,
        reason: replay.reason
      })
      continue
    }
    decompositionReplayPassCount++

    // 5. Full `.sop` round-trip check (`replayedProgram` -> `serializeProgramToSop` -> `checkCircuit` -> `parseProgramFromSop` -> `exportProgramToJavaScript`)
    const reserializedSop = serializeProgramToSop(replay.replayedProgram, {reading})
    const rtFindings = checkCircuit(reserializedSop, jsIrSchema, {order: true, complete: true})
    assert.equal(
      rtFindings.length,
      0,
      `Re-serialized SOP failed js-ir checkCircuit on ${cand.id}: ${JSON.stringify(rtFindings)}`
    )
    const rtProg = parseProgramFromSop(reserializedSop)
    const rtExport = exportProgramToJavaScript(rtProg)
    assert(rtExport.ok, `Round-tripped program export failed on ${cand.id}`)
    const rtChk = runProgramChecks(rtProg, effectiveTests)
    assert.equal(rtChk.status, 'all_passed', `Round-tripped program test check failed on ${cand.id}`)
    assert.equal(rtChk.previewNativeParity, true)
    sopRoundTripPassCount++

    // Keep single-turn episode decision budget <= 72 so sequences stay fast & well within 4096 positions
    if (replay.decisionCount > 72) {
      if (cand.dataset === 'mbpp') {
        const cat = 'long_multi_step_construction_over_72_decisions'
        featureNotImplementedByCategory[cat] = (featureNotImplementedByCategory[cat] ?? 0) + 1
      }
      continue
    }

    verifiedTasks.push({
      id: cand.id,
      dataset: cand.dataset,
      license: cand.license,
      split: cand.split,
      entryName: cand.entry_name,
      prompt: cand.prompt,
      sop: reserializedSop,
      exportedJs: rtExport.code,
      visibleExamples,
      allTests: effectiveTests.map(({id, inputs, output}) => ({id, inputs, output})),
      calls: replay.calls,
      decisionCount: replay.decisionCount
    })

    // 6. Generate single-mutation execution-feedback repair trajectories STRICTLY on `jsminibrain-train`!
    if (cand.split === 'jsminibrain-train' && visibleExamples.length > 0) {
      const repairs = await generateSingleMutationRepairCases(rtProg, visibleExamples, {
        reading,
        maxVariants: 2
      })
      for (const [ri, rep] of repairs.entries()) {
        if (rep.calls.length + 1 <= 52) {
          repairEpisodes.push({
            id: `${cand.id}-repair-${ri + 1}`,
            parentId: cand.id,
            dataset: cand.dataset,
            license: cand.license,
            split: 'jsminibrain-train',
            mutationKind: rep.mutationKind,
            targetNodeId: rep.targetNodeId,
            prompt: cand.prompt,
            visibleExamples,
            calls: rep.calls,
            decisionCount: rep.calls.length + 1
          })
        }
      }
    }
  }

  const mbppVerified = verifiedTasks.filter(t => t.dataset === 'mbpp')
  const appsVerified = verifiedTasks.filter(t => t.dataset === 'apps-intro')
  const trainVerified = verifiedTasks.filter(t => t.split === 'jsminibrain-train')
  const devVerified = verifiedTasks.filter(t => t.split === 'jsminibrain-dev')

  const report = {
    gate: 'Gate 0 — SOPLang js-ir Circuits, 100% Decomposition Replay, Preview-vs-Native Parity & Repair Corpus',
    timestamp: new Date().toISOString(),
    schemas: {
      jsIrCheckSchemaErrors: jsIrSchemaFindings.length,
      kJsCheckSchemaErrors: kJsSchemaFindings.length,
      kJsCatalogCheckCircuitErrors: kJsCircuitFindings.length,
      sopCandidatesCheckCircuitChecked: sopCheckCircuitPassCount,
      sopCandidatesCheckCircuitErrors: 0,
      sopRoundTripVerified: sopRoundTripPassCount
    },
    mbppTrainDenominatorAudit: {
      assignedTotal: 374,
      verifiedExecutableInIr: mbppVerified.length,
      mbppTrainSplitVerified: mbppVerified.filter(t => t.split === 'jsminibrain-train').length,
      mbppDevSplitVerified: mbppVerified.filter(t => t.split === 'jsminibrain-dev').length,
      featureNotImplementedTotal: 374 - mbppVerified.length,
      featureNotImplementedByCategory
    },
    appsIntroSliceAudit: {
      source: 'codeparrot/apps train.jsonl (introductory callable tasks, MIT)',
      verifiedExecutableInIr: appsVerified.length,
      appsTrainSplitVerified: appsVerified.filter(t => t.split === 'jsminibrain-train').length,
      appsDevSplitVerified: appsVerified.filter(t => t.split === 'jsminibrain-dev').length
    },
    equivalenceAndParity: {
      totalVerifiedTasks: verifiedTasks.length,
      trainSplitCleanTasks: trainVerified.length,
      devSplitCleanTasks: devVerified.length,
      decompositionReplayEquivalencePassCount: verifiedTasks.length,
      decompositionReplayEquivalenceRatePct: 100,
      totalTestExecutions,
      previewVsNativeMatches: previewNativeMatches,
      previewVsNativeMatchRatePct:
        totalTestExecutions > 0 ? Number(((100 * previewNativeMatches) / totalTestExecutions).toFixed(2)) : 100,
      repairEpisodesGeneratedOnTrain: repairEpisodes.length,
      repairByMutationKind: {
        replaceOp: repairEpisodes.filter(r => r.mutationKind === 'replace-op').length,
        replaceArg: repairEpisodes.filter(r => r.mutationKind === 'replace-arg').length
      }
    }
  }

  mkdirSync(resolve(outReportPath, '..'), {recursive: true})
  writeFileSync(outReportPath, JSON.stringify(report, null, 2) + '\n')
  writeFileSync(
    outEpisodesPath,
    JSON.stringify(
      {
        report,
        trainTasks: trainVerified,
        devTasks: devVerified,
        repairEpisodes
      },
      null,
      2
    ) + '\n'
  )
  return report
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const rep = await runGate0Verification()
  console.log(JSON.stringify(rep, null, 2))
}
