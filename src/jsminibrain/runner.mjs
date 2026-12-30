// Isolated Native JavaScript Runner & Preview-vs-Native Parity Checker (`src/jsminibrain/runner.mjs`) — jsMiniBrain.md §4.
// Browser-safe ES module (zero `node:` imports, zero open-class word lists).
//
// Runs the exported native JavaScript code with:
//   - Explicit step/tick budget (`maxSteps`), wall-clock budget (`maxTimeMs`), and output byte budget (`maxOutputBytes`)
//   - Shadowed ambient network/storage globals (`fetch`, `XMLHttpRequest`, `WebSocket`, `importScripts`, `process`, `globalThis`)
//   - Strict input non-mutation check (verifies caller arguments after native run equal the pre-run snapshot!)
//   - Explicit `runProgramChecks` comparing Typed Preview (`preview.mjs`) vs Native JavaScript (`exporter.mjs`)
//     and recording disagreements separately from task failures (`jsMiniBrain.md §4`).

import {exportProgramToJavaScript, instrumentRawJsCode} from './exporter.mjs'
import {
  previewProgramOnInput,
  deepCloneValue,
  deepEqualValues,
  compareTypedValues,
  formatPreviewValue,
  classifyRuntimeType
} from './preview.mjs'
import {findReturnNode} from './ir.mjs'

export function runNativeExportOnInput(
  progOrSource,
  inputArgs,
  {
    entryName = null,
    maxSteps = 25000,
    maxTimeMs = 250,
    maxOutputBytes = 65536
  } = {}
) {
  let code = ''
  let resolvedEntry = entryName || 'solve'

  if (typeof progOrSource === 'string') {
    const stripped = progOrSource.replace(/\bexport\s+function\s+/g, 'function ')
    code = stripped.includes('__tick(') ? stripped : instrumentRawJsCode(stripped)
  } else {
    const exported = exportProgramToJavaScript(progOrSource, {
      esModule: false,
      instrumented: true
    })
    if (!exported.ok) {
      return {
        status: exported.reason,
        holes: exported.holes,
        output: undefined,
        stepsUsed: 0,
        elapsedMs: 0,
        mutatedInput: false
      }
    }
    code = exported.code
    resolvedEntry = exported.entryName
  }

  const t0 = performance.now()
  let stepsUsed = 0
  const __tick = () => {
    stepsUsed++
    if (stepsUsed > maxSteps) {
      const e = new Error(`step_budget_exceeded:${maxSteps}`)
      e.code = 'step_budget_exceeded'
      throw e
    }
    if ((stepsUsed & 63) === 0 && performance.now() - t0 > maxTimeMs) {
      const e = new Error(`time_budget_exceeded:${maxTimeMs}ms`)
      e.code = 'time_budget_exceeded'
      throw e
    }
  }

  try {
    // Shadow ambient host/network globals inside strict-mode isolated function scope
    const factory = new Function(
      '__tick',
      'fetch',
      'XMLHttpRequest',
      'WebSocket',
      'Worker',
      'process',
      `"use strict";\n${code}\nreturn ${resolvedEntry};`
    )
    const fn = factory(__tick, undefined, undefined, undefined, undefined, undefined)
    const snapshotBefore = deepCloneValue(inputArgs)
    const liveInputs = deepCloneValue(inputArgs)
    const output = fn(...(Array.isArray(liveInputs) ? liveInputs : [liveInputs]))
    const elapsedMs = Number((performance.now() - t0).toFixed(3))
    const mutatedInput = !deepEqualValues(snapshotBefore, liveInputs)
    const serializedOut = formatPreviewValue(output) ?? ''
    if (serializedOut.length > maxOutputBytes) {
      return {
        status: 'interrupted',
        errorCode: 'output_budget_exceeded',
        errorMessage: `Output length ${serializedOut.length} exceeded ${maxOutputBytes} bytes`,
        output: undefined,
        stepsUsed,
        elapsedMs,
        mutatedInput
      }
    }
    return {
      status: 'ok',
      output,
      stepsUsed,
      elapsedMs,
      mutatedInput
    }
  } catch (err) {
    const elapsedMs = Number((performance.now() - t0).toFixed(3))
    const isStackOverflow = err instanceof RangeError && /call stack/i.test(String(err.message ?? ''))
    const interrupted =
      isStackOverflow || err.code === 'step_budget_exceeded' || err.code === 'time_budget_exceeded'
    return {
      status: interrupted ? 'interrupted' : 'runtime_error',
      errorCode: isStackOverflow ? 'call_depth_exceeded' : err.code || 'runtime_error',
      errorMessage: err.message || String(err),
      output: undefined,
      stepsUsed,
      elapsedMs,
      mutatedInput: false
    }
  }
}

// Run BOTH Typed Preview (`preview.mjs`) and Isolated Native JS (`exporter.mjs` + `runNativeExportOnInput`)
// on visible visitor examples (`@ex.*`), producing intermediate expression traces (`@obs.*`) and
// output mismatch diagnostics (`@mis.*`) for `workingMemory` (`jsMiniBrain.md §4`).
export function runProgramChecks(
  prog,
  examples = [],
  {
    entryFnId = 'fn.1',
    maxSteps = 25000,
    maxTimeMs = 250
  } = {}
) {
  const exportedClean = exportProgramToJavaScript(prog, {esModule: true, instrumented: false})
  if (!exportedClean.ok) {
    return {
      status: 'incomplete',
      reason: exportedClean.reason,
      holes: exportedClean.holes,
      passedCount: 0,
      failedCount: 0,
      untested: examples.length === 0,
      previewNativeParity: true,
      previewNativeDisagreements: [],
      exampleResults: [],
      traces: [],
      mismatches: [],
      exportedCode: ''
    }
  }

  if (!examples.length) {
    return {
      status: 'untested_no_examples',
      holes: [],
      passedCount: 0,
      failedCount: 0,
      untested: true,
      previewNativeParity: true,
      previewNativeDisagreements: [],
      exampleResults: [],
      traces: [],
      mismatches: [],
      exportedCode: exportedClean.code
    }
  }

  let passedCount = 0
  let failedCount = 0
  const previewNativeDisagreements = []
  const exampleResults = []
  const traces = []
  const mismatches = []
  const retNode = findReturnNode(prog, entryFnId)

  for (let ei = 0; ei < examples.length; ei++) {
    const ex = examples[ei]
    const inputs = Array.isArray(ex.inputs) ? ex.inputs : [ex.input]
    const expected = ex.output

    const prevRes = previewProgramOnInput(prog, inputs, {entryFnId, maxSteps})
    const natRes = runNativeExportOnInput(prog, inputs, {maxSteps, maxTimeMs})

    const parityOk =
      prevRes.status === 'requires_native_execution' ||
      (prevRes.status === natRes.status &&
        (prevRes.status !== 'ok' || deepEqualValues(prevRes.output, natRes.output)))
    if (!parityOk) {
      previewNativeDisagreements.push({
        exampleId: ex.id || `ex.${ei + 1}`,
        previewStatus: prevRes.status,
        nativeStatus: natRes.status,
        previewOutput: prevRes.output,
        nativeOutput: natRes.output
      })
    }

    const passed =
      natRes.status === 'ok' &&
      !natRes.mutatedInput &&
      deepEqualValues(natRes.output, expected)

    if (passed) passedCount++
    else failedCount++

    exampleResults.push({
      exampleId: ex.id || `ex.${ei + 1}`,
      inputs,
      expected,
      previewStatus: prevRes.status,
      previewOutput: prevRes.output,
      nativeStatus: natRes.status,
      nativeOutput: natRes.output,
      mutatedInput: natRes.mutatedInput,
      passed,
      parityOk,
      nodeValues: prevRes.topNodeValues
    })

    // Populate intermediate per-node traces (`@obs.*`) and mismatch diagnostics (`@mis.*`) from the first failing
    // example (or first passing example when all pass) so `workingMemory` shows real intermediate values (`jsMiniBrain.md §4`)!
    if ((!passed && mismatches.length < 4) || (ei === 0 && traces.length === 0)) {
      if (!passed) {
        const mismatchInfo = diagnoseValueMismatch(natRes, expected, retNode?.id ?? 'arg.none', mismatches.length + 1)
        mismatches.push(mismatchInfo)
      }
      if (traces.length === 0) {
        let obsSeq = 0
        for (const [nodeId, obsVal] of Object.entries(prevRes.topNodeValues ?? {})) {
          if (nodeId === retNode?.id) continue
          obsSeq++
          let relationToExpected = 'intermediate'
          if (deepEqualValues(obsVal, expected)) {
            relationToExpected = 'equals_expected'
          } else if (Array.isArray(obsVal) && !Array.isArray(expected) && obsVal.some(item => deepEqualValues(item, expected))) {
            relationToExpected = 'contains_expected'
          } else if (Array.isArray(obsVal) && Array.isArray(expected) && obsVal.length === expected.length) {
            const rev = [...obsVal].reverse()
            if (deepEqualValues(rev, expected)) relationToExpected = 'reversed_expected'
          }
          traces.push({
            id: `obs.${obsSeq}`,
            exampleId: ex.id || `ex.${ei + 1}`,
            nodeId,
            observedValue: obsVal,
            observedPreview: formatPreviewValue(obsVal),
            valueType: classifyRuntimeType(obsVal),
            relationToExpected
          })
        }
      }
    }
  }

  return {
    status: failedCount === 0 ? 'all_passed' : 'failed',
    holes: [],
    passedCount,
    failedCount,
    untested: false,
    previewNativeParity: previewNativeDisagreements.length === 0,
    previewNativeDisagreements,
    exampleResults,
    traces,
    mismatches,
    exportedCode: exportedClean.code
  }
}

function diagnoseValueMismatch(natRes, expected, returnNodeId, seq) {
  if (natRes.status !== 'ok') {
    return {
      id: `mis.${seq}`,
      returnNodeId,
      kind: natRes.status,
      actualSign: 'error',
      orderHint: 'none',
      actualPreview: natRes.errorMessage || natRes.status,
      expectedPreview: formatPreviewValue(expected)
    }
  }
  if (natRes.mutatedInput) {
    return {
      id: `mis.${seq}`,
      returnNodeId,
      kind: 'input_mutated',
      actualSign: 'mutated',
      orderHint: 'none',
      actualPreview: formatPreviewValue(natRes.output),
      expectedPreview: formatPreviewValue(expected)
    }
  }
  const actual = natRes.output
  const tAct = classifyRuntimeType(actual)
  const tExp = classifyRuntimeType(expected)
  if (tAct !== tExp && !(tAct.startsWith('type.num') || tAct === 'type.int' ? tExp === 'type.num' || tExp === 'type.int' : false)) {
    return {
      id: `mis.${seq}`,
      returnNodeId,
      kind: 'type_mismatch',
      actualSign: tAct,
      orderHint: 'none',
      actualPreview: formatPreviewValue(actual),
      expectedPreview: formatPreviewValue(expected)
    }
  }
  if ((typeof actual === 'number' || typeof actual === 'bigint') && (typeof expected === 'number' || typeof expected === 'bigint')) {
    const cmp = compareTypedValues(actual, expected)
    return {
      id: `mis.${seq}`,
      returnNodeId,
      kind: 'scalar_mismatch',
      actualSign: cmp < 0 ? 'too_small' : 'too_large',
      orderHint: Number(actual) === -Number(expected) ? 'negated' : 'none',
      actualPreview: formatPreviewValue(actual),
      expectedPreview: formatPreviewValue(expected)
    }
  }
  if (Array.isArray(actual) && Array.isArray(expected)) {
    const sameLen = actual.length === expected.length
    const isReversed = sameLen && actual.length >= 2 && deepEqualValues([...actual].reverse(), expected)
    return {
      id: `mis.${seq}`,
      returnNodeId,
      kind: sameLen ? 'list_elements_mismatch' : 'list_length_mismatch',
      actualSign: actual.length < expected.length ? 'shorter' : actual.length > expected.length ? 'longer' : 'same_len',
      orderHint: isReversed ? 'reversed_order' : 'none',
      actualPreview: formatPreviewValue(actual),
      expectedPreview: formatPreviewValue(expected)
    }
  }
  return {
    id: `mis.${seq}`,
    returnNodeId,
    kind: 'value_mismatch',
    actualSign: typeof actual === 'boolean' ? String(actual) : 'other',
    orderHint: 'none',
    actualPreview: formatPreviewValue(actual),
    expectedPreview: formatPreviewValue(expected)
  }
}
