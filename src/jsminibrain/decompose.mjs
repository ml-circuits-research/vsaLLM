// Canonical Program Graph Decomposer, Replay Equivalence Verifier & Single-Mutation Repair Generator
// (`src/jsminibrain/decompose.mjs`) — jsMiniBrain.md §1, §3, §4, §7.
// Browser-safe ES module (zero `node:` imports, zero open-class word lists).
//
// 1. `decomposeProgramGraphToCalls(prog, {reading, includeCheckAndSubmit})`:
//    Deterministically decomposes ANY verified `ProgramGraph` (or parsed SOPLang `js-ir` `.sop` circuit!)
//    into its canonical sequence of typed `jsMiniBrain` tool calls (`tool.js-fn-def`, `tool.js-param-add`,
//    `tool.js-literal-add`, `tool.js-node-add`, `tool.js-bind-arg`, `tool.js-run-checks`, `tool.js-submit`).
// 2. `verifyDecompositionReplay(prog, examples, {reading})`:
//    Replays the canonical edit sequence step-by-step through `executeJsMiniBrainTool` from a blank
//    `sessionState` and verifies 100% behavioral equivalence (`preview` + `native JS` vs reference outputs).
// 3. `generateSingleMutationRepairCases(prog, examples, {reading})`:
//    Produces single-mutation repair trajectories (spoiling 1 operator, sort order, comparison, rank, or
//    filter polarity on a passing training program, executing `tool.js-run-checks` so `workingMemory`
//    captures the REAL intermediate & output mismatch wires, and labelling the exact repair tool + re-check + submit!).

import {
  JS_CONST_DEFS,
  JS_CONST_BY_ID,
  parseProgramFromSop
} from './ir.mjs'
import {deepEqualValues} from './preview.mjs'
import {runProgramChecks, runNativeExportOnInput} from './runner.mjs'
import {
  createEmptyJsSessionState,
  buildJsMiniBrainWorkingMemory,
  encodeTurnStateForDecision,
  executeJsMiniBrainTool,
  appendJsStepResultWires
} from './loop.mjs'

// Map exact primitive JS values to `const.*` structural handles when available.
export function findConstPrimitiveHandle(val) {
  for (const c of JS_CONST_DEFS) {
    if (typeof val === 'number' && typeof c.value === 'number' && Object.is(val, c.value)) return c.id
    if (typeof val === 'boolean' && c.value === val) return c.id
    if (val === null && c.value === null) return c.id
    if (typeof val === 'string' && c.value === val) return c.id
    if (Array.isArray(val) && val.length === 0 && c.id === 'const.empty_list') return c.id
    if (
      val &&
      typeof val === 'object' &&
      !Array.isArray(val) &&
      Object.keys(val).length === 0 &&
      c.id === 'const.empty_rec'
    ) {
      return c.id
    }
  }
  return null
}

// Construct an arbitrary integer literal strictly from structural primitive constants (`const.0`, `const.1`, `const.2`, `const.10`, `const.neg1`)
// via balanced decimal/binary arithmetic when the request text itself did not write that literal in a `code.span`!
function emitConstructedNumberNodes(numVal, fnId, nextNodeIdFn, outCalls, memoByNum) {
  const prim = findConstPrimitiveHandle(numVal)
  if (prim) return prim
  if (memoByNum.has(numVal)) return memoByNum.get(numVal)

  if (Number.isInteger(numVal) && Math.abs(numVal) <= 1_000_000_000) {
    if (numVal < 0) {
      const posH = emitConstructedNumberNodes(-numVal, fnId, nextNodeIdFn, outCalls, memoByNum)
      const nid = nextNodeIdFn()
      outCalls.push({type: 'tool.js-node-add', args: {fn: fnId, op: 'op.arith_neg', a: posH, b: 'arg.none', c: 'arg.none'}})
      memoByNum.set(numVal, nid)
      return nid
    }
    if (numVal < 10) {
      // Binary decomposition: `2 * q + r` (`<= 4` steps for `3..9`)
      const q = Math.floor(numVal / 2)
      const r = numVal % 2
      const qH = emitConstructedNumberNodes(q, fnId, nextNodeIdFn, outCalls, memoByNum)
      const mulId = nextNodeIdFn()
      outCalls.push({type: 'tool.js-node-add', args: {fn: fnId, op: 'op.arith_mul', a: qH, b: 'const.2', c: 'arg.none'}})
      if (r === 0) {
        memoByNum.set(numVal, mulId)
        return mulId
      }
      const addId = nextNodeIdFn()
      outCalls.push({type: 'tool.js-node-add', args: {fn: fnId, op: 'op.arith_add', a: mulId, b: 'const.1', c: 'arg.none'}})
      memoByNum.set(numVal, addId)
      return addId
    }
    // Base-10 decomposition: `10 * q + r`
    const q = Math.floor(numVal / 10)
    const r = numVal % 10
    const qH = emitConstructedNumberNodes(q, fnId, nextNodeIdFn, outCalls, memoByNum)
    const mulId = nextNodeIdFn()
    outCalls.push({type: 'tool.js-node-add', args: {fn: fnId, op: 'op.arith_mul', a: qH, b: 'const.10', c: 'arg.none'}})
    if (r === 0) {
      memoByNum.set(numVal, mulId)
      return mulId
    }
    const rH = emitConstructedNumberNodes(r, fnId, nextNodeIdFn, outCalls, memoByNum)
    const addId = nextNodeIdFn()
    outCalls.push({type: 'tool.js-node-add', args: {fn: fnId, op: 'op.arith_add', a: mulId, b: rH, c: 'arg.none'}})
    memoByNum.set(numVal, addId)
    return addId
  }
  return null
}

// Construct a short ASCII string literal from character codes (`op.from_char_code` + `op.combine_concat`) when absent from `reading.codeSpans`.
function emitConstructedStringNodes(strVal, fnId, nextNodeIdFn, outCalls, memoByNum, memoByStr) {
  const prim = findConstPrimitiveHandle(strVal)
  if (prim) return prim
  if (memoByStr.has(strVal)) return memoByStr.get(strVal)
  const chars = [...String(strVal)]
  if (chars.length === 0) return 'const.empty_str'
  if (chars.length > 16) return null
  const charHandles = []
  for (const ch of chars) {
    const cPrim = findConstPrimitiveHandle(ch)
    if (cPrim) {
      charHandles.push(cPrim)
      continue
    }
    if (memoByStr.has(ch)) {
      charHandles.push(memoByStr.get(ch))
      continue
    }
    const cp = ch.codePointAt(0)
    const cpH = emitConstructedNumberNodes(cp, fnId, nextNodeIdFn, outCalls, memoByNum)
    if (!cpH) return null
    const chNode = nextNodeIdFn()
    outCalls.push({type: 'tool.js-node-add', args: {fn: fnId, op: 'op.from_char_code', a: cpH, b: 'arg.none', c: 'arg.none'}})
    memoByStr.set(ch, chNode)
    charHandles.push(chNode)
  }
  let acc = charHandles[0]
  for (let i = 1; i < charHandles.length; i++) {
    const catNode = nextNodeIdFn()
    outCalls.push({type: 'tool.js-node-add', args: {fn: fnId, op: 'op.combine_concat', a: acc, b: charHandles[i], c: 'arg.none'}})
    acc = catNode
  }
  memoByStr.set(strVal, acc)
  return acc
}

// Deterministically decompose a `ProgramGraph` (or `js-ir` `.sop` text) into executable `jsMiniBrain` calls!
export function decomposeProgramGraphToCalls(
  progOrSop,
  {
    reading = null,
    includeCheckAndSubmit = true,
    hasVisibleExamples = true
  } = {}
) {
  const prog = typeof progOrSop === 'string' ? parseProgramFromSop(progOrSop) : progOrSop
  if (!prog.functions?.length) return {ok: false, reason: 'no_functions', calls: []}
  if ((prog.nodes ?? []).some(n => !n.deleted && n.isNative)) {
    return {ok: false, reason: 'contains_native_node', calls: []}
  }

  const calls = []
  const fnRemap = new Map()
  const paramRemap = new Map()
  const litRemap = new Map()
  const nodeRemap = new Map()

  let simFnSeq = 1
  let simVarSeq = 1
  let simLitSeq = 1
  let simNodeSeq = 1
  const nextNodeIdFn = () => `node.${simNodeSeq++}`

  // 1. Declare all functions up front (`tool.js-fn-def`) so mutual recursion & helper references are in scope!
  for (const fn of prog.functions) {
    const newFnId = `fn.${simFnSeq++}`
    fnRemap.set(fn.id, newFnId)
    calls.push({
      type: 'tool.js-fn-def',
      args: {
        kind: fn.kind || 'fnkind.entry',
        returnType: fn.returnType || 'type.any'
      }
    })
  }

  // 2. Declare parameters per function in index order (`tool.js-param-add`)
  for (const fn of prog.functions) {
    const newFnId = fnRemap.get(fn.id)
    const fParams = (prog.params ?? []).filter(p => p.fnId === fn.id).sort((a, b) => a.index - b.index)
    for (const p of fParams) {
      const newVarId = `var.${simVarSeq++}`
      paramRemap.set(p.id, newVarId)
      const hintSpan =
        reading?.specInputs?.[p.index]?.id ?? 'arg.none'
      calls.push({
        type: 'tool.js-param-add',
        args: {
          fn: newFnId,
          ptype: p.ptype || 'type.any',
          hint: hintSpan
        }
      })
    }
  }

  // Index any `code.span` literals available in `reading` by value so `tool.js-literal-add` or `@code.*` binds directly!
  const readingSpanByValue = []
  for (const sp of reading?.codeSpans ?? []) {
    if (sp.parsedOk) {
      readingSpanByValue.push({spanId: sp.spanId, value: sp.parsedValue})
    }
  }

  // 3. Emit nodes per function in dependency order (`tool.js-literal-add` / `tool.js-node-add`)
  for (const fn of prog.functions) {
    const newFnId = fnRemap.get(fn.id)
    const fnNodes = (prog.nodes ?? []).filter(n => !n.deleted && n.fnId === fn.id)
    const memoByNum = new Map()
    const memoByStr = new Map()

    const resolveOperand = rawH => {
      if (!rawH || rawH === 'arg.none') return {ok: true, handle: 'arg.none'}
      if (JS_CONST_BY_ID.has(rawH)) return {ok: true, handle: rawH}
      if (fnRemap.has(rawH)) return {ok: true, handle: fnRemap.get(rawH)}
      if (paramRemap.has(rawH)) return {ok: true, handle: paramRemap.get(rawH)}
      if (nodeRemap.has(rawH)) return {ok: true, handle: nodeRemap.get(rawH)}
      if (litRemap.has(rawH)) return {ok: true, handle: litRemap.get(rawH)}

      const litObj = prog.literals?.[rawH]
      if (litObj) {
        // a) Structural primitive constant (`0, 1, 2, -1, 10, true, false, null, "", " ", [], {}`)
        const prim = findConstPrimitiveHandle(litObj.value)
        if (prim) return {ok: true, handle: prim}

        // b) Exact `code.span` present in `reading` -> bind via `tool.js-literal-add` into `@lit.K`!
        if (reading?.codeSpans?.some(s => s.spanId === rawH && s.parsedOk)) {
          const newLitId = `lit.${simLitSeq++}`
          calls.push({
            type: 'tool.js-literal-add',
            args: {source: rawH, ptype: litObj.ptype || 'type.any'}
          })
          litRemap.set(rawH, newLitId)
          return {ok: true, handle: newLitId}
        }
        const matchedSpan = readingSpanByValue.find(s => deepEqualValues(s.value, litObj.value))
        if (matchedSpan) {
          const newLitId = `lit.${simLitSeq++}`
          calls.push({
            type: 'tool.js-literal-add',
            args: {source: matchedSpan.spanId, ptype: litObj.ptype || 'type.any'}
          })
          litRemap.set(rawH, newLitId)
          return {ok: true, handle: newLitId}
        }

        // c) Construct integer or short string from smaller primitive units (`jsMiniBrain.md §3`:
        //    "Permit the model to build fresh names and literals from smaller units when the request supplies no suitable reference.")
        if (typeof litObj.value === 'number' && Number.isInteger(litObj.value)) {
          const builtNum = emitConstructedNumberNodes(litObj.value, newFnId, nextNodeIdFn, calls, memoByNum)
          if (builtNum) return {ok: true, handle: builtNum}
        }
        if (typeof litObj.value === 'string') {
          const builtStr = emitConstructedStringNodes(litObj.value, newFnId, nextNodeIdFn, calls, memoByNum, memoByStr)
          if (builtStr) return {ok: true, handle: builtStr}
        }
        return {ok: false, reason: `unconstructible_literal:${rawH}=${JSON.stringify(litObj.value)}`}
      }

      return {ok: false, reason: `unresolved_operand:${rawH}`}
    }

    for (const n of fnNodes) {
      const ra = resolveOperand(n.args.a)
      if (!ra.ok) return {ok: false, reason: ra.reason, calls: []}
      const rb = resolveOperand(n.args.b)
      if (!rb.ok) return {ok: false, reason: rb.reason, calls: []}
      const rc = resolveOperand(n.args.c)
      if (!rc.ok) return {ok: false, reason: rc.reason, calls: []}

      const newNodeId = nextNodeIdFn()
      nodeRemap.set(n.id, newNodeId)
      calls.push({
        type: 'tool.js-node-add',
        args: {
          fn: newFnId,
          op: n.op,
          a: ra.handle,
          b: rb.handle,
          c: rc.handle
        }
      })
    }
  }

  if (includeCheckAndSubmit) {
    const entryFnId = fnRemap.get(prog.functions[0].id) || 'fn.1'
    if (hasVisibleExamples) {
      calls.push({
        type: 'tool.js-run-checks',
        args: {fn: entryFnId}
      })
    }
    calls.push({
      type: 'tool.js-submit',
      args: {fn: entryFnId}
    })
  }

  return {
    ok: true,
    calls,
    nodeRemap,
    fnRemap
  }
}

// Replay decomposed tool calls step-by-step through `executeJsMiniBrainTool` and verify 100% behavioral equivalence!
export async function verifyDecompositionReplay(
  progOrSop,
  allTests = [],
  {
    reading = null,
    visibleExamples = null,
    config = null
  } = {}
) {
  const visEx = visibleExamples ?? allTests.slice(0, Math.min(2, allTests.length))
  const decomp = decomposeProgramGraphToCalls(progOrSop, {
    reading,
    includeCheckAndSubmit: true,
    hasVisibleExamples: visEx.length > 0
  })
  if (!decomp.ok) {
    return {ok: false, stage: 'decompose', reason: decomp.reason}
  }

  let state = createEmptyJsSessionState()
  if (reading) {
    const {registerReadingLiterals} = await import('./ir.mjs')
    state = {
      ...state,
      program: registerReadingLiterals(state.program, reading),
      examples: visEx
    }
  } else {
    state = {...state, examples: visEx}
  }

  const wm = await buildJsMiniBrainWorkingMemory({sessionState: state, reading})
  const encoded = config ? encodeTurnStateForDecision(config, state, reading ?? {wires: [], words: [], pauses: []}, wm) : null

  for (let i = 0; i < decomp.calls.length; i++) {
    const call = decomp.calls[i]
    const knownIds = encoded
      ? new Set(encoded.enc.handles.filter(Boolean))
      : new Set(['arg.none', ...JS_CONST_DEFS.map(c => c.id), ...Object.keys(state.program.literals), ...state.program.functions.map(f => f.id), ...state.program.params.map(p => p.id), ...state.program.nodes.map(n => n.id)])
    const res = await executeJsMiniBrainTool(call, {
      stepNumber: i + 1,
      sessionState: state,
      reading,
      workingMemory: {...wm, activeExamples: visEx},
      knownCircuitIds: knownIds
    })
    if (res.outcome.status === 'rejected') {
      return {
        ok: false,
        stage: 'tool_replay',
        stepNumber: i + 1,
        call,
        reason: res.outcome.reason
      }
    }
    state = res.nextSessionState
    if (encoded) appendJsStepResultWires(encoded, res.wires)
  }

  if (!state.submittedCode) {
    return {ok: false, stage: 'missing_submission', reason: 'no_submitted_code'}
  }

  // Verify 100% behavioral equivalence + preview-vs-native parity on ALL tests!
  const fullCheck = runProgramChecks(state.program, allTests)
  if (fullCheck.status !== 'all_passed' || !fullCheck.previewNativeParity) {
    return {
      ok: false,
      stage: 'behavioral_verification',
      checkStatus: fullCheck.status,
      passedCount: fullCheck.passedCount,
      failedCount: fullCheck.failedCount,
      previewNativeParity: fullCheck.previewNativeParity,
      firstFailure: fullCheck.exampleResults.find(r => !r.passed) ?? null
    }
  }

  return {
    ok: true,
    decisionCount: decomp.calls.length + 1, // +1 for final STOP
    calls: decomp.calls,
    replayedProgram: state.program,
    submittedCode: state.submittedCode,
    submittedSop: state.submittedSop,
    passedTests: fullCheck.passedCount,
    previewNativeParity: fullCheck.previewNativeParity
  }
}

const OP_MUTATION_PAIRS = Object.freeze([
  ['op.order_desc', 'op.order_asc'],
  ['op.order_asc', 'op.order_desc'],
  ['op.arith_add', 'op.arith_sub'],
  ['op.arith_sub', 'op.arith_add'],
  ['op.arith_mul', 'op.arith_add'],
  ['op.arith_idiv', 'op.arith_sub'],
  ['op.cmp_lt', 'op.cmp_gt'],
  ['op.cmp_lte', 'op.cmp_gt'],
  ['op.cmp_gt', 'op.cmp_lt'],
  ['op.cmp_gte', 'op.cmp_lt'],
  ['op.cmp_eq', 'op.cmp_neq'],
  ['op.cmp_neq', 'op.cmp_eq'],
  ['op.agg_max', 'op.agg_min'],
  ['op.agg_min', 'op.agg_max'],
  ['op.agg_sum', 'op.agg_product'],
  ['op.filter_keep', 'op.filter_reject'],
  ['op.filter_reject', 'op.filter_keep'],
  ['op.str_upper', 'op.str_lower'],
  ['op.str_lower', 'op.str_upper'],
  ['op.select_first', 'op.select_last'],
  ['op.select_last', 'op.select_first'],
  ['op.math_max2', 'op.math_min2'],
  ['op.math_min2', 'op.math_max2'],
  ['op.math_floor', 'op.math_ceil'],
  ['op.math_ceil', 'op.math_floor']
])

const ARG_MUTATION_PAIRS = Object.freeze([
  ['const.1', 'const.2'],
  ['const.2', 'const.1'],
  ['const.0', 'const.1'],
  ['const.1', 'const.0'],
  ['const.true', 'const.false'],
  ['const.false', 'const.true']
])

// Generate verified single-mutation execution-feedback repair trajectories (`jsMiniBrain.md §4 & §7.6`)!
// Spoils 1 operator or constant argument on a passing decomposed call sequence, verifies that `tool.js-run-checks`
// genuinely observes a failure on visible examples (`failedCount >= 1`, not infinite timeout), and appends:
//   `tool.js-replace-op` / `tool.js-replace-arg` -> `tool.js-run-checks` (`all_passed`) -> `tool.js-submit`!
export async function generateSingleMutationRepairCases(
  progOrSop,
  visibleExamples,
  {
    reading = null,
    maxVariants = 2
  } = {}
) {
  if (!Array.isArray(visibleExamples) || visibleExamples.length === 0) return []
  const baseDecomp = decomposeProgramGraphToCalls(progOrSop, {
    reading,
    includeCheckAndSubmit: false,
    hasVisibleExamples: true
  })
  if (!baseDecomp.ok) return []

  const constructionCalls = baseDecomp.calls
  const entryFnId = 'fn.1'
  const variants = []

  // Track which `@node.K` each `tool.js-node-add` creates
  let nodeCounter = 0
  const nodeAddSites = []
  for (let idx = 0; idx < constructionCalls.length; idx++) {
    const c = constructionCalls[idx]
    if (c.type === 'tool.js-node-add') {
      nodeCounter++
      nodeAddSites.push({callIdx: idx, nodeId: `node.${nodeCounter}`, call: c})
    }
  }

  // Candidate 1: single operator mutation (`tool.js-replace-op`)
  for (const site of nodeAddSites) {
    if (variants.length >= maxVariants) break
    const origOp = site.call.args.op
    const pair = OP_MUTATION_PAIRS.find(([from]) => from === origOp)
    if (!pair) continue
    const spoiledOp = pair[1]

    const spoiledCalls = constructionCalls.map((c, idx) =>
      idx === site.callIdx ? {type: c.type, args: {...c.args, op: spoiledOp}} : c
    )
    const repairCall = {
      type: 'tool.js-replace-op',
      args: {target: site.nodeId, op: origOp}
    }

    const fullCalls = [
      ...spoiledCalls,
      {type: 'tool.js-run-checks', args: {fn: entryFnId}},
      repairCall,
      {type: 'tool.js-run-checks', args: {fn: entryFnId}},
      {type: 'tool.js-submit', args: {fn: entryFnId}}
    ]

    const verified = await verifyRepairTrajectory(fullCalls, visibleExamples, reading)
    if (verified.ok) {
      variants.push({
        mutationKind: 'replace-op',
        targetNodeId: site.nodeId,
        spoiledOp,
        repairedOp: origOp,
        calls: fullCalls,
        failedObservedCount: verified.firstCheckFailed
      })
    }
  }

  // Candidate 2: single constant/rank/base-case argument mutation (`tool.js-replace-arg`)
  for (const site of nodeAddSites) {
    if (variants.length >= maxVariants) break
    if (site.call.args.op === 'op.return') continue
    for (const sk of ['a', 'b', 'c']) {
      if (variants.length >= maxVariants) break
      const origArg = site.call.args[sk]
      const argPair = ARG_MUTATION_PAIRS.find(([from]) => from === origArg)
      if (!argPair) continue
      const spoiledArg = argPair[1]

      const spoiledCalls = constructionCalls.map((c, idx) =>
        idx === site.callIdx ? {type: c.type, args: {...c.args, [sk]: spoiledArg}} : c
      )
      const repairCall = {
        type: 'tool.js-replace-arg',
        args: {target: site.nodeId, slot: `slot.${sk}`, value: origArg}
      }
      const fullCalls = [
        ...spoiledCalls,
        {type: 'tool.js-run-checks', args: {fn: entryFnId}},
        repairCall,
        {type: 'tool.js-run-checks', args: {fn: entryFnId}},
        {type: 'tool.js-submit', args: {fn: entryFnId}}
      ]

      const verified = await verifyRepairTrajectory(fullCalls, visibleExamples, reading)
      if (verified.ok) {
        variants.push({
          mutationKind: 'replace-arg',
          targetNodeId: site.nodeId,
          slot: `slot.${sk}`,
          spoiledArg,
          repairedArg: origArg,
          calls: fullCalls,
          failedObservedCount: verified.firstCheckFailed
        })
      }
    }
  }

  return variants
}

async function verifyRepairTrajectory(calls, visibleExamples, reading) {
  let state = createEmptyJsSessionState()
  if (reading) {
    const {registerReadingLiterals} = await import('./ir.mjs')
    state = {
      ...state,
      program: registerReadingLiterals(state.program, reading),
      examples: visibleExamples
    }
  } else {
    state = {...state, examples: visibleExamples}
  }
  const wm = await buildJsMiniBrainWorkingMemory({sessionState: state, reading})
  let checkIdx = 0
  let firstCheckFailed = 0
  let secondCheckPassed = false

  for (let i = 0; i < calls.length; i++) {
    const call = calls[i]
    const knownIds = new Set([
      'arg.none',
      ...JS_CONST_DEFS.map(c => c.id),
      ...Object.keys(state.program.literals),
      ...state.program.functions.map(f => f.id),
      ...state.program.params.map(p => p.id),
      ...state.program.nodes.filter(n => !n.deleted).map(n => n.id)
    ])
    const res = await executeJsMiniBrainTool(call, {
      stepNumber: i + 1,
      sessionState: state,
      reading,
      workingMemory: {...wm, activeExamples: visibleExamples},
      knownCircuitIds: knownIds
    })
    if (res.outcome.status === 'rejected') return {ok: false}
    state = res.nextSessionState
    if (call.type === 'tool.js-run-checks') {
      checkIdx++
      if (checkIdx === 1) {
        // First check MUST fail with real mismatch (`failed`) and NOT interrupt/hang
        if (res.outcome.checkStatus !== 'failed' || !(res.outcome.failedCount >= 1)) return {ok: false}
        firstCheckFailed = res.outcome.failedCount
      } else if (checkIdx === 2) {
        if (res.outcome.checkStatus !== 'all_passed') return {ok: false}
        secondCheckPassed = true
      }
    }
  }
  return {
    ok: Boolean(firstCheckFailed >= 1 && secondCheckPassed && state.submittedCode),
    firstCheckFailed
  }
}
