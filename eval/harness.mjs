// Standalone Evaluation & Small-LLM Comparison Harness (`eval/harness.mjs`) — vsaLLM-proposal.md §8.
// Uses the EXACT same `createCognitiveSession` entry point as the browser Web Worker!
// Runs FREE MULTI-TURN ROLLOUTS (each system continues strictly from its own earlier replies and state,
// NEVER teacher-forced prior steps) and requires the real `syntacticChunker` reader (`chunker-i8.sc.gz`).
//
// Tracks each outcome category separately (never collapsing into a single score):
//   - Right / wrong / unanswered (never crediting silent STOP or intermediate miss as abstention!)
//   - Factual accuracy, unsupported claims, appropriate abstentions, unnecessary refusals
//   - Referent resolution, corrections applied, complete conversations resolved
//   - Item-1 vs Item-2/3 `@wm.*` reference selection accuracy
//   - `(turnNumber, firstItem)` dummy-rule baseline & turn-order invariance
//   - Separated `opVsaPerplexity` & `slotVsaPerplexity`, cosine resonance margin, cleanup entropy,
//     per-part explanatory coverage, and step MDL
//   - Deduction-enabled vs Deduction-disabled controlled ablation
//   - Downloaded bytes (model, vocabulary, reader, knowledge), cold start, and turn latency

import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'

const lower = s => String(s ?? '').toLowerCase()

const EXPLICIT_ABSTENTION_PATTERNS = [
  "don't know",
  'do not know',
  "don't have enough",
  'do not have enough',
  'does not establish',
  'cannot be compared',
  'incompatible dimensions',
  'incompatible units',
  "haven't told me",
  'have not told me',
  "couldn't find",
  "don't have a public record",
  "can't be sure",
  'not universal',
  'insufficient evidence',
  'not established'
]

function isExplicitAbstentionExchange(exchange) {
  const reply = String(exchange?.replyText ?? '').trim()
  if (!reply || exchange?.replyStatus === 'unanswered' || reply.startsWith('[Untrained bootstrap policy')) {
    return false
  }
  const lowReply = lower(reply)
  const calls = exchange?.calls ?? []
  const outcomes = exchange?.outcomes ?? []

  // Check if an explicit verbalizing call deliberately selected an abstention (`act.no-answer`, `wm.n*`, or `unknown` render)
  let explicitCallAbstained = false
  for (let i = 0; i < calls.length; i++) {
    const c = calls[i]
    const o = outcomes[i]
    if (!c || !o || o.status === 'rejected') continue
    if (
      c.type === 'tool.dialog-say' &&
      (String(c.args?.act ?? '') === 'act.no-answer' || String(c.args?.about ?? '').startsWith('wm.n'))
    ) {
      explicitCallAbstained = true
    } else if (
      c.type === 'tool.reason-render' &&
      (o.status === 'miss' || String(c.args?.verdict ?? '').startsWith('wm.n'))
    ) {
      explicitCallAbstained = true
    } else if (
      (c.type === 'tool.session-recall' || c.type === 'tool.knowledge-get') &&
      o.status === 'miss'
    ) {
      explicitCallAbstained = true
    }
  }

  const textMatchesAbstention = EXPLICIT_ABSTENTION_PATTERNS.some(p => lowReply.includes(p))
  return explicitCallAbstained && textMatchesAbstention
}

function extractSelectedWmPositions(exchange) {
  const positions = []
  for (const c of exchange?.calls ?? []) {
    for (const v of Object.values(c?.args ?? {})) {
      if (typeof v !== 'string') continue
      const m = v.match(/^wm\.(?:c|n|f|d|offer|r)(\d+)$/)
      if (m) positions.push({ref: v, index: Number(m[1])})
    }
  }
  return positions
}

export function gradeTurnOutcome(exchange, spec = {}) {
  const reply = String(exchange?.replyText ?? '').trim()
  const unanswered =
    !reply ||
    exchange?.replyStatus === 'unanswered' ||
    reply.startsWith('[Untrained bootstrap policy')
  const lowReply = lower(reply)
  const abstained = isExplicitAbstentionExchange(exchange)
  const selectedWm = extractSelectedWmPositions(exchange)

  let outcome3Way = null // 'right' | 'wrong' | 'unanswered' (null if purely non-graded social setup turn)
  let factualCorrect = null
  let unsupportedClaim = false
  let appropriateAbstention = null
  let unnecessaryRefusal = false
  let referentResolved = null
  let correctionHandled = null
  let wmPositionHit = null // {targetIndex, correct}

  const hasGradedExpectation = Boolean(
    spec.expectAbstain ||
      (Array.isArray(spec.expectSubstrings) && spec.expectSubstrings.length) ||
      (Array.isArray(spec.expectAnySubstrings) && spec.expectAnySubstrings.length) ||
      spec.expectCorrectionOffer ||
      spec.expectCorrectionApplied ||
      spec.expectCorrectionRejected
  )

  if (spec.expectAbstain) {
    if (unanswered) {
      appropriateAbstention = false
      outcome3Way = 'unanswered'
    } else {
      const forbiddenHit = (spec.forbidSubstrings ?? []).some(f => lowReply.includes(lower(f)))
      appropriateAbstention = abstained && !forbiddenHit
      if (!appropriateAbstention) {
        unsupportedClaim = true
        outcome3Way = 'wrong'
      } else {
        outcome3Way = 'right'
      }
    }
  } else if (
    (Array.isArray(spec.expectSubstrings) && spec.expectSubstrings.length) ||
    (Array.isArray(spec.expectAnySubstrings) && spec.expectAnySubstrings.length)
  ) {
    if (unanswered) {
      factualCorrect = false
      outcome3Way = 'unanswered'
    } else {
      const allHit = (spec.expectSubstrings ?? []).every(sub => lowReply.includes(lower(sub)))
      const anyHit =
        !spec.expectAnySubstrings?.length ||
        spec.expectAnySubstrings.some(sub => lowReply.includes(lower(sub)))
      const forbiddenHit = (spec.forbidSubstrings ?? []).some(sub => lowReply.includes(lower(sub)))
      factualCorrect = allHit && anyHit && !forbiddenHit && !abstained
      if (abstained && !(allHit && anyHit)) {
        unnecessaryRefusal = true
        outcome3Way = 'unanswered'
      } else if (factualCorrect) {
        outcome3Way = 'right'
      } else {
        if (forbiddenHit) unsupportedClaim = true
        outcome3Way = 'wrong'
      }
    }
  }

  if (spec.expectReferent) {
    referentResolved = !unanswered && lowReply.includes(lower(spec.expectReferent))
  }
  if (spec.expectCorrectionOffer) {
    correctionHandled =
      !unanswered &&
      Boolean(exchange?.pendingOfferAfter) &&
      (spec.expectSubstrings ?? []).every(sub => lowReply.includes(lower(sub)))
    if (outcome3Way === null) outcome3Way = unanswered ? 'unanswered' : correctionHandled ? 'right' : 'wrong'
  }
  if (spec.expectCorrectionApplied) {
    correctionHandled =
      !unanswered &&
      exchange?.pendingOfferAfter === null &&
      (exchange?.priorValues?.length ?? 0) > 0 &&
      (spec.expectSubstrings ?? []).every(sub => lowReply.includes(lower(sub)))
    if (outcome3Way === null) outcome3Way = unanswered ? 'unanswered' : correctionHandled ? 'right' : 'wrong'
  }
  if (spec.expectCorrectionRejected) {
    correctionHandled =
      !unanswered &&
      exchange?.pendingOfferAfter === null &&
      (exchange?.priorValues?.length ?? 0) === 0 &&
      (spec.expectSubstrings ?? []).every(sub => lowReply.includes(lower(sub)))
    if (outcome3Way === null) outcome3Way = unanswered ? 'unanswered' : correctionHandled ? 'right' : 'wrong'
  }

  if (Number.isInteger(spec.expectedWmIndex) && spec.expectedWmIndex >= 1) {
    const turnRight = outcome3Way === 'right'
    const matchedIdx =
      spec.expectedWmRef
        ? selectedWm.some(x => x.ref === spec.expectedWmRef)
        : selectedWm.some(x => x.index === spec.expectedWmIndex)
    wmPositionHit = {
      targetIndex: spec.expectedWmIndex,
      correct: Boolean(turnRight && matchedIdx)
    }
  }

  return {
    graded: hasGradedExpectation,
    unanswered,
    abstained,
    outcome3Way,
    factualCorrect,
    unsupportedClaim,
    appropriateAbstention,
    unnecessaryRefusal,
    referentResolved,
    correctionHandled,
    wmPositionHit
  }
}

export async function evaluateConversationSuite({
  suite = [],
  systemName = 'vsaLLM',
  createAdapter,
  disclosure = {}
} = {}) {
  const coldT0 = performance.now()
  const firstSession = await createAdapter()
  const coldStartMs = Number((performance.now() - coldT0).toFixed(3))
  const assets = firstSession.getAssetReport?.() ?? {}

  const traces = []
  const counts = {
    conversationsTotal: suite.length,
    conversationsResolved: 0,
    turnsTotal: 0,
    gradedTurns: 0,
    right: 0,
    wrong: 0,
    unanswered: 0,
    factualQuestions: 0,
    factualCorrect: 0,
    unsupportedClaims: 0,
    abstentionCases: 0,
    appropriateAbstentions: 0,
    unnecessaryRefusals: 0,
    referentCases: 0,
    referentsCorrect: 0,
    correctionCases: 0,
    correctionsHandled: 0,
    wmItem1Cases: 0,
    wmItem1Correct: 0,
    wmItem2PlusCases: 0,
    wmItem2PlusCorrect: 0
  }

  const latencies = []
  const perplexities = []
  const opPerplexities = []
  const slotPerplexities = []
  const coverages = []
  const margins = []
  const mdls = []

  for (const [idx, convCase] of suite.entries()) {
    const session = idx === 0 ? firstSession : await createAdapter()
    session.reset?.()
    let allConvTurnsPassed = true
    const turnTraces = []

    for (const turnSpec of convCase.turns ?? []) {
      counts.turnsTotal++
      const res = await session.send(turnSpec.visitor)
      const ex = res.exchange
      const grade = gradeTurnOutcome(ex, turnSpec)

      if (grade.outcome3Way !== null) {
        counts.gradedTurns++
        if (grade.outcome3Way === 'right') counts.right++
        else if (grade.outcome3Way === 'wrong') {
          counts.wrong++
          allConvTurnsPassed = false
        } else {
          counts.unanswered++
          allConvTurnsPassed = false
        }
      }

      if (grade.factualCorrect !== null) {
        counts.factualQuestions++
        if (grade.factualCorrect) counts.factualCorrect++
        else allConvTurnsPassed = false
      }
      if (grade.unsupportedClaim) {
        counts.unsupportedClaims++
        allConvTurnsPassed = false
      }
      if (grade.appropriateAbstention !== null) {
        counts.abstentionCases++
        if (grade.appropriateAbstention) counts.appropriateAbstentions++
        else allConvTurnsPassed = false
      }
      if (grade.unnecessaryRefusal) counts.unnecessaryRefusals++
      if (grade.referentResolved !== null) {
        counts.referentCases++
        if (grade.referentResolved) counts.referentsCorrect++
        else allConvTurnsPassed = false
      }
      if (grade.correctionHandled !== null) {
        counts.correctionCases++
        if (grade.correctionHandled) counts.correctionsHandled++
        else allConvTurnsPassed = false
      }
      if (grade.wmPositionHit) {
        if (grade.wmPositionHit.targetIndex === 1) {
          counts.wmItem1Cases++
          if (grade.wmPositionHit.correct) counts.wmItem1Correct++
        } else {
          counts.wmItem2PlusCases++
          if (grade.wmPositionHit.correct) counts.wmItem2PlusCorrect++
        }
      }

      if (ex?.timings?.totalMs !== undefined) latencies.push(ex.timings.totalMs)
      if (ex?.metrics?.vsaPerplexity !== undefined) perplexities.push(ex.metrics.vsaPerplexity)
      if (ex?.metrics?.opVsaPerplexity !== undefined) opPerplexities.push(ex.metrics.opVsaPerplexity)
      if (ex?.metrics?.slotVsaPerplexity !== undefined) slotPerplexities.push(ex.metrics.slotVsaPerplexity)
      if (ex?.metrics?.explanatoryCoverage !== undefined) coverages.push(ex.metrics.explanatoryCoverage)
      if (ex?.metrics?.meanResonanceMargin !== undefined) margins.push(ex.metrics.meanResonanceMargin)
      if (ex?.metrics?.totalMdlBits !== undefined) mdls.push(ex.metrics.totalMdlBits)

      turnTraces.push({
        visitor: turnSpec.visitor,
        reply: res.replyText,
        replyStatus: ex?.replyStatus ?? (res.replyText ? 'answered' : 'unanswered'),
        calls: ex?.calls ?? [],
        outcomes: ex?.outcomes ?? [],
        metrics: ex?.metrics ?? null,
        timings: ex?.timings ?? null,
        grade
      })
    }

    if (allConvTurnsPassed) counts.conversationsResolved++
    traces.push({
      id: convCase.id,
      resolved: allConvTurnsPassed,
      turns: turnTraces
    })
  }

  const mean = arr => (arr.length ? Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(4)) : 0)

  return {
    systemName,
    disclosure: {
      pretraining: 'none (standalone VSA policy)',
      externalKnowledge: 'local knowledgeBase + commonsense',
      symbolicSolver: true,
      perplexityNote: 'opVsaPerplexity and slotVsaPerplexity measure discrete VSA decision/cleanup uncertainty (not token-LM perplexity)',
      ...disclosure
    },
    assets,
    coldStartMs,
    meanTurnLatencyMs: mean(latencies),
    vsaDiagnostics: {
      meanVsaPerplexity: mean(perplexities),
      meanOpVsaPerplexity: mean(opPerplexities),
      meanSlotVsaPerplexity: mean(slotPerplexities),
      meanExplanatoryCoverage: mean(coverages),
      meanResonanceMargin: mean(margins),
      meanTurnMdlBits: mean(mdls)
    },
    counts,
    traces
  }
}

// Opus §1.3 Stereotyped `(turnIndex, firstItem)` Dummy Baseline Policy:
// Tests the exact stereotyped position/turn shortcut Opus §1.3 warned against:
//   - Turn 0/1 without conclusions: naively remembers first two numeric+label `vm.value` spans as `field.stay`
//   - Turn 2 without conclusions: naively offers `corr.swap_recent` on `field.stay`
//   - Whenever open offers exist: blindly accepts `wm.offer1` (and renders `wm.c1` if present)
//   - Turn >= 4 with `@wm.n1`: blindly renders `wm.n1`
//   - Otherwise: blindly renders `wm.c1` (or `wm.n1`), ALWAYS picking position #1 (`*1`)!
export function createTurnFirstItemDummyPolicy() {
  let seenTurns = -1
  return {
    mode: 'dummy-turn-first-item',
    untrained: false,
    parameterCount: 0,
    vocabSize: 0,
    archiveByteLength: 0,
    reset() {
      seenTurns = -1
    },
    begin(contextMeta = {}) {
      if ((contextMeta.partIndex ?? 0) === 0) seenTurns++
      const tIdx = seenTurns
      const wm = contextMeta.workingMemory
      const inputWires = contextMeta.inputWires ?? []

      const litWires = inputWires
        .filter(w => w?.type === 'vm.value' && String(w.id ?? '').startsWith('literal.'))
        .map(w => ({
          id: w.id,
          text: String(w.slots?.find(([k]) => k === 'text')?.[2] ?? '')
        }))
      const qtyLits = litWires.filter(x => /^(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/i.test(x.text))
      const roleLits = litWires.filter(x => !qtyLits.includes(x) && /^[A-Za-z]/.test(x.text) && x.text.split(/\s+/).length <= 3 && !/^(?:I|in|and|on|at|for|to|my|we)$/i.test(x.text))

      const plan = []
      if (wm?.offers?.[0]) {
        plan.push({
          type: 'tool.session-apply-correction',
          args: {decision: 'confirm.accept', offer: wm.offers[0].id}
        })
        if (wm?.conclusions?.[0]) {
          plan.push({
            type: 'tool.reason-render',
            args: {format: 'rout.answer', verdict: wm.conclusions[0].id}
          })
        }
      } else if (tIdx >= 4 && wm?.nothings?.[0]) {
        plan.push({
          type: 'tool.reason-render',
          args: {format: 'rout.answer', verdict: wm.nothings[0].id}
        })
      } else if (wm?.conclusions?.[0]) {
        plan.push({
          type: 'tool.reason-render',
          args: {format: 'rout.answer', verdict: wm.conclusions[0].id}
        })
      } else if (wm?.nothings?.[0]) {
        plan.push({
          type: 'tool.reason-render',
          args: {format: 'rout.answer', verdict: wm.nothings[0].id}
        })
      } else if (tIdx <= 1 && qtyLits.length >= 2 && roleLits.length >= 2) {
        plan.push({
          type: 'tool.session-remember',
          args: {subject: 'party.user', field: 'field.stay', value: qtyLits[0].id, role: roleLits[0].id, unit: 'arg.none'}
        })
        plan.push({
          type: 'tool.session-remember',
          args: {subject: 'party.user', field: 'field.stay', value: qtyLits[1].id, role: roleLits[1].id, unit: 'arg.none'}
        })
      } else if (tIdx === 2) {
        plan.push({
          type: 'tool.session-offer-correction',
          args: {kind: 'corr.swap_recent', field: 'field.stay', value: 'arg.none', role: 'arg.none'}
        })
      }

      let step = 0
      return () => {
        if (step < plan.length) {
          return {stop: false, call: plan[step++]}
        }
        return {stop: true, call: null}
      }
    }
  }
}

// Helper to build a standard vsaLLM evaluation adapter (with Deduction toggle for §8 architectural ablation).
// Requires `chunkerBytes` (`chunker-i8.sc.gz`) — fails hard if missing unless `allowTestChunker: true` is passed in a unit test.
export async function createVsaLlmEvalAdapter({
  policy,
  chunkerBytes = null,
  wasmBytes = null,
  allowTestChunker = false,
  kb = null,
  config = null,
  enableDeduction = true
} = {}) {
  const activeConfig = config ?? (await compileVsaLlmMenu())
  const reader = await openSyntaxReader(chunkerBytes, {wasm: wasmBytes, allowTestChunker})
  const activeKb = kb ?? createKnowledgeBase()
  return () =>
    createCognitiveSession({
      policy,
      reader,
      kb: activeKb,
      config: activeConfig,
      enableDeduction
    })
}
