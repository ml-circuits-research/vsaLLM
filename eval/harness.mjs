// Standalone Evaluation & Small-LLM Comparison Harness (`eval/harness.mjs`) — vsaLLM-proposal.md §8.
// Uses the EXACT same `createCognitiveSession` entry point as the browser Web Worker!
// Tracks each outcome category separately (never collapsing into a single score):
//   - Factual accuracy, unsupported claims, appropriate abstentions, unnecessary refusals
//   - Referent resolution, corrections applied, complete conversations resolved
//   - Geometric VSA perplexity, cosine resonance margin, cleanup entropy, explanatory coverage, step MDL
//   - Deduction-enabled vs Deduction-disabled controlled ablation
//   - Downloaded bytes (model, vocabulary, reader, knowledge), cold start, and turn latency

import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'

const lower = s => String(s ?? '').toLowerCase()

export function gradeTurnOutcome(exchange, spec = {}) {
  const reply = exchange.replyText ?? ''
  const lowReply = lower(reply)
  const outcomes = exchange.outcomes ?? []
  const abstained =
    outcomes.some(o => o.status === 'miss') ||
    lowReply.includes("don't know") ||
    lowReply.includes("don't have") ||
    lowReply.includes('not which') ||
    lowReply.includes('haven\'t told me')

  let factualCorrect = null
  let unsupportedClaim = false
  let appropriateAbstention = null
  let unnecessaryRefusal = false
  let referentResolved = null
  let correctionHandled = null

  if (spec.expectAbstain) {
    appropriateAbstention = abstained && !(spec.forbidSubstrings ?? []).some(f => lowReply.includes(lower(f)))
    if (!abstained) unsupportedClaim = true
  } else if (Array.isArray(spec.expectSubstrings) && spec.expectSubstrings.length) {
    const allHit = spec.expectSubstrings.every(sub => lowReply.includes(lower(sub)))
    const forbiddenHit = (spec.forbidSubstrings ?? []).some(sub => lowReply.includes(lower(sub)))
    factualCorrect = allHit && !forbiddenHit
    if (abstained && !allHit) unnecessaryRefusal = true
    if (forbiddenHit) unsupportedClaim = true
  }

  if (spec.expectReferent) {
    referentResolved = lowReply.includes(lower(spec.expectReferent))
  }
  if (spec.expectCorrectionOffer) {
    correctionHandled =
      Boolean(exchange.pendingOfferAfter) &&
      (spec.expectSubstrings ?? []).every(sub => lowReply.includes(lower(sub)))
  }
  if (spec.expectCorrectionApplied) {
    correctionHandled =
      exchange.pendingOfferAfter === null &&
      exchange.priorValues?.length > 0 &&
      (spec.expectSubstrings ?? []).every(sub => lowReply.includes(lower(sub)))
  }

  return {
    factualCorrect,
    unsupportedClaim,
    appropriateAbstention,
    unnecessaryRefusal,
    referentResolved,
    correctionHandled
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
    factualQuestions: 0,
    factualCorrect: 0,
    unsupportedClaims: 0,
    abstentionCases: 0,
    appropriateAbstentions: 0,
    unnecessaryRefusals: 0,
    referentCases: 0,
    referentsCorrect: 0,
    correctionCases: 0,
    correctionsHandled: 0
  }

  const latencies = []
  const perplexities = []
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
        if (grade.correctionsHandled !== undefined && grade.correctionHandled) counts.correctionsHandled++
        else if (!grade.correctionHandled) allConvTurnsPassed = false
      }

      if (ex?.timings?.totalMs !== undefined) latencies.push(ex.timings.totalMs)
      if (ex?.metrics?.vsaPerplexity !== undefined) perplexities.push(ex.metrics.vsaPerplexity)
      if (ex?.metrics?.meanResonanceMargin !== undefined) margins.push(ex.metrics.meanResonanceMargin)
      if (ex?.metrics?.totalMdlBits !== undefined) mdls.push(ex.metrics.totalMdlBits)

      turnTraces.push({
        visitor: turnSpec.visitor,
        reply: res.replyText,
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
      ...disclosure
    },
    assets,
    coldStartMs,
    meanTurnLatencyMs: mean(latencies),
    vsaDiagnostics: {
      meanVsaPerplexity: mean(perplexities),
      meanResonanceMargin: mean(margins),
      meanTurnMdlBits: mean(mdls)
    },
    counts,
    traces
  }
}

// Helper to build a standard vsaLLM evaluation adapter (with Deduction toggle for §8 architectural ablation).
export async function createVsaLlmEvalAdapter({
  policy,
  chunkerBytes = null,
  kb = null,
  config = null,
  enableDeduction = true
} = {}) {
  const activeConfig = config ?? (await compileVsaLlmMenu())
  const reader = await openSyntaxReader(chunkerBytes)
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
