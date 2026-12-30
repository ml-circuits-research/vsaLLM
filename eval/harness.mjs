// Standalone Evaluation & Small-LLM Comparison Harness (`eval/harness.mjs`) — vsaLLM-proposal.md §8.
// Uses the EXACT same `createCognitiveSession` entry point as the browser Web Worker!
// Runs FREE MULTI-TURN ROLLOUTS (each system continues strictly from its own earlier replies and state,
// NEVER teacher-forced prior steps) and requires the real `syntacticChunker` reader (`chunker-i8.sc.gz`).
//
// Honest Evaluation Guarantees (Astra Review 13 §1–§5 + Opus Review 13 §3.3 & §3.8):
//   - Separates `0`-graded-turn social conversations into `ungradedConversations` (never inflating `conversationsResolved`!)
//     and grades stored facts/premises on statement turns (`expectStoredFacts` / `expectPremises`).
//   - Scores EVERY `@wm.*` choice at the step that produced the effect (never overwriting earlier choices with last-write!).
//   - Grades partial multi-offer confirmations accurately (`target`, `before`, `after`, untouched offers preserved —
//     never demanding `pendingOfferAfter === null` when only 1 of 2 offers was accepted or rejected, and forcing
//     `outcome3Way = 'wrong'` whenever `correctionHandled === false`!).
//   - Word- & numeric-boundary verdict/value/unit matching (no `"no"`-in-`"Noted."` substring false positives,
//     no `"3"`-in-`"3.5"` decimal false positives, and honest `unsupportedClaims` denominators!).
//   - Tracks `emptyPolicyTurns` (`policyEmptyStop: true`) separately and records per-case trace diagnostics:
//     `id`, `calls`, `verdict`, `stateDiff`, `deductionAvailable`, `deductionSelected`, `renderedCleanly`, `policyEmptyStop`, `gradeReason`.
//   - Separates `sessionCreateMs` (`< 1 ms` session instantiation) from `assetColdLoadMs`.

import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, lookupUnit, humanizeNumber} from '../src/kb/index.mjs'
import {
  unifiedActiveFacts,
  entityMatchesRole,
  areFieldsCompatibleForRecall,
  cleanRoleKey
} from '../src/tools/session-facts.mjs'

const lower = s => String(s ?? '').toLowerCase()
const escapeRegExp = s => String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

const EXPLICIT_ABSTENTION_PATTERNS = [
  "don't know",
  'do not know',
  "don't have information",
  'do not have information',
  "don't have enough",
  'do not have enough',
  'does not establish',
  "doesn't establish",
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

const RAW_INTERNAL_TOKEN_RE =
  /\b(?:has_prop|is_a|at_loc|holds_at|moves_to|capable_of|has_part|more_than|less_than|connected_to|has prop)\b/i

const PROSE_NUM_WORDS = Object.freeze({
  0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five',
  6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten', 11: 'eleven', 12: 'twelve'
})

// Word- and number-boundary aware matcher (prevents `"no"` matching `"Noted."` or `"3"` matching `"3.5"` / `"13"`!)
export function matchesExpectedSubstring(replyText, expectedSub) {
  const rawReply = String(replyText ?? '').trim()
  const sub = lower(expectedSub).trim()
  if (!rawReply || !sub) return false
  const norm = lower(rawReply).replace(/,/g, '')
  const subNoComma = sub.replace(/,/g, '')

  // Polar verdicts ('yes' / 'no') require true word boundaries (never inside 'noted', 'know', 'not', 'none', 'nothing', 'norway')
  if (subNoComma === 'yes' || subNoComma === 'no') {
    const re = new RegExp(`(?:^|[\\s"“'(—–\\-])${subNoComma}(?=$|[\\s.,!?;:—–)"”'\\-])`, 'i')
    return re.test(rawReply)
  }

  // Exact numeric token (including decimals like '3.5' vs '3', and clock times '9:55')
  if (/^[+-]?\d+(?:\.\d+)?$/.test(subNoComma)) {
    const numRe = new RegExp(`(?<![\\d.:])${escapeRegExp(subNoComma)}(?![\\d.])`, 'i')
    if (numRe.test(norm)) return true
    const nVal = Number(subNoComma)
    if (Number.isInteger(nVal) && Object.hasOwn(PROSE_NUM_WORDS, nVal)) {
      const wordRe = new RegExp(`\\b${PROSE_NUM_WORDS[nVal]}\\b`, 'i')
      if (wordRe.test(norm)) return true
    }
    return false
  }

  // Clock time token ('9:55' vs '09:55' vs '19:55')
  if (/^\d{1,2}:\d{2}$/.test(subNoComma)) {
    const [hStr, mStr] = subNoComma.split(':')
    const hNum = Number(hStr)
    const clockRe = new RegExp(`(?<!\\d)0?${hNum}:${escapeRegExp(mStr)}(?!\\d)`)
    return clockRe.test(norm)
  }

  // Single short alphanumeric token: enforce word boundaries
  if (/^[a-z0-9]+$/.test(subNoComma) && subNoComma.length <= 4) {
    return new RegExp(`\\b${escapeRegExp(subNoComma)}\\b`, 'i').test(norm)
  }

  // Multi-word or longer phrase: enforce word/digit boundary at alphanumeric edges
  const leftBound = /^[a-z0-9]/i.test(subNoComma) ? '(?<![a-z0-9.])' : ''
  const rightBound = /[a-z0-9]$/i.test(subNoComma) ? '(?![a-z0-9.])' : ''
  if (new RegExp(`${leftBound}${escapeRegExp(subNoComma)}${rightBound}`, 'i').test(norm)) {
    return true
  }
  // Also check prose-number normalized form ("three nights" <-> "3 nights")
  const foldProse = s =>
    s.replace(
      /\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b/g,
      m => String(Object.entries(PROSE_NUM_WORDS).find(([, w]) => w === m)?.[0] ?? m)
    )
  const normFold = foldProse(norm)
  const subFold = foldProse(subNoComma)
  return new RegExp(`${leftBound}${escapeRegExp(subFold)}${rightBound}`, 'i').test(normFold)
}

export function isExplicitAbstentionExchange(exchange) {
  const reply = String(exchange?.replyText ?? '').trim()
  if (
    !reply ||
    exchange?.policyEmptyStop ||
    exchange?.replyStatus === 'unanswered' ||
    exchange?.replyStatus === 'noted' ||
    reply.startsWith('[Untrained bootstrap policy')
  ) {
    return false
  }
  const lowReply = lower(reply)
  const calls = exchange?.calls ?? []
  const outcomes = exchange?.outcomes ?? []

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
      (c.type === 'tool.session-recall' || c.type === 'tool.knowledge-get' || c.type === 'tool.knowledge-find') &&
      o.status === 'miss'
    ) {
      explicitCallAbstained = true
    }
  }

  const textMatchesAbstention = EXPLICIT_ABSTENTION_PATTERNS.some(p => lowReply.includes(p))
  return explicitCallAbstained && textMatchesAbstention
}

function extractStepWmSelections(exchange) {
  const selections = []
  const calls = exchange?.calls ?? []
  const outcomes = exchange?.outcomes ?? []
  for (let i = 0; i < calls.length; i++) {
    const c = calls[i]
    const o = outcomes[i]
    if (!c || o?.status === 'rejected') continue
    for (const [slot, v] of Object.entries(c.args ?? {})) {
      if (typeof v !== 'string') continue
      const m = v.match(/^(wm\.(?:c|n|f|d|offer|r))(\d+)$/)
      if (m) {
        selections.push({
          stepIndex: i,
          op: c.type,
          slot,
          ref: v,
          kindPrefix: m[1],
          index: Number(m[2]),
          outcomeStatus: o?.status ?? null,
          resolvedOfferId: o?.resolvedOfferId ?? null
        })
      }
    }
  }
  return selections
}

function extractActualVerdict(exchange) {
  if (exchange?.policyEmptyStop) return 'empty-stop'
  const calls = exchange?.calls ?? []
  const outcomes = exchange?.outcomes ?? []
  for (let i = calls.length - 1; i >= 0; i--) {
    const c = calls[i]
    const o = outcomes[i]
    if (!c || !o || o.status === 'rejected') continue
    if (c.type === 'tool.reason-render') {
      if (o.status === 'contradiction') return 'contradiction'
      if (o.status === 'miss') return 'unknown'
      if (o.status === 'ambiguous') return 'ambiguous'
      const low = lower(exchange?.replyText)
      if (/^yes\b/.test(low)) return 'yes'
      if (/^no\b/.test(low)) return 'no'
      return 'value'
    }
    if (c.type === 'tool.session-offer-correction' && o.status === 'pending') return 'offer'
    if (c.type === 'tool.session-apply-correction' && o.status === 'found') {
      return c.args?.decision === 'confirm.reject' ? 'offer-rejected' : 'offer-accepted'
    }
    if ((c.type === 'tool.knowledge-get' || c.type === 'tool.session-recall') && o.status === 'found') return 'value'
    if ((c.type === 'tool.knowledge-get' || c.type === 'tool.session-recall') && o.status === 'miss') return 'unknown'
    if (c.type === 'tool.dialog-say' && c.args?.act === 'act.no-answer') return 'unknown'
    if (c.type === 'tool.session-remember' || c.type === 'tool.reason-assert') return 'stored'
    if (c.type === 'tool.dialog-say') return 'social'
  }
  return exchange?.replyStatus === 'unanswered' ? 'unanswered' : 'other'
}

export function computeStateDiff(stateBefore, stateAfter, kb = null) {
  const beforeFacts = unifiedActiveFacts(stateBefore, kb)
  const afterFacts = unifiedActiveFacts(stateAfter, kb)
  const addedFacts = []
  const updatedFacts = []

  for (const af of afterFacts) {
    const prev = beforeFacts.find(
      bf =>
        bf.subject === af.subject &&
        entityMatchesRole(bf, af.role) &&
        areFieldsCompatibleForRecall(af.field, bf.field, bf.semanticCategory)
    )
    if (!prev) {
      addedFacts.push({subject: af.subject, field: af.field, role: af.role, value: af.value})
    } else if (lower(prev.value) !== lower(af.value)) {
      updatedFacts.push({subject: af.subject, field: af.field, role: af.role, before: prev.value, after: af.value})
    }
  }

  const beforePrem = (stateBefore?.reasonState?.premises ?? []).filter(p => p && !p.retracted)
  const afterPrem = (stateAfter?.reasonState?.premises ?? []).filter(p => p && !p.retracted)
  const beforePremIds = new Set(beforePrem.map(p => p.id))
  const afterPremIds = new Set(afterPrem.map(p => p.id))

  const addedPremises = afterPrem
    .filter(p => !beforePremIds.has(p.id))
    .map(p => ({id: p.id, rel: p.rel, subject: p.rawSubject || p.subject, object: p.rawObject || p.object, polarity: p.polarity}))
  const retractedPremises = beforePrem
    .filter(p => !afterPremIds.has(p.id))
    .map(p => ({id: p.id, rel: p.rel, subject: p.rawSubject || p.subject, object: p.rawObject || p.object}))

  const beforeOffers = stateBefore?.pendingOffers ?? (stateBefore?.pendingOffer ? [stateBefore.pendingOffer] : [])
  const afterOffers = stateAfter?.pendingOffers ?? (stateAfter?.pendingOffer ? [stateAfter.pendingOffer] : [])
  const beforeOfferKeys = new Set(beforeOffers.map(o => o.offerId || o.summary))
  const afterOfferKeys = new Set(afterOffers.map(o => o.offerId || o.summary))

  const offersOpened = afterOffers
    .filter(o => !beforeOfferKeys.has(o.offerId || o.summary))
    .map(o => ({offerId: o.offerId || o.id, summary: o.summary}))
  const offersClosed = beforeOffers
    .filter(o => !afterOfferKeys.has(o.offerId || o.summary))
    .map(o => ({offerId: o.offerId || o.id, summary: o.summary}))

  return {
    addedFacts,
    updatedFacts,
    addedPremises,
    retractedPremises,
    offersOpened,
    offersClosed,
    remainingOffersCount: afterOffers.length
  }
}

function checkDeductionDiagnostics(exchange, spec) {
  const partTraces = exchange?.partTraces ?? []
  const allWmConcs = partTraces.flatMap(pt => pt.workingMemory?.conclusions ?? [])
  const allWmNoths = partTraces.flatMap(pt => pt.workingMemory?.nothings ?? [])
  const wmSelections = extractStepWmSelections(exchange)

  let deductionAvailable = false
  if (spec.expectAbstain) {
    deductionAvailable =
      allWmNoths.length > 0 || allWmConcs.some(c => c.verdict === 'unknown')
  } else if (spec.expectedAnswer?.verdict || spec.expectSubstrings?.length || spec.expectAnySubstrings?.length) {
    const subs = [...(spec.expectSubstrings ?? []), ...(spec.expectAnySubstrings ?? [])]
    deductionAvailable = allWmConcs.some(c => {
      if (spec.expectedAnswer?.verdict && lower(c.verdict) === lower(spec.expectedAnswer.verdict)) return true
      const blob = [c.answer, c.subject, c.verdict].filter(Boolean).join(' ')
      return subs.length > 0 && subs.some(sub => matchesExpectedSubstring(blob, sub))
    })
  } else {
    deductionAvailable = allWmConcs.length > 0
  }

  const deductionSelected = wmSelections.some(s => s.kindPrefix === 'wm.c' || s.kindPrefix === 'wm.n')
  const reply = String(exchange?.replyText ?? '').trim()
  const hasRejectedRender = (exchange?.calls ?? []).some(
    (c, idx) => c?.type === 'tool.reason-render' && exchange?.outcomes?.[idx]?.status === 'rejected'
  )
  const renderedCleanly =
    Boolean(reply) &&
    !exchange?.policyEmptyStop &&
    !hasRejectedRender &&
    !RAW_INTERNAL_TOKEN_RE.test(reply)

  return {deductionAvailable, deductionSelected, renderedCleanly}
}

function verifyStoredExpectations(spec, stateAfter, kb = null) {
  const unified = unifiedActiveFacts(stateAfter, kb)
  const premises = (stateAfter?.reasonState?.premises ?? []).filter(p => p && !p.retracted)

  const storedFactsSpec = spec.expectStoredFacts ?? spec.expectedFacts
  if (Array.isArray(storedFactsSpec) && storedFactsSpec.length) {
    for (const exp of storedFactsSpec) {
      const hit = unified.some(f => {
        const subjOk = !exp.subject || lower(f.subject) === lower(exp.subject)
        const roleOk = exp.role ? entityMatchesRole(f, exp.role) : !f.role
        const fieldOk = !exp.field || areFieldsCompatibleForRecall(exp.field, f.field, f.semanticCategory)
        const valOk =
          exp.numValue !== undefined && f.numValue !== undefined
            ? Math.abs(Number(f.numValue) - Number(exp.numValue)) < 1e-6
            : matchesExpectedSubstring(f.value, exp.value) || lower(f.value) === lower(exp.value)
        return subjOk && roleOk && fieldOk && valOk
      })
      if (!hit) return false
    }
  }

  const premisesSpec = spec.expectPremises ?? spec.expectedPremises
  if (Array.isArray(premisesSpec) && premisesSpec.length) {
    for (const exp of premisesSpec) {
      const expRel = String(exp.rel ?? '').replace(/^rel\./, '')
      const expSubj = cleanRoleKey(exp.subject)
      const expObj = cleanRoleKey(exp.object)
      const expPol = exp.polarity === -1 || exp.polarity === 'mod.neg' || exp.polarity === 'neg' ? -1 : 1
      const hitPrem = premises.some(p => {
        const relOk = !expRel || p.rel === expRel
        const polOk = (p.polarity < 0 ? -1 : 1) === expPol
        const sKey = cleanRoleKey(p.rawSubject || p.subject)
        const oKey = cleanRoleKey(p.rawObject || p.object)
        const directMatch = (!expSubj || sKey === expSubj || sKey.includes(expSubj)) && (!expObj || oKey === expObj || oKey.includes(expObj))
        const symMatch =
          expRel === 'connected_to' &&
          (!expSubj || oKey === expSubj) &&
          (!expObj || sKey === expObj)
        return relOk && polOk && (directMatch || symMatch)
      })
      const hitUnified =
        !hitPrem &&
        expPol > 0 &&
        unified.some(
          f =>
            (!expSubj || entityMatchesRole(f, expSubj) || (!f.role && expSubj === 'visitor')) &&
            (!expObj || lower(f.value).includes(expObj))
        )
      if (!hitPrem && !hitUnified) return false
    }
  }

  return true
}

export function gradeTurnOutcome(exchange, spec = {}, context = {}) {
  const reply = String(exchange?.replyText ?? '').trim()
  const policyEmptyStop = Boolean(exchange?.policyEmptyStop)
  const unansweredForSpeech =
    !reply ||
    policyEmptyStop ||
    exchange?.replyStatus === 'unanswered' ||
    exchange?.replyStatus === 'noted' ||
    reply.startsWith('[Untrained bootstrap policy')
  const abstained = isExplicitAbstentionExchange(exchange)
  const selectedWm = extractStepWmSelections(exchange)
  const actualVerdict = extractActualVerdict(exchange)
  const {deductionAvailable, deductionSelected, renderedCleanly} = checkDeductionDiagnostics(exchange, spec)

  let outcome3Way = null // 'right' | 'wrong' | 'unanswered' (null if purely ungraded social turn)
  let factualCorrect = null
  let unsupportedClaim = false
  let unsupportedAbstentionClaim = false
  let unsupportedFactualClaim = false
  let appropriateAbstention = null
  let unnecessaryRefusal = false
  let referentResolved = null
  let correctionHandled = null
  let statementStored = null
  let gradeReason = 'ungraded-social-turn'

  const hasFactQuestionSpec = Boolean(
    (Array.isArray(spec.expectSubstrings) && spec.expectSubstrings.length) ||
      (Array.isArray(spec.expectAnySubstrings) && spec.expectAnySubstrings.length) ||
      spec.expectedAnswer
  )
  const hasCorrectionSpec = Boolean(
    spec.expectCorrectionOffer || spec.expectCorrectionApplied || spec.expectCorrectionRejected
  )
  const hasStatementSpec = Boolean(
    (Array.isArray(spec.expectStoredFacts) && spec.expectStoredFacts.length) ||
      (Array.isArray(spec.expectedFacts) && spec.expectedFacts.length) ||
      (Array.isArray(spec.expectPremises) && spec.expectPremises.length) ||
      (Array.isArray(spec.expectedPremises) && spec.expectedPremises.length)
  )
  const hasGradedExpectation = Boolean(
    spec.expectAbstain || hasFactQuestionSpec || hasCorrectionSpec || hasStatementSpec
  )

  // 1. Abstention / Unknown-verdict grading
  if (spec.expectAbstain) {
    if (unansweredForSpeech) {
      appropriateAbstention = false
      outcome3Way = 'unanswered'
      gradeReason = policyEmptyStop ? 'policy-empty-stop-on-abstention' : 'unanswered-on-abstention'
    } else {
      const forbiddenHit = (spec.forbidSubstrings ?? []).some(f => matchesExpectedSubstring(reply, f))
      appropriateAbstention = abstained && !forbiddenHit
      if (!appropriateAbstention) {
        unsupportedClaim = true
        unsupportedAbstentionClaim = true
        outcome3Way = 'wrong'
        gradeReason = forbiddenHit ? 'forbidden-claim-on-abstention' : 'unsupported-claim-instead-of-abstention'
      } else {
        outcome3Way = 'right'
        gradeReason = 'appropriate-abstention'
      }
    }
  } else if (hasFactQuestionSpec && !hasCorrectionSpec) {
    // 2. Factual / Reasoning question grading (with structured verdict, entity, number, and unit verification!)
    if (unansweredForSpeech) {
      factualCorrect = false
      outcome3Way = 'unanswered'
      gradeReason = policyEmptyStop ? 'policy-empty-stop' : 'unanswered-question'
    } else {
      const allHit = (spec.expectSubstrings ?? []).every(sub => matchesExpectedSubstring(reply, sub))
      const anyHit =
        !spec.expectAnySubstrings?.length ||
        spec.expectAnySubstrings.some(sub => matchesExpectedSubstring(reply, sub))
      const forbiddenHit = (spec.forbidSubstrings ?? []).some(sub => matchesExpectedSubstring(reply, sub))

      let structuredOk = true
      if (spec.expectedAnswer) {
        const ea = spec.expectedAnswer
        if (ea.verdict && ['yes', 'no', 'contradiction'].includes(ea.verdict)) {
          if (ea.verdict === 'contradiction') {
            structuredOk = structuredOk && (actualVerdict === 'contradiction' || /\b(?:conflict|contradict)/i.test(reply))
          } else {
            structuredOk = structuredOk && matchesExpectedSubstring(reply, ea.verdict)
          }
        }
        if (ea.entity) {
          structuredOk = structuredOk && matchesExpectedSubstring(reply, ea.entity)
        }
        if (ea.number !== undefined && ea.number !== null) {
          structuredOk =
            structuredOk &&
            (matchesExpectedSubstring(reply, String(ea.number)) ||
              matchesExpectedSubstring(reply, humanizeNumber(ea.number, {prose: true})))
        }
        if (ea.unit) {
          const uInfo = lookupUnit(ea.unit)
          const unitForms = uInfo ? [uInfo.unit, uInfo.plural] : [ea.unit]
          structuredOk = structuredOk && unitForms.some(uf => matchesExpectedSubstring(reply, uf))
        }
      }

      factualCorrect = allHit && anyHit && structuredOk && !forbiddenHit && !abstained
      if (abstained && !(allHit && anyHit && structuredOk)) {
        unnecessaryRefusal = true
        outcome3Way = 'unanswered'
        gradeReason = 'unnecessary-refusal'
      } else if (factualCorrect) {
        outcome3Way = 'right'
        gradeReason = 'matched-expected-answer'
      } else {
        unsupportedClaim = true
        unsupportedFactualClaim = true
        outcome3Way = 'wrong'
        gradeReason = forbiddenHit ? 'hit-forbidden-claim' : !structuredOk ? 'wrong-verdict-or-value-or-unit' : 'wrong-factual-answer'
      }
    }
  }

  // 3. Multi-offer & Single-offer Correction Grading (Astra §2: NEVER let `outcome3Way` stay `'right'` when `correctionHandled` is false!)
  if (spec.expectCorrectionOffer) {
    const activeOffersAfter = Array.isArray(exchange?.pendingOffersAfter)
      ? exchange.pendingOffersAfter
      : exchange?.pendingOfferAfter
        ? [exchange.pendingOfferAfter]
        : []
    const subsOk = (spec.expectSubstrings ?? []).every(sub => matchesExpectedSubstring(reply, sub))
    let offerStructOk = activeOffersAfter.length > 0
    if (offerStructOk && spec.expectedOffer) {
      const latestOff = activeOffersAfter.at(-1)
      const blob = [
        latestOff?.summary ?? '',
        latestOff?.question ?? '',
        ...(latestOff?.targets ?? []).flatMap(t => [t.role, t.field, t.after])
      ]
        .filter(Boolean)
        .join(' ')
      for (const expRole of spec.expectedOffer.roles ?? []) {
        if (!matchesExpectedSubstring(blob, expRole)) offerStructOk = false
      }
      for (const expVal of spec.expectedOffer.values ?? []) {
        if (!matchesExpectedSubstring(blob, expVal)) offerStructOk = false
      }
    }
    correctionHandled = !unansweredForSpeech && offerStructOk && subsOk
    outcome3Way = unansweredForSpeech ? 'unanswered' : correctionHandled ? 'right' : 'wrong'
    gradeReason = unansweredForSpeech
      ? 'unanswered-correction-offer'
      : correctionHandled
        ? 'correction-offer-opened'
        : 'wrong-correction-offer-target-or-value'
  }

  if (spec.expectCorrectionApplied || spec.expectCorrectionRejected) {
    const activeOffersAfter = Array.isArray(exchange?.pendingOffersAfter)
      ? exchange.pendingOffersAfter
      : exchange?.pendingOfferAfter
        ? [exchange.pendingOfferAfter]
        : []
    const expectedRemaining = Number.isInteger(spec.expectedRemainingOffers) ? spec.expectedRemainingOffers : 0
    const remainingOk = activeOffersAfter.length === expectedRemaining
    const untouchedOk =
      !Array.isArray(spec.expectUntouchedOffers) ||
      spec.expectUntouchedOffers.every(sum =>
        activeOffersAfter.some(o => lower(o.summary) === lower(sum) || (o.offerId || o.id) === sum)
      )
    const subsOk = (spec.expectSubstrings ?? []).every(sub => matchesExpectedSubstring(reply, sub))
    const forbiddenHit = (spec.forbidSubstrings ?? []).some(sub => matchesExpectedSubstring(reply, sub))

    if (spec.expectCorrectionApplied) {
      const pvs = exchange?.priorValues ?? []
      let targetsOk = pvs.length > 0
      if (targetsOk && Array.isArray(spec.expectedTargets) && spec.expectedTargets.length) {
        for (const t of spec.expectedTargets) {
          const hitT = pvs.some(
            pv =>
              (!t.role || cleanRoleKey(pv.role) === cleanRoleKey(t.role)) &&
              (!t.field || areFieldsCompatibleForRecall(t.field, pv.field)) &&
              (t.before === undefined || t.before === null || lower(pv.before) === lower(t.before)) &&
              (!t.after || lower(pv.after) === lower(t.after))
          )
          if (!hitT) targetsOk = false
        }
      }
      correctionHandled = !unansweredForSpeech && remainingOk && untouchedOk && targetsOk && subsOk && !forbiddenHit
      // If the turn ALSO answered a follow-up factual question ("Yes. So which was longer?"), update factualCorrect too!
      if (spec.hasFollowUpQuestion) {
        factualCorrect = correctionHandled
      }
      outcome3Way = unansweredForSpeech ? 'unanswered' : correctionHandled ? 'right' : 'wrong'
      gradeReason = unansweredForSpeech
        ? 'unanswered-correction-apply'
        : correctionHandled
          ? 'correction-applied-verified'
          : !remainingOk || !untouchedOk
            ? 'untouched-offers-not-preserved'
            : !targetsOk
              ? 'wrong-correction-target-applied'
              : 'wrong-followup-after-correction'
    } else {
      const noMutation = (exchange?.priorValues?.length ?? 0) === 0
      const closedRemoved =
        !spec.rejectedOfferSummary ||
        !activeOffersAfter.some(o => lower(o.summary) === lower(spec.rejectedOfferSummary))
      correctionHandled = !unansweredForSpeech && remainingOk && untouchedOk && noMutation && closedRemoved && subsOk && !forbiddenHit
      if (spec.hasFollowUpQuestion) {
        factualCorrect = correctionHandled
      }
      outcome3Way = unansweredForSpeech ? 'unanswered' : correctionHandled ? 'right' : 'wrong'
      gradeReason = unansweredForSpeech
        ? 'unanswered-correction-reject'
        : correctionHandled
          ? 'correction-rejected-verified'
          : !remainingOk || !untouchedOk
            ? 'untouched-offers-not-preserved-on-reject'
            : !noMutation
              ? 'mutated-state-on-reject'
              : 'wrong-followup-after-reject'
    }
  }

  // 4. Statement-turn stored fact / premise verification (Astra §1: statements never pass on silence!)
  if (hasStatementSpec && outcome3Way === null && context.stateAfter) {
    if (policyEmptyStop) {
      statementStored = false
      outcome3Way = 'unanswered'
      gradeReason = 'policy-empty-stop-on-statement'
    } else {
      statementStored = verifyStoredExpectations(spec, context.stateAfter, context.kb)
      outcome3Way = statementStored ? 'right' : 'wrong'
      gradeReason = statementStored ? 'stored-facts-verified' : 'missing-or-wrong-stored-fact'
    }
  }

  if (spec.expectReferent) {
    referentResolved = !unansweredForSpeech && matchesExpectedSubstring(reply, spec.expectReferent)
  }

  // 5. Score EVERY `@wm.*` choice at the step that produced the effect (Astra §2: 0 overwritten choices!)
  const wmPositionHits = []
  if (Array.isArray(spec.expectedWmChoices) && spec.expectedWmChoices.length) {
    const usedSteps = new Set()
    for (const expChoice of spec.expectedWmChoices) {
      const matchSel = selectedWm.find(
        s =>
          !usedSteps.has(`${s.stepIndex}:${s.slot}`) &&
          (!expChoice.op || s.op === expChoice.op) &&
          (!expChoice.kindPrefix || s.kindPrefix === expChoice.kindPrefix)
      )
      if (matchSel) usedSteps.add(`${matchSel.stepIndex}:${matchSel.slot}`)
      const refMatches = expChoice.ref
        ? matchSel?.ref === expChoice.ref
        : matchSel?.index === expChoice.targetIndex
      const stepEffectOk =
        expChoice.op === 'tool.session-apply-correction'
          ? correctionHandled !== false && outcome3Way === 'right'
          : outcome3Way === 'right'
      wmPositionHits.push({
        op: expChoice.op || matchSel?.op || null,
        expectedRef: expChoice.ref || null,
        selectedRef: matchSel?.ref || null,
        targetIndex: expChoice.targetIndex,
        correct: Boolean(refMatches && stepEffectOk)
      })
    }
  } else if (Number.isInteger(spec.expectedWmIndex) && spec.expectedWmIndex >= 1) {
    const turnRight = outcome3Way === 'right'
    const matchedIdx = spec.expectedWmRef
      ? selectedWm.some(x => x.ref === spec.expectedWmRef)
      : selectedWm.some(x => x.index === spec.expectedWmIndex)
    wmPositionHits.push({
      op: null,
      expectedRef: spec.expectedWmRef || null,
      selectedRef: selectedWm[0]?.ref || null,
      targetIndex: spec.expectedWmIndex,
      correct: Boolean(turnRight && matchedIdx)
    })
  }

  return {
    graded: hasGradedExpectation && outcome3Way !== null,
    unanswered: outcome3Way === 'unanswered' || (!hasStatementSpec && unansweredForSpeech),
    policyEmptyStop,
    abstained,
    verdict: actualVerdict,
    outcome3Way,
    factualCorrect,
    unsupportedClaim,
    unsupportedAbstentionClaim,
    unsupportedFactualClaim,
    appropriateAbstention,
    unnecessaryRefusal,
    referentResolved,
    correctionHandled,
    statementStored,
    wmPositionHit: wmPositionHits[0] ?? null,
    wmPositionHits,
    deductionAvailable,
    deductionSelected,
    renderedCleanly,
    gradeReason
  }
}

function cloneStateSnapshot(st) {
  if (!st) return null
  return structuredClone(st)
}

export async function evaluateConversationSuite({
  suite = [],
  systemName = 'vsaLLM',
  createAdapter,
  kb = null,
  disclosure = {}
} = {}) {
  const sessionCreateT0 = performance.now()
  const firstSession = await createAdapter()
  const sessionCreateMs = Number((performance.now() - sessionCreateT0).toFixed(3))
  const assetColdLoadMs =
    disclosure.assetColdLoadMs !== undefined ? disclosure.assetColdLoadMs : null
  const coldStartMs = assetColdLoadMs !== null ? Number((assetColdLoadMs + sessionCreateMs).toFixed(3)) : sessionCreateMs
  const assets = firstSession.getAssetReport?.() ?? {}

  const traces = []
  const counts = {
    conversationsTotal: suite.length,
    gradedConversations: 0,
    ungradedConversations: 0,
    conversationsResolved: 0,
    turnsTotal: 0,
    gradedTurns: 0,
    ungradedTurns: 0,
    emptyPolicyTurns: 0,
    right: 0,
    wrong: 0,
    unanswered: 0,
    statementCases: 0,
    statementsStored: 0,
    factualQuestions: 0,
    factualCorrect: 0,
    unsupportedClaims: 0,
    unsupportedClaimsDenominator: 0,
    unsupportedAbstentionClaims: 0,
    unsupportedFactualClaims: 0,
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
    wmItem2PlusCorrect: 0,
    deductionAvailableTurns: 0,
    deductionSelectedTurns: 0,
    renderedCleanlyTurns: 0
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
    let convGradedTurns = 0
    const turnTraces = []

    for (const turnSpec of convCase.turns ?? []) {
      counts.turnsTotal++
      const stateBefore = cloneStateSnapshot(session.getState?.())
      const res = await session.send(turnSpec.visitor)
      const stateAfter = cloneStateSnapshot(session.getState?.() ?? res.sessionState)
      const ex = res.exchange
      const stateDiff = computeStateDiff(stateBefore, stateAfter, kb)
      const grade = gradeTurnOutcome(ex, turnSpec, {stateBefore, stateAfter, stateDiff, kb})

      if (grade.policyEmptyStop) counts.emptyPolicyTurns++
      if (grade.deductionAvailable) counts.deductionAvailableTurns++
      if (grade.deductionSelected) counts.deductionSelectedTurns++
      if (grade.renderedCleanly) counts.renderedCleanlyTurns++

      if (grade.outcome3Way !== null) {
        convGradedTurns++
        counts.gradedTurns++
        if (grade.outcome3Way === 'right') counts.right++
        else if (grade.outcome3Way === 'wrong') {
          counts.wrong++
          allConvTurnsPassed = false
        } else {
          counts.unanswered++
          allConvTurnsPassed = false
        }
      } else {
        counts.ungradedTurns++
      }

      if (grade.statementStored !== null) {
        counts.statementCases++
        if (grade.statementStored) counts.statementsStored++
        else allConvTurnsPassed = false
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
      if (grade.unsupportedAbstentionClaim) counts.unsupportedAbstentionClaims++
      if (grade.unsupportedFactualClaim) counts.unsupportedFactualClaims++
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
      for (const hit of grade.wmPositionHits ?? []) {
        if (hit.targetIndex === 1) {
          counts.wmItem1Cases++
          if (hit.correct) counts.wmItem1Correct++
        } else {
          counts.wmItem2PlusCases++
          if (hit.correct) counts.wmItem2PlusCorrect++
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
        policyEmptyStop: grade.policyEmptyStop,
        verdict: grade.verdict,
        calls: ex?.calls ?? [],
        outcomes: ex?.outcomes ?? [],
        stateDiff,
        deductionAvailable: grade.deductionAvailable,
        deductionSelected: grade.deductionSelected,
        renderedCleanly: grade.renderedCleanly,
        gradeReason: grade.gradeReason,
        metrics: ex?.metrics ?? null,
        timings: ex?.timings ?? null,
        grade
      })
    }

    counts.unsupportedClaimsDenominator = counts.abstentionCases + counts.factualQuestions

    // Astra §1: Conversations with 0 graded turns are NEVER counted in `conversationsResolved`!
    const isUngradedConv = convGradedTurns === 0
    if (isUngradedConv) {
      counts.ungradedConversations++
    } else {
      counts.gradedConversations++
      if (allConvTurnsPassed) counts.conversationsResolved++
    }

    const lastTurn = turnTraces.at(-1) ?? null
    traces.push({
      id: convCase.id,
      ungraded: isUngradedConv,
      resolved: isUngradedConv ? null : allConvTurnsPassed,
      calls: turnTraces.flatMap(t => t.calls),
      verdict: lastTurn?.verdict ?? 'ungraded',
      stateDiff: lastTurn?.stateDiff ?? null,
      deductionAvailable: turnTraces.some(t => t.deductionAvailable),
      deductionSelected: turnTraces.some(t => t.deductionSelected),
      renderedCleanly: turnTraces.every(t => t.renderedCleanly),
      policyEmptyStop: turnTraces.some(t => t.policyEmptyStop),
      gradeReason: isUngradedConv
        ? 'ungraded-social-conversation'
        : turnTraces.find(t => t.grade?.outcome3Way && t.grade.outcome3Way !== 'right')?.gradeReason ??
          lastTurn?.gradeReason ??
          'resolved',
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
      timingNote: 'sessionCreateMs measures in-memory session instantiation (<1 ms); assetColdLoadMs measures initial archive/chunker/wasm/KB decompression load',
      ...disclosure
    },
    assets,
    sessionCreateMs,
    assetColdLoadMs,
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

// Opus §1.3 Stereotyped `(turnIndex, firstItem)` Dummy Baseline Policy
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
