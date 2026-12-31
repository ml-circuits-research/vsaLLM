// Read-only observation of the same Decision calls that drive the scored conversation.
// No case data or scoring function crosses the policy boundary.
import {allowedPointer} from '../src/vsa/contract.mjs'
import {get} from '../src/vsa/wires.mjs'

const render = 'tool.reason-render'
const refId = id => id?.startsWith('@') ? id.slice(1) : id
const normalized = value => typeof value === 'string' || Number.isFinite(value)
  ? String(value).trim().toLowerCase().replace(/\s+/gu, ' ')
  : ''

export const conclusionAuditContract = {
  scope: 'Count a conversation once per observation in scope. The final turn includes every part. Earlier answers can be unrelated to the final question.',
  totals: 'Parts are counted individually. Decisions, action frequencies, rejections, capped attempts and changed render references are counted per step. Actions include STOP and incomplete calls.',
  exact: 'Whole workingMemory answer equals a nonempty gold alias after case and whitespace normalization. No explanation, substring, unit conversion or inferred equivalence. Only exactEligible cases have aliases.',
  evidence: 'Counts indicate available sessionState premises and workingMemory facts. They do not verify that the required premises were read, retained or used.',
  visible: 'A typed handle is in the current Decision input and encoder, and the menu allows it as a reason-render verdict. Its concrete answer need not be encoded.',
  selected: 'A complete model call requests that visible handle as a reason-render verdict. This includes rejected or capped attempts. Confirmed means Execution returned the same reference without rejection.',
  toolResults: 'Later Decisions can see Execution quantities (amount only) and verdicts (scalar value, calculation text or polarity). toolResultOnlyExact requires no matching workingMemory conclusion in scope. Results without another Decision can be missed.',
  toolReplies: 'The existing reply scorer is applied separately to found lookup, recall and calculation replies. This can count intermediate outputs, and is distinct from exact equality and final reply accuracy.',
  limits: 'These observations describe the executed path only. They establish neither premise completeness nor a performance bound.'
}

// A verdict is scoped to the part that produced its wire. A previous part can have
// left a different verdict under the same ID in sessionState.
function resultValue(wire, sessionState) {
  if (wire.type === 'value.quantity') return wire.payload?.amount
  const v = sessionState.reasonState?.verdicts?.[wire.id]
  if (!v || v.twoReadings) return
  if (v.kind === 'calc') return v.text
  if (v.openQuery) return v.values?.length === 1 ? v.values[0] : undefined
  return v.believedLocation ?? v.verdict
}

function observeStep(config, enc, {allVisibleWires, sessionState, stepNumber}, decision) {
  const op = config.ops.indexOf(render)
  const slot = config.slots[op].indexOf('verdict')
  const visible = new Map()
  const toolResults = new Map()
  let foundBatch = false
  for (const w of allVisibleWires) {
    if (w.type === 'knowledge.batch' && Number(get(w, 'total')) > 0) foundBatch = true
    if (!['wm.conclusion', 'wm.fact', 'reason.verdict', 'value.quantity'].includes(w.type)) continue
    const at = enc.handles.indexOf(w.id)
    if (at < 0 || at >= enc.handles.length - 1 || enc.disabledOps?.has(render) ||
        !allowedPointer(config, op, slot, enc.types, at)) continue
    if (w.type === 'reason.verdict' || w.type === 'value.quantity') {
      toolResults.set(w.id, resultValue(w, sessionState))
    } else {
      visible.set(w.id, w.type)
    }
  }
  return {
    step: stepNumber, visible, toolResults, foundBatch,
    action: decision.stop ? 'STOP' : (decision.call ?? decision.missingSlot).type,
    requested: decision.call?.type === render ? refId(decision.call.args.verdict) : null
  }
}

export function observePolicy(model) {
  const parts = []
  const policy = {
    ...model,
    begin(context) {
      const stepper = model.begin(context)
      const {workingMemory, partIndex} = context
      const part = {
        partIndex,
        conclusions: workingMemory.conclusions.map(({id, answer}) => ({id, answer})),
        facts: workingMemory.facts.map(({id, source}) => ({id, source})),
        steps: []
      }
      parts.push(part)
      return (enc, meta) => {
        const decision = stepper(enc, meta)
        if (!part.steps.length) {
          part.hasPremises = meta.sessionState.reasonState?.premises?.some(p => !p.retracted && !p.superseded)
        }
        // Snapshot before Execution appends wires to these same arrays in place.
        part.steps.push(observeStep(model.config, enc, meta, decision))
        return decision
      }
    }
  }

  function finishTurn(exchange) {
    const traces = exchange.partTraces
    if (parts.length !== traces.length) throw Error('Decision and turn part counts disagree')
    for (const [i, part] of parts.entries()) {
      const trace = traces[i]
      if (part.partIndex !== trace.partIndex) throw Error('Decision and turn part indices disagree')
      for (const step of part.steps) {
        const recorded = trace.steps.find(s => s.step === step.step)
        // A final non-STOP Decision over the call budget is not executed or in the trace.
        if (!recorded && trace.stopReason === 'max-calls-reached' && step === part.steps.at(-1)) {
          step.capped = true
          continue
        }
        if (recorded?.action !== step.action) throw Error('Decision and Execution traces disagree')
        step.outcome = recorded.outcome
      }
    }
    return parts.splice(0)
  }
  return {policy, finishTurn}
}

function emptyCounts() {
  return {
    total: 0, exactEligible: 0, parts: 0, decisions: 0, actions: {}, actionsWithVisibleExact: {},
    rejected: 0, capped: 0, renderReferenceChanges: 0,
    activePremises: 0, retrievedFacts: 0, visibleFacts: 0, visibleSessionPremises: 0, nonemptyKnowledgeBatch: 0,
    producedExact: 0, visibleExact: 0, selectedExact: 0, confirmedExact: 0,
    visibleToolResultExact: 0, selectedToolResultExact: 0, toolResultOnlyExact: 0,
    rightToolReply: 0, rightToolReplyWithoutExactConclusion: 0
  }
}

function countConversation(parts, answers, isRightReply) {
  const row = emptyCounts()
  row.total = 1
  row.parts = parts.length
  row.exactEligible = Number(answers.size > 0)
  for (const part of parts) {
    if (part.hasPremises) row.activePremises = 1
    if (part.facts.length) row.retrievedFacts = 1
    const exact = part.conclusions.filter(c => answers.has(normalized(c.answer)))
    if (exact.length) row.producedExact = 1
    for (const step of part.steps) {
      const {action, outcome, requested, visible, toolResults} = step
      row.decisions++
      row.actions[action] = (row.actions[action] ?? 0) + 1
      if (step.capped) row.capped++
      if (outcome?.status === 'rejected') row.rejected++
      if (requested && outcome?.selectedRef && requested !== refId(outcome.selectedRef)) row.renderReferenceChanges++
      if (step.foundBatch) row.nonemptyKnowledgeBatch = 1
      for (const f of part.facts) {
        if (visible.get(f.id) !== 'wm.fact') continue
        row.visibleFacts = 1
        if (f.source === 'session.premise') row.visibleSessionPremises = 1
      }
      const options = exact.filter(c => visible.get(c.id) === 'wm.conclusion')
      if (options.length) {
        row.visibleExact = 1
        row.actionsWithVisibleExact[action] = (row.actionsWithVisibleExact[action] ?? 0) + 1
      }
      if (options.some(c => c.id === requested)) {
        row.selectedExact = 1
        if (outcome?.status !== 'rejected' && refId(outcome?.selectedRef) === requested) row.confirmedExact = 1
      }
      for (const [id, value] of toolResults) {
        if (!answers.has(normalized(value))) continue
        row.visibleToolResultExact = 1
        if (requested === id) row.selectedToolResultExact = 1
      }
      if (outcome?.status === 'found' && outcome.reply &&
          ['tool.knowledge-get', 'tool.session-recall', 'tool.reason-calc'].includes(action) &&
          isRightReply(outcome.reply)) row.rightToolReply = 1
    }
  }
  if (row.exactEligible && !row.producedExact) {
    row.toolResultOnlyExact = row.visibleToolResultExact
    row.rightToolReplyWithoutExactConclusion = row.rightToolReply
  }
  return row
}

function addRow(bucket, row) {
  for (const [key, count] of Object.entries(row)) {
    if (key === 'actions' || key === 'actionsWithVisibleExact') {
      for (const [action, n] of Object.entries(count)) bucket[key][action] = (bucket[key][action] ?? 0) + n
    } else bucket[key] += count
  }
}

export function createConclusionAudit() {
  const conversation = {overall: emptyCounts(), byKind: {}}
  const finalTurn = {overall: emptyCounts(), byKind: {}}
  return {
    conversation, finalTurn,
    // Only invoked after the conversation has completed. The scorer never reaches Decision.
    add(turns, kind, goldAnswers, isRightReply) {
      const answers = new Set((goldAnswers ?? []).map(normalized).filter(Boolean))
      for (const [scope, parts] of [[conversation, turns.flat()], [finalTurn, turns.at(-1) ?? []]]) {
        const row = countConversation(parts, answers, isRightReply)
        addRow(scope.overall, row)
        addRow(scope.byKind[kind] ??= emptyCounts(), row)
      }
    }
  }
}
