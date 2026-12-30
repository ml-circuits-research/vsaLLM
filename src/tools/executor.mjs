// Step 5 · Execution (`src/tools/executor.mjs`) — vsaLLM-proposal.md §2 & §3.
// Executes ONE model-selected tool against `workingMemory` and `sessionState`,
// returning distinguishable typed outcomes BEFORE the next Decision step:
//   `found` (with count/items), `miss`, `contradiction`, `ambiguous`, `pending`, `rejected` (with reason).

import {wire, atom, str, ref, get} from '../vsa/wires.mjs'
import {WH_WORDS, ANAPHOR_WORDS} from '../kb/grammar.mjs'
import {extractCoordinatedEndpoints} from '../cognitive/reading.mjs'
import {
  executeSessionRemember,
  executeSessionOfferCorrection,
  executeSessionApplyCorrection,
  executeSessionRecall,
  unifiedActiveFacts,
  cleanRoleKey,
  entityMatchesRole
} from './session-facts.mjs'
import {executeKnowledgeFind, executeKnowledgeGet} from './knowledge.mjs'
import {
  ensureReasonState,
  applyReasonScope,
  applyReasonAssert,
  applyReasonKb,
  solveReasonQuery,
  computeReasonCalc
} from './reasoning.mjs'
import {executeReasonRender} from './render.mjs'
import {executeDialogSay} from './converse.mjs'

const OUTCOME_STATUSES = new Set(['found', 'miss', 'contradiction', 'ambiguous', 'pending', 'rejected'])
const QUANTITY_PRODUCER_OPS = new Set(['tool.session-recall', 'tool.knowledge-get', 'tool.reason-calc'])

function buildQuantityValueWire(stepNumber, callId, quantity, {leftRef = '', rightRef = '', wireById = null} = {}) {
  const valId = `v${stepNumber}`
  const subj = String(quantity.subject ?? '')
  const amtStr = String(quantity.amount)
  const unitStr = String(quantity.unit ?? '')
  const srcStr = String(quantity.source ?? 'calculator')
  const summary = [subj, amtStr, unitStr].filter(Boolean).join(' ')
  const slots = [
    ref('by', callId),
    str('summary', summary),
    str('subject', subj),
    atom('amount', amtStr),
    str('unit', unitStr),
    str('source', srcStr)
  ]
  if (quantity.op) slots.push(atom('op', String(quantity.op)))
  if (leftRef && (!wireById || wireById.has(leftRef))) slots.push(ref('left', leftRef))
  if (rightRef && (!wireById || wireById.has(rightRef))) slots.push(ref('right', rightRef))
  if (quantity.tie !== undefined) slots.push(atom('tie', quantity.tie ? 'true' : 'false'))
  return wire(valId, 'value.quantity', ...slots)
}

export function buildExecutionWires(stepNumber, call, outcome, {wireById = null} = {}) {
  const callId = 't' + stepNumber
  const status = OUTCOME_STATUSES.has(outcome?.status) ? outcome.status : 'found'

  if (status === 'rejected') {
    return [
      wire(
        'rej' + stepNumber,
        'host.rejection',
        str('op', String(call?.type ?? 'unknown')),
        atom('status', 'rejected'),
        str('reason', String(outcome?.reason ?? 'invalid-call'))
      )
    ]
  }

  const cleanArgs = Object.entries(call?.args ?? {})
    .filter(([, v]) => v !== undefined && v !== null && v !== '' && v !== 'arg.none')
    .map(([k, v]) => [k, String(v).startsWith('@') ? String(v).slice(1) : String(v)])
  const callWire = wire(callId, call.type, ...cleanArgs.map(([k, v]) => ref(k, v)))
  const resultSlots = [
    ref('by', callId),
    atom('status', status),
    ...(outcome?.count !== undefined ? [atom('count', String(outcome.count))] : [])
  ]
  const resultWire = wire('r' + stepNumber, 'vm.result', ...resultSlots)
  const outWires = [callWire, resultWire]

  if (call.type === 'tool.reason-query' || call.type === 'tool.reason-calc') {
    const verdictId = `verdict.${stepNumber}`
    const vStatus = outcome?.verdict ?? status
    outWires.push(wire(verdictId, 'reason.verdict', ref('by', callId), atom('status', vStatus)))
  }

  if (call.type === 'tool.knowledge-find') {
    const batchId = outcome?.batchId ?? `batch.t${stepNumber}`
    outWires.push(
      wire(
        batchId,
        'knowledge.batch',
        ref('by', callId),
        atom('total', String(outcome?.total ?? 0))
      )
    )
  }

  // Emit reusable typed `@v*` (`value.quantity`) wire ONLY on `found` numeric/quantity/duration/clock outcomes
  // (NEVER on `miss`, `ambiguous`, `pending`, `contradiction`, or `rejected` — Astra §3)!
  if (
    status === 'found' &&
    QUANTITY_PRODUCER_OPS.has(call.type) &&
    outcome?.quantity &&
    Number.isFinite(Number(outcome.quantity.amount))
  ) {
    const leftArg = call.type === 'tool.reason-calc' ? String(call.args?.a ?? '').replace(/^@/, '') : ''
    const rightArg = call.type === 'tool.reason-calc' ? String(call.args?.b ?? '').replace(/^@/, '') : ''
    outWires.push(
      buildQuantityValueWire(stepNumber, callId, outcome.quantity, {
        leftRef: leftArg,
        rightRef: rightArg,
        wireById
      })
    )
  }

  return outWires
}

export async function executeSelectedTool(
  call,
  {
    stepNumber = 1,
    turnIndex = 0,
    sessionState,
    reasonState,
    workingMemory,
    kb,
    inputWires = [],
    reading = [],
    batchStore = new Map()
  } = {}
) {
  if (!call || typeof call.type !== 'string') {
    const outcome = {status: 'rejected', reason: 'null-or-malformed-call', origin: 'executor'}
    return {outcome, reasonState, wires: buildExecutionWires(stepNumber, call, outcome)}
  }

  const wireById = new Map((inputWires ?? []).map(w => [w.id, w]))
  const stripAt = id => (typeof id === 'string' && id.startsWith('@') ? id.slice(1) : id)
  const resolveWireText = rawId => {
    const id = stripAt(rawId)
    if (!id || id === 'arg.none') return ''
    const w = wireById.get(id)
    if (!w) return String(id)
    if (w.type === 'vm.value') return String(get(w, 'text') ?? '')
    if (w.type === 'value.quantity') {
      return [get(w, 'amount'), get(w, 'unit')].filter(Boolean).join(' ')
    }
    if (w.type?.startsWith('wm.')) {
      return String(get(w, 'label') || get(w, 'answer') || get(w, 'value') || get(w, 'spanLabel') || get(w, 'subject') || id)
    }
    return String(get(w, 'name') || get(w, 'text') || id)
  }

  // Read structured `@v*` (`value.quantity`) operands directly from typed wire slots / `rs.values` — NEVER scraping prose!
  const resolveCalcOperand = (rawId, curRs) => {
    const id = stripAt(rawId)
    if (!id || id === 'arg.none') return ''
    const stored = curRs?.values?.[id]
    const w = wireById.get(id)
    if (stored || w?.type === 'value.quantity') {
      const amt = stored ? stored.amount : Number(get(w, 'amount'))
      const unit = stored ? stored.unit : String(get(w, 'unit') ?? '')
      const subject = stored ? stored.subject : String(get(w, 'subject') ?? '')
      const source = stored ? stored.source : String(get(w, 'source') ?? 'calculator')
      return {
        isStructuredQuantity: true,
        wireId: id,
        value: amt,
        amount: amt,
        unit,
        scale: stored?.scale ?? undefined,
        subject,
        source,
        citations: stored?.citations ?? (source && source !== 'calculator' ? [source] : []),
        clockMeta: stored?.clockMeta ?? null,
        traceStep: stored?.traceStep ?? (subject ? `${subject}: ${amt}${unit && unit !== 'clock' ? ' ' + unit : ''}` : `${amt}${unit && unit !== 'clock' ? ' ' + unit : ''}`),
        tie: stored?.tie
      }
    }
    return resolveWireText(id)
  }

  let rs = ensureReasonState(reasonState)
  let outcome

  switch (call.type) {
    case 'tool.session-remember':
      outcome = executeSessionRemember(call, {sessionState, workingMemory, wireById, resolveWireText, turnIndex, reading, kb})
      break
    case 'tool.session-offer-correction':
      outcome = executeSessionOfferCorrection(call, {sessionState, workingMemory, wireById, resolveWireText, turnIndex, kb})
      break
    case 'tool.session-apply-correction':
      outcome = executeSessionApplyCorrection(call, {sessionState, workingMemory, turnIndex})
      break
    case 'tool.session-recall':
      outcome = executeSessionRecall(call, {sessionState, resolveWireText, turnIndex, reading, kb})
      if (outcome?.status === 'found' && outcome.quantity) {
        const valId = `v${stepNumber}`
        outcome.valueId = valId
        rs = {
          ...rs,
          values: {
            ...rs.values,
            [valId]: {
              kind: 'value',
              valueId: valId,
              ...outcome.quantity,
              text: outcome.reply,
              sources: ['session.facts']
            }
          }
        }
      }
      break
    case 'tool.knowledge-find':
      outcome = await executeKnowledgeFind(call, {kb, resolveWireText, stepNumber, batchStore, reading})
      break
    case 'tool.knowledge-get':
      outcome = executeKnowledgeGet(call, {kb, batchStore, reading, sessionState})
      if (outcome?.status === 'found' && outcome.quantity) {
        const valId = `v${stepNumber}`
        outcome.valueId = valId
        rs = {
          ...rs,
          values: {
            ...rs.values,
            [valId]: {
              kind: 'value',
              valueId: valId,
              ...outcome.quantity,
              text: outcome.reply,
              sources: outcome.citations?.length ? outcome.citations : ['knowledgeBase']
            }
          }
        }
      }
      break
    case 'tool.reason-scope': {
      rs = applyReasonScope(rs, {
        mode: call.args?.mode,
        agent: call.args?.agent && call.args.agent !== 'arg.none' ? resolveWireText(call.args.agent) : null,
        anchor: call.args?.anchor && call.args.anchor !== 'arg.none' ? resolveWireText(call.args.anchor) : null
      })
      outcome = {status: 'found', count: 1, items: [rs.scope], origin: 'tool.reason-scope'}
      break
    }
    case 'tool.reason-assert': {
      let subj = resolveWireText(call.args?.subject)
      const obj = resolveWireText(call.args?.object)
      const prop = call.args?.prop && call.args.prop !== 'arg.none' ? resolveWireText(call.args.prop) : ''
      if (!subj || !obj) {
        outcome = {status: 'rejected', reason: 'missing-assert-subject-or-object', origin: 'tool.reason-assert'}
      } else {
        // Resolve anaphoric subject ("it", "he", "she") across unified store when `rs.lastSubject` is absent
        if (ANAPHOR_WORDS.has(subj.trim().toLowerCase()) && !rs.lastSubject) {
          const unified = unifiedActiveFacts(sessionState, kb)
          const latestRole = [...unified].reverse().find(f => Boolean(f.role))
          if (latestRole?.role) subj = latestRole.role
        }
        // Preserve coordinated second endpoints ("A is connected to B and C" -> both (A,B) and (A,C)!)
        const relClean = String(call.args?.rel ?? '').replace(/^rel\./, '')
        const endpoints =
          relClean === 'connected_to' || /\s+and\s+/i.test(obj)
            ? extractCoordinatedEndpoints(reading, obj)
            : [obj]
        const targetObjs = endpoints.length ? endpoints : [obj]

        const addedPremises = []
        let anyDuplicate = false
        for (const singleObj of targetObjs) {
          const res = applyReasonAssert(
            rs,
            {
              rel: call.args?.rel,
              polarity: call.args?.polarity,
              weight: call.args?.weight,
              subject: subj,
              object: singleObj,
              ...(prop ? {prop} : {})
            },
            {cs: kb?.commonsense, turn: turnIndex}
          )
          rs = res.reason
          if (res.premise) addedPremises.push(res.premise)
          if (res.duplicate) anyDuplicate = true
        }

        // Retract any superseded `sessionState.facts` entry on world-scope positive place/work/schedule assertions!
        const retractedFactIds = []
        if ((rs.scope?.mode ?? 'world') === 'world' && String(call.args?.polarity ?? 'mod.pos') !== 'mod.neg') {
          const effSubj = addedPremises[0]?.rawSubject || subj
          for (const f of sessionState?.facts ?? []) {
            if (!f || f.retracted || !f.role) continue
            if (!entityMatchesRole(f, effSubj) && cleanRoleKey(f.role) !== cleanRoleKey(effSubj)) continue
            const sameCat =
              (['at_loc', 'moves_to'].includes(relClean) && ['location', 'place', 'city'].includes(f.field)) ||
              (relClean === 'holds_at' && ['schedule', 'day', 'time'].includes(f.field)) ||
              (relClean === 'is_a' && f.field === 'work')
            if (sameCat) retractedFactIds.push(f.id)
          }
        }

        outcome = {
          status: 'found',
          count: addedPremises.length,
          duplicate: anyDuplicate && addedPremises.length <= 1,
          items: addedPremises,
          ...(retractedFactIds.length ? {retractedFactIds} : {}),
          origin: 'tool.reason-assert'
        }
      }
      break
    }
    case 'tool.reason-kb': {
      const subj = resolveWireText(call.args?.subject)
      if (!subj) {
        outcome = {status: 'rejected', reason: 'missing-reason-kb-subject', origin: 'tool.reason-kb'}
      } else {
        const res = applyReasonKb(rs, {domain: call.args?.domain, subject: subj, rel: call.args?.rel}, {cs: kb?.commonsense})
        rs = res.reason
        outcome = {
          status: res.entry.count > 0 ? 'found' : 'miss',
          count: res.entry.count,
          items: res.matches,
          origin: 'tool.reason-kb'
        }
      }
      break
    }
    case 'tool.reason-query': {
      const subj = resolveWireText(call.args?.subject)
      const obj = call.args?.object && call.args.object !== 'arg.none' ? resolveWireText(call.args.object) : ''
      const prop = call.args?.prop && call.args.prop !== 'arg.none' ? resolveWireText(call.args.prop) : ''
      const rWords = Array.isArray(reading)
        ? reading.flatMap(r => (r?.sourceOrder ?? []).map(o => String(o?.value ?? '')))
        : []
      const isWhQuestion = rWords.some(w => WH_WORDS.has(w.toLowerCase()))
      const kFacts = typeof workingMemory?.knowledgeFacts === 'function' ? workingMemory.knowledgeFacts() : []
      const solved = solveReasonQuery(
        rs,
        {op: call.args?.op, rel: call.args?.rel, subject: subj, object: obj, prop},
        {cs: kb?.commonsense, knowledgeFacts: kFacts, isWhQuestion, sessionState, readingWords: rWords}
      )
      const verdictId = `verdict.${stepNumber}`
      rs = {...rs, verdicts: {...rs.verdicts, [verdictId]: solved}, lastSubject: subj || rs.lastSubject}
      const status =
        solved.verdict === 'contradiction' || solved.verdict === 'conflict'
          ? 'contradiction'
          : solved.verdict === 'unknown'
            ? 'miss'
            : 'found'
      outcome = {
        status,
        verdict: solved.verdict,
        verdictId,
        count: solved.values?.length ?? (status === 'found' ? 1 : 0),
        items: [solved],
        sources: solved.sources ?? [],
        origin: 'tool.reason-query'
      }
      break
    }
    case 'tool.reason-calc': {
      const opA = resolveCalcOperand(call.args?.a, rs)
      const opB = resolveCalcOperand(call.args?.b, rs)
      const calc = computeReasonCalc(call.args?.op, opA, opB)
      if (!calc.ok) {
        outcome = {status: 'rejected', reason: calc.error, origin: 'tool.reason-calc'}
      } else {
        const verdictId = `verdict.${stepNumber}`
        const valueId = `v${stepNumber}`
        const leftId = stripAt(call.args?.a ?? '')
        const rightId = stripAt(call.args?.b ?? '')
        const leftRec = rs.values?.[leftId] ?? null
        const rightRec = rs.values?.[rightId] ?? null
        const priorNotes = [...(leftRec?.chainNotes ?? []), ...(rightRec?.chainNotes ?? [])]
        const stepSym =
          calc.op === 'add' || calc.op === 'time_add'
            ? '+'
            : calc.op === 'sub' || calc.op === 'time_diff'
              ? '−'
              : calc.op === 'mul'
                ? '×'
                : calc.op === 'div'
                  ? '÷'
                  : calc.op
        const fmtOpnd = (opnd, rec) => {
          if (rec?.subject) return `${rec.subject} (${rec.amount}${rec.unit && rec.unit !== 'clock' ? ' ' + rec.unit : ''})`
          if (typeof opnd === 'object' && opnd.isStructuredQuantity) {
            return opnd.subject
              ? `${opnd.subject} (${opnd.amount}${opnd.unit && opnd.unit !== 'clock' ? ' ' + opnd.unit : ''})`
              : `${opnd.amount}${opnd.unit && opnd.unit !== 'clock' ? ' ' + opnd.unit : ''}`
          }
          return String(opnd)
        }
        const curNote =
          calc.op === 'min' || calc.op === 'max'
            ? calc.tie && calc.tiedSubjects?.length === 2
              ? `${calc.op}(${fmtOpnd(opA, leftRec)}, ${fmtOpnd(opB, rightRec)}) = ${calc.text}`
              : `${calc.op}(${fmtOpnd(opA, leftRec)}, ${fmtOpnd(opB, rightRec)}) → ${calc.text}`
            : `${fmtOpnd(opA, leftRec)} ${stepSym} ${fmtOpnd(opB, rightRec)} = ${calc.text}`
        const chainNotes = [...new Set([...priorNotes, curNote])]
        const explainText = `${calc.text} (${chainNotes.join('; ')})`
        const effSources = calc.sources?.length ? calc.sources : ['calculator']
        const effCitations = calc.citations ?? []
        const quantityMeta = calc.quantity
          ? {...calc.quantity, left: leftId, right: rightId}
          : null
        const vRec = {
          kind: 'calc',
          ...calc,
          verdictId,
          valueId,
          left: leftId,
          right: rightId,
          chainNotes,
          explainText,
          sources: effSources,
          citations: effCitations
        }
        rs = {
          ...rs,
          verdicts: {...rs.verdicts, [verdictId]: vRec, [valueId]: vRec},
          values: quantityMeta
            ? {
                ...rs.values,
                [valueId]: {
                  ...vRec,
                  ...quantityMeta
                }
              }
            : rs.values
        }
        outcome = {
          status: 'found',
          verdict: 'value',
          verdictId,
          valueId,
          count: 1,
          items: [vRec],
          ...(quantityMeta ? {quantity: quantityMeta} : {}),
          sources: effSources,
          ...(effCitations.length ? {citations: effCitations} : {}),
          origin: 'tool.reason-calc',
          reply: calc.text.endsWith('.') ? calc.text : `${calc.text}.`
        }
      }
      break
    }
    case 'tool.reason-render':
      outcome = executeReasonRender(call, {reasonState: rs, workingMemory, resolveWireText, turnIndex})
      break
    case 'tool.dialog-say':
      outcome = executeDialogSay(call, {sessionState, workingMemory, resolveWireText, turnIndex})
      break
    default:
      outcome = {status: 'rejected', reason: 'unsupported-tool:' + call.type, origin: 'executor'}
  }

  const wires = buildExecutionWires(stepNumber, call, outcome, {wireById})
  return {outcome, reasonState: rs, wires}
}
