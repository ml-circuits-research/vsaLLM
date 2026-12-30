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

export function buildExecutionWires(stepNumber, call, outcome) {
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

  const cleanArgs = Object.entries(call?.args ?? {}).filter(
    ([, v]) => v !== undefined && v !== null && v !== '' && v !== 'arg.none'
  )
  const callWire = wire(callId, call.type, ...cleanArgs.map(([k, v]) => ref(k, v)))
  const resultSlots = [
    ref('by', callId),
    atom('status', status),
    ...(outcome?.count !== undefined ? [atom('count', String(outcome.count))] : [])
  ]
  const resultWire = wire('r' + stepNumber, 'vm.result', ...resultSlots)

  if (call.type === 'tool.reason-query' || call.type === 'tool.reason-calc') {
    const verdictId = `verdict.${stepNumber}`
    const vStatus = outcome?.verdict ?? status
    const verdictWire = wire(verdictId, 'reason.verdict', ref('by', callId), atom('status', vStatus))
    return [callWire, resultWire, verdictWire]
  }

  if (call.type === 'tool.knowledge-find') {
    const batchId = outcome?.batchId ?? `batch.t${stepNumber}`
    const batchWire = wire(
      batchId,
      'knowledge.batch',
      ref('by', callId),
      atom('total', String(outcome?.total ?? 0))
    )
    return [callWire, resultWire, batchWire]
  }

  return [callWire, resultWire]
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
  const resolveWireText = id => {
    if (!id || id === 'arg.none') return ''
    const w = wireById.get(id)
    if (!w) return String(id)
    if (w.type === 'vm.value') return String(get(w, 'text') ?? '')
    if (w.type?.startsWith('wm.')) {
      return String(get(w, 'label') || get(w, 'answer') || get(w, 'spanLabel') || get(w, 'subject') || id)
    }
    return String(get(w, 'name') || get(w, 'text') || id)
  }

  let rs = ensureReasonState(reasonState)
  let outcome

  switch (call.type) {
    case 'tool.session-remember':
      outcome = executeSessionRemember(call, {sessionState, resolveWireText, turnIndex, reading, kb})
      break
    case 'tool.session-offer-correction':
      outcome = executeSessionOfferCorrection(call, {sessionState, resolveWireText, turnIndex, kb})
      break
    case 'tool.session-apply-correction':
      outcome = executeSessionApplyCorrection(call, {sessionState, workingMemory, turnIndex})
      break
    case 'tool.session-recall':
      outcome = executeSessionRecall(call, {sessionState, resolveWireText, turnIndex, reading, kb})
      break
    case 'tool.knowledge-find':
      outcome = await executeKnowledgeFind(call, {kb, resolveWireText, stepNumber, batchStore, reading})
      break
    case 'tool.knowledge-get':
      outcome = executeKnowledgeGet(call, {kb, batchStore, reading, sessionState})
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
      const a = resolveWireText(call.args?.a)
      const b = resolveWireText(call.args?.b)
      const calc = computeReasonCalc(call.args?.op, a, b)
      if (!calc.ok) {
        outcome = {status: 'rejected', reason: calc.error, origin: 'tool.reason-calc'}
      } else {
        const verdictId = `verdict.${stepNumber}`
        const vRec = {kind: 'calc', ...calc, sources: ['calculator']}
        rs = {...rs, verdicts: {...rs.verdicts, [verdictId]: vRec}}
        outcome = {
          status: 'found',
          verdict: 'value',
          verdictId,
          count: 1,
          items: [vRec],
          sources: ['calculator'],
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

  const wires = buildExecutionWires(stepNumber, call, outcome)
  return {outcome, reasonState: rs, wires}
}
