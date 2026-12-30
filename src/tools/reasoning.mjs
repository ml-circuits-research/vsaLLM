// Tool Family 3: Symbolic Reasoning & Unit-Converting Calculator (`src/tools/reasoning.mjs`).
// Implements `tool.reason-scope`, `tool.reason-assert`, `tool.reason-kb`, `tool.reason-query`, `tool.reason-calc`.
// Hypothetical/scoped premises live strictly inside `reasonState` (never mutating confirmed visitor session facts!).
// Browser-bundleable: zero node: imports, zero diagram/proof-graph logic.

import {canonicalTerm, termForms, normalizeTerm, emptyCommonsense} from '../kb/commonsense.mjs'
import {
  parseQuantityPhrase,
  parseNumberToken,
  parseClockTime,
  formatClockMinutes,
  convertQuantity,
  humanizeQuantity,
  humanizeNumber
} from '../kb/units.mjs'
import {lookupComparativeAxis} from '../kb/lexicon.mjs'
import {ANAPHOR_WORDS, WH_WORDS} from '../kb/grammar.mjs'
import {projectFactsAsPremises} from './session-facts.mjs'

export const WEIGHT_VALUES = Object.freeze({
  all: 1.0,
  most: 0.85,
  likely: 0.70,
  even: 0.50,
  some: 0.35,
  rarely: 0.15,
  never: 0.0
})

const TIER_RANK = Object.freeze({session: 3, knowledge: 2, commonsense: 1})
const NON_UNIVERSAL_WEIGHTS = new Set(['some', 'most', 'likely', 'even', 'rarely'])
const GEO_KINDS = new Set([
  'city', 'town', 'capital', 'country', 'nation', 'state', 'province', 'island',
  'mountain', 'river', 'lake', 'sea', 'ocean', 'continent', 'village', 'county', 'region'
])
const MUTUAL_EXCLUSION_GROUPS = Object.freeze([
  new Set(['solid', 'liquid', 'gas']),
  new Set(['living', 'nonliving']),
  new Set(['alive', 'dead']),
  new Set(['mortal', 'immortal']),
  new Set(['open', 'closed']),
  new Set(['hot', 'cold']),
  new Set(['wet', 'dry']),
  new Set(['true', 'false']),
  new Set(['full', 'empty']),
  new Set(['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'black', 'white', 'grey', 'gray'])
])

const stripPrefix = (val, prefix) => {
  const s = String(val ?? '')
  return s.startsWith(prefix) ? s.slice(prefix.length) : s
}
const stripPrefixes = val => {
  const s = String(val ?? '')
  for (const p of ['rel.', 'mod.', 'wt.', 'scope.', 'kbdom.', 'rop.', 'rout.', 'calcop.']) {
    if (s.startsWith(p)) return s.slice(p.length)
  }
  return s
}

export function emptyReasonState() {
  return {
    premises: [],
    premiseKeys: [],
    scope: {mode: 'world', agent: null, anchor: null},
    kb: [],
    nextId: 1,
    lastSubject: null,
    verdicts: {}
  }
}

export function ensureReasonState(state) {
  const r = state?.reasonState ?? state?.reason ?? state
  if (!r || !Array.isArray(r.premises)) return emptyReasonState()
  return {
    premises: r.premises,
    premiseKeys: Array.isArray(r.premiseKeys) ? r.premiseKeys : r.premises.map(p => p.key).filter(Boolean),
    scope: r.scope ?? {mode: 'world', agent: null, anchor: null},
    kb: Array.isArray(r.kb) ? r.kb : [],
    nextId: Number(r.nextId ?? r.premises.length + 1) || 1,
    lastSubject: r.lastSubject ?? null,
    verdicts: {...(r.verdicts ?? {})}
  }
}

function normalizeModality(modArg) {
  const m = stripPrefix(modArg, 'mod.')
  switch (m) {
    case 'neg': return {modality: 'neg', polarity: -1, deontic: null, alethic: null}
    case 'must': return {modality: 'must', polarity: 1, deontic: 'must', alethic: null}
    case 'may': return {modality: 'may', polarity: 1, deontic: 'may', alethic: null}
    case 'must_not': return {modality: 'must_not', polarity: -1, deontic: 'must_not', alethic: null}
    case 'can': return {modality: 'can', polarity: 1, deontic: null, alethic: 'can'}
    case 'cannot': return {modality: 'cannot', polarity: -1, deontic: null, alethic: 'cannot'}
    case 'always': return {modality: 'always', polarity: 1, deontic: null, alethic: 'always'}
    default: return {modality: 'pos', polarity: 1, deontic: null, alethic: null}
  }
}

function parseWeight(weightArg, rawObj = '') {
  const w = stripPrefix(weightArg, 'wt.')
  if (w === 'explicit_pct') {
    const m = String(rawObj ?? '').trim().match(/^(\d+(?:\.\d+)?)\s*%?$/)
    if (m) {
      const n = Number(m[1])
      return {label: 'explicit_pct', value: Math.max(0, Math.min(1, n > 1 ? n / 100 : n))}
    }
    return {label: 'explicit_pct', value: 0.5}
  }
  return {label: Object.hasOwn(WEIGHT_VALUES, w) ? w : 'all', value: WEIGHT_VALUES[w] ?? 1.0}
}

function canonicalComparative(rawProp, rel = 'more_than') {
  const clean = normalizeTerm(rawProp ?? '')
  const info = lookupComparativeAxis(clean, rel)
  return {
    axis: info.primaryAxis,
    axes: info.axes,
    sign: info.sign,
    signByAxis: info.signByAxis,
    label: info.label || clean,
    inverse: info.inverse
  }
}

function premiseKeyOf(p) {
  const sc = p.scope ?? {mode: 'world', agent: null, anchor: null}
  return [
    sc.mode ?? 'world',
    normalizeTerm(sc.agent ?? ''),
    normalizeTerm(sc.anchor ?? ''),
    p.rel,
    p.polarity,
    p.weight ?? 1,
    normalizeTerm(p.subject ?? ''),
    normalizeTerm(p.object ?? ''),
    normalizeTerm(p.prop ?? '')
  ].join('|')
}

export function applyReasonScope(reasonState, args) {
  const rs = ensureReasonState(reasonState)
  const mode = stripPrefix(args.mode ?? 'scope.world', 'scope.') || 'world'
  const agent = args.agent ? canonicalTerm(args.agent) : null
  const anchor = args.anchor != null && String(args.anchor).trim() ? String(args.anchor).trim().toLowerCase() : null
  return {...rs, scope: {mode, agent, anchor}}
}

export function applyReasonAssert(reasonState, args, {cs = emptyCommonsense(), turn = 0} = {}) {
  const rs = ensureReasonState(reasonState)
  const rel = stripPrefix(args.rel, 'rel.')
  const mod = normalizeModality(args.polarity)
  let rawSubj = String(args.subject ?? '').trim()
  const rawObj = String(args.object ?? '').trim()
  const rawProp = String(args.prop ?? '').trim()
  if (ANAPHOR_WORDS.has(rawSubj.toLowerCase()) && rs.lastSubject) {
    rawSubj = rs.lastSubject
  }
  const cleanSubjDisplay = rawSubj.replace(/^(?:the|a|an)\s+/i, '').trim() || rawSubj
  const cleanObjDisplay = rawObj.replace(/^(?:the|a|an|to|with)\s+/i, '').trim() || rawObj
  const weightInfo = parseWeight(args.weight, cleanObjDisplay)
  const subject = canonicalTerm(cleanSubjDisplay, cs?.terms)
  const object = canonicalTerm(cleanObjDisplay, cs?.terms)
  if (!subject || !object) return {reason: rs, added: false, duplicate: false}

  const comp = rel === 'more_than' || rel === 'less_than' ? canonicalComparative(rawProp, rel) : null
  const polarity = weightInfo.label === 'never' ? -1 : mod.polarity
  const scope = {...(args.scope ?? rs.scope ?? {mode: 'world', agent: null, anchor: null})}
  const isDefault = scope.mode === 'default_rule' || weightInfo.label === 'most' || weightInfo.label === 'likely'
  const premise = {
    id: 'p' + rs.nextId,
    rel,
    modality: mod.modality,
    deontic: mod.deontic,
    alethic: mod.alethic,
    polarity,
    weight: weightInfo.value,
    weightLabel: weightInfo.label,
    subject,
    rawSubject: cleanSubjDisplay,
    object,
    rawObject: cleanObjDisplay,
    ...(comp
      ? {
          prop: comp.label || rawProp,
          compAxis: comp.axis,
          compAxes: comp.axes,
          compDir: comp.sign,
          compSignByAxis: comp.signByAxis
        }
      : rawProp
        ? {prop: canonicalTerm(rawProp, cs?.terms) || rawProp}
        : {}),
    scope,
    isDefault,
    origin: 'session',
    source: 'session.premise',
    turn: Number(turn) || 0,
    order: rs.nextId
  }
  premise.key = premiseKeyOf(premise)
  if (rs.premiseKeys.includes(premise.key)) {
    return {reason: rs, added: false, premise, duplicate: true}
  }
  let basePremises = rs.premises
  if (polarity > 0 && scope.mode === 'world' && (rel === 'made_of' || rel === 'at_loc' || rel === 'holds_at')) {
    basePremises = basePremises.filter(
      p => !(p.turn < premise.turn && p.polarity > 0 && p.scope?.mode === 'world' && p.rel === rel && p.subject === subject)
    )
  }
  const nextSubj = !ANAPHOR_WORDS.has(cleanSubjDisplay.toLowerCase()) ? cleanSubjDisplay : rs.lastSubject
  return {
    reason: {
      ...rs,
      premises: [...basePremises, premise],
      premiseKeys: [...basePremises.map(p => p.key), premise.key],
      nextId: rs.nextId + 1,
      lastSubject: nextSubj
    },
    added: true,
    premise,
    duplicate: false
  }
}

export function applyReasonKb(reasonState, args, {cs = emptyCommonsense()} = {}) {
  const rs = ensureReasonState(reasonState)
  const domain = stripPrefix(args.domain ?? 'kbdom.general', 'kbdom.')
  const rel = stripPrefix(args.rel ?? 'rel.is_a', 'rel.')
  const rawSubj = String(args.subject ?? '').trim()
  const subject = canonicalTerm(rawSubj, cs?.terms)
  const matches = cs.lookup(subject, rel === 'none' ? null : rel).slice(0, 24)
  const entry = {domain, subject, rel, count: matches.length, triples: matches}
  const key = `${domain}|${subject}|${rel}`
  const exists = rs.kb.some(k => `${k.domain}|${k.subject}|${k.rel}` === key)
  const nextSubj = rawSubj && !ANAPHOR_WORDS.has(rawSubj.toLowerCase()) ? rawSubj : rs.lastSubject
  return {
    reason: {...rs, kb: exists ? rs.kb : [...rs.kb, entry], lastSubject: nextSubj},
    entry,
    matches
  }
}

function sameTerm(a, b, cs) {
  const fa = new Set(termForms(a))
  for (const fb of termForms(b)) if (fa.has(fb)) return true
  const ca = canonicalTerm(a, cs?.terms)
  const cb = canonicalTerm(b, cs?.terms)
  return Boolean(ca && cb && ca === cb)
}

function isSubkind(sub, sup, cs, maxHops = 4) {
  const start = canonicalTerm(sub, cs?.terms)
  const target = canonicalTerm(sup, cs?.terms)
  if (!start || !target) return false
  if (start === target || sameTerm(start, target, cs)) return true
  const q = [{term: start, d: 0}]
  const seen = new Set([start])
  while (q.length) {
    const cur = q.shift()
    if (cur.d >= maxHops) continue
    for (const e of cs?.bySubject?.get(cur.term) ?? []) {
      if (e.rel !== 'is_a' || e.polarity <= 0) continue
      const next = canonicalTerm(e.object, cs?.terms)
      if (!next || seen.has(next)) continue
      if (next === target || sameTerm(next, target, cs)) return true
      seen.add(next)
      q.push({term: next, d: cur.d + 1})
    }
  }
  return false
}

function sameLeafPlaceKind(a, b, cs) {
  if (sameTerm(a, b, cs)) return false
  const ca = canonicalTerm(a, cs?.terms)
  const cb = canonicalTerm(b, cs?.terms)
  if (!ca || !cb) return false
  return (
    (isSubkind(ca, 'room', cs, 3) && isSubkind(cb, 'room', cs, 3)) ||
    (isSubkind(ca, 'city', cs, 3) && isSubkind(cb, 'city', cs, 3)) ||
    (isSubkind(ca, 'country', cs, 3) && isSubkind(cb, 'country', cs, 3))
  )
}

function mutuallyExclusive(a, b, cs) {
  if (sameTerm(a, b, cs)) return false
  const ca = canonicalTerm(a, cs?.terms)
  const cb = canonicalTerm(b, cs?.terms)
  if (isSubkind(ca, cb, cs, 4) || isSubkind(cb, ca, cs, 4)) return false
  for (const g of MUTUAL_EXCLUSION_GROUPS) {
    if ((g.has(a) || g.has(ca)) && (g.has(b) || g.has(cb))) return true
  }
  return cs.antonymsOf(a).includes(b) || cs.areDisjoint(a, b)
}

// Preserve told entity casing ("Hugo", "Turku", "Maelle") across solver steps and verdicts!
function resolveDisplayTerm(canon, rawFallback = '', facts = null, cs = null) {
  const rawClean = String(rawFallback ?? '').replace(/^(?:the|a|an)\s+/i, '').trim()
  if (rawClean && /[A-Z]/.test(rawClean) && !WH_WORDS.has(rawClean.toLowerCase())) {
    return rawClean
  }
  for (const e of facts?.sessionFacts ?? []) {
    if (e.rawSubject && /[A-Z]/.test(e.rawSubject) && sameTerm(e.subject, canon, cs)) {
      return e.rawSubject.replace(/^(?:the|a|an)\s+/i, '').trim()
    }
    if (e.rawObject && /[A-Z]/.test(e.rawObject) && sameTerm(e.object, canon, cs)) {
      return e.rawObject.replace(/^(?:the|a|an)\s+/i, '').trim()
    }
  }
  return rawClean || canon || ''
}

function edgeText(f) {
  const neg = f.polarity < 0
  const rel = f.rel
  const s = f.rawSubject || f.subject
  const o = f.rawObject || f.object
  const tag = `[${f.origin === 'commonsense' ? f.source || 'commonsense' : f.origin}]`
  if (f.deontic === 'must') return `${s} must ${o} ${tag}`
  if (f.deontic === 'may') return `${s} may ${o} ${tag}`
  if (f.deontic === 'must_not') return `${s} must not ${o} ${tag}`
  if (rel === 'is_a') {
    if (!neg && NON_UNIVERSAL_WEIGHTS.has(f.weightLabel)) {
      return `${f.weightLabel} ${s} are ${o} ${tag}`
    }
    return neg ? `${s} is not a ${o} ${tag}` : `${s} is a ${o} ${tag}`
  }
  if (rel === 'capable_of') return neg ? `${s} cannot ${o} ${tag}` : `${s} can ${o} ${tag}`
  if (rel === 'has_prop') {
    if (!neg && NON_UNIVERSAL_WEIGHTS.has(f.weightLabel)) return `${f.weightLabel} ${s} are ${o} ${tag}`
    return neg ? `${s} is not ${o} ${tag}` : `${s} is ${o} ${tag}`
  }
  if (rel === 'has_part') return neg ? `${s} lacks ${o} ${tag}` : `${s} has ${o} ${tag}`
  if (rel === 'at_loc') return neg ? `${s} is not in ${o} ${tag}` : `${s} is in ${o} ${tag}`
  if (rel === 'made_of') return neg ? `${s} is not made of ${o} ${tag}` : `${s} is made of ${o} ${tag}`
  if (rel === 'used_for') return neg ? `${s} is not used for ${o} ${tag}` : `${s} is used for ${o} ${tag}`
  if (rel === 'connected_to') return neg ? `${s} is not connected to ${o} ${tag}` : `${s} is connected to ${o} ${tag}`
  if (rel === 'same_as') return `${s} is ${o} ${tag}`
  if (rel === 'causes') return neg ? `${s} does not cause ${o} ${tag}` : `${s} causes ${o} ${tag}`
  if (rel === 'requires') return `${s} requires ${o} ${tag}`
  if (rel === 'moves_to') return `${s} moves to ${o} ${tag}`
  if (rel === 'holds_at') return `${s} is at ${o} ${tag}`
  if (rel === 'before') return `${s} is before ${o} ${tag}`
  if (rel === 'after') return `${s} is after ${o} ${tag}`
  if (rel === 'more_than' || rel === 'less_than') {
    const word = f.prop ? `${f.prop} than` : rel === 'less_than' ? 'less than' : 'more than'
    return neg ? `${s} is not ${word} ${o} ${tag}` : `${s} is ${word} ${o} ${tag}`
  }
  return `${s} ${neg ? 'is not related to ' : 'relates to '}${o} ${tag}`
}

const isUniversalEdge = e =>
  !NON_UNIVERSAL_WEIGHTS.has(e.weightLabel) &&
  e.alethic !== 'may' &&
  e.deontic !== 'may' &&
  ((e.weight ?? 1.0) >= 1.0 || (e.origin === 'commonsense' && !e.isDefault && (e.weight ?? 0) >= 0.8))

function collectFacts(reasonState, knowledgeFacts, cs, sessionState = null) {
  const rs = ensureReasonState(reasonState)
  const activePremises = rs.premises.filter(p => p && !p.retracted)
  const projectedSession = sessionState ? projectFactsAsPremises(sessionState) : []
  const seenKeys = new Set(activePremises.map(p => `${p.rel}|${p.subject}|${p.object}|${p.polarity}`))
  const mergedSessionFacts = [...activePremises]
  for (const pf of projectedSession) {
    const k = `${pf.rel}|${pf.subject}|${pf.object}|${pf.polarity}`
    if (!seenKeys.has(k)) {
      seenKeys.add(k)
      mergedSessionFacts.push(pf)
    }
  }
  const kbFacts = [
    ...(Array.isArray(knowledgeFacts) ? knowledgeFacts : []),
    ...rs.kb.flatMap(k => (k.triples ?? []).map(t => ({...t, origin: 'knowledge', scope: {mode: 'world'}})))
  ]
  const csFacts = (subject, rel) => {
    const canon = canonicalTerm(subject, cs?.terms)
    const forms = canon && cs?.bySubject?.has(canon) ? [canon] : termForms(subject)
    const out = []
    const seen = new Set()
    for (const f of forms) {
      for (const t of cs.bySubject.get(f) ?? []) {
        if (rel && t.rel !== rel) continue
        const k = `${t.subject}|${t.rel}|${t.object}|${t.polarity}`
        if (!seen.has(k)) {
          seen.add(k)
          out.push(t)
        }
      }
    }
    return out
  }
  return {sessionFacts: mergedSessionFacts, kbFacts, csFacts}
}

function getAncestors(subject, facts, cs, maxDepth = 6) {
  const best = new Map()
  const start = canonicalTerm(subject, cs?.terms)
  const queue = [{term: start, dist: 0, tier: TIER_RANK.session, universal: true, path: []}]
  best.set(start, queue[0])
  if (!cs?.hasTerm?.(start)) {
    for (const f of termForms(subject)) {
      if (!best.has(f)) {
        const entry = {term: f, dist: 0, tier: TIER_RANK.session, universal: true, path: []}
        best.set(f, entry)
        queue.push(entry)
      }
    }
  }
  while (queue.length) {
    const cur = queue.shift()
    if (cur.dist >= maxDepth) continue
    const edges = [
      ...facts.sessionFacts.filter(f => f.rel === 'is_a' && f.polarity > 0 && f.scope?.mode !== 'believe' && sameTerm(f.subject, cur.term, cs)),
      ...facts.kbFacts.filter(f => f.rel === 'is_a' && f.polarity > 0 && sameTerm(f.subject, cur.term, cs)),
      ...facts.csFacts(cur.term, 'is_a').filter(f => f.polarity > 0)
    ]
    for (const e of edges) {
      const edgeUniv = isUniversalEdge(e)
      if (!edgeUniv && (!cur.universal || cur.dist > 0)) continue
      const nextUniversal = cur.universal && edgeUniv
      const next = canonicalTerm(e.object, cs?.terms)
      if (!next || next === cur.term) continue
      const nextDist = cur.dist + 1
      const nextTier = Math.min(cur.tier, TIER_RANK[e.origin] ?? 1)
      const prev = best.get(next)
      if (prev && (Number(prev.universal) > Number(nextUniversal) || (prev.universal === nextUniversal && prev.dist <= nextDist))) {
        continue
      }
      const entry = {term: next, dist: nextDist, tier: nextTier, universal: nextUniversal, path: [...cur.path, e]}
      best.set(next, entry)
      queue.push(entry)
    }
  }
  return [...best.values()].sort((a, b) => a.dist - b.dist || Number(b.universal) - Number(a.universal) || b.tier - a.tier)
}

function getAllEdgesFor(term, rel, facts, cs) {
  return [
    ...facts.sessionFacts.filter(f => f.rel === rel && f.scope?.mode !== 'believe' && sameTerm(f.subject, term, cs)),
    ...facts.kbFacts.filter(f => f.rel === rel && sameTerm(f.subject, term, cs)),
    ...facts.csFacts(term, rel)
  ]
}

function chooseWinner(candidates) {
  if (!candidates.length) return {status: 'none', winner: null, conflicts: []}
  const ranked = [...candidates].sort((a, b) =>
    b.tier - a.tier ||
    a.dist - b.dist ||
    Number(a.isDefault) - Number(b.isDefault) ||
    (b.weight ?? 1) - (a.weight ?? 1)
  )
  const top = ranked[0]
  const peers = ranked.filter(c => c.tier === top.tier && c.dist === top.dist && Boolean(c.isDefault) === Boolean(top.isDefault))
  const pos = peers.find(c => c.polarity > 0)
  const neg = peers.find(c => c.polarity < 0)
  if (pos && neg) {
    return {status: top.isDefault ? 'conflict' : 'contradiction', winner: null, conflicts: [pos, neg]}
  }
  return {status: 'decided', winner: top, conflicts: []}
}

function parseAnchorStep(anchor) {
  if (!anchor) return null
  const m = String(anchor).trim().toLowerCase().match(/^(?:t|step|turn|time)?\s*(\d+)$/)
  return m ? Number(m[1]) : null
}

function solveTemporal(subject, rel, object, facts, cs) {
  const s = canonicalTerm(subject, cs?.terms)
  const o = canonicalTerm(object, cs?.terms)
  const temporalEdges = facts.sessionFacts.filter(f => ['before', 'after', 'during', 'until'].includes(f.rel) && f.polarity > 0)
  const fluentEdges = facts.sessionFacts.filter(f => ['moves_to', 'holds_at', 'at_loc'].includes(f.rel) && f.scope?.mode !== 'believe')

  if (rel === 'at_loc' || rel === 'holds_at' || rel === 'moves_to' || (!temporalEdges.length && fluentEdges.length)) {
    const sorted = [...fluentEdges].sort((a, b) => {
      const ta = parseAnchorStep(a.scope?.anchor)
      const tb = parseAnchorStep(b.scope?.anchor)
      if (ta != null && tb != null && ta !== tb) return ta - tb
      return (a.order ?? 0) - (b.order ?? 0)
    })
    const state = new Map()
    const trace = []
    for (const e of sorted) {
      if (e.polarity > 0) {
        state.set(e.subject, {loc: e.object, edge: e})
        trace.push(edgeText(e))
      } else if (state.get(e.subject) && sameTerm(state.get(e.subject).loc, e.object, cs)) {
        state.delete(e.subject)
        trace.push(edgeText(e))
      }
    }
    // Follow transitive container movement (e.g. coin in box, box moves_to attic => coin in attic)
    let found = state.get(s)
    if (found) {
      let hops = 0
      let loc = found.loc
      const visited = new Set([s])
      while (hops < 3 && state.has(loc) && !visited.has(loc)) {
        visited.add(loc)
        loc = state.get(loc).loc
        hops++
      }
      found = {...found, loc}
    }
    if (!found) {
      return {verdict: 'unknown', polarity: 0, op: 'temporal', rel, subject: s, object: o, steps: trace, sources: ['session']}
    }
    if (o && !sameTerm(s, o, cs)) {
      if (sameTerm(found.loc, o, cs)) {
        return {verdict: 'yes', polarity: 1, op: 'temporal', rel, subject: s, object: o, location: found.loc, steps: trace, sources: ['session']}
      }
      if (sameLeafPlaceKind(found.loc, o, cs) || sorted.some(e => sameTerm(e.object, o, cs))) {
        return {verdict: 'no', polarity: -1, op: 'temporal', rel, subject: s, object: o, location: found.loc, steps: trace, sources: ['session']}
      }
      return {verdict: 'unknown', polarity: 0, op: 'temporal', rel, subject: s, object: o, knownValues: [found.loc], steps: trace, sources: ['session']}
    }
    return {
      verdict: 'yes',
      openQuery: true,
      values: [found.loc],
      polarity: 1,
      op: 'temporal',
      rel,
      subject: s,
      object: found.loc,
      location: found.loc,
      steps: trace,
      sources: ['session']
    }
  }

  // Directed temporal "before" graph
  const adj = new Map()
  const addEdge = (a, b, e) => {
    if (!adj.has(a)) adj.set(a, [])
    adj.get(a).push({to: b, edge: e})
  }
  for (const e of temporalEdges) {
    if (e.rel === 'before') addEdge(e.subject, e.object, e)
    else if (e.rel === 'after') addEdge(e.object, e.subject, e)
  }
  const findPath = (src, dst) => {
    const q = [{node: src, path: []}]
    const seen = new Set([src])
    while (q.length) {
      const cur = q.shift()
      if (cur.node === dst && cur.path.length) return cur.path
      for (const {to, edge} of adj.get(cur.node) ?? []) {
        if (!seen.has(to)) {
          seen.add(to)
          q.push({node: to, path: [...cur.path, edge]})
        }
      }
    }
    return null
  }
  if (!s || !o) return {verdict: 'unknown', polarity: 0, op: 'temporal', rel, subject: s, object: o, steps: [], sources: ['session']}
  const fwd = findPath(s, o)
  const rev = findPath(o, s)
  if (fwd && rev) return {verdict: 'contradiction', polarity: 0, op: 'temporal', rel, subject: s, object: o, steps: [...fwd, ...rev].map(edgeText), sources: ['session']}
  const wantAfter = rel === 'after'
  if (wantAfter ? rev : fwd) {
    const p = wantAfter ? rev : fwd
    return {verdict: 'yes', polarity: 1, op: 'temporal', rel, subject: s, object: o, steps: p.map(edgeText), sources: ['session']}
  }
  if (wantAfter ? fwd : rev) {
    const p = wantAfter ? fwd : rev
    return {verdict: 'no', polarity: -1, op: 'temporal', rel, subject: s, object: o, steps: p.map(edgeText), sources: ['session']}
  }
  return {verdict: 'unknown', polarity: 0, op: 'temporal', rel, subject: s, object: o, steps: [], sources: ['session']}
}

function solveBelief(subject, rel, object, reasonState, facts, cs) {
  const rs = ensureReasonState(reasonState)
  const activeAgent = rs.scope?.agent ? canonicalTerm(rs.scope.agent, cs?.terms) : null
  const s = canonicalTerm(subject, cs?.terms)
  const o = canonicalTerm(object, cs?.terms)
  const agent = activeAgent ?? s
  const entity = activeAgent ? s : o
  const sorted = [...facts.sessionFacts].sort((a, b) => (a.order ?? 0) - (b.order ?? 0))

  const worldState = new Map()
  const agentBelief = new Map()
  const agentSeeing = new Map()
  const steps = []

  for (const e of sorted) {
    const sc = e.scope ?? {mode: 'world'}
    if (e.rel === 'sees' || e.rel === 'told') {
      if (sameTerm(e.subject, agent, cs)) {
        agentSeeing.set(e.object, e.polarity > 0)
        if (e.rel === 'told' && e.polarity > 0 && worldState.has(e.object)) {
          agentBelief.set(e.object, worldState.get(e.object))
        }
        steps.push(edgeText(e))
      }
      continue
    }
    if (['moves_to', 'holds_at', 'at_loc'].includes(e.rel)) {
      if (sc.mode === 'believe' || sc.mode === 'know') {
        if (!sc.agent || sameTerm(sc.agent, agent, cs)) {
          agentBelief.set(e.subject, {loc: e.object, edge: e})
          steps.push(edgeText(e))
        }
        continue
      }
      worldState.set(e.subject, {loc: e.object, edge: e})
      steps.push(edgeText(e))
      const saw = agentSeeing.get(e.subject) === true || agentSeeing.get('all') === true
      if (!agentBelief.has(e.subject) && agentSeeing.get(e.subject) !== false) {
        agentBelief.set(e.subject, {loc: e.object, edge: e})
      } else if (saw) {
        agentBelief.set(e.subject, {loc: e.object, edge: e})
      }
    }
  }
  const target = entity || (worldState.size === 1 ? [...worldState.keys()][0] : '')
  const believed = agentBelief.get(target)
  const actual = worldState.get(target)
  if (!believed) return {verdict: 'unknown', polarity: 0, op: 'belief', rel, subject: agent, object: target, steps, sources: ['session']}
  const matchObj = o && activeAgent && !sameTerm(o, target, cs) ? o : null
  const verdict = matchObj ? (sameTerm(believed.loc, matchObj, cs) ? 'yes' : 'no') : 'yes'
  return {
    verdict,
    polarity: verdict === 'yes' ? 1 : -1,
    op: 'belief',
    rel,
    subject: agent,
    object: target,
    believedLocation: believed.loc,
    worldLocation: actual?.loc ?? null,
    falseBelief: Boolean(actual && !sameTerm(believed.loc, actual.loc, cs)),
    steps,
    sources: ['session']
  }
}

// Transitive graph connectivity solver (`rel.connected_to` — Opus §3.6).
function solveConnected(subject, rel, object, facts, cs) {
  const s = canonicalTerm(subject, cs?.terms)
  const o = canonicalTerm(object, cs?.terms)
  const dispS = resolveDisplayTerm(s, subject, facts, cs)
  const dispO = resolveDisplayTerm(o, object, facts, cs)
  const connEdges = facts.sessionFacts.filter(f => f.rel === 'connected_to' && f.scope?.mode !== 'believe')

  if (!s || !o || !connEdges.length) {
    return {
      verdict: 'unknown',
      polarity: 0,
      op: 'check',
      rel: 'connected_to',
      subject: s,
      object: o,
      displaySubject: dispS,
      displayObject: dispO,
      steps: [],
      sources: []
    }
  }

  const graphNodes = new Set()
  const certainAdj = new Map()
  const uncertainAdj = new Map()
  const blockedDirect = new Set()

  const addAdj = (map, u, v, edge) => {
    if (!map.has(u)) map.set(u, [])
    map.get(u).push({to: v, edge})
  }

  for (const e of connEdges) {
    graphNodes.add(e.subject)
    graphNodes.add(e.object)
    const isDirected = e.prop === 'directed' || e.prop === 'one_way'
    if (e.polarity < 0) {
      blockedDirect.add(`${e.subject}|${e.object}`)
      if (!isDirected) blockedDirect.add(`${e.object}|${e.subject}`)
      continue
    }
    const targetMap = isUniversalEdge(e) ? certainAdj : uncertainAdj
    addAdj(targetMap, e.subject, e.object, e)
    if (!isDirected) addAdj(targetMap, e.object, e.subject, e)
  }

  const bfs = includeUncertain => {
    const q = [{node: s, nodes: [s], edges: []}]
    const seen = new Set([s])
    while (q.length) {
      const cur = q.shift()
      if (cur.node === o && cur.edges.length > 0) return cur
      const neighbors = [
        ...(certainAdj.get(cur.node) ?? []),
        ...(includeUncertain ? uncertainAdj.get(cur.node) ?? [] : [])
      ]
      for (const {to, edge} of neighbors) {
        if (blockedDirect.has(`${cur.node}|${to}`)) continue
        if (!seen.has(to)) {
          seen.add(to)
          q.push({node: to, nodes: [...cur.nodes, to], edges: [...cur.edges, edge]})
        }
      }
    }
    return null
  }

  if (sameTerm(s, o, cs) && graphNodes.has(s)) {
    return {
      verdict: 'yes',
      polarity: 1,
      op: 'check',
      rel: 'connected_to',
      subject: s,
      object: o,
      displaySubject: dispS,
      displayObject: dispO,
      pathNodes: [dispS],
      steps: [],
      sources: ['session']
    }
  }

  const certainPath = bfs(false)
  if (certainPath) {
    const pathNodes = certainPath.nodes.map(n => resolveDisplayTerm(n, '', facts, cs))
    return {
      verdict: 'yes',
      polarity: 1,
      op: 'check',
      rel: 'connected_to',
      subject: s,
      object: o,
      displaySubject: dispS,
      displayObject: dispO,
      pathNodes,
      steps: certainPath.edges.map(edgeText),
      sources: ['session']
    }
  }

  const maybePath = bfs(true)
  if (maybePath) {
    return {
      verdict: 'unknown',
      partial: true,
      polarity: 0,
      op: 'check',
      rel: 'connected_to',
      subject: s,
      object: o,
      displaySubject: dispS,
      displayObject: dispO,
      steps: maybePath.edges.map(edgeText),
      sources: ['session']
    }
  }

  // If either endpoint was never mentioned in the graph at all, reachability is genuinely unknown!
  if (!graphNodes.has(s) || !graphNodes.has(o)) {
    return {
      verdict: 'unknown',
      polarity: 0,
      op: 'check',
      rel: 'connected_to',
      subject: s,
      object: o,
      displaySubject: dispS,
      displayObject: dispO,
      steps: [],
      sources: ['session']
    }
  }

  // Both endpoints are stated nodes in the graph and lie in disconnected components (or are explicitly disconnected)
  const negStep = connEdges.find(
    e => e.polarity < 0 && ((e.subject === s && e.object === o) || (e.subject === o && e.object === s))
  )
  return {
    verdict: 'no',
    polarity: -1,
    op: 'check',
    rel: 'connected_to',
    subject: s,
    object: o,
    displaySubject: dispS,
    displayObject: dispO,
    steps: negStep ? [edgeText(negStep)] : connEdges.slice(0, 4).map(edgeText),
    sources: ['session']
  }
}

function solveComparative(subject, rel, object, prop, facts, cs, isWhQuestion = false) {
  const rawSubjLow = normalizeTerm(subject)
  const rawObjLow = normalizeTerm(object)
  const subjIsWh = !rawSubjLow || WH_WORDS.has(rawSubjLow)
  const objIsWh = !rawObjLow || WH_WORDS.has(rawObjLow)
  const s = subjIsWh ? '' : canonicalTerm(subject, cs?.terms)
  const o = objIsWh ? '' : canonicalTerm(object, cs?.terms)
  const dispS = s ? resolveDisplayTerm(s, subject, facts, cs) : ''
  const dispO = o ? resolveDisplayTerm(o, object, facts, cs) : ''

  // Include temporal `before`/`after` edges when comparative axis is `time` (`earlier`/`later`/`before`/`after`)
  const compEdges = facts.sessionFacts.filter(
    f => (f.rel === 'more_than' || f.rel === 'less_than' || f.rel === 'before' || f.rel === 'after') && f.polarity > 0
  )
  if (!compEdges.length) {
    return {verdict: 'unknown', polarity: 0, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, steps: [], sources: []}
  }

  let qComp = canonicalComparative(prop, rel)
  if (!prop) {
    const axes = [...new Set(compEdges.map(e => e.compAxis ?? (e.rel === 'before' || e.rel === 'after' ? 'time' : 'degree')))]
    if (axes.length === 1) qComp = {...qComp, axis: axes[0], axes: [axes[0]]}
  }

  // Build directed greater-than graph for any edge whose axis overlaps `qComp.axes`
  // (`height` and `length` both match polysemous `shorter`!).
  const adj = new Map()
  const revAdj = new Map()
  const nodes = new Set()
  const matchedEdges = []

  const addDir = (u, v, edge) => {
    nodes.add(u)
    nodes.add(v)
    if (!adj.has(u)) adj.set(u, [])
    adj.get(u).push({to: v, edge})
    if (!revAdj.has(v)) revAdj.set(v, [])
    revAdj.get(v).push({from: u, edge})
    matchedEdges.push(edge)
  }

  let activeAxis = qComp.axis
  for (const e of compEdges) {
    let eAxes = e.compAxes ?? (e.compAxis ? [e.compAxis] : [])
    let eDir = e.compDir ?? 1
    if (e.rel === 'before') {
      eAxes = ['time']
      eDir = 1 // `earlier`/`before` has sign +1 on `time` axis in `COMPARATIVE_AXIS_DEFS`
    } else if (e.rel === 'after') {
      eAxes = ['time']
      eDir = -1
    }
    const sharedAxis = (qComp.axes ?? [qComp.axis]).find(ax => eAxes.includes(ax))
    if (!sharedAxis) continue
    activeAxis = sharedAxis
    const dirOnShared = e.compSignByAxis?.[sharedAxis] ?? eDir
    if (dirOnShared >= 0) addDir(e.subject, e.object, e)
    else addDir(e.object, e.subject, e)
  }

  const wantSign = qComp.signByAxis?.[activeAxis] ?? qComp.sign

  // Open WH comparative query ("Who is younger?", "Who is shorter?", "Which one is taller?")
  if ((isWhQuestion && (!s || !o)) || (!s && !o)) {
    if (nodes.size < 2) {
      return {verdict: 'unknown', polarity: 0, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, steps: [], sources: []}
    }
    // Check reachability across all nodes to ensure a unique total-order extremum (not two incomparable sinks)
    const reachableFrom = start => {
      const seen = new Set([start])
      const q = [start]
      while (q.length) {
        const cur = q.shift()
        for (const {to} of adj.get(cur) ?? []) {
          if (!seen.has(to)) {
            seen.add(to)
            q.push(to)
          }
        }
      }
      return seen
    }
    const candidates = []
    for (const n of nodes) {
      if (wantSign >= 0) {
        // Unique maximum: reaches every node in the connected component / graph and has 0 incoming greater-than edges
        if (!(revAdj.get(n)?.length) && reachableFrom(n).size === nodes.size) candidates.push(n)
      } else {
        // Unique minimum: every other node reaches `n` and `n` has 0 outgoing greater-than edges
        const allReachN = [...nodes].every(other => other === n || reachableFrom(other).has(n))
        if (!(adj.get(n)?.length) && allReachN) candidates.push(n)
      }
    }
    if (candidates.length === 1) {
      const winDisp = resolveDisplayTerm(candidates[0], '', facts, cs)
      return {
        verdict: 'yes',
        openQuery: true,
        values: [winDisp],
        polarity: 1,
        op: 'check',
        rel,
        subject: winDisp,
        object: winDisp,
        displaySubject: winDisp,
        displayObject: winDisp,
        prop: qComp.label,
        steps: matchedEdges.map(edgeText),
        sources: ['session']
      }
    }
    return {verdict: 'unknown', polarity: 0, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, steps: [], sources: ['session']}
  }

  if (!s || !o) {
    return {verdict: 'unknown', polarity: 0, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, steps: [], sources: []}
  }

  const findPath = (src, dst) => {
    const q = [{node: src, path: []}]
    const seen = new Set([src])
    while (q.length) {
      const cur = q.shift()
      if (cur.node === dst && cur.path.length) return cur.path
      for (const {to, edge} of adj.get(cur.node) ?? []) {
        if (!seen.has(to)) {
          seen.add(to)
          q.push({node: to, path: [...cur.path, edge]})
        }
      }
    }
    return null
  }
  const greater = findPath(s, o)
  const lesser = findPath(o, s)
  if (greater && lesser) {
    return {verdict: 'contradiction', polarity: 0, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, steps: [...greater, ...lesser].map(edgeText), sources: ['session']}
  }
  const wantGreater = wantSign >= 0
  if (greater) {
    return {verdict: wantGreater ? 'yes' : 'no', polarity: wantGreater ? 1 : -1, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, prop: qComp.label, steps: greater.map(edgeText), sources: ['session']}
  }
  if (lesser) {
    return {verdict: wantGreater ? 'no' : 'yes', polarity: wantGreater ? -1 : 1, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, prop: qComp.label, steps: lesser.map(edgeText), sources: ['session']}
  }
  return {verdict: 'unknown', polarity: 0, op: 'check', rel, subject: s, object: o, displaySubject: dispS, displayObject: dispO, prop: qComp.label, steps: [], sources: []}
}

function solveDeductive(subject, rel, object, facts, cs, isWhQuestion = false) {
  const s = canonicalTerm(subject, cs?.terms)
  const o = canonicalTerm(object, cs?.terms)
  const ancestors = getAncestors(s, facts, cs, 6)
  const sessionNamedOnly = facts.sessionFacts.some(f => sameTerm(f.subject, s, cs)) && !cs.hasTerm(s)
  const isGeoPlace = ancestors.some(a => GEO_KINDS.has(a.term))

  if (rel === 'at_loc' && facts.sessionFacts.some(f => f.rel === 'moves_to' && f.polarity > 0 && sameTerm(f.subject, s, cs))) {
    return solveTemporal(s, rel, o, facts, cs)
  }

  // Open WH query ("What is a seat used for?", "Where is the flowerpot?")
  const openObj = !o || sameTerm(s, o, cs)
  if (openObj && ['used_for', 'at_loc', 'made_of', 'capable_of', 'has_part', 'has_prop', 'is_a'].includes(rel)) {
    const hits = []
    for (const anc of ancestors) {
      if (rel === 'is_a' && anc.dist > 0) continue
      if (anc.dist > 2) continue
      for (const e of getAllEdgesFor(anc.term, rel, facts, cs)) {
        if (e.polarity <= 0) continue
        if (rel === 'at_loc' && anc.dist > 0 && e.origin === 'commonsense' && (sessionNamedOnly || isGeoPlace)) continue
        hits.push({val: String(e.object ?? '').trim(), tier: TIER_RANK[e.origin] ?? 1, dist: anc.dist, weight: e.weight ?? 1, edge: e})
      }
    }
    if (hits.length) {
      hits.sort((a, b) => b.tier - a.tier || a.dist - b.dist || b.weight - a.weight)
      const uniqueVals = []
      const topEdges = []
      for (const h of hits) {
        if (h.val && !uniqueVals.some(x => x.toLowerCase() === h.val.toLowerCase())) {
          uniqueVals.push(h.val)
          topEdges.push(h.edge)
          if (uniqueVals.length >= 3) break
        }
      }
      return {
        verdict: 'yes',
        openQuery: true,
        values: uniqueVals,
        polarity: 1,
        op: 'check',
        rel,
        subject: s,
        object: uniqueVals[0],
        steps: topEdges.map(edgeText),
        sources: [...new Set(topEdges.map(e => e.origin))]
      }
    }
  }

  if (rel === 'is_a') {
    const directNeg = []
    for (const anc of ancestors) {
      for (const e of getAllEdgesFor(anc.term, 'is_a', facts, cs)) {
        if (e.polarity < 0 && sameTerm(e.object, o, cs)) {
          directNeg.push({polarity: -1, weight: e.weight ?? 1, tier: TIER_RANK[e.origin] ?? 1, dist: anc.dist, isDefault: Boolean(e.isDefault), path: [...anc.path, e]})
        }
      }
    }
    const posMatch = ancestors.find(a => a.dist > 0 && sameTerm(a.term, o, cs))
    for (const anc of ancestors) {
      if (cs.areDisjoint(anc.term, o)) {
        if (posMatch) {
          return {verdict: 'contradiction', polarity: 0, op: 'check', rel, subject: s, object: o, steps: [...anc.path.map(edgeText), `${anc.term} is disjoint from ${o}`], sources: ['session', 'commonsense']}
        }
        return {verdict: 'no', polarity: -1, op: 'check', rel, subject: s, object: o, steps: [...anc.path.map(edgeText), `${anc.term} is disjoint from ${o}`], sources: ['commonsense']}
      }
    }
    if (posMatch) {
      if (!posMatch.universal) {
        return {verdict: 'unknown', partial: true, polarity: 0, op: 'check', rel, subject: s, object: o, steps: posMatch.path.map(edgeText), sources: [...new Set(posMatch.path.map(e => e.origin))]}
      }
      return {verdict: 'yes', polarity: 1, op: 'check', rel, subject: s, object: o, steps: posMatch.path.map(edgeText), sources: [...new Set(posMatch.path.map(e => e.origin))]}
    }
    if (directNeg.length) {
      const w = chooseWinner(directNeg).winner
      return {verdict: 'no', polarity: -1, op: 'check', rel, subject: s, object: o, steps: w.path.map(edgeText), sources: [...new Set(w.path.map(e => e.origin))]}
    }
    // Modus Tollens: All O are P, S is not P => S is not O
    for (const rule of [...facts.sessionFacts, ...facts.kbFacts]) {
      if (rule.polarity > 0 && isUniversalEdge(rule) && sameTerm(rule.subject, o, cs)) {
        const negS = facts.sessionFacts.find(f => f.polarity < 0 && f.rel === rule.rel && sameTerm(f.subject, s, cs) && sameTerm(f.object, rule.object, cs))
        if (negS) {
          return {verdict: 'no', polarity: -1, op: 'check', rel, subject: s, object: o, steps: [edgeText(rule), edgeText(negS)], sources: ['session']}
        }
      }
    }
    return {verdict: 'unknown', polarity: 0, op: 'check', rel, subject: s, object: o, steps: [], sources: []}
  }

  const candidates = []
  const partialCandidates = []
  for (const anc of ancestors) {
    for (const e of getAllEdgesFor(anc.term, rel, facts, cs)) {
      const eObj = canonicalTerm(e.object, cs?.terms)
      const isPartial = !anc.universal || NON_UNIVERSAL_WEIGHTS.has(e.weightLabel)
      if (sameTerm(eObj, o, cs)) {
        const cand = {polarity: e.polarity, weight: e.weight ?? 1, tier: TIER_RANK[e.origin] ?? 1, dist: anc.dist, isDefault: Boolean(e.isDefault), path: [...anc.path, e]}
        if (isPartial) partialCandidates.push(cand)
        else candidates.push(cand)
      } else if (e.polarity > 0 && mutuallyExclusive(eObj, o, cs)) {
        const cand = {polarity: -1, weight: e.weight ?? 1, tier: TIER_RANK[e.origin] ?? 1, dist: anc.dist, isDefault: Boolean(e.isDefault), excludedBy: eObj, path: [...anc.path, e]}
        if (isPartial) partialCandidates.push(cand)
        else candidates.push(cand)
      }
    }
  }

  const pick = chooseWinner(candidates)
  if (pick.status === 'contradiction' || pick.status === 'conflict') {
    return {verdict: pick.status, polarity: 0, op: 'check', rel, subject: s, object: o, steps: pick.conflicts.flatMap(c => c.path.map(edgeText)), sources: ['session']}
  }
  if (pick.status === 'decided' && pick.winner) {
    const w = pick.winner
    return {verdict: w.polarity > 0 ? 'yes' : 'no', polarity: w.polarity, op: 'check', rel, subject: s, object: o, steps: w.path.map(edgeText), sources: [...new Set(w.path.map(e => e.origin))]}
  }
  if (partialCandidates.length) {
    const pw = partialCandidates[0]
    return {verdict: 'unknown', partial: true, polarity: 0, op: 'check', rel, subject: s, object: o, steps: pw.path.map(edgeText), sources: [...new Set(pw.path.map(e => e.origin))]}
  }
  return {verdict: 'unknown', polarity: 0, op: 'check', rel, subject: s, object: o, steps: [], sources: []}
}

export function solveReasonQuery(
  reasonState,
  args,
  {cs = emptyCommonsense(), knowledgeFacts = [], isWhQuestion = false, sessionState = null, readingWords = []} = {}
) {
  const op = stripPrefixes(args.op ?? 'rop.check')
  const rel = stripPrefixes(args.rel ?? 'rel.is_a')
  const subject = args.subject ?? ''
  const object = args.object ?? ''
  const prop = args.prop ?? ''
  const facts = collectFacts(reasonState, knowledgeFacts, cs, sessionState)

  const attachCasing = res => {
    if (!res) return res
    const dispS = res.displaySubject || resolveDisplayTerm(res.subject, subject, facts, cs)
    const dispO = res.displayObject || resolveDisplayTerm(res.object, object, facts, cs)
    const casedValues = Array.isArray(res.values)
      ? res.values.map(v => resolveDisplayTerm(canonicalTerm(v, cs?.terms), v, facts, cs))
      : undefined
    return {
      ...res,
      displaySubject: dispS,
      displayObject: dispO,
      ...(casedValues ? {values: casedValues} : {})
    }
  }

  if (rel === 'connected_to') return attachCasing(solveConnected(subject, rel, object, facts, cs))
  if (rel === 'more_than' || rel === 'less_than') {
    return attachCasing(solveComparative(subject, rel, object, prop, facts, cs, isWhQuestion))
  }
  // Opus §3.5: If an open WH comparative question ("Who is younger?") was routed to `has_prop` with `object: "young"/"younger"`
  // while comparative premises exist on that axis and zero named entities appear in the question, redirect cleanly to `solveComparative`!
  if (
    isWhQuestion &&
    rel === 'has_prop' &&
    (object || prop) &&
    facts.sessionFacts.some(f => f.rel === 'more_than' || f.rel === 'less_than')
  ) {
    const candComp = lookupComparativeAxis(object || prop)
    if (
      candComp &&
      candComp.primaryAxis !== (object || prop).toLowerCase() &&
      (!readingWords.length ||
        !facts.sessionFacts.some(f =>
          readingWords.some(w => sameTerm(w, f.subject, cs) || sameTerm(w, f.object, cs))
        ))
    ) {
      return attachCasing(solveComparative('', 'more_than', '', object || prop, facts, cs, true))
    }
  }

  if (op === 'temporal') return attachCasing(solveTemporal(subject, rel, object, facts, cs))
  if (op === 'belief') return attachCasing(solveBelief(subject, rel, object, reasonState, facts, cs))
  if (op === 'deontic') {
    const s = canonicalTerm(subject, cs?.terms)
    const o = canonicalTerm(object, cs?.terms)
    const hits = facts.sessionFacts.filter(f => f.deontic && sameTerm(f.subject, s, cs) && (!o || sameTerm(f.object, o, cs)))
    if (!hits.length) return attachCasing({verdict: 'unknown', polarity: 0, op: 'deontic', rel, subject: s, object: o, steps: [], sources: []})
    const pos = hits.some(h => h.deontic !== 'must_not')
    const neg = hits.some(h => h.deontic === 'must_not')
    if (pos && neg) return attachCasing({verdict: 'contradiction', polarity: 0, op: 'deontic', rel, subject: s, object: o, steps: hits.map(edgeText), sources: ['session']})
    return attachCasing({verdict: pos ? 'yes' : 'no', polarity: pos ? 1 : -1, deontic: hits[0].deontic, op: 'deontic', rel, subject: s, object: o, steps: hits.map(edgeText), sources: ['session']})
  }
  return attachCasing({...solveDeductive(subject, rel, object, facts, cs, isWhQuestion), op})
}

function parseClockOrDuration(raw) {
  const s = String(raw ?? '').trim().toLowerCase().replace(/^(?:at|from|until|by|for|about|in|after)\s+/, '')
  if (!s) return null
  const clock = parseClockTime(s)
  if (clock) {
    return {
      kind: 'clock',
      minutes: clock.totalMinutes,
      use12h: clock.use12h,
      zeroPaddedHour: clock.zeroPaddedHour
    }
  }
  const qty = parseQuantityPhrase(s)
  if (qty && qty.scale === 'duration') {
    const mins = convertQuantity(qty.value, qty.unit || 'minute', 'minute')
    if (mins !== null) return {kind: 'duration', minutes: mins}
  }
  return null
}

function fmtClock(totalMinutes, use12h = false, zeroPaddedHour = false) {
  return formatClockMinutes(totalMinutes, {use12h, zeroPaddedHour})
}

function fmtMinutes(mins) {
  const abs = Math.abs(Math.round(mins))
  const h = Math.floor(abs / 60)
  const m = abs % 60
  const sign = mins < 0 ? '-' : ''
  if (h && m) return `${sign}${h} ${h === 1 ? 'hour' : 'hours'} ${m} ${m === 1 ? 'minute' : 'minutes'}`
  if (h) return `${sign}${h} ${h === 1 ? 'hour' : 'hours'}`
  return `${sign}${m} ${m === 1 ? 'minute' : 'minutes'}`
}

export function computeReasonCalc(opRaw, aRaw, bRaw) {
  const op = stripPrefixes(opRaw)
  if (op === 'time_diff') {
    const oa = parseClockOrDuration(aRaw)
    const ob = parseClockOrDuration(bRaw)
    if (!oa || !ob || oa.kind !== ob.kind) return {ok: false, error: 'incompatible-time-operands'}
    let diff = ob.minutes - oa.minutes
    if (diff < 0 && oa.kind === 'clock') diff += 1440
    return {ok: true, op, value: diff, unit: 'minute', text: fmtMinutes(diff)}
  }
  if (op === 'time_add' || (op === 'add' && (parseClockTime(aRaw) || parseClockTime(bRaw)))) {
    let oa = parseClockOrDuration(aRaw)
    let ob = parseClockOrDuration(bRaw)
    // When adding a duration to a clock time and the second operand was bound as a bare number
    // (e.g. "begins at 10:20 and lasts 25 minutes" -> a="10:20", b="25"), interpret bare integer as minutes.
    if (oa?.kind === 'clock' && !ob) {
      const bareB = parseNumberToken(bRaw)
      if (bareB !== null && Number.isFinite(bareB)) ob = {kind: 'duration', minutes: bareB}
    } else if (ob?.kind === 'clock' && !oa) {
      const bareA = parseNumberToken(aRaw)
      if (bareA !== null && Number.isFinite(bareA)) oa = {kind: 'duration', minutes: bareA}
    }
    if (oa?.kind === 'clock' && ob?.kind === 'duration') {
      const total = oa.minutes + ob.minutes
      return {ok: true, op: 'time_add', value: total, unit: 'clock', text: fmtClock(total, oa.use12h, oa.zeroPaddedHour)}
    }
    if (ob?.kind === 'clock' && oa?.kind === 'duration') {
      const total = ob.minutes + oa.minutes
      return {ok: true, op: 'time_add', value: total, unit: 'clock', text: fmtClock(total, ob.use12h, ob.zeroPaddedHour)}
    }
    if (oa?.kind === 'duration' && ob?.kind === 'duration') {
      const sum = oa.minutes + ob.minutes
      return {ok: true, op: 'time_add', value: sum, unit: 'minute', text: fmtMinutes(sum)}
    }
    return {ok: false, error: 'invalid-time-add-operands'}
  }
  if (op === 'sub' && (parseClockTime(aRaw) || parseClockTime(bRaw))) {
    const oa = parseClockOrDuration(aRaw)
    const ob = parseClockOrDuration(bRaw)
    if (oa?.kind === 'clock' && ob?.kind === 'clock') {
      let diff = oa.minutes - ob.minutes
      if (diff < 0) diff += 1440
      return {ok: true, op: 'time_diff', value: diff, unit: 'minute', text: fmtMinutes(diff)}
    }
    if (oa?.kind === 'clock' && ob?.kind === 'duration') {
      const total = oa.minutes - ob.minutes
      return {ok: true, op: 'time_sub', value: total, unit: 'clock', text: fmtClock(total, oa.use12h, oa.zeroPaddedHour)}
    }
  }

  const qa = parseQuantityPhrase(aRaw)
  const qb = parseQuantityPhrase(bRaw)
  if (!qa || !qb) return {ok: false, error: 'invalid-numeric-operands'}

  // Unit-aware conversion when operands carry units
  let va = qa.value
  let vb = qb.value
  let outUnit = qa.unit || qb.unit || ''
  const outCountNoun = !outUnit ? qa.countNoun || qb.countNoun || '' : ''
  if (qa.unit && qb.unit && qa.unit !== qb.unit) {
    if (qa.scale !== qb.scale) return {ok: false, error: `incompatible-units:${qa.unit}-vs-${qb.unit}`}
    const convB = convertQuantity(qb.value, qb.unit, qa.unit)
    if (convB === null) return {ok: false, error: 'unit-conversion-failed'}
    // Convert into the smaller granularity unit for clean integer arithmetic (e.g. week + days -> days)
    if (qa.canonicalValue / Math.max(1e-9, qa.value) > qb.canonicalValue / Math.max(1e-9, qb.value)) {
      va = convertQuantity(qa.value, qa.unit, qb.unit)
      vb = qb.value
      outUnit = qb.unit
    } else {
      vb = convB
      outUnit = qa.unit
    }
  }

  const fmtCountOrUnit = val => {
    if (outUnit) return humanizeQuantity(val, outUnit)
    if (outCountNoun) {
      const singular = outCountNoun.endsWith('s') && outCountNoun.length > 3 ? outCountNoun.slice(0, -1) : outCountNoun
      const noun = Math.abs(val) === 1 ? singular : outCountNoun
      return `${humanizeNumber(val)} ${noun}`
    }
    return humanizeNumber(val)
  }

  if (op === 'add') {
    const val = va + vb
    return {ok: true, op, value: val, unit: outUnit || outCountNoun, text: fmtCountOrUnit(val)}
  }
  if (op === 'sub') {
    const val = va - vb
    return {ok: true, op, value: val, unit: outUnit || outCountNoun, text: fmtCountOrUnit(val)}
  }
  if (op === 'mul') {
    const val = va * vb
    return {ok: true, op, value: val, unit: outUnit, text: humanizeNumber(val)}
  }
  if (op === 'div') {
    if (vb === 0) return {ok: false, error: 'division-by-zero'}
    const val = va / vb
    return {ok: true, op, value: val, unit: '', text: humanizeNumber(val)}
  }
  if (op === 'compare') {
    const diff = Math.abs(va - vb)
    const diffText = outUnit ? humanizeQuantity(diff, outUnit, {prose: true}) : humanizeNumber(diff)
    const aText = outUnit ? humanizeQuantity(qa.value, qa.unit || outUnit) : humanizeNumber(va)
    const bText = outUnit ? humanizeQuantity(qb.value, qb.unit || outUnit) : humanizeNumber(vb)
    const relation = va < vb ? 'less' : va > vb ? 'greater' : 'equal'
    const text =
      relation === 'equal'
        ? `${aText} equals ${bText}.`
        : relation === 'greater'
          ? `${aText} is more than ${bText} (by ${diffText}).`
          : `${bText} is more than ${aText} (by ${diffText}).`
    return {ok: true, op, value: va - vb, diff, unit: outUnit, relation, text}
  }
  return {ok: false, error: 'unsupported-calc-op:' + op}
}
