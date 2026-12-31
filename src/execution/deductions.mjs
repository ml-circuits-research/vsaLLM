// Validate typed references and execute only learned implications.
import {seed} from '../models/common/seed.mjs'

export const term = v => typeof v === 'string' && v.length > 0
export const optional = v => v === undefined || term(v)
export const valid = p => term(p?.subject) && term(p.object) && term(p.rel) &&
  optional(p.prop) && optional(p.polarity) && optional(p.weight)
export const keyOf = (body, head) => JSON.stringify([body, head])
export const idOf = key => 'derive.' + seed(key).toString(36)
// Numeric slots are local variables. Preserve the observed equality pattern
// in both directions, so different roles cannot collapse onto the same term.
function bind(pattern, fact, bindings) {
  if (!valid(fact) || pattern.rel !== fact.rel || pattern.polarity !== fact.polarity ||
      pattern.weight !== fact.weight) return null
  const next = bindings.slice()
  function match(slot, value) {
    if (typeof slot !== 'number') return slot === value
    if (!term(value) || !Number.isSafeInteger(slot) || slot < 0 || slot > next.length) return false
    if (slot < next.length) return next[slot] === value
    if (next.includes(value)) return false
    next.push(value)
    return true
  }
  return match(pattern.subject, fact.subject) && match(pattern.object, fact.object) &&
    match(pattern.prop, fact.prop) ? next : null
}

function resultOf(head, bindings) {
  const out = {subject: bindings[head.subject], object: bindings[head.object], rel: head.rel}
  if (head.prop !== undefined) {
    out.prop = typeof head.prop === 'number' ? bindings[head.prop] : head.prop
    if (!term(out.prop)) return null
  }
  return valid(out) ? out : null
}

function intact(p) {
  return Array.isArray(p?.body) && p.body.length && p.head &&
    p.id === idOf(keyOf(p.body, p.head))
}

// Rebind only the exact references selected by the policy. No search or
// substitution on failure. The caller retains scope and premise versions.
export function runDeduction(procedure, premises, refs) {
  if (!intact(procedure) || !Array.isArray(premises) || !Array.isArray(refs) ||
      refs.length !== procedure.body.length || new Set(refs).size !== refs.length) return null
  let bindings = []
  for (const [i, ref] of refs.entries()) {
    if (!Number.isSafeInteger(ref) || ref < 0 || ref >= premises.length ||
        premises[ref]?.scope !== premises[refs[0]]?.scope) return null
    bindings = bind(procedure.body[i], premises[ref], bindings)
    if (!bindings) return null
  }
  return resultOf(procedure.head, bindings)
}

// Roles and local graph degrees let a learned policy distinguish bindings
// without encoding entity names, world IDs, premise order or a future query.
function features({id, body, head}, result, degrees) {
  return [id, 'arity:' + body.length, 'out:' + head.rel,
    'from:' + head.subject, 'to:' + head.object,
    'from-degree:' + degrees.get(result.subject), 'to-degree:' + degrees.get(result.object),
    ...body.flatMap((p, i) => ['in:' + p.rel, 'binding:' + i + ':' + JSON.stringify(p)])]
}

// The learned policy can choose none, one or several of these alternatives.
export function deductionCandidates(library, premises) {
  const candidates = []
  if (!Array.isArray(premises)) return candidates
  const scopes = new Map()
  for (const fact of premises) {
    if (!valid(fact)) continue
    if (!scopes.has(fact.scope)) scopes.set(fact.scope, new Map())
    const degrees = scopes.get(fact.scope)
    for (const value of [fact.subject, fact.object]) degrees.set(value, (degrees.get(value) ?? 0) + 1)
  }
  for (const proc of library) {
    if (!intact(proc) || proc.body.length > premises.length) continue
    function visit(refs, bindings) {
      if (refs.length === proc.body.length) {
        const result = resultOf(proc.head, bindings)
        const degrees = scopes.get(premises[refs[0]].scope)
        if (result) candidates.push({id: proc.id, refs, result, features: features(proc, result, degrees)})
        return
      }
      for (const [ref, fact] of premises.entries()) {
        if (refs.includes(ref) || (refs.length && fact?.scope !== premises[refs[0]].scope)) continue
        const next = bind(proc.body[refs.length], fact, bindings)
        if (next) visit([...refs, ref], next)
      }
    }
    visit([], [])
  }
  return candidates
}

// Candidate generation for learning happens before strict binding. Keep the
// input relation types and connectedness, but let the policy compare the role
// wiring itself. No execution, inferred conclusion or aggregate validity bit.
function proposalFeatures(proc, facts) {
  const features = [proc.id, 'arity:' + facts.length]
  const variables = []
  const categoryIds = new Map()
  function categoryId(value) {
    if (!categoryIds.has(value)) categoryIds.set(value, categoryIds.size)
    return categoryIds.get(value)
  }
  function category(pos, role, expected, observed) {
    if (expected === undefined && observed === undefined) return
    const pair = categoryId(expected) + '/' + categoryId(observed)
    features.push('category:' + role + ':' + pair, 'field:' + pos + ':' + role + ':' + pair)
  }
  function variable(pos, role, expected, observed) {
    for (const prev of variables) {
      const pair = Number(expected === prev.expected) + '/' + Number(observed === prev.observed)
      features.push('sharing:' + pair, 'roles:' + prev.role + ':' + role + ':' + pair,
        'wire:' + prev.pos + '.' + prev.role + ':' + pos + '.' + role + ':' + pair)
    }
    variables.push({pos, role, expected, observed})
  }
  for (const [i, fact] of facts.entries()) {
    const p = proc.body[i]
    features.push('in:' + i + ':' + p.rel)
    variable(i, 'subject', p.subject, fact.subject)
    variable(i, 'object', p.object, fact.object)
    if (typeof p.prop === 'number') variable(i, 'prop', p.prop, fact.prop)
    else category(i, 'prop', p.prop, fact.prop)
    category(i, 'polarity', p.polarity, fact.polarity)
    category(i, 'weight', p.weight, fact.weight)
  }
  return features
}

export function deductionProposals(library, premises) {
  const proposals = []
  if (!Array.isArray(premises)) return proposals
  for (const proc of library) {
    if (!intact(proc) || proc.body.length > premises.length) continue
    function visit(refs, terms) {
      if (refs.length === proc.body.length) {
        proposals.push({id: proc.id, refs, features: proposalFeatures(proc, refs.map(i => premises[i]))})
        return
      }
      const pattern = proc.body[refs.length]
      for (const [ref, fact] of premises.entries()) {
        if (!valid(fact) || refs.includes(ref) || pattern.rel !== fact.rel ||
            (fact.prop === undefined) !== (pattern.prop === undefined) ||
            (refs.length && fact.scope !== premises[refs[0]].scope)) continue
        const values = [fact.subject, fact.object]
        if (typeof pattern.prop === 'number') values.push(fact.prop)
        if (refs.length && !values.some(v => terms.has(v))) continue
        visit([...refs, ref], new Set([...terms, ...values]))
      }
    }
    visit([], new Set())
  }
  return proposals
}
