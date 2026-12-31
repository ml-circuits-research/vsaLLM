// Offline induction of typed implications.
import {term, valid, keyOf, idOf} from '../../src/execution/deductions.mjs'

const same = (p, q) => p.subject === q.subject && p.object === q.object &&
  p.rel === q.rel && p.prop === q.prop

// Number variables in traversal order. An attribute shared with an endpoint
// binds like any other term. Unlinked attributes are categorical parameters
// of a relation, retained only in patterns supported by independent groups.
function abstract(frames, conclusion, endpoints) {
  const variables = new Map()
  function slot(value) {
    if (!variables.has(value)) variables.set(value, variables.size)
    return variables.get(value)
  }
  function pattern(p) {
    const out = {rel: p.rel, subject: slot(p.subject), object: slot(p.object)}
    if (p.prop !== undefined) out.prop = endpoints.has(p.prop) ? slot(p.prop) : p.prop
    return out
  }
  const body = frames.map(p => {
    const bind = pattern(p)
    if (p.polarity !== undefined) bind.polarity = p.polarity
    if (p.weight !== undefined) bind.weight = p.weight
    return bind
  })
  return keyOf(body, pattern(conclusion))
}

// Follow shared roles starting at the conclusion subject. Each internal
// variable needs another witness, including a condition in the prop slot.
// This avoids taking unrelated facts and dangling branches as requirements.
function fragments(premises, goal) {
  const endpoints = new Set(premises.flatMap(p => [p.subject, p.object]))
  const roles = p => new Set([p.subject, p.object, ...(endpoints.has(p.prop) ? [p.prop] : [])])
  const required = roles(goal)
  const edges = premises.map(roles)
  const choices = new Map()
  function extend(refs, counts) {
    const open = refs.length
      ? [...counts.keys()].find(v => !required.has(v) && counts.get(v) < 2)
      : goal.subject
    if (open === undefined) {
      for (const v of required) if (!counts.has(v)) return
      const frames = refs.map(i => premises[i])
      // Require evidence on both sides for categorical transformations.
      // Otherwise an unbound condition might be memorized as a category.
      const categorical = p => p.prop !== undefined && !endpoints.has(p.prop)
      if (categorical(goal) !== frames.some(categorical)) return
      const key = abstract(frames, goal, endpoints)
      const set = [...refs].sort((a, b) => a - b).join(',')
      if (!choices.has(set) || key < choices.get(set)) choices.set(set, key)
      return
    }
    for (const [i, edge] of edges.entries()) {
      if (refs.includes(i) || !edge.has(open)) continue
      const countsNext = new Map(counts)
      for (const v of edge) countsNext.set(v, (counts.get(v) ?? 0) + 1)
      extend([...refs, i], countsNext)
    }
  }
  extend([], new Map())
  return new Set(choices.values())
}

export function induceDeductions(rows) {
  const support = new Map()
  for (const {group, split, premises, conclusion, verdict} of rows) {
    if (split !== 'train' || verdict !== 'yes' || !(Number.isFinite(group) || term(group) && group.trim()) ||
        !Array.isArray(premises) || !premises.length || !premises.every(valid) ||
        !valid(conclusion) || conclusion.polarity !== undefined || conclusion.weight !== undefined ||
        premises.some(p => p.scope !== premises[0].scope || same(p, conclusion)) ||
        (conclusion.scope !== undefined && conclusion.scope !== premises[0].scope)) continue
    for (const key of fragments(premises, conclusion)) {
      if (!support.has(key)) support.set(key, new Set())
      support.get(key).add(String(group))
    }
  }
  const ids = new Set()
  return [...support.keys()].sort().filter(key => support.get(key).size >= 2).map(key => {
    const id = idOf(key)
    if (ids.has(id)) throw new Error('Deduction procedure ID collision')
    ids.add(id)
    const [body, head] = JSON.parse(key)
    return {id, support: support.get(key).size, body, head}
  })
}
