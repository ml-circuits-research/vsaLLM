// Two learned choices in the conversation policy. Neither sees a catalog
// result, expected answer, annotated span or previous gold action.
import {shapeOf} from '../../vendor/nlu/chunker.mjs'
import {choose} from '../common/choice-memory.mjs'

const bind = (role, keys) => Array.from(keys, k => [role, k])

export function queryChoices({widths}, {words, tokens, slots, gaps = []}) {
  const candidates = [null]
  const alternatives = [[['lookup/query', 'none']]]
  const shapes = words.map(shapeOf)
  for (let first = 0; first < words.length; first++) {
    for (const width of widths) {
      const last = first + width - 1
      if (last >= words.length) continue
      const a = slots[first], b = slots[last]
      const left = tokens[first - 1], right = tokens[last + 1]
      const shape = shapes.slice(first, last + 1).join('/')
      candidates.push({first, last})
      alternatives.push(bind('lookup/query', [
        'width:' + width, 'shape:' + shape, 'from:' + first, 'end:' + (words.length - last - 1),
        'left:' + left, 'right:' + right, 'around:' + left + '/' + right,
        'marks:' + gaps[first] + '/' + gaps[last + 1],
        'bounds:' + (a?.first === first) + '/' + (b?.last === last),
        'chunk:' + a?.kind + '/' + a?.role + '/' + b?.kind,
        'same:' + (a === b), 'start:' + shape + '/' + left, 'stop:' + shape + '/' + right
      ]))
    }
  }
  return {candidates, alternatives}
}

// The menu contains only observed typed signatures. A find-only signature
// differs from abstaining before a lookup. Previous wording can disambiguate
// an elliptical follow-up without automatically inheriting any prior field.
export function schemaChoices({types}, {tokens, slots, previous}) {
  const keys = new Set(['bias', 'length:' + tokens.length])
  for (const [i, token] of tokens.entries()) {
    const c = slots[i]
    keys.add('term:' + token)
    keys.add('pair:' + tokens[i - 1] + '/' + token)
    keys.add('kind:' + c?.kind + '/' + c?.role + '/' + token)
  }
  for (const token of previous?.tokens ?? []) keys.add('prior:' + token)
  const alternatives = [[['lookup/type', 'none']]]
  for (const type of types) {
    const role = ['lookup/type', type.source, type.field, type.direction].join('/')
    alternatives.push(bind(role, keys))
  }
  return {candidates: [null, ...types], alternatives}
}

export async function lookup(model, library, current, kb) {
  const trace = {origin: 'vsaLLM', decisions: []}
  function select(slot, {candidates, alternatives}) {
    if (candidates.length < 2) {
      trace.decisions.push({slot, candidates, status: 'no-candidates'})
      return null
    }
    const choice = choose(model, alternatives)
    const selected = candidates[choice.best]
    trace.decisions.push({slot, candidates, ...choice, selected})
    return selected
  }
  function empty(reason) {
    trace.reason = reason
    return {value: null, evidenceId: null, trace}
  }
  const pointer = select('query', queryChoices(library, current))
  if (!pointer) return empty('unbound-query')
  const type = select('schema', schemaChoices(library, current))
  if (!type) return empty('unbound-schema')
  const query = current.resolve(pointer.first, pointer.last)
  const {source, field, direction, slot} = type
  trace.lookup = {query, source, field, direction}
  if (!kb) return empty('catalog-unavailable')
  const hit = await kb.find(query, source)
  trace.status = hit.status
  if (hit.truncated) trace.indexedCount = hit.indexedCount
  trace.records = hit.records?.map(r => r.id) ?? []
  if (hit.degraded) return empty('degraded')
  if (hit.status !== 'found') return empty(hit.status)
  if (!field) return empty('find-only')
  // The historical answer renderer could prefer a record type or supplement
  // the result from a different catalog. Read only the requested typed slot,
  // preserving every direct source and every conflict before any rendering.
  if (direction !== 'direction.out' || !slot) return empty('unsupported-projection')
  const projections = []
  for (const r of hit.records) {
    if (!r.id?.startsWith('k.') || !r.fields || !Object.hasOwn(r.fields,slot)) continue
    const matches = [r.fields.name,r.fields.word].some(v =>
      typeof v==='string' && v.toLowerCase()===query.toLowerCase())
    if (!matches) continue
    for (const raw of [r.fields[slot]].flat()) {
      if (raw==null || typeof raw==='object' || !String(raw).trim()) continue
      projections.push({id:r.id,source:r.source,slot,value:String(raw).trim()})
    }
  }
  trace.projections=projections
  if (!projections.length) return empty('no-direct-slot')
  if (projections.some(e=>!e.source)) return empty('uncited-field')
  if (new Set(projections.map(p=>p.value)).size!==1) return empty('non-unique-value')
  const [evidence]=projections
  const {value}=evidence
  trace.fieldStatus='found'
  trace.citations=[...new Set(projections.map(p=>p.source))]
  trace.evidence = {id:evidence.id,source:evidence.source,slot}
  return {value, evidenceId: evidence.id, trace}
}
