// Two learned choices in the conversation policy. Neither sees a catalog
// result, expected answer, annotated span or previous gold action.
import {shapeOf} from '../vendor/nlu/chunker.mjs'
import {choose} from './choice-memory.mjs'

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
  trace.records = hit.records?.map(r => r.id) ?? []
  if (hit.degraded) return empty('degraded')
  if (hit.status !== 'found') return empty(hit.status)
  if (!field) return empty('find-only')
  const result = kb.get({...hit, query, source}, field, direction)
  trace.fieldStatus = result.status
  trace.citations = result.citations ?? []
  if (result.status !== 'found' || !trace.citations.length) return empty('uncited-field')
  if (result.values?.length !== 1) return empty('non-unique-value')
  const value = String(result.values[0]).trim()
  // A formatted reply or a different field containing the same text does
  // not certify this attribution. Require the exact selected source slot.
  const evidence = hit.records.find(r => r.id.startsWith('k.') && r.source && value &&
    [r.fields.name, r.fields.word].some(v => typeof v === 'string' && v.toLowerCase() === query.toLowerCase()) &&
    [r.fields[slot]].flat().some(v => v != null && String(v).trim() === value))
  if (!evidence) return empty('no-direct-slot')
  trace.evidence = {id: evidence.id, source: evidence.source, slot}
  return {value, evidenceId: evidence.id, trace}
}
