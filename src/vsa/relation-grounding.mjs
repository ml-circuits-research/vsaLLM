// Typed relation pointers over one soplang-nlu reading. The conversation policy
// supplies the mode. No premise, question answer or future turn is an input.
import {shapeOf} from '../vendor/nlu/chunker.mjs'
import {choose} from './choice-memory.mjs'

const bind = (role, keys) => keys.map(k => [role, k])

export function relationView(library, {words, chunks}, mode) {
  if (mode !== 'assert' && mode !== 'query') throw Error('Invalid grounding mode')
  const types = library.filter(s => s.mode === mode)
  const syntax = new Array(words.length)
  for (const c of chunks) syntax.fill(c, c.first, c.last + 1)
  const terms = words.map(w => w.toLowerCase())
  const shapes = words.map(shapeOf)
  const prefix = 'ground:' + mode + ':'
  const objectWidths = [...new Set(types.flatMap(s => s.widths.object))].sort((a, b) => a - b)

  // Enumerate references by learned slot widths. All positions compete,
  // including subjects appearing after the object. Index ranges are inclusive.
  function pointers(slot, from, object, schema) {
    const widths = schema ? schema.widths[slot] : objectWidths
    const role = prefix + slot
    const candidates = [null]
    const alternatives = [bind(role, ['none', 'remaining:' + (words.length - from)])]
    for (let i = from; i < words.length; i++) {
      for (const width of widths) {
        const j = i + width - 1
        if (j >= words.length) continue
        const first = syntax[i], last = syntax[j]
        const ref = object?.first ?? from
        const distance = i - ref
        const features = [
          'width:' + width, 'at:' + i, 'end:' + (words.length - 1 - j),
          'gap:' + distance, 'side:' + Math.sign(distance),
          'shape:' + shapes[i] + '/' + shapes[j] + '/' + width,
          'chunk:' + first?.kind + '/' + first?.role + '/' + first?.marker,
          'bounds:' + (i === first?.first) + '/' + (j === last?.last),
          'left:' + terms[i - 1], 'right:' + terms[j + 1],
          'edges:' + terms[i - 1] + '/' + terms[j + 1],
          'value:' + terms[i], 'last:' + terms[j]
        ]
        if (object) {
          features.push('request:' + (first?.request === syntax[ref]?.request),
            'verb:' + (first?.verb === syntax[ref]?.verb),
            schema.rel + ':gap:' + distance, schema.rel + ':left:' + terms[i - 1])
        }
        candidates.push({first: i, last: j})
        alternatives.push(bind(role, features))
      }
    }
    return {slot, candidates, alternatives}
  }

  function schemas(object) {
    const i = object.first
    const c = syntax[i]
    const keys = ['type', 'at:' + i, 'kind:' + c?.kind, 'marker:' + c?.marker, 'role:' + c?.role]
    for (let j = 0; j < terms.length; j++) {
      const s = syntax[j]
      keys.push('offset:' + (j - i) + ':' + terms[j])
      if (s?.request === c?.request) keys.push('term:' + terms[j])
      if (j === s?.first) keys.push('syntax:' + (j - i) + ':' + s.kind + '/' + s.form + '/' + s.negated)
    }
    const alternatives = [[[prefix, 'unbound']]]
    for (const s of types) {
      const role = [prefix, s.rel, s.prop, s.polarity, s.weight].join('/')
      alternatives.push(bind(role, keys))
    }
    return {slot: 'schema', candidates: [null, ...types], alternatives}
  }

  const value = span => words.slice(span.first, span.last + 1).join(' ')
  return {pointers, schemas, value}
}

export function ground(model, library, reading, mode) {
  const view = relationView(library, reading, mode)
  const facts = [], trace = []
  function select({slot, candidates, alternatives}) {
    if (candidates.length === 1) {
      trace.push({mode, slot, candidates, status: 'no-candidates'})
      return null
    }
    const choice = choose(model, alternatives)
    trace.push({mode, slot, candidates, ...choice})
    return candidates[choice.best]
  }
  // Anchor each fact on the next object mention. A null pointer is STOP.
  let from = 0
  while (true) {
    const object = select(view.pointers('object', from))
    if (!object) break
    const schema = select(view.schemas(object))
    if (!schema) break
    const subject = select(view.pointers('subject', 0, object, schema))
    if (!subject) break
    const fact = {rel: schema.rel, subject: view.value(subject), object: view.value(object)}
    if (schema.prop) {
      const prop = select(view.pointers('prop', 0, object, schema))
      if (!prop) break
      fact.prop = view.value(prop)
    }
    if (schema.polarity !== undefined) fact.polarity = schema.polarity
    if (schema.weight !== undefined) fact.weight = schema.weight
    facts.push(fact)
    if (mode === 'query') break
    from = object.last + 1
  }
  return {facts, trace}
}
