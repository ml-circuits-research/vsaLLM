// Offline alignment of archived typed annotations to emitted token positions.
// Gold fields select targets only. Runtime and training share relationView.
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {relationView} from '../src/vsa/relation-grounding.mjs'

const signature = (mode, p) => JSON.stringify([mode, p.rel, p.polarity, p.weight, p.prop !== undefined])

function inventory(rows) {
  const types = new Map()
  function add(mode, p) {
    const key = signature(mode, p)
    if (!types.has(key)) {
      const type = {mode, rel: p.rel, prop: p.prop !== undefined, widths: {subject: [], object: [], prop: []}}
      if (p.polarity !== undefined) type.polarity = p.polarity
      if (p.weight !== undefined) type.weight = p.weight
      types.set(key, type)
    }
    for (const [field, widths] of Object.entries(types.get(key).widths)) {
      if (p[field] === undefined) continue
      const {words} = readerInput(p[field])
      if (words.length && !widths.includes(words.length)) widths.push(words.length)
    }
  }
  for (const row of rows) {
    for (const p of row.premises) add('assert', p)
    add('query', row.conclusion)
  }
  return [...types.keys()].sort().map(key => {
    const type = types.get(key)
    for (const widths of Object.values(type.widths)) widths.sort((a, b) => a - b)
    return type
  })
}

function align(view, p, from) {
  const pointers = view.pointers('object', from)
  const anchor = pointers.candidates.findIndex(span => span && view.value(span) === p.object)
  if (anchor < 1) return null
  const object = pointers.candidates[anchor]
  const schemas = view.schemas(object)
  const type = schemas.candidates.findIndex(s => s && s.rel === p.rel && s.polarity === p.polarity &&
    s.weight === p.weight && s.prop === (p.prop !== undefined))
  if (type < 1) return null
  const schema = schemas.candidates[type]
  const steps = [
    {alternatives: pointers.alternatives, targets: [anchor]},
    {alternatives: schemas.alternatives, targets: [type]}
  ]
  for (const field of schema.prop ? ['subject', 'prop'] : ['subject']) {
    const {candidates, alternatives} = view.pointers(field, 0, object, schema)
    // The original labels name values, not occurrences. Treat matching
    // occurrences as alternatives instead of guessing a unique gold span.
    const targets = candidates.flatMap((s, i) => s && view.value(s) === p[field] ? [i] : [])
    if (!targets.length) return null
    steps.push({alternatives, targets})
  }
  return {steps, next: object.last + 1}
}

export function trainGrounding(train, reader) {
  const rows = train.filter(r => r.split === 'train')
  const library = inventory(rows)
  const decisions = []
  const coverage = {rows: rows.length, aligned: 0, unaligned: 0, assertions: 0, queries: 0, turns: 0}
  // Intern identical feature pairs to keep the sparse fit small. No examples
  // or token lists survive in the serialized library.
  const features = new Map()
  function remember(step) {
    for (const vector of step.alternatives) {
      for (const [i, pair] of vector.entries()) {
        const [role, value] = pair
        if (!features.has(role)) features.set(role, new Map())
        const entries = features.get(role)
        if (!entries.has(value)) entries.set(value, pair)
        vector[i] = entries.get(value)
      }
    }
    decisions.push(step)
  }
  for (const row of rows) {
    const pending = []
    let used = 0
    let complete = true
    for (const turn of row.turns.slice(0, -1)) {
      const view = relationView(library, reader.read(turn.say), 'assert')
      const before = used
      let from = 0
      while (used < row.premises.length) {
        const bound = align(view, row.premises[used], from)
        if (!bound) break
        pending.push(...bound.steps)
        from = bound.next
        used++
      }
      // An unaligned turn is not a supervised instruction to stop.
      if (before === used) complete = false
      const stop = view.pointers('object', from)
      if (stop.candidates.length > 1) pending.push({alternatives: stop.alternatives, targets: [0]})
    }
    const query = relationView(library, reader.read(row.turns.at(-1).say), 'query')
    const last = align(query, row.conclusion, 0)
    if (!complete || used !== row.premises.length || !last) {
      coverage.unaligned++
      continue
    }
    for (const step of [...pending, ...last.steps]) remember(step)
    coverage.aligned++
    coverage.turns += row.turns.length
    coverage.assertions += used
    coverage.queries++
  }
  return {library, decisions, coverage}
}
