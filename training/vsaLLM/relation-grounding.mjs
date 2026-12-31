// Offline alignment of archived typed annotations to emitted token positions.
// Gold fields select targets only. Runtime and training share relationView.
import {readerInput, wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {relationView} from '../../src/models/vsaLLM/relation-grounding.mjs'

const arity = p => p.object === undefined ? 1 : 2
const signature = (mode, p) => JSON.stringify([mode, p.rel, p.polarity, p.weight, p.prop !== undefined,
  ...(mode === 'solveRelation' ? [arity(p)] : [])])

function inventory(rows) {
  const types = new Map()
  function add(mode, p) {
    const key = signature(mode, p)
    if (!types.has(key)) {
      const type = {mode, rel: p.rel, prop: p.prop !== undefined, widths: {subject: [], object: [], prop: []}}
      if (mode === 'solveRelation') type.arity = arity(p)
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
    add(row.mode ?? 'query', row.conclusion)
  }
  return [...types.keys()].sort().map(key => {
    const type = types.get(key)
    for (const widths of Object.values(type.widths)) widths.sort((a, b) => a - b)
    return type
  })
}

// Source offsets narrow supervision only. The full turn and every competing
// span remain visible to the model, including repeated names in prior clauses.
function evidence(row, turn, edge) {
  const bindings = edge === undefined ? row.bindings?.goal : row.bindings?.edges?.[edge]
  const source = edge === undefined ? row.spans?.goal : row.spans?.edges?.[edge]
  if (!bindings && !source) return null
  const words = wordsOf(row.turns[turn].say)
  return (field, span) => {
    const start = words[span.first]?.start, end = words[span.last]?.end
    if (start === undefined || end === undefined) return false
    if (source && (source.turn !== turn || start < source.start || end > source.exclusiveEnd)) return false
    return !bindings || bindings[field]?.some(b => b.turn === turn && b.start === start && b.exclusiveEnd === end)
  }
}

function align(view, p, from, allowed = null) {
  function matches(menu) {
    return menu.candidates.flatMap((span, i) => span && view.value(span) === p[menu.slot] &&
      (!allowed || allowed(menu.slot, span)) ? [i] : [])
  }
  const pointers = view.pointers(view.anchorSlot, from)
  const anchors = matches(pointers)
  if (!anchors.length) return null
  // For the ordered assertion stream the first matching object advances
  // the cursor, as in the original policy. Goal anchors have no cursor.
  if (view.anchorSlot === 'object') anchors.length = 1
  const steps = [{alternatives: pointers.alternatives, targets: anchors}]
  for (const index of anchors) {
    const anchor = pointers.candidates[index]
    const schemas = view.schemas(anchor)
    const type = schemas.candidates.findIndex(s => s && s.rel === p.rel && s.polarity === p.polarity &&
      s.weight === p.weight && s.prop === (p.prop !== undefined) &&
      (s.arity === undefined || s.arity === arity(p)))
    if (type < 1) return null
    steps.push({alternatives: schemas.alternatives, targets: [type]})
    const schema = schemas.candidates[type]
    for (const field of view.remainingSlots(schema)) {
      const menu = view.pointers(field, 0, anchor, schema)
      const targets = matches(menu)
      if (!targets.length) return null
      steps.push({alternatives:menu.alternatives, targets})
    }
  }
  return {steps, next: pointers.candidates[anchors[0]].last + 1}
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
    const mode = row.mode ?? 'query'
    const indexed = mode === 'solveRelation' && row.premises.every(p => Number.isInteger(p.turn))
    const final = row.turns.length - 1
    let finalReading
    // Indexed edges can share the last turn with a goal. A context-only
    // declaration provides no negative assertion label and no STOP target.
    for (const [i,turn] of row.turns.entries()) {
      if (indexed ? row.premises[used]?.turn !== i : i === final) continue
      const reading = reader.read(turn.say)
      if (i === final) finalReading = reading
      const view = relationView(library, reading, 'assert')
      const before = used
      let from = 0
      while (used < row.premises.length) {
        if (indexed && row.premises[used].turn !== i) break
        const bound = align(view, row.premises[used], from, indexed ? evidence(row, i, used) : null)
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
    const query = relationView(library, finalReading ?? reader.read(row.turns[final].say), mode)
    const last = align(query, row.conclusion, 0, mode === 'solveRelation' ? evidence(row, final) : null)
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
