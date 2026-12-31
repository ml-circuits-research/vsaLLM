// Offline annotation alignment only. Neither entity strings nor record IDs
// are retained in the lookup library or supplied to the choice functions.
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {frame} from '../../src/models/vsaLLM/choices.mjs'
import {queryChoices, schemaChoices} from '../../src/models/vsaLLM/knowledge-choices.mjs'

const signature = ({source, field, direction}) => JSON.stringify([source, field, direction])
const terms = query => wordsOf(query).map(w => w.text.toLowerCase())

export function trainKnowledge(train, reader) {
  const rows = train.filter(r => r.split === 'train' && r.action === 'lookup')
  const widths = new Set(), schemas = new Map()
  for (const {lookup} of rows) {
    const {query, source, field, direction} = lookup
    const width = terms(query).length
    if (!width) continue
    widths.add(width)
    // The catalog field kb.antonym projects WordNet's SOP slot opposite.
    const slot = field === 'kb.antonym' ? 'opposite' : field?.slice(3) ?? null
    schemas.set(signature(lookup), {source, field, direction, slot})
  }
  const library = {widths: [...widths].sort((a,b) => a - b), types: [...schemas.keys()].sort().map(k => schemas.get(k))}
  const decisions = []
  const coverage = {rows: rows.length, aligned: 0, unaligned: 0, repeated: 0, findOnly: 0}
  for (const {turns, lookup} of rows) {
    const current = frame(reader.read(turns.at(-1).say))
    if (turns.length > 1) current.previous = frame(reader.read(turns.at(-2).say))
    const refs = queryChoices(library, current)
    const types = schemaChoices(library, current)
    const query = terms(lookup.query).join(' ')
    const targets = refs.candidates.flatMap((ref, i) =>
      ref && current.resolve(ref.first, ref.last).toLowerCase() === query ? [i] : [])
    const type = types.candidates.findIndex(t => t && signature(t) === signature(lookup))
    if (!targets.length || type < 1) {
      coverage.unaligned++
      continue
    }
    decisions.push({alternatives: refs.alternatives, targets},
      {alternatives: types.alternatives, targets: [type]})
    coverage.aligned++
    if (targets.length > 1) coverage.repeated++
    if (!lookup.field) coverage.findOnly++
  }
  return {library, decisions, coverage}
}
