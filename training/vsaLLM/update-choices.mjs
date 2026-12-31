// Align source UTF-16 annotations to the same soplang-nlu token positions
// as the reader. Only earlier supervised turns can supply an active value.
import assert from 'node:assert/strict'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {frame} from '../../src/models/vsaLLM/choices.mjs'
import {updateMenus} from '../../src/models/vsaLLM/update-choices.mjs'

const supervised = row => row.split === 'train' && row.action === 'update'
const reference = (role, span) => JSON.stringify([role.service, role.slot, span.turn, span.start, span.exclusiveEnd])

export function induceSlots(train) {
  const roles = new Map()
  for (const row of train) {
    if (!supervised(row)) continue
    for (const {service, slot} of row.updates) roles.set(JSON.stringify([service, slot]), {service, slot})
  }
  return [...roles.keys()].sort().map(k => roles.get(k))
}

function align(labels, say, current, prior) {
  const positions = wordsOf(say)
  const {words} = current
  if (words.length !== positions.length || words.some((w, i) => w !== positions[i].text)) return null
  const items = []
  for (const label of [...labels].sort((a, b) => a.start - b.start)) {
    const first = positions.findIndex(w => w.start === label.start)
    const last = positions.findIndex(w => w.end === label.exclusiveEnd)
    if (first < 0 || last < first || first <= items.at(-1)?.last) return null
    assert.equal(say.slice(label.start, label.exclusiveEnd), label.value)
    const previous = label.previous ? prior.get(reference(label, label.previous)) : null
    assert(previous !== undefined, 'Missing prior update reference')
    items.push({service: label.service, slot: label.slot, first, last, previous, key: reference(label, label)})
  }
  return items
}

export function* updateDecisions(library, row, reader) {
  if (!supervised(row)) return
  const state = [], prior = new Map()
  const labeled = Object.groupBy(row.updates, u => u.turn)
  for (const [turn, labels] of Object.entries(labeled)) {
    const {say} = row.turns[turn]
    const current = frame(reader.read(say))
    const items = align(labels, say, current, prior)
    // A missing boundary or overlapping annotation cannot supervise STOP.
    // Omit the dependent suffix rather than fabricate a prior state.
    if (!items) return
    const menus = updateMenus(library, current, state)
    let step = menus.next(), index = -1
    while (!step.done) {
      const {kind, candidates, alternatives} = step.value
      if (kind === 'first') index++
      // Only annotated turns supervise the end of a span sequence.
      const expected = index === items.length && kind === 'first' ? null : items[index][kind]
      const target = candidates.indexOf(expected)
      assert(target >= 0, 'Unavailable update target')
      yield {alternatives, targets: [target]}
      step = menus.next(expected)
    }
    const {proposals, reason} = step.value
    assert.equal(proposals.length, items.length, reason)
    for (const [i, item] of proposals.entries()) {
      if (item.previous !== null) state[item.previous].active = false
      prior.set(items[i].key, state.length)
      state.push({service: item.service, slot: item.slot, value: item.value, active: true})
    }
  }
}
