// Candidate menus for the conversation policy. Training and inference use
// the same sequence of choices. No action here changes the session.
import {shapeOf} from '../vendor/nlu/chunker.mjs'
import {choose} from './choice-memory.mjs'

const bind = (role, keys) => Array.from(keys, key => [role, key])
const sameRole = (a, b) => a.service === b.service && a.slot === b.slot

function menu(kind, items, features, none = ['none']) {
  const role = 'update/' + kind
  return {kind, candidates: [null, ...items],
    alternatives: [bind(role, none), ...items.map(item => bind(role, features(item)))]}
}

export function* updateMenus(library, current, state) {
  const {tokens, slots, words} = current
  const positions = tokens.map((_, i) => i)
  const shapes = words.map(shapeOf)
  const services = [...new Set(library.map(r => r.service))]
  const active = state.flatMap((s, i) => s.active ? [i] : [])
  const proposals = []
  const terms = [...new Set(tokens)].map(t => 'word:' + t)
  const known = new Set(active.map(i => state[i].service))
  let from = 0
  while (from < tokens.length && services.length) {
    const first = yield menu('first', positions.slice(from), i => [
      'token:' + tokens[i], 'left:' + tokens[i - 1], 'right:' + tokens[i + 1],
      'shape:' + shapes[i], 'end:' + (tokens.length - i), 'offset:' + (i - from),
      'chunk:' + slots[i]?.kind + '/' + slots[i]?.role,
      'start:' + (slots[i]?.first === i), 'after:' + tokens[i - 1] + '/' + shapes[i],
      'next:' + !!from + '/' + shapes[i]
    ], ['stop', 'after:' + !!from, 'remaining:' + (tokens.length - from)])
    if (first === null) return {proposals, reason: 'stop'}
    const last = yield menu('last', positions.slice(first), i => [
      'token:' + tokens[i], 'right:' + tokens[i + 1], 'length:' + (i - first + 1),
      'shape:' + shapes[first] + '/' + shapes[i] + '/' + shapes[i + 1],
      'start:' + tokens[first] + '/' + (i - first), 'end:' + (slots[i]?.last === i),
      'chunk:' + (slots[i] === slots[first]), 'near:' + tokens[i] + '/' + tokens[i + 1]
    ])
    if (last === null) return {proposals, reason: 'unbound-end'}
    const left = tokens[first - 1], right = tokens[last + 1]
    const service = yield menu('service', services, s => [
      'prior:' + known.has(s), 'current:' + proposals.some(p => p.service === s),
      ...terms.map(t => s + '/' + t)
    ])
    if (service === null) return {proposals, reason: 'unbound-service'}
    const roles = library.filter(r => r.service === service).map(r => r.slot)
    const labels = ['left:' + left, 'right:' + right, 'before:' + tokens[first - 2],
      'shape:' + shapes[first] + '/' + shapes[last], 'length:' + (last - first + 1),
      'first:' + tokens[first], 'last:' + tokens[last], 'role:' + slots[first]?.role]
    const slot = yield menu('slot', roles, k => [
      'prior:' + active.some(i => sameRole(state[i], {service, slot: k})),
      'current:' + proposals.some(p => sameRole(p, {service, slot: k})),
      ...labels.map(t => k + '/' + t), ...terms.map(t => service + '/' + k + '/' + t)
    ])
    if (slot === null) return {proposals, reason: 'unbound-slot'}
    const value = current.resolve(first, last)
    const item = {service, slot, value, first, last, previous: null}
    if (proposals.some(p => sameRole(p, item))) return {proposals, reason: 'duplicate-in-turn'}
    if (active.length) {
      item.previous = yield menu('previous', active, i => [
        'service:' + (state[i].service === service), 'slot:' + (state[i].slot === slot),
        'both:' + sameRole(state[i], item), 'identical:' + (state[i].value === value),
        'age:' + (state.length - i)
      ])
      // Do not silently redirect a bad reference to a compatible one.
      if (item.previous !== null && !sameRole(state[item.previous], item)) {
        return {proposals, reason: 'incompatible-reference'}
      }
      if (item.previous === null && active.some(i => sameRole(state[i], item))) {
        return {proposals, reason: 'unresolved-replacement'}
      }
    }
    proposals.push(item)
    from = last + 1
  }
  return {proposals, reason: services.length ? 'end-of-input' : 'empty-library'}
}

export function updateProposals(model, library, current, state) {
  const trace = {origin: 'vsaLLM', decisions: []}
  const menus = updateMenus(library, current, state)
  let step = menus.next()
  while (!step.done) {
    const {kind, candidates, alternatives} = step.value
    const choice = choose(model, alternatives)
    const selected = candidates[choice.best]
    trace.decisions.push({slot: kind, candidates, ...choice, selected})
    step = menus.next(selected)
  }
  trace.reason = step.value.reason
  return {proposals: step.value.proposals, trace}
}
