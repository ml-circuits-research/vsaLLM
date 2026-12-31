import {choose} from '../common/choice-memory.mjs'
import {runArithmetic} from '../../execution/arithmetic.mjs'

const bind = (role, keys) => keys.map(k => [role,k])
export function methodChoices(library, view) {
  return [bind('method:none', view.keys), ...library.map(p =>
    bind('method:' + p.id, [...view.keys, 'delta=' + (view.amounts.length - p.arity)]))]
}

export function argumentChoices(p, view, refs) {
  const position = refs.length
  const context = 'slot:' + position
  const specific = p.id + ':' + context
  const {tokens, amounts} = view
  return [[[context,'unbound'], [specific,'unbound']], ...amounts.map(({index, value}, j) => {
    const features = ['at=' + j, 'rev=' + (amounts.length - 1 - j),
      'order=' + amounts.map(x => Math.sign(value - x.value)).join('/'),
      'min=' + amounts.every(x => value <= x.value), 'max=' + amounts.every(x => value >= x.value)]
    for (const offset of [-2, -1, 1, 2]) features.push('near' + offset + '=' + tokens[index + offset])
    for (const [k, prev] of refs.entries()) {
      features.push('distance' + k + '=' + (j - prev), 'same' + k + '=' + (j === prev))
    }
    return [...bind(context, features), ...bind(specific, features)]
  })]
}

export function solveArithmetic({model, library}, view) {
  const choice = choose(model, methodChoices(library, view))
  const trace = [{decision:'method', candidates:[null, ...library.map(p => p.id)], ...choice}]
  const p = library[choice.best - 1]
  const refs = []
  if (!p) return {id:null, refs, trace, result:null}
  for (let i = 0; i < p.arity; i++) {
    const decision = choose(model, argumentChoices(p, view, refs))
    trace.push({decision:'bind', slot:i, candidates:[null, ...view.amounts.map(a => a.index)], ...decision})
    if (!decision.best) return {id:p.id, refs, trace, result:null}
    refs.push(decision.best - 1)
  }
  const values = refs.map(i => view.amounts[i].value)
  return {id:p.id, refs, trace, values, result:runArithmetic(p, values)}
}
