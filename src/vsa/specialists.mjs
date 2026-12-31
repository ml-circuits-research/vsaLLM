// The specialists receive different working views. No expected answer,
// source program, future question or benchmark identifier enters either view.
import {parseNumberToken} from '../kb/units.mjs'
import {classesOf} from '../vendor/nlu/words.mjs'
import {choose} from './choice-memory.mjs'
import {runArithmetic} from './arithmetic-circuits.mjs'
import {deductionProposals, runDeduction} from './deduction-circuits.mjs'

// Only soplang-nlu's emitted tokens and syntactic chunks are consumed here.
export function goalView({words, chunks}) {
  const amounts = []
  const tokens = words.map((word, index) => {
    const value = parseNumberToken(word)
    if (!Number.isFinite(value)) return word.toLowerCase()
    // An indefinite article can imply a quantity. It must not turn a name
    // or a determiner into an explicit numeral before the policy even runs.
    if (classesOf(word).includes('article')) {
      amounts.push({index,value,implicit:true})
      return word.toLowerCase()
    }
    amounts.push({index, value})
    return '#'
  })
  const keys = new Set(['bias', 'arity=' + amounts.filter(a=>!a.implicit).length])
  for (let i = 0; i < tokens.length; i++) {
    keys.add('lex=' + tokens[i])
    if (i) keys.add('pair=' + tokens[i - 1] + '/' + tokens[i])
  }
  for (const chunk of chunks) {
    const role = [chunk.kind, chunk.role, chunk.marker, chunk.form, chunk.negated].join('/')
    for (let i = chunk.first; i <= chunk.last; i++) keys.add(role + '=' + tokens[i])
  }
  return {tokens, amounts, keys:[...keys]}
}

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
    if (amounts[j].implicit) features.push('implicit')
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

export function consequenceChoices(library, premises) {
  const candidates = deductionProposals(library, premises)
  // Each hypothesis has its own abstention alternative. Never force a
  // binding or let an unasked implication compete against an observed one.
  return candidates.map(c => {
    const roles = c.features.map(f => ['hypothesis', f])
    const pairs = [...roles, ...c.refs.flatMap((ref, i) => {
      const p = premises[ref]
      return [['source' + i, p.rel], ['sign' + i, p.polarity ?? '']]
    })]
    return {...c, alternatives: [[['stop','bias']], pairs]}
  })
}

export function derive({model, library}, premises) {
  const trace = [], derived = []
  for (const c of consequenceChoices(library, premises)) {
    const choice = choose(model, c.alternatives)
    trace.push({id:c.id, refs:c.refs, ...choice})
    if (choice.best !== 1) continue
    const result = runDeduction(library.find(p => p.id === c.id), premises, c.refs)
    if (!result) {
      trace.at(-1).rejected = true
      continue
    }
    derived.push({result, id:c.id, refs:c.refs, support:c.refs.map(i => ({
      index:i, version:premises[i].version, scope:premises[i].scope
    }))})
  }
  return {derived, trace}
}
