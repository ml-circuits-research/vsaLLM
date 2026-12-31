import {choose} from '../common/choice-memory.mjs'
import {deductionProposals, runDeduction} from '../../execution/deductions.mjs'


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
