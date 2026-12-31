import {induceDeductions} from '../induction/deductions.mjs'
import {runDeduction} from '../../src/execution/deductions.mjs'
import {consequenceChoices, derive} from '../../src/models/deductionVSA/derive.mjs'
import {source, saveFit} from '../specialist-run.mjs'

const [name, mode] = process.argv.slice(2)
const {train,held,provenance} = source('deductionVSA','relations-v1')
const library = induceDeductions(train)
const procedures = new Map(library.map(p => [p.id, p]))
const same = (x,y) => x && x.rel === y.rel && x.subject === y.subject &&
  x.object === y.object && x.prop === y.prop
const decisions = []
const counts = {positive:0, unsupportedBinding:0, unresolved:0, validUnobserved:0}
for (const row of train) {
  // Inference only sees facts. Only the training oracle may inspect the
  // later observation or check a binding before the choice.
  for (const c of consequenceChoices(library, row.premises)) {
    const value = runDeduction(procedures.get(c.id), row.premises, c.refs)
    if (!value) {
      counts.unsupportedBinding++
      decisions.push({alternatives:c.alternatives, targets:[0]})
    } else if (same(value, row.conclusion) && row.verdict === 'yes') {
      counts.positive++
      decisions.push({alternatives:c.alternatives, targets:[1]})
    } else if (same(value, row.conclusion)) {
      counts.unresolved++
    } else {
      counts.validUnobserved++
    }
  }
}
provenance.trainingCoverage = counts
function evaluate(policy) {
  const stats = {worlds:held.length, hypotheses:0, selected:0, rejected:0, returned:0,
    requestedPositive:0, available:0, recovered:0, negativeOrUnknown:0, contradictedOrUnsupported:0,
    unasked:0, noCandidate:0, alreadyAsserted:0}
  const byRelation = {}
  for (const {premises,conclusion,verdict} of held) {
    const {trace,derived} = derive(policy,premises)
    const found = derived.some(c => same(c.result,conclusion))
    const possible = trace.some(c => same(runDeduction(procedures.get(c.id), premises, c.refs), conclusion))
    stats.hypotheses += trace.length
    stats.noCandidate += Number(!trace.length)
    stats.selected += trace.filter(c=>c.best===1).length
    stats.rejected += trace.filter(c=>c.rejected).length
    stats.returned += derived.length
    stats.unasked += derived.filter(c=>!same(c.result,conclusion)).length
    const sub = byRelation[conclusion.rel] ??= {positive:0,available:0,recovered:0,other:0,unexpected:0}
    if (verdict === 'yes') {
      stats.requestedPositive++
      sub.positive++
      stats.alreadyAsserted += +premises.some(p=>same(p,conclusion))
      stats.available += +possible
      stats.recovered += +found
      sub.available += +possible
      sub.recovered += +found
    } else {
      stats.negativeOrUnknown++
      sub.other++
      stats.contradictedOrUnsupported += +found
      sub.unexpected += +found
    }
  }
  return {input:'typed premise prefixes, no queries or later evidence',stats,byRelation}
}

await saveFit({name,trial:mode==='--trial',decisions,library,provenance,evaluate})
