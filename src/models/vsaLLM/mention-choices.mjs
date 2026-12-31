// A reference predictor in the conversation policy. Surface identity is
// evidence for a link, never permission to merge two facts or pick an intent.
import {choose} from '../common/choice-memory.mjs'
import {shapeOf} from '../../vendor/nlu/chunker.mjs'

export function mentionChoices(observed,refs) {
  const candidates = [null,...refs]
  const key = observed.normalize('NFKC').toLowerCase()
  const alternatives = [[[ 'mention','new' ]]]
  for (const ref of refs) {
    const exact = observed === ref
    const folded = key === ref.normalize('NFKC').toLowerCase()
    const shape = shapeOf(observed) === shapeOf(ref)
    alternatives.push([['mention','prior'],['mention','exact:'+exact],
      ['mention','folded:'+folded],['mention','shape:'+shape],
      ['mention','identity:'+exact+'/'+folded]])
  }
  return {candidates,alternatives}
}

// Rebuild the inventory from committed session references. A question may
// point to them without appending its own terms to the authoritative state.
export function linkMentions(model,premises,observations) {
  const refs = [...new Set(premises.flatMap(p=>[p.subject,p.object]).filter(v=>v!=null))]
  const trace = []
  const facts = observations.map((observation,index)=>{
    const fact = {...observation}
    for (const role of ['subject','object']) {
      const value = observation[role]
      if (value==null) continue
      if (refs.length) {
        const {candidates,alternatives} = mentionChoices(value,refs)
        const choice = choose(model,alternatives)
        const selected = candidates[choice.best]
        trace.push({origin:'vsaLLM',index,role,value,candidates,...choice,selected})
        if (selected!==null) fact[role] = selected
      }
      if (!refs.includes(fact[role])) refs.push(fact[role])
    }
    return fact
  })
  return {facts,trace}
}
