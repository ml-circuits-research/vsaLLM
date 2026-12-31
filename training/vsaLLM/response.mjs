// Fit on system-selected actions, retrieved evidence and computed values.
// Only the scoring of an offer has access to the training annotation.
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {dialogueSession} from '../../src/models/vsaLLM/session.mjs'
import {fitChoices} from '../fit-choice-memory.mjs'
import {matchesCollectionOutcome} from '../induction/collections.mjs'

const norm = s => wordsOf(String(s)).map(w=>w.text.toLowerCase()).join(' ')
export const reservedForResponse = r => parseInt(r.group.slice(-8),16)%5===0

export function scoreOffer(row,{action,menu,evidence,trace}) {
  if (action!==row.action) return 'decline'
  if (action==='query') {
    const target = row.conclusion
    if (!evidence.query || !['subject','object','rel','prop'].every(k=>
        evidence.query[k]===target[k])) return 'decline'
    return menu.candidates.includes(row.verdict) ? row.verdict : 'decline'
  }
  if (action==='solveRelation') {
    const selected=trace.goal?.relation
    if (!selected || !['rel','subject','object'].every(k=>selected[k]===row.goal[k])) return 'decline'
    if (!matchesCollectionOutcome(evidence.observation ?? evidence.value,row.answer)) return 'decline'
    const target = Number.isSafeInteger(row.answer) ? 'answer' : row.answer
    return menu.candidates.includes(target) ? target : 'decline'
  }
  if (evidence.value==null || row.answer==null || !menu.candidates.includes('answer')) return 'decline'
  if (action==='lookup' && (trace.lookup?.evidence?.id!==row.evidenceId ||
      trace.lookup.lookup?.field!==row.lookup.field)) return 'decline'
  if (typeof row.answer==='number') {
    const delta = Math.abs(evidence.value-row.answer)
    const tolerance = Number.EPSILON*row.expression.flat(Infinity).length*Math.max(1,Math.abs(row.answer))
    return delta<=tolerance ? 'answer' : 'decline'
  }
  return norm(evidence.value)===norm(row.answer) ? 'answer' : 'decline'
}

// Remove all supporting spans for a counterfactual **extractive** offer.
// These are not negative facts about the user. No question is fabricated.
export function withoutEvidence(row) {
  if (row.action!=='recall' || row.answer==null) return null
  const target = ' '+norm(row.answer)+' '
  const earlier = row.turns.slice(0,-1).filter(t=>!(' '+norm(t.say)+' ').includes(target))
  if (!earlier.length || earlier.length===row.turns.length-1) return null
  return {...row,answer:null,turns:[...earlier,row.turns.at(-1)]}
}

export async function trainResponses(rows,settings,exclusions,exclusionReason) {
  const training = []
  const counts = {rows:0,counterfactuals:0,skippedOverlap:0,noOffer:0,targets:{}}
  async function replay(row) {
    let last
    const session = dialogueSession({...settings,observeOffer:({action,evidence,trace,menu})=>{
      last = {action,evidence,trace,menu}
    }})
    for (const [i,t] of row.turns.entries()) {
      await session.turn(t.say)
      if (i!==row.turns.length-1 && ((last.action==='assert' && row.action==='query') ||
          (last.action==='update' && row.action==='recall' && row.answer!=null && row.updates?.some(u=>u.turn===i)))) {
        training.push({alternatives:last.menu.alternatives,targets:[last.menu.candidates.indexOf('stop')]})
        counts.targets.stop = (counts.targets.stop??0)+1
      }
    }
    if (last.action==='stop') { counts.noOffer++; return }
    const target = scoreOffer(row,last)
    const index = last.menu.candidates.indexOf(target)
    if (index<0) throw Error('Training produced an illegal reply type')
    counts.targets[target] = (counts.targets[target]??0)+1
    training.push({alternatives:last.menu.alternatives,targets:[index]})
  }
  for (const row of rows) {
    if (row.split!=='train'||!reservedForResponse(row)) throw Error('Response fit received an unauthorized parent')
    counts.rows++
    await replay(row)
    const missing = withoutEvidence(row)
    if (missing) {
      if (exclusionReason(missing,exclusions)) counts.skippedOverlap++
      else { counts.counterfactuals++; await replay(missing) }
    }
  }
  const {model,settings:options,steps,history} = fitChoices(training)
  return {response:{...model,weights:Array.from(model.weights)},summary:{counts,steps,options,history}}
}
