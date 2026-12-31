import {mentionChoices} from '../../src/models/vsaLLM/mention-choices.mjs'

// Augment typed mention presentation after partitioning. Never change a
// target identity based on its spelling. Contrasting distinct source labels
// keep their own identities. Repeated cases with contradictory aliases are
// left out of augmentation, not removed from the original observations.
export function* mentionDecisions(rows) {
  for (const row of rows) {
    if (row.split!=='train') continue
    const refs = []
    for (const p of [...row.premises,row.conclusion]) {
      for (const value of [p.subject,p.object]) {
        if (value==null) continue
        if (refs.length) {
          const index = refs.indexOf(value)
          const variants = new Set([value,value.toLowerCase(),value.toUpperCase()])
          for (const form of variants) {
            if (form!==value && refs.some(r=>r!==value && r.toLowerCase()===form.toLowerCase())) continue
            const {alternatives} = mentionChoices(form,refs)
            yield {alternatives,targets:[index+1]}
          }
        }
        if (!refs.includes(value)) refs.push(value)
      }
    }
  }
}
