// The response head observes only actual offers from the actor, never a
// teacher-selected reference or an expected answer. Its weights are trained
// on a separate parent partition of the dialogue training conversations.
import {responseChoices} from './dialogue-choices.mjs'

function certainty(step) {
  if (!step?.scores?.length || step.best==null) return 'absent'
  const s = step.scores
  // Quantize the model's own smooth log-odds, without a decision threshold.
  if (s.length<2) return 'unique'
  let rival = 0
  for (const [i,logit] of s.entries()) if (i!==step.best) rival+=Math.exp(logit-s[step.best])
  return Math.round(-Math.log(Math.max(Number.MIN_VALUE,rival)))
}

export function offerChoices(action,evidence,trace) {
  const base = responseChoices(action,evidence)
  const options = base.candidates.filter(o=>o!=='unknown'||evidence.query||evidence.observation!=null)
  options.push('decline')
  const cues = ['action='+action,'count='+trace.decisions.length,
    'available='+(evidence.value!=null),'goal='+trace.goal?.amounts?.length,
    'support='+trace.lookup?.status,'field='+trace.lookup?.lookup?.field,
    'calls='+trace.solution?.calls?.length,'outcome='+trace.solution?.status]
  function add(role,x) {
    cues.push(role+'='+certainty(x),action+'/'+role+'='+certainty(x))
  }
  for (const decision of trace.decisions) add(decision.slot,decision)
  for (const d of trace.lookup?.decisions ?? []) add('lookup/'+d.slot,d)
  for (const d of trace.grounding?.trace ?? []) add('ground/'+d.slot,d)
  for (const d of trace.solution?.trace ?? []) add('solution/'+d.decision,d)
  if (trace.recall) {
    const {length,age,inside,shape,atBoundary}=trace.recall
    cues.push('span='+length,'age='+age,'inside='+inside,'shape='+shape,'boundary='+atBoundary)
    if (trace.recall.versions!=null) {
      const {support,versions} = trace.recall
      cues.push('versioned='+(versions>0),'supported='+support?.active,'linked='+support?.slot)
    }
  }
  // Preserve the typed relational match features for every candidate,
  // including declining. The response model must learn whether they suffice.
  const features = [...new Set([...base.alternatives[0].map(([,k])=>k),...cues])]
  return {candidates:options,alternatives:options.map(c=>features.map(k=>['offer/'+c,k]))}
}
