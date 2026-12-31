// No raw language, supervision or case identifiers outside the reader.
// All content decisions on this path belong to one of the three fitted models.
import {lookup} from './knowledge-choices.mjs'
import {offerChoices} from './response.mjs'
import {shapeOf} from '../../vendor/nlu/chunker.mjs'
import {solveComposed} from '../proceduralVSA/composition.mjs'
import {solveCollection} from '../proceduralVSA/collection-choices.mjs'
import {frame, intentChoices, recallChoices, responseChoices} from './choices.mjs'
import {linkMentions} from './mention-choices.mjs'
import {ground} from './relation-grounding.mjs'
import {choose} from '../common/choice-memory.mjs'
import {applyUpdates, updateProposals} from './update-choices.mjs'
import {derive} from '../deductionVSA/derive.mjs'
import {goalView} from '../../reading/quantities.mjs'
import {solveArithmetic} from '../proceduralVSA/arithmetic.mjs'

export function solveGoal(procedural, goal) {
  return procedural.provenance.mode === 'composition' ?
    solveComposed(procedural,goal) : solveArithmetic(procedural,goal)
}

export function composeGoal(readings) {
  const chunks = [], words = []
  for (const {chunks:parts,words:terms} of readings) {
    const shift = words.length
    for (const c of parts) chunks.push({...c,first:c.first+shift,last:c.last+shift})
    words.push(...terms)
  }
  return goalView({words,chunks})
}

function decide(model,trace,slot,menu) {
  const choice = choose(model,menu.alternatives)
  const selected = menu.candidates[choice.best]
  trace.push({origin:'vsaLLM',slot,candidates:menu.candidates,...choice,selected})
  return selected
}

export function dialogueSession({reader,conversation,deduction,procedural,identity,linkReferences=false,kb,observeOffer}) {
  const history = [], sessionState = {facts:[],consequences:[],values:[]}
  const {model,library} = conversation
  return {
    async turn(text) {
      const current = frame(reader.read(text))
      const trace = {identity,decisions:[],turn:history.length}
      const completed = []
      const next = () => decide(model,trace.decisions,'action',intentChoices(history,current,
        {knowledge:!!conversation.lookupLibrary,updates:!!conversation.updateHead,
          collections:!!procedural?.collectionHead,completed}))
      let action = next()
      const evidence = {}
      function bindRelation(mode) {
        const parsed = ground(model,library,current,mode)
        trace.grounding = {origin:'vsaLLM',...parsed}
        const links = linkReferences ? linkMentions(model,sessionState.facts,parsed.facts) : parsed
        if (linkReferences) trace.references = links.trace
        return links.facts
      }
      while (action==='update' || action==='assert') {
        if (action==='update') {
          const head = conversation.updateHead
          const output = updateProposals(head.model,head.library,current,sessionState.values)
          const commit = applyUpdates(sessionState.values,history.length,current,head.library,output)
          trace.update = {...output,commit}
        } else {
          const facts = bindRelation(action)
          if (facts.length) {
            const before = sessionState.facts.length
            for (const fact of facts) sessionState.facts.push({...fact,version:sessionState.facts.length+1,
              scope:'session',turn:history.length})
            trace.appended = [before,sessionState.facts.length]
            if (deduction) {
              const result = derive(deduction,sessionState.facts)
              sessionState.consequences = result.derived
              trace.derivation = {origin:'deductionVSA',...result}
            }
          }
        }
        if (!conversation.continueAfterWrite) break
        completed.push(action)
        action = next()
      }
      if (conversation.continueAfterWrite) trace.finalAction=action
      if (action === 'recall') {
        const selector = conversation.recallHead ?? model
        const state = sessionState.values
        const first = decide(selector,trace.decisions,'start',recallChoices(history,current,null,state))
        const last = first && decide(selector,trace.decisions,'end',recallChoices(history,current,first,state))
        if (last) {
          const reading = history[first.turn].reading
          evidence.value = reading.resolve(first.index,last.index)
          trace.recall = {turn:first.turn,age:history.length-first.turn,length:last.index-first.index+1,
            inside:current.tokens.includes(reading.tokens[first.index]),
            shape:shapeOf(evidence.value),atBoundary:last.index===reading.slots[first.index]?.last}
          if (conversation.updateHead) {
            const link = state.find(s=>s.turn===first.turn && s.first===first.index && s.last===last.index)
            trace.recall.versions=state.length
            if (link) trace.recall.support = {version:link.version,active:link.active,
              service:link.service,slot:link.slot,previous:link.previous}
          }
        }
      }
      if (action==='lookup') {
        const found = await lookup(model,conversation.lookupLibrary,{...current,previous:history.at(-1)?.reading},kb)
        evidence.value = found.value
        trace.lookup = found.trace
      }
      if (action === 'solve' || action === 'solveHistory') {
        const readings = action === 'solve' ? [current] : [...history.map(t=>t.reading),current]
        const goal = composeGoal(readings)
        const result = solveGoal(procedural,goal)
        trace.goal = {origin:'vsaLLM',scope:action,amounts:goal.amounts}
        trace.solution = {origin:'proceduralVSA',...result}
        evidence.value = result.result
      }
      if (action === 'query' || action==='solveRelation') {
        if (trace.grounding) trace.assertion={grounding:trace.grounding,references:trace.references}
        const [goal] = bindRelation(action)
        if (action==='solveRelation') {
          trace.goal = {origin:'vsaLLM',scope:action,relation:goal}
          if (goal) {
            const result = solveCollection(procedural.collectionHead,sessionState.facts,goal)
            trace.solution = {origin:'proceduralVSA',...result}
            if (typeof result.result === 'number') evidence.value = result.result
            else if (result.result != null) evidence.observation = result.result
          }
        } else {
          evidence.query = goal
          evidence.facts = sessionState.facts
          evidence.derived = sessionState.consequences.map(d=>d.result)
        }
      }
      const menu = conversation.response || observeOffer ?
        offerChoices(action,evidence,trace) : responseChoices(action,evidence)
      if (observeOffer) observeOffer({menu,action,evidence,trace})
      const response = action === 'stop' ? action :
        decide(conversation.response ?? model,trace.decisions,'finish',menu)
      // Terminal actions end this exchange. No repair, second attempt or
      // unselected reply is substituted when a requested value is missing.
      const reply = response === 'stop' ? '' : response === 'decline' ? "I don't know." : response === 'answer'  ? String(evidence.value) : response
      trace.response = response
      history.push({reading:current,reply})
      return {reply,trace}
    }
  }
}
