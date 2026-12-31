// Isolated parameter-head calibration. Which turns contain updates is GIVEN.
// This never counts as a complete dialogue rollout, and missing labels on a
// turn are not supervised negatives. All earlier states are predicted.
import {source, saveFit} from '../specialist-run.mjs'
import {openReader} from '../../scripts/fit-assets.mjs'
import {frame} from '../../src/models/vsaLLM/choices.mjs'
import {updateProposals} from '../../src/models/vsaLLM/update-choices.mjs'
import {induceSlots, updateDecisions} from './update-choices.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'

const [name,...flags] = process.argv.slice(2)
const {train,held,provenance} = source('vsaLLM','updates-v1')
const {reader,wasm,chunker} = await openReader()
const library = induceSlots(train)
Object.assign(provenance,{head:'updates',wasm,chunker})
const trial = flags.includes('--trial')
const decisions = {length:0,*[Symbol.iterator]() {
  for (const row of train) {
    for (const d of updateDecisions(library,row,reader)) {
      this.length++
      yield d
      if (trial && this.length===30) return
    }
  }
}}
const text = v=>wordsOf(v).map(t=>t.text).join(' ')
const role = u=>JSON.stringify([u.service,u.slot])
function evaluate({model}) {
  const m = {givenLabeledTurns:0,exactTurns:0,conversations:held.length,exactConversations:0,
    expected:0,proposed:0,visibleAsTokens:0,span:0,roleAndSpan:0,replacements:0,
    replacementAndValue:0,extraOrMismatched:0,stops:{}}
  for (const row of held) {
    const state=[]
    let full = true
    for (const [turn,labels] of Object.entries(Object.groupBy(row.updates,u=>u.turn))) {
      const {say} = row.turns[turn]
      const {proposals,trace} = updateProposals(model,library,frame(reader.read(say)),state)
      const spans = wordsOf(say)
      m.givenLabeledTurns++
      m.expected+=labels.length
      m.proposed+=proposals.length
      m.stops[trace.reason]=(m.stops[trace.reason]??0)+1
      let matches = 0
      for (const item of labels) {
        const first=spans.findIndex(w=>w.start===item.start)
        const last=spans.findIndex(w=>w.end===item.exclusiveEnd)
        m.visibleAsTokens+=+(first>=0 && last>=first)
        const same=proposals.filter(p=>p.first===first && p.last===last)
        m.span+=+!!same.length
        const p = same.find(p=>role(p)===role(item))
        m.roleAndSpan+=+!!p
        if(item.previous) {
          m.replacements++
          const prior = p?.previous==null ? null : state[p.previous]
          if (prior && prior.turn===item.previous.turn && prior.value===text(item.previous.value)) {
            m.replacementAndValue++
            matches++
          }
        } else if (p && p.previous==null) matches++
      }
      const ok=matches===labels.length && matches===proposals.length
      full = full && ok
      m.extraOrMismatched+=proposals.length-matches
      m.exactTurns+=+ok
      for (const p of proposals) {
        if (p.previous!==null) state[p.previous].active=false
        state.push({...p,active:true,turn:Number(turn)})
      }
    }
    m.exactConversations+=+full
  }
  return m
}
await saveFit({name,trial,decisions,library,provenance,evaluate})
