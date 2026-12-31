// Rebuild with the committed supervised conversations and two fitted specialists.
// Always run via pworker. No legacy model, forecast or decision enters this fit.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import {loadFit,openReader} from '../scripts/circuit-runtime.mjs'
import {SOPWORLDS_ROOT,REPO_ROOT} from '../scripts/workspace-root.mjs'
import {readerInput,wordsOf} from '../src/vendor/nlu/reader-input.mjs'
import {source,saveFit} from './specialist-run.mjs'
import {loadExclusions,exclusionReason} from './circuit-hygiene.mjs'
import {mentionDecisions} from './mention-choices.mjs'
import {trainGrounding} from './relation-grounding.mjs'
import {frame, intentChoices, recallChoices, responseChoices} from '../src/vsa/dialogue-choices.mjs'
import {dialogueSession} from '../src/vsa/dialogue-session.mjs'
import {trainKnowledge} from './knowledge-choices.mjs'
import {loadHostedKnowledge} from './build-circuit-knowledge.mjs'
import {reservedForResponse,trainResponses} from './response.mjs'

const [name,...flags] = process.argv.slice(2)
const linkReferences = true
const trial = flags.includes('--trial')
const memory = source('vsaLLM','dialogue-v1')
const math = source('proceduralVSA','arithmetic-v1')
const logic = source('deductionVSA','relations-v1')
const knowledge = source('vsaLLM','knowledge-v1')
const catalog = {}
const kb = await loadHostedKnowledge(catalog)
const {reader,chunker,wasm} = await openReader()
const hygiene = loadExclusions()
const linked = JSON.parse(readFileSync(join(SOPWORLDS_ROOT,
  'sop-llm-dataset/datasets/common/simulation/batches/vsaLLM/vsaLLM/dialogue-v1/manifest.json'))).related
const provenance = {...memory.provenance,chunker,wasm,specialists:{},linkReferences,knowledge:knowledge.provenance,catalog}
function specialist(data,run) {
  const fit = loadFit(join(REPO_ROOT,'runs',run))
  const {model,batch,checks} = data.provenance
  assert.equal(fit.provenance.model,model)
  assert.equal(fit.provenance.batch,batch)
  assert.equal(fit.provenance.checks.sha256,checks.sha256)
  assert.equal(linked[model+'/'+batch].sha256,checks.sha256)
  provenance.specialists[model]={run,sha256:fit.sha256,source:data.provenance}
  return fit
}
const procedural = specialist(math,flags.find(f=>f.startsWith('--solve='))?.slice(8) ?? 'r28-procedural-1')
const deduction = specialist(logic,flags.find(f=>f.startsWith('--derive='))?.slice(9) ?? 'r28-deduction-1')
assert.equal(procedural.provenance.chunker,chunker)
assert.equal(procedural.provenance.wasm,wasm)
const actor = r => !reservedForResponse(r)
const support = trainKnowledge(knowledge.train.filter(actor),reader)
const policy = trainGrounding(logic.train.filter(actor),reader)
const {library,decisions,coverage} = policy
const counts = {binding:decisions.length,lookup:support.decisions.length,lookupCoverage:support.coverage,coverage,filteredVariants:0,identicalPrefix:0}
provenance.trainingCoverage = counts
const norm = s => s.toLowerCase().normalize('NFKC')
function* examples(split) {
  for (const r of logic[split]) yield {...r,action:'query',answer:r.verdict}
  for (const r of memory[split]) yield r
  for (const r of knowledge[split]) yield r
  for (const r of math[split]) {
    const whole = [{say:r.say}]
    yield {...r,action:'solve',answer:r.result,turns:whole}
    const turns = readerInput(r.say,{segments:true}).segments.map(({start,end})=>({say:r.say.slice(start,end).trim()}))
    if (turns.length < 2) continue
    if (exclusionReason({...r,turns},hygiene)) {
      if (split === 'train') counts.filteredVariants++
      continue
    }
    yield {...r,action:'solveHistory',answer:r.result,turns}
  }
}
const heldParents = new Set([logic,math,memory,knowledge].flatMap(d=>d.held.map(r=>r.group)))
const seen = new Set()
function supervise(slot,menu,targets) {
  assert(targets.length && targets.every(i=>i>=0 && i<menu.candidates.length),slot)
  counts[slot] = (counts[slot] ?? 0)+1
  return {alternatives:menu.alternatives,targets}
}
function* observations() {
  yield* decisions
  yield* support.decisions
  counts.linking = 0
  if (linkReferences) {
    for (const step of mentionDecisions(logic.train.filter(actor))) {
      counts.linking++
      yield step
    }
  }
  const cached = new Map()
  for (const row of examples('train')) {
    assert(!heldParents.has(row.group))
    if (!actor(row)) continue
    const history = [], prefix = []
    for (const [i,t] of row.turns.entries()) {
      // Read the current turn only. Cache syntax, never a policy prediction.
      if (!cached.has(t.say)) cached.set(t.say,frame(reader.read(t.say)))
      const current = cached.get(t.say)
      prefix.push(t.say)
      const final = i===row.turns.length-1
      const action = final ? row.action : row.action==='query' ? 'assert' : 'stop'
      const key = JSON.stringify([prefix,action])
      if (!final && (seen.has(key)||row.action==='lookup')) {
        counts.identicalPrefix++
        history.push({reading:current})
        continue
      }
      seen.add(key)
      const choices = intentChoices(history,current,{knowledge:true})
      yield supervise('intent',choices,[choices.candidates.indexOf(action)])
      if (action==='recall') {
        const tokens = wordsOf(row.answer).map(w=>norm(w.text))
        const starts = recallChoices(history,current)
        const matches = starts.candidates.flatMap((ref,k)=>{
          if (!ref) return []
          const read = history[ref.turn].reading
          if (ref.index+tokens.length>read.tokens.length) return []
          return norm(read.resolve(ref.index,ref.index+tokens.length-1))===tokens.join(' ')?[k]:[]
        })
        yield supervise('start',starts,matches)
        for (const k of matches) {
          const first = starts.candidates[k]
          const ends = recallChoices(history,current,first)
          yield supervise('end',ends,[tokens.length])
        }
      }
      history.push({reading:current})
    }
  }
}

const training = {get length(){return counts.linking+counts.binding+counts.lookup+counts.intent+counts.start+counts.end},
  [Symbol.iterator]:observations}
async function finish(conversation) {
  const lookupLibrary = support.library
  const rows = [...examples('train')].filter(reservedForResponse)
  const {response,summary} = await trainResponses(rows,{reader,conversation:{...conversation,lookupLibrary},deduction,procedural,linkReferences,kb},hygiene,exclusionReason)
  provenance.responseFit = summary
  return {lookupLibrary,response}
}
async function evaluate(conversation) {
  const groups = {}
  for (const row of examples('held')) {
    const session = dialogueSession({reader,conversation,deduction,procedural,linkReferences,kb})
    let last
    for (const t of row.turns) last = await session.turn(t.say)
    const action = last.trace.decisions[0].selected
    const group = groups[row.lookup?.field ?? row.action] ??= {total:0,declined:0,finalAction:0,empty:0,right:0,byAction:{}}
    group.total++
    group.byAction[action] = (group.byAction[action]??0)+1
    group.finalAction+=+(action===row.action)
    if (last.trace.response==='decline') group.declined++
    if (row.answer==null) group.right+=+(last.trace.response==='decline')
    else if (!last.reply) group.empty++
    else if (typeof row.answer==='number') {
      const error = Math.abs(Number(last.reply)-row.answer)
      group.right+=+(error<=Number.EPSILON*row.expression.flat(Infinity).length*Math.max(1,Math.abs(row.answer)))
    } else group.right+=+(norm(last.reply)===norm(wordsOf(row.answer).map(w=>w.text).join(' ')))
  }
  return {groups}
}
console.log(JSON.stringify({stage:'prepared',name,trial,coverage}))
await saveFit({name,trial,decisions:training,library,provenance,evaluate,finish})
