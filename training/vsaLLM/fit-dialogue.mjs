// Rebuild with the committed supervised conversations and two fitted specialists.
// Always run via pworker. No legacy model, forecast or decision enters this fit.
import assert from 'node:assert/strict'
import {join} from 'node:path'
import {readFileSync} from 'node:fs'
import {loadFit, openReader} from '../../scripts/fit-assets.mjs'
import {SOPWORLDS_ROOT, REPO_ROOT} from '../../scripts/workspace-root.mjs'
import {readerInput, wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {source, saveFit} from '../specialist-run.mjs'
import {loadExclusions, exclusionReason} from '../quality/circuit-hygiene.mjs'
import {mentionDecisions} from './mention-choices.mjs'
import {trainGrounding} from './relation-grounding.mjs'
import {frame, intentChoices, recallChoices, responseChoices} from '../../src/models/vsaLLM/choices.mjs'
import {dialogueSession} from '../../src/models/vsaLLM/session.mjs'
import {learnProjections} from '../induction/projections.mjs'
import {trainKnowledge} from './knowledge-choices.mjs'
import {loadHostedKnowledge} from '../../scripts/load-catalog.mjs'
import {reservedForResponse, trainResponses} from './response.mjs'
import {attachUpdates, trainRecall} from './versioned-recall.mjs'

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
const updateRun = flags.find(f=>f.startsWith('--updates='))?.slice(10)
const updateHead = updateRun && attachUpdates(updateRun,memory,provenance)
function specialist(data,run) {
  assert(run, 'Specify --derive and --solve explicitly')
  const fit = loadFit(join(REPO_ROOT,'runs',run))
  const {model,batch,checks} = data.provenance
  assert.equal(fit.provenance.model,model)
  assert.equal(fit.provenance.batch,batch)
  assert.equal(fit.provenance.checks.sha256,checks.sha256)
  assert.equal(linked[model+'/'+batch].sha256,checks.sha256)
  provenance.specialists[model]={run,sha256:fit.sha256,source:data.provenance}
  return fit
}
const procedural = specialist(math,flags.find(f=>f.startsWith('--solve='))?.slice(8))
const deduction = specialist(logic,flags.find(f=>f.startsWith('--derive='))?.slice(9))
assert.equal(procedural.provenance.chunker,chunker)
assert.equal(procedural.provenance.wasm,wasm)
const actor = r => !reservedForResponse(r)
const lookupTraining=knowledge.train.filter(actor)
const projection=await learnProjections(lookupTraining,kb)
provenance.projection=projection.coverage
const support = trainKnowledge(lookupTraining,reader,projection.bindings)
const collectionRun = flags.find(f=>f.startsWith('--collections='))?.slice(14)
const graphs = collectionRun && source('proceduralVSA','graphs-v1')
if (graphs) {
  const head = loadFit(join(REPO_ROOT,'runs',collectionRun))
  assert.equal(head.provenance.model,'proceduralVSA')
  assert.equal(head.provenance.mode,'collections')
  assert.equal(head.provenance.checks.sha256,graphs.provenance.checks.sha256)
  procedural.collectionHead=head
  provenance.collections={run:collectionRun,sha256:head.sha256,source:graphs.provenance}
}
function* relationRows(split) {
  for (const r of logic[split]) yield {...r,action:'query',answer:r.verdict}
  for (const r of graphs?.[split]??[]) yield {...r,action:'solveRelation',mode:'solveRelation',
    premises:r.edges,conclusion:r.goal}
}
const relationTrain = [...relationRows('train')].filter(actor)
const policy = trainGrounding(relationTrain,reader)
const {library,decisions,coverage} = policy
const counts = {binding:decisions.length,lookup:support.decisions.length,lookupCoverage:support.coverage,coverage,filteredVariants:0,identicalPrefix:0}
provenance.trainingCoverage = counts
const norm = s => s.toLowerCase().normalize('NFKC')
function* examples(split) {
  yield* relationRows(split)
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
const heldParents = new Set([logic,math,memory,knowledge,graphs].filter(Boolean).flatMap(d=>d.held.map(r=>r.group)))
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
    for (const step of mentionDecisions(relationTrain)) {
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
      const labeled = row.updates?.some(u=>u.turn===i)
      const assertion = row.edges?.some(e=>e.turn===i) || (!final && row.action==='query')
      const action = assertion ? 'assert' : final ? row.action : labeled ? 'update' : 'stop'
      const key = JSON.stringify([prefix,action])
      if (!final && (seen.has(key)||row.action==='lookup'||(row.updates && !labeled)||(row.edges && !assertion))) {
        counts.identicalPrefix++
        history.push({reading:current})
        continue
      }
      seen.add(key)
      if (labeled) counts.updates=(counts.updates??0)+1
      const options = {knowledge:true,updates:!!updateHead,collections:!!graphs}
      const choices = intentChoices(history,current,options)
      yield supervise('intent',choices,[choices.candidates.indexOf(action)])
      if (graphs && (assertion || labeled)) {
        const next = intentChoices(history,current,{...options,completed:[action]})
        const expected = final ? row.action : 'stop'
        if (final) counts.multiple=(counts.multiple??0)+1
        yield supervise('continuation',next,[next.candidates.indexOf(expected)])
      }
      if (action==='recall' && !updateHead) {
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

const training = {get length(){return counts.linking+counts.binding+counts.lookup+counts.intent+(counts.start??0)+(counts.end??0)+(counts.continuation??0)},
  [Symbol.iterator]:observations}
async function finish(conversation) {
  const heads = {lookupLibrary:support.library}
  if (graphs) heads.continueAfterWrite=true
  const settings = {reader,deduction,procedural,linkReferences,kb}
  if (updateHead) {
    heads.updateHead=updateHead
    const trained=await trainRecall(memory.train.filter(actor),{...settings,conversation:{...conversation,...heads}})
    heads.recallHead=trained.recallHead
    provenance.recallFit=trained.summary
  }
  const rows = [...examples('train')].filter(reservedForResponse)
  const {response,summary} = await trainResponses(rows,{...settings,conversation:{...conversation,...heads}},hygiene,exclusionReason)
  provenance.responseFit = summary
  return {...heads,response}
}
async function evaluate(conversation) {
  const groups = {}
  const changes = {aligned:0,labeledTurns:0,authorized:0,labels:0,roleAndSpan:0,
    priorLinks:0,bothVersions:0,unlabeledWrites:0,invalid:0,finalSupported:0,answerWithSupport:0,
    linkedActive:0,linkedSuperseded:0}
  for (const row of examples('held')) {
    const session = dialogueSession({reader,conversation,deduction,procedural,linkReferences,kb})
    let last
    const values=[]
    if (row.updates) changes.aligned++
    for (const [turn,t] of row.turns.entries()) {
      last = await session.turn(t.say)
      const u=last.trace.update
      const labels=row.updates?.filter(a=>a.turn===turn)??[]
      if (labels.length) {
        changes.labeledTurns++
        changes.authorized+=+!!u
      }
      if (u && !u.commit.accepted) changes.invalid++
      const added=u?.commit.accepted?u.proposals:[]
      if (!labels.length) changes.unlabeledWrites+=added.length
      const spans=wordsOf(t.say)
      for (const a of labels) {
        changes.labels++
        const p=added.find(x=>x.service===a.service && x.slot===a.slot &&
          spans[x.first].start===a.start && spans[x.last].end===a.exclusiveEnd)
        changes.roleAndSpan+=+!!p
        if (a.previous) {
          changes.priorLinks++
          const prior=p?.previous==null?null:values[p.previous]
          if (prior?.turn===a.previous.turn && prior.start===a.previous.start &&
              prior.exclusiveEnd===a.previous.exclusiveEnd) changes.bothVersions++
        }
      }
      for (const p of added) values.push({turn,start:spans[p.first].start,exclusiveEnd:spans[p.last].end})
    }
    const link=last.trace.recall?.support
    if (link) changes[link.active?'linkedActive':'linkedSuperseded']++
    if (row.support) {
      changes.finalSupported++
      if (last.trace.response==='answer' && link?.active && link.slot===row.target.slot &&
          link.service===row.target.service && values[link.version-1]?.turn===row.support.turn &&
          values[link.version-1]?.start===row.support.start &&
          values[link.version-1]?.exclusiveEnd===row.support.exclusiveEnd) changes.answerWithSupport++
    }
    const action = last.trace.finalAction??last.trace.decisions[0].selected
    const group = groups[row.lookup?.field ?? row.action] ??= {total:0,declined:0,finalAction:0,empty:0,right:0,byAction:{}}
    group.total++
    group.byAction[action] = (group.byAction[action]??0)+1
    group.finalAction+=+(action===row.action)
    if (last.trace.response==='decline') group.declined++
    if (row.answer==null) group.right+=+(last.trace.response==='decline')
    else if (!last.reply) group.empty++
    else if (row.edges) group.right+=+(String(row.answer)===last.reply)
    else if (typeof row.answer==='number') {
      const error = Math.abs(Number(last.reply)-row.answer)
      group.right+=+(error<=Number.EPSILON*row.expression.flat(Infinity).length*Math.max(1,Math.abs(row.answer)))
    } else group.right+=+(norm(last.reply)===norm(wordsOf(row.answer).map(w=>w.text).join(' ')))
  }
  return updateHead ? {groups,changes} : {groups}
}
console.log(JSON.stringify({stage:'prepared',name,trial,coverage}))
await saveFit({name,trial,decisions:training,library,provenance,evaluate,finish})
