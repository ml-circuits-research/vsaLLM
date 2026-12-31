// Train reference selection on the updates that the actor actually chose.
// Source annotations can supervise an action or a pointer, never runtime state.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {join} from 'node:path'
import {REPO_ROOT} from '../../scripts/workspace-root.mjs'
import {loadFit, digest} from '../../scripts/fit-assets.mjs'
import {frame, recallChoices} from '../../src/models/vsaLLM/choices.mjs'
import {applyUpdates} from '../../src/models/vsaLLM/update-choices.mjs'
import {dialogueSession} from '../../src/models/vsaLLM/session.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {fitChoices} from '../fit-choice-memory.mjs'
import {source} from '../specialist-run.mjs'

export function attachUpdates(run,memory,provenance) {
  const data = source('vsaLLM','updates-v1')
  const head = loadFit(join(REPO_ROOT,'runs',run))
  const p = head.provenance
  for (const field of ['model','batch']) assert.equal(p[field],data.provenance[field])
  for (const field of ['chunker','wasm']) assert.equal(p[field],provenance[field])
  assert.equal(p.head,'updates')
  assert.equal(p.checks.sha256,data.provenance.checks.sha256)
  const known = new Set([...data.train,...data.held].map(r=>r.group))
  const raw = execFileSync('python3',['-B',join(REPO_ROOT,'training/data/align-circuit-slots.py')],
    {maxBuffer: 16*1024*1024})
  const aligned = new Map(raw.toString().trim().split('\n').map(line=>JSON.parse(line)).map(r=>[r.id,r]))
  const counts = {}
  for (const split of ['train','held']) {
    counts[split]={aligned:0,linked:0}
    for (const r of memory[split]) {
      assert(!known.has(r.group))
      const match = aligned.get(r.id)
      if (!match) continue
      assert.deepEqual(match.turns,r.turns)
      for (const key of ['group','answer','split']) assert.equal(match[key],r[key])
      Object.assign(r,{updates:match.updates,support:match.support,target:match.target})
      aligned.delete(r.id)
      counts[split].aligned++
      counts[split].linked+=+(match.support!=null)
    }
  }
  assert.equal(aligned.size,0)
  provenance.updates={run,sha256:head.sha256,alignment:digest(raw),counts,source:data.provenance}
  return {library:head.library,model:{...head.model,weights:Array.from(head.model.weights)}}
}

const norm = s=>s.toLowerCase().normalize('NFKC')
export function referenceExamples(row,history,current,state) {
  const target = wordsOf(row.answer).map(w=>norm(w.text))
  const starts = recallChoices(history,current,null,state)
  const support = row.support
  const positions = support && wordsOf(row.turns[support.turn].say)
  const matches = starts.candidates.flatMap((ref,k)=>{
    if (!ref) return []
    const read = history[ref.turn].reading
    const end = ref.index+target.length-1
    if (end>=read.tokens.length) return []
    if (support && (ref.turn!==support.turn || positions[ref.index]?.start!==support.start ||
        positions[end]?.end!==support.exclusiveEnd)) return []
    return norm(read.resolve(ref.index,end))===target.join(' ')?[k]:[]
  })
  if (!matches.length) return []
  return [{alternatives:starts.alternatives,targets:matches},...matches.map(k=>{
    const first = starts.candidates[k]
    const ends = recallChoices(history,current,first,state)
    return {alternatives:ends.alternatives,targets:[target.length]}
  })]
}

export async function trainRecall(rows,settings) {
  const training = []
  const counts = {rows:0,unbound:0,withVersions:0,changed:0}
  for (const row of rows) {
    assert.equal(row.split,'train')
    assert.equal(row.action,'recall')
    const history=[], state=[]
    const session = dialogueSession(settings)
    for (const [turn,t] of row.turns.slice(0,-1).entries()) {
      const {trace} = await session.turn(t.say)
      const reading=frame(settings.reader.read(t.say))
      const u=trace.update
      if (u) assert.deepEqual(applyUpdates(state,turn,reading,settings.conversation.updateHead.library,u),u.commit)
      history.push({reading})
    }
    const query=frame(settings.reader.read(row.turns.at(-1).say))
    const samples=referenceExamples(row,history,query,state)
    counts.rows++
    counts.withVersions+=+(state.length>0)
    counts.changed+=+state.some(s=>!s.active)
    if (!samples.length) counts.unbound++
    training.push(...samples)
  }
  const {model,settings:options,steps,history} = fitChoices(training)
  return {recallHead:{...model,weights:Array.from(model.weights)},summary:{counts,options,steps,history}}
}
