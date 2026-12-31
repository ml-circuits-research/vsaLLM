// Offline diagnostics only. A withheld span is not a prediction of the
// complete model. The unchanged scorer judges both, in separate buckets.
import assert from 'node:assert/strict'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {readFileSync} from 'node:fs'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'
import {readerInput} from '../src/vendor/nlu/reader-input.mjs'
import {digest} from './circuit-runtime.mjs'

export function offeredRecall(pred,turns) {
  const trace = pred.steps.at(-1)?.trace
  if (trace?.decisions[0].selected!=='recall') return undefined
  const start = trace.decisions.find(d=>d.slot==='start')?.selected
  const end = trace.decisions.find(d=>d.slot==='end')?.selected
  if (!start || !end) return null
  assert(start.turn===end.turn && start.turn>=0 && start.turn<turns.length-1)
  const {words} = readerInput(turns[start.turn])
  assert(start.index>=0 && end.index>=start.index && end.index<words.length)
  return words.slice(start.index,end.index+1).join(' ')
}

async function main(path) {
  const folder=join(SOPWORLDS_ROOT,'nlu-demo/benchmarks/webmeet/cases/vsallm-dev')
  const scorer=join(folder,'score-vsallm-dev.mjs')
  const bytes=readFileSync(join(folder,'conversations.jsonl'))
  const report=JSON.parse(readFileSync(path))
  assert.equal(digest(bytes),report.casesSha256)
  assert.equal(digest(readFileSync(scorer)),report.scorerSha256)
  const {scoreSingleCase}=await import(pathToFileURL(scorer))
  const cases=new Map(bytes.toString().trim().split('\n').map(line=>{
    const c=JSON.parse(line)
    return [c.id,c]
  }))
  assert.equal(report.predictions.length,cases.size)
  const groups={}
  for (const p of report.predictions) {
    const c=cases.get(p.id)
    assert(c)
    cases.delete(p.id)
    const value=offeredRecall(p,c.turns)
    if (value===undefined) continue
    const d=groups[c.kind]??={total:0,unbound:0,answered:0,declined:0,
      correctSpanWithheld:0,wrongSpanWithheld:0,otherSpanWithheld:0,correctDecline:0}
    d.total++
    if (value===null) d.unbound++
    if (p.steps.at(-1).trace.response==='answer') {
      assert.equal(p.reply,value)
      d.answered++
    }
    if (p.steps.at(-1).trace.response!=='decline') continue
    d.declined++
    if (scoreSingleCase(c,p)==='right') d.correctDecline++
    if (value==null) continue
    const diagnostic=scoreSingleCase(c,{reply:value})
    if (diagnostic==='right') d.correctSpanWithheld++
    else if (diagnostic==='wrong') d.wrongSpanWithheld++
    else d.otherSpanWithheld++
  }
  console.log(JSON.stringify(groups))
}
if(process.argv[1] && pathToFileURL(resolve(process.argv[1])).href===import.meta.url) await main(process.argv[2])
