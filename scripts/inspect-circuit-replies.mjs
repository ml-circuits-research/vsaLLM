// Use the frozen scorer on previously saved answers. No inference, changed
// answers, score tuning or disclosure of individual cases.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {createHash} from 'node:crypto'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'
const folder=join(SOPWORLDS_ROOT,'nlu-demo/benchmarks/webmeet/cases/vsallm-dev')
const scorer=join(folder,'score-vsallm-dev.mjs')
const {scoreSingleCase}=await import(pathToFileURL(scorer))
const data=readFileSync(join(folder,'conversations.jsonl'))
const rows=data.toString().trim().split('\n').map(line=>JSON.parse(line))
const sha=b=>createHash('sha256').update(b).digest('hex')
const outcomes=['right','wrong','no_answer','empty']
function inspect(report) {
  assert.equal(report.casesSha256,sha(data))
  assert.equal(report.scorerSha256,sha(readFileSync(scorer)))
  assert.equal(rows.length,report.predictions.length)
  const stats={}
  const grades=rows.map((row,i)=>{
    const pred=report.predictions[i]
    assert.equal(pred.id,row.id)
    const grade=scoreSingleCase(row,pred)
    const t=pred.steps.at(-1)?.trace
    const visible=pred.firstErrorStage?[]:t.parts?.filter(p=>p.reply).map(p=>p.trace)??(pred.reply?[t]:[])
    const type=visible.length>1?'multiple':!visible.length?'silent':
      visible[0].response==='decline'?'decline':'single'
    for (const group of ['all',row.kind]) {
      const bucket=stats[group]??={}
      for (const label of ['total',type]) {
        const bin=bucket[label]??={right:0,wrong:0,no_answer:0,empty:0}
        bin[grade]++
      }
    }
    return grade
  })
  for (const [key,bucket] of Object.entries(stats)) {
    const official=key==='all'?report.overall:report.byKind[key]
    for (const k of outcomes) assert.equal(official[k],bucket.total[k])
    const {right,wrong}=bucket.total
    bucket.rightAmongGraded=right+wrong ? right/(right+wrong) : null
  }
  return {grades,stats}
}
const files=process.argv.slice(2)
assert.equal(files.length,2)
const [a,b]=files.map(path=>inspect(JSON.parse(readFileSync(path))))
const changes={}
for (const group of Object.keys(a.stats)) {
  const selection=rows.map((r,i)=>i).filter(i=>group==='all'||rows[i].kind===group)
  const gained=selection.filter(i=>a.grades[i]!=='right'&&b.grades[i]==='right').length
  const lost=selection.filter(i=>a.grades[i]==='right'&&b.grades[i]!=='right').length
  changes[group]={gained,lost,before:a.stats[group],after:b.stats[group]}
}
console.log(JSON.stringify(changes,null,2))
