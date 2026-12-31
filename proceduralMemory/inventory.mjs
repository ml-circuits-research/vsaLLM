// Read-only inventory. Never imported by a model. Do not confuse eligible
// programs, actual executions and the correctness of a final conversation.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join,resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {loadFit} from '../scripts/fit-assets.mjs'
import {REPO_ROOT} from '../scripts/workspace-root.mjs'

export function inventory(sources,report) {
  const byId=new Map()
  const totals={}
  for (const [family,{library,sha256}] of Object.entries(sources)) {
    const rows=totals[family]={sha256,available:library.length,executed:0,distinctExecuted:0}
    for (const p of library) {
      assert(p.id && !byId.has(p.id),'Missing or duplicate procedure')
      byId.set(p.id,{rows,support:p.support,executions:0,family})
    }
  }
  function count(id) {
    const item=byId.get(id)
    assert(item,'Unrecognized procedure in trace')
    if (!item.executions++) item.rows.distinctExecuted++
    item.rows.executed++
  }
  for (const session of report?.predictions??[]) for (const step of session.steps) {
    for (const {trace} of step.trace.parts??[step]) {
      for (const result of trace.derivation?.derived??[]) count(result.id)
      const method=trace.solution
      if (!method) continue
      if (method.calls) {
        for (const call of method.calls) if (call.result!=null) count(call.id)
      } else if (method.status==='returned') count(method.id)
    }
  }
  return {totals,available:byId.size,distinctExecuted:[...byId.values()].filter(r=>r.executions).length,
    programs:[...byId].map(([id,{family,support,executions}])=>({id,family,support,executions}))}
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href===import.meta.url) {
  const [, ,run, traceFile]=process.argv
  const actor=loadFit(resolve(run))
  const p=actor.provenance
  assert.equal(p.model,'vsaLLM')
  const report=traceFile ? JSON.parse(readFileSync(traceFile)) : null
  const sources={}
  for (const [kind,ref] of Object.entries({...p.specialists,collections:p.collections})) {
    const fit=loadFit(join(REPO_ROOT,'runs',ref.run))
    assert.equal(fit.sha256,ref.sha256)
    sources[kind]=fit
  }
  for (const session of report?.predictions??[]) for (const step of session.steps) {
    for (const {trace} of step.trace.parts??[step]) {
      assert.equal(trace.identity.vsaLLM,actor.sha256)
      for (const [kind,fit] of Object.entries(sources)) assert.equal(trace.identity[kind],fit.sha256)
    }
  }
  console.log(JSON.stringify({model:actor.sha256,sessions:report?.predictions.length??null,
    ...inventory(sources,report)},null,2))
}
