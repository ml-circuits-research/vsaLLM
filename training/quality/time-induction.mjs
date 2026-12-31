// Train-only profiling of induction, candidate creation and controlled
// generation. Stages are timed separately. No trial weights are read.
import {performance} from 'node:perf_hooks'
import {source} from '../specialist-run.mjs'
import {compositionLibrary, compositionDecisions} from '../proceduralVSA/composition.mjs'
import {induceDeductions} from '../induction/deductions.mjs'
import {consequenceChoices} from '../../src/models/deductionVSA/derive.mjs'
import {induceCollections} from '../induction/collections.mjs'
import {goalView} from '../../src/reading/quantities.mjs'
import {buildContrasts} from '../data/build-graph-contrasts.mjs'
import {loadExclusions} from './circuit-hygiene.mjs'
import {openReader} from '../../scripts/fit-assets.mjs'

const start=performance.now()
const train=(batch,model='proceduralVSA')=>source(model,batch).train
const arithmetic=[...train('arithmetic-v1'),...train('compositions-v1')]
const relations=train('relations-v1','deductionVSA'), graphs=train('graphs-v1')
const {reader}=await openReader()
const guard=loadExclusions()
const setupMs=performance.now()-start
const times=[]
function measure(stage,rows,run) {
  const begin=performance.now()
  const value=run()
  const ms=performance.now()-begin
  const n=rows ?? value.rows.length
  times.push({stage,rows:n,ms,msPerRow:ms/n,outputs:Array.isArray(value)?value.length:value.rows?.length??value})
  return value
}
const formulas=measure('arithmetic induction',arithmetic.length,()=>compositionLibrary(arithmetic))
measure('arithmetic syntax and action supervision',arithmetic.length,()=>{
  let count=0
  for (const row of arithmetic) {
    const view=goalView(reader.read(row.say))
    for (const _ of compositionDecisions(formulas,row,view)) count++
  }
  return count
})
const derivations=measure('deduction induction',relations.length,()=>induceDeductions(relations))
measure('deduction proposals',relations.length,()=>relations.reduce((n,r)=>n+consequenceChoices(derivations,r.premises).length,0))
measure('collection induction',graphs.length,()=>induceCollections(graphs))
const {diversity}=measure('generate and verify controlled variations',null,()=>buildContrasts(graphs,guard))
console.log(JSON.stringify({setupMs,times,generated:[diversity.train.rows,diversity.held.rows]}))
