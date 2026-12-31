// Compare the same learned composition process with and without additional
// multi-step supervision. Neither partition supplies text to inference early.
import assert from 'node:assert/strict'
import {source, saveFit} from '../specialist-run.mjs'
import {openReader} from '../../scripts/fit-assets.mjs'
import {compositionLibrary, compositionDecisions} from './composition.mjs'
import {solveComposed} from '../../src/models/proceduralVSA/composition.mjs'
import {arithmeticTarget} from '../induction/arithmetic.mjs'
import {goalView} from '../../src/reading/quantities.mjs'

const [name,...flags] = process.argv.slice(2)
const initial = source('proceduralVSA','arithmetic-v1')
const extension = source('proceduralVSA','compositions-v1')
const {reader,chunker,wasm} = await openReader()
const add = flags.includes('--extended')
const train = add ? [...initial.train,...extension.train] : initial.train
const held = new Set([...initial.held,...extension.held].map(r=>r.group))
assert(!train.some(r=>held.has(r.group)))
const library = compositionLibrary(train)
const shapes = new Set(train.map(r=>arithmeticTarget(r.expression).id))
const provenance = {...initial.provenance,chunker,wasm,mode:'composition',
  extension:extension.provenance,useExtension:add,shapes:shapes.size,groups:new Set(train.map(r=>r.group)).size}
const decisions = {length:0, *[Symbol.iterator]() {
  for (const row of train) {
    const view = goalView(reader.read(row.say))
    for (const step of compositionDecisions(library,row,view)) {
      this.length++
      yield step
    }
  }
}}
function evaluate(policy) {
  const metrics = {}
  for (const data of [initial,extension]) {
    const groups = metrics[data.provenance.batch] = {}
    for (const row of data.held) {
      const view = goalView(reader.read(row.say))
      const out = solveComposed(policy,view)
      const target = arithmeticTarget(row.expression)
      const shape = out.id === target.id
      const exact = shape && target.values.every((value,i)=>out.values[i]===value)
      const right = out.result!=null && Math.abs(out.result-row.result)<=
        Number.EPSILON * target.values.length * Math.max(1,Math.abs(row.result))
      for (const slice of ['all',shapes.has(target.id)?'seenShape':'novelShape',target.values.length>2?'nested':'simple']) {
        const stats = groups[slice] ??= {total:0,shape:0,exact:0,right:0,wrong:0,missing:0,status:{}}
        stats.total++
        stats.shape+=+shape
        stats.exact+=+exact
        stats.right+=+right
        stats.missing+=+(out.result==null)
        stats.wrong+=+(out.result!=null && !right)
        stats.status[out.status]=(stats.status[out.status]??0)+1
      }
    }
  }
  return metrics
}
await saveFit({name,trial:flags.includes('--trial'),decisions,library,provenance,evaluate})
