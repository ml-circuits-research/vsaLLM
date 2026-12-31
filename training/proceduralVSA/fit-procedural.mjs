import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {SOPWORLDS_ROOT as root} from '../../scripts/workspace-root.mjs'
import {openSyntaxReader} from '../../src/reading/reader.mjs'
import {arithmeticTarget, induceArithmetic} from '../induction/arithmetic.mjs'
import {goalView} from '../../src/reading/quantities.mjs'
import {argumentChoices, methodChoices, solveArithmetic} from '../../src/models/proceduralVSA/arithmetic.mjs'
import {source, saveFit} from '../specialist-run.mjs'

const [name, mode] = process.argv.slice(2)
const {train,held,provenance} = source('proceduralVSA','arithmetic-v1')
const library = induceArithmetic(train)
const weights = join(root,'wireVM-webmeet/models')
const chunker = readFileSync(join(weights,'textVSA/weights/chunker-i8.sc.gz'))
const wasm = readFileSync(join(weights,'common/assets/kernels.wasm'))
const reader = await openSyntaxReader(chunker,{wasm})
provenance.chunker = createHash('sha256').update(chunker).digest('hex')
provenance.wasm = createHash('sha256').update(wasm).digest('hex')

const decisions = []
const coverage = {missingMethod:0, missingOperand:0, ambiguousOperand:0}
for (const row of train) {
  const {id,values} = arithmeticTarget(row.expression)
  const view = goalView(reader.read(row.say))
  const i = library.findIndex(p => p.id === id)
  const positions = values.map(value => view.amounts.flatMap((a, j) => !a.implicit && a.value === value ? [j] : []))
  if (i < 0) coverage.missingMethod++
  if (positions.some(a => !a.length)) coverage.missingOperand++
  if (positions.some(a => a.length > 1)) coverage.ambiguousOperand++
  decisions.push({alternatives:methodChoices(library,view),targets:[i+1]})
  if (i < 0) continue
  const refs = []
  for (const indices of positions) {
    const targets = indices.length ? indices.map(j => j + 1) : [0]
    decisions.push({alternatives:argumentChoices(library[i],view,refs), targets})
    if (!indices.length) break
    refs.push(indices[0])
  }
}
provenance.trainingCoverage = coverage
function evaluate(policy) {
  const overall = {}, nested = {}, byOp = {}
  for (const r of held) {
    const view = goalView(reader.read(r.say))
    const actual = solveArithmetic(policy, view)
    const {id,values} = arithmeticTarget(r.expression)
    const operation = r.expression[0]
    const metrics = {
      total:1, methodAvailable:+library.some(p=>p.id===id),
      operandsAvailable:+values.every(x=>view.amounts.some(a=>a.value===x)),
      correctMethod:+(actual.id===id),
      exactBindings:+(actual.id===id && values.every((x,i)=>actual.values?.[i]===x)),
      right:+(actual.result !== null && Math.abs(actual.result-r.result) <=
        Number.EPSILON * values.length * Math.max(1,Math.abs(r.result))),
      unanswered:+(actual.result === null)
    }
    metrics.wrong = 1 - metrics.right - metrics.unanswered
    const groups = [overall, byOp[operation] ??= {}]
    if (values.length > 2) groups.push(nested)
    for (const group of groups) {
      for (const [key,value] of Object.entries(metrics)) group[key]=(group[key]??0)+value
    }
  }
  return {input:'isolated numerical request via syntacticChunker, no dialogue model',overall,nested,byOp}
}

await saveFit({name,trial:mode==='--trial',decisions,library,provenance,evaluate})
