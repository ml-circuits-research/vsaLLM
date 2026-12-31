// Reproducible CPU pilot. Only run via pworker. No released weights are loaded.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {readFileSync, writeFileSync, mkdirSync} from 'node:fs'
import {join} from 'node:path'
import {gzipSync, gunzipSync} from 'node:zlib'
import {createHash} from 'node:crypto'
import {REPO_ROOT, SOPWORLDS_ROOT as root} from '../scripts/workspace-root.mjs'
import {checkBatch, loadExclusions} from './quality/circuit-hygiene.mjs'
import {fitKey} from './cache.mjs'
import {fitChoices} from './fit-choice-memory.mjs'

const sha = x => createHash('sha256').update(x).digest('hex')
const revision = directory => execFileSync('git',['-C', directory,'rev-parse','HEAD'],{encoding:'utf8'}).trim()

let exclusions
export function source(model, batch) {
  const dataset = join(root, 'sop-llm-dataset')
  const dir = join(dataset,'datasets/common/simulation/batches/vsaLLM',model,batch)
  const meta = JSON.parse(readFileSync(join(dir,'manifest.json')))
  assert.equal(meta.model, model)
  assert.equal(meta.batch, batch)
  const file = 'fit/train.jsonl.gz'
  const input = readFileSync(join(dir, file))
  const committed = execFileSync('git',['-C',dir,'show','HEAD:./' + file], {maxBuffer:64 * 1024 * 1024})
  assert.equal(sha(input), sha(committed))
  const checks = checkBatch(dir, exclusions ??= loadExclusions())
  assert(checks.ok, JSON.stringify(checks))
  execFileSync('python3',[join(root,'wireVM-webmeet/tools/check-batch.py'),dir,
    join(root,'nlu-demo/benchmarks/webmeet/cases/vsallm-dev')],{stdio:'inherit'})
  const rows = gunzipSync(input).toString().trim().split('\n').map(line=>JSON.parse(line))
  const train = rows.filter(r => r.split === 'train')
  const held = rows.filter(r => r.split === 'held')
  assert.equal(train.length, meta.train)
  assert.equal(held.length, meta.held)
  assert.equal(train.length + held.length, rows.length)
  const groups = new Set(train.map(r => r.group))
  assert(!held.some(r => groups.has(r.group)))
  return {train, held, provenance:{model,batch,checks, codeCommit:revision(REPO_ROOT),
    datasetCommit:revision(dataset), train:train.length, held:held.length}}
}

export async function saveFit({name, trial, decisions, library, provenance, evaluate, finish}) {
  assert(/^[a-z0-9-]+$/.test(name))
  const identity=JSON.parse(process.env.VSA_FIT_KEY ?? 'null')
  assert(identity,'Use training/build.mjs to declare dependencies before fitting')
  assert.deepEqual(fitKey({entries:[process.argv[1]],inputs:identity.inputs,options:identity.options}),identity)
  assert(name.endsWith(identity.sha256))
  provenance.fitKey=identity
  provenance.format='learned-only/1'
  const start = performance.now()
  const options = trial ? {maxSteps:30} : {}
  const {model,settings,history,steps} = fitChoices(decisions, options)
  if (trial) {
    assert.equal(steps, 30)
    console.log(JSON.stringify({trial:true, provenance, settings, steps, history}))
    return
  }
  const heads = finish ? await finish({model,library,provenance}) : {}
  const folder = join(REPO_ROOT,'runs',name)
  mkdirSync(folder)
  const bytes = gzipSync(JSON.stringify({model:{...model,weights:Array.from(model.weights)},library,provenance,...heads}))
  writeFileSync(join(folder,'pilot.json.gz'),bytes)
  const restored = JSON.parse(gunzipSync(bytes))
  const fitMs = performance.now() - start
  const metrics = await evaluate(restored)
  const result = {trial:false, provenance, settings, steps, history, fitMs,
    procedures:library.length, decisions:decisions.length, profile:{bytes:bytes.length, sha256:sha(bytes)},
    rssMiB:process.resourceUsage().maxRSS / 1024, metrics}
  writeFileSync(join(folder,'results.json'),JSON.stringify(result,null,2)+'\n')
  console.log(JSON.stringify(result))
}
