// Train-only arithmetic extensions. Preserve the existing parent assignment.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {gzipSync,gunzipSync} from 'node:zlib'
import {REPO_ROOT, SOPWORLDS_ROOT} from '../../scripts/workspace-root.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {loadExclusions, exclusionReason} from '../quality/circuit-hygiene.mjs'
import {diversity} from '../quality/circuit-diversity.mjs'
import {arithmeticTarget, induceArithmetic} from '../induction/arithmetic.mjs'

const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const path = join(SOPWORLDS_ROOT,'sop-llm-dataset/datasets/common/simulation/batches')
const model = 'proceduralVSA', batch = 'compositions-v1'
const base = join(path,'vsaLLM',model)
const file = 'fit/train.jsonl.gz'
const parse = bytes => bytes.toString().trim().split('\n').map(s=>JSON.parse(s))
const mode = process.argv[2] ?? '--inspect'
assert(['--inspect','--write','--verify'].includes(mode))
const exclusions = loadExclusions()
const generator = Object.fromEntries(['training/data/build-circuit-compositions.mjs','training/data/extract-circuit-gsm.py',
  'training/data/extract-circuit-arithmetic.py','training/quality/circuit-hygiene.mjs','training/quality/circuit-diversity.mjs',
  'src/execution/arithmetic.mjs'].map(f=>[f,hash(readFileSync(join(REPO_ROOT,f)))]))
const primary = readFileSync(join(base,'arithmetic-v1',file))
const original = JSON.parse(readFileSync(join(base,'arithmetic-v1/manifest.json')))
assert.equal(original.files[file].sha256,hash(primary))
const earlier = parse(gunzipSync(primary))
const parents = new Set(earlier.map(r=>r.group))
const source = 'openai/gsm8k:main/train'
const sources = {[source]:JSON.parse(readFileSync(join(path,'vsallm-public-train-v7/sources.json'))).localFileHashes[source].sha256,
  'arithmetic-v1':hash(primary)}
const rows = parse(execFileSync(process.env.CIRCUIT_PYTHON || join(process.env.HOME,'nlp-venv/bin/python'),
  ['-B',join(REPO_ROOT,'training/data/extract-circuit-gsm.py')],{maxBuffer:32*1024*1024}))
const key = r => hash(JSON.stringify(wordsOf(r.say).map(({text})=>
  Number.isFinite(Number(text)) ? '#' : text.toLowerCase()))).slice(0,24)
const rejected = {}, accepted = []
for (const [group,siblings] of Object.entries(Object.groupBy(rows,key))) {
  const reason = parents.has(group) ? 'earlier-parent' : siblings.map(r=>exclusionReason(r,exclusions)).find(Boolean)
  if (reason) {
    rejected[reason] = (rejected[reason]??0)+siblings.length
    continue
  }
  const split = parseInt(group.slice(0,8),16)%5 ? 'train' : 'held'
  for (const row of siblings) accepted.push({...row,group,split})
}
const train = accepted.filter(r=>r.split==='train')
const held = accepted.filter(r=>r.split==='held')
assert(train.length && held.length)
assert.equal(accepted.length,new Set(accepted.map(r=>r.id)).size)
const availability = {}
for (const [key,examples] of Object.entries({initial:earlier,expanded:[...earlier,...train]})) {
  const library = new Set(induceArithmetic(examples.filter(r=>r.split==='train')).map(p=>p.id))
  availability[key] = {procedures:library.size,heldRoots:held.filter(r=>library.has(arithmeticTarget(r.expression).id)).length}
}
const bytes = gzipSync(accepted.map(r=>JSON.stringify(r)+'\n').join(''),{level:9})
const manifest = {model,batch,status:'procedure-training-pilot',sources,generator,offered:rows.length,rejected,
  train:train.length,held:held.length,files:{[file]:{rows:accepted.length,sha256:hash(bytes)}},
  availability,diversity:{before:diversity(rows),train:diversity(train),held:diversity(held)}}
const readme = `# proceduralVSA / compositions-v1

Astra extracted ${train.length} training and ${held.length} diagnostic word problems from the original GSM8K main train split (MIT, attributed in vsallm-public-train-v7/sources.json). Only the question is input. Each annotated calculator step and the final result replay exactly as rationals. Inputs must appear as quantities. Where the same value occurs more than once, all occurrences remain binding candidates.

A step can refer to a unique preceding result that does not also appear as an input. This is inferred supervision, not a supplied dependency graph. Equal numbers can still have different meanings. Every step must contribute to the final result. Reusing an intermediate duplicates its subtree. Reject inconsistent, ambiguous and disconnected chains. Rebuild diagnostics with node training/data/build-circuit-compositions.mjs --verify from vsaLLM.

Group by the same literal-number-masked question digest used by arithmetic-v1. Exclude overlapping groups, including prior arithmetic parents. Digest bucket zero modulo five is held before procedure discovery. Paraphrases or numbers in words may still cross groups. Availability counts held expressions whose exact operation tree occurs in the training library, independently of whether any model chooses or binds them correctly.
`
const output = {[file]:bytes,'manifest.json':JSON.stringify(manifest,null,2)+'\n','README.md':readme}
if (mode==='--write') {
  assert(!existsSync(join(base,batch)))
  mkdirSync(join(base,batch,'fit'),{recursive:true})
  for (const [f,data] of Object.entries(output)) writeFileSync(join(base,batch,f),data,{flag:'wx'})
}
if (mode==='--verify') {
  for (const [f,data] of Object.entries(output)) assert.equal(hash(readFileSync(join(base,batch,f))),hash(data),f)
}
const {expressions} = manifest.diversity.train
console.log(JSON.stringify({rejected,train:train.length,held:held.length,bytes:bytes.length,availability,
  nested:expressions.nestedRows,structures:expressions.distinct,roots:expressions.rootOperations}))
