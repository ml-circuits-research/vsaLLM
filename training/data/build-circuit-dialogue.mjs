// Only verified upstream labels and input turns survive this projection.
// Retain sibling specialist labels by reference, never in the policy input.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {readFileSync, writeFileSync, mkdirSync, existsSync} from 'node:fs'
import {gzipSync,gunzipSync} from 'node:zlib'
import {join} from 'node:path'
import {SOPWORLDS_ROOT, REPO_ROOT} from '../../scripts/workspace-root.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {exclusionReason, loadExclusions} from '../quality/circuit-hygiene.mjs'
import {dialogueDiversity} from '../quality/dialogue-diversity.mjs'

const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const records = bytes => bytes.toString().trim().split('\n').map(s => JSON.parse(s))
const batches = join(SOPWORLDS_ROOT,'sop-llm-dataset/datasets/common/simulation/batches')
const legacy = join(batches,'vsallm-public-train-v7')
const mode = process.argv[2] ?? '--inspect'
assert(['--write','--verify','--inspect'].includes(mode))
const file = 'fit/train.jsonl.gz'
const model = 'vsaLLM', batch = 'dialogue-v1'
const root = join(batches,model,model,batch)
const info = (dir,name) => JSON.parse(readFileSync(join(dir,name)))
const exclusions = loadExclusions()
const sources = {}
const generator = Object.fromEntries(['build-circuit-dialogue.mjs','dialogue-diversity.mjs',
  'circuit-hygiene.mjs','extract-circuit-memory.py'].map(f =>
  [f,hash(readFileSync(join(REPO_ROOT,'training',f)))]))
const raw = records(execFileSync('python3',['-B',join(REPO_ROOT,'training/data/extract-circuit-memory.py')],{maxBuffer:32*1024*1024}))
const parent = 'facebookresearch/ToMi:fb_all_train'
sources[parent] = info(legacy,'sources.json').localFileHashes[parent].sha256
const rows = raw.map(r => ({...r,turns:r.turns.flatMap(t =>
  t.say.split('\n').map(line => ({say:line.replaceAll('_',' ')}))), answer:r.answer.replaceAll('_',' '),action:'recall'}))
// Slot values come from the train split's annotated state. No legacy calls,
// inferred facts, rival labels, or policy-generated answers are imported.
const previous = 'authored/train.jsonl.gz'
const bytes = readFileSync(join(legacy,previous))
sources['vsallm-public-train-v7'] = hash(bytes)
assert.equal(hash(bytes),info(legacy,'manifest.json').files[previous].sha256)
for (const r of records(gunzipSync(bytes))) {
  if (r.kind !== 'slot_corrections') continue
  assert.equal(r.sourceSplit,'train')
  assert.equal(r.goldAnswers.length,1)
  rows.push({id:r.id, sourceDataset:r.sourceDataset, sourceItemId:r.sourceItemId,
    group:hash(JSON.stringify([r.sourceDataset,r.sourceItemId])),turns:r.turns.map(({say})=>({say})),
    answer:r.goldAnswers[0],action:'recall'})
}

const tokens = s => wordsOf(s).map(w=>w.text.toLowerCase())
function supported(row) {
  const label = tokens(row.answer)
  return label.length && row.turns.slice(0,-1).some(t=>{
    const words = tokens(t.say)
    return words.some((_,i)=>label.every((v,j)=>v===words[i+j]))
  })
}
const accepted = []
const rejected = {}
const dropped = reason => {rejected[reason] = (rejected[reason] ?? 0) + 1}
for (const [group, family] of Object.entries(Object.groupBy(rows,r=>r.group))) {
  const overlap = family.map(r=>exclusionReason(r,exclusions)).find(Boolean)
  const split = parseInt(group.slice(0,8),16) % 5 ? 'train' : 'held'
  for (const row of family) {
    if (overlap) dropped(overlap)
    else if (!supported(row)) dropped('no-evidence-span')
    else accepted.push({...row,split})
  }
}
const train = accepted.filter(r=>r.split==='train')
const held = accepted.filter(r=>r.split==='held')
assert(train.length && held.length)
assert.equal(new Set(accepted.map(r=>r.id)).size,accepted.length)
const gz = gzipSync(accepted.map(r=>JSON.stringify(r)+'\n').join(''),{level:9})
const related = {}
for (const key of ['proceduralVSA/arithmetic-v1','deductionVSA/relations-v1']) {
  const dir = join(batches,'vsaLLM',key)
  const meta = info(dir,'manifest.json')
  const digest = hash(readFileSync(join(dir,file)))
  assert.equal(meta.files[file].sha256,digest)
  related[key] = {sha256:digest,train:meta.train,held:meta.held}
}
const manifest = {model,batch,status:'dialogue-training-pilot',sources,related,generator,
  offered:rows.length, rejected, train:train.length,held:held.length,
  files:{[file]:{sha256:hash(gz),rows:accepted.length}},
  diversity:{before:dialogueDiversity(rows),train:dialogueDiversity(train),held:dialogueDiversity(held)}}
const readme = `# vsaLLM / dialogue-v1

Astra projected ${train.length} training and ${held.length} diagnostic conversations. The decision is to identify the span that answers the last question using earlier visitor turns. The earlier statements are history, not assertions authorized by this annotation. Keep all matching spans as alternatives. A text match alone does not prove semantic support.

ToMi fb_all_train (MIT) supplies stories and labels. Each numbered statement is a turn. Replace the dataset's underscore separators with spaces, including in answers. The other source is the correction subset of vsallm-public-train-v7 (SGD and MultiWOZ, attribution and licensing in that batch). Only original user turns, the previously prepared question and upstream annotated final slot value enter this projection. That source was filtered for successful legacy replay, a selection bias. Never import its actions, inferred answers or scores.

Exclude the entire story or source dialogue on any checked overlap. Exclude labels without a matching earlier word span. Bucket zero of the first 32 digest bits modulo five is held. Different stories with similar wording can cross the split. Shared-word masking also hides repeated function words. It does not identify all names.

The related entries reference existing supervised calculation and relation data without copying it. Their exact parent splits remain in force for the dialogue policy. No diagnostic or demo row enters a fit. Verify from vsaLLM with node training/data/build-circuit-dialogue.mjs --verify.
`
const output = {[file]:gz,'manifest.json':JSON.stringify(manifest,null,2)+'\n','README.md':readme}
if (mode === '--write') {
  assert(!existsSync(root))
  mkdirSync(join(root,'fit'),{recursive:true})
  for (const [path,data] of Object.entries(output)) writeFileSync(join(root,path),data,{flag:'wx'})
}
if (mode === '--verify') {
  for (const [path,data] of Object.entries(output)) assert.equal(hash(readFileSync(join(root,path))),hash(data),path)
}
console.log(JSON.stringify({rejected,train:train.length,held:held.length,bytes:gz.length,summary:manifest.diversity.train.prompts}))
