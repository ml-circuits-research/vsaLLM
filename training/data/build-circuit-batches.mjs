// Offline, train-only migration. The previous policy never runs.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {gzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT, REPO_ROOT} from '../../scripts/workspace-root.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {loadExclusions, exclusionReason} from '../quality/circuit-hygiene.mjs'
import {diversity} from '../quality/circuit-diversity.mjs'

const batches = join(SOPWORLDS_ROOT, 'sop-llm-dataset/datasets/common/simulation/batches')
const hash = data => createHash('sha256').update(data).digest('hex')
const exclusions = loadExclusions()
const mode = process.argv[2] ?? '--inspect'
assert(['--inspect', '--verify', '--write'].includes(mode))
const sourceFiles = ['training/data/build-circuit-batches.mjs', 'training/quality/circuit-hygiene.mjs',
  'training/quality/circuit-diversity.mjs', 'training/data/extract-circuit-arithmetic.py']
const generator = Object.fromEntries(sourceFiles.map(file => [file, hash(readFileSync(join(REPO_ROOT, file)))]))
const records = bytes => bytes.toString().trim().split('\n').map(line => JSON.parse(line))

function arithmetic() {
  const input = execFileSync(process.env.CIRCUIT_PYTHON || join(process.env.HOME, 'nlp-venv/bin/python'),
    ['-B', join(REPO_ROOT, 'training/data/extract-circuit-arithmetic.py')], {maxBuffer: 32 * 1024 * 1024})
  const rows = records(input)
  const parent = JSON.parse(readFileSync(join(batches, 'vsallm-public-train-v7/sources.json')))
    .localFileHashes['MU-NLPC/Calc-mawps:train']
  return {model: 'proceduralVSA', batch: 'arithmetic-v1', rows, sources: {'MU-NLPC/Calc-mawps:train': parent.sha256},
    describe: 'MAWPS original-splits train (MIT). Exact rational replay against the annotated result precedes filtering. The question is the only language input. Expression and result are supervision only. Group by number-masked question before partitioning. Different phrasings of the same problem can still cross this diagnostic split. No claim of independent evaluation.'}
}

function deductions() {
  const sources = {}
  const rows = []
  for (const name of ['vsallm-everyday-v2', 'vsallm-structural-v4']) {
    const path = join(batches, name)
    const file = 'authored/train.jsonl'
    const spec = JSON.parse(readFileSync(join(path, 'manifest.json'))).files[file]
    const bytes = readFileSync(join(path, file))
    assert.equal(hash(bytes), spec.sha256)
    sources[name] = spec.sha256
    const data = records(bytes)
    assert.equal(data.length, spec.rows)
    for (const r of data) {
      if (!r.expectedVerdict) continue
      const prefix = r.turns.slice(0, -1)
      const assertions = prefix.flatMap(t => t.calls)
      const queries = r.turns.at(-1).calls.filter(c => c.type === 'tool.reason-query')
      if (!assertions.length || !assertions.every(c => c.type === 'tool.reason-assert') || queries.length !== 1) continue
      const premises = assertions.map(c => c.args)
      const {op, ...conclusion} = queries[0].args
      // These source generators explicitly verify paths, not adjacency.
      const family = r.family ?? r.slice
      if (['word_connectivity_graphs', 'indexed_entity_designators'].includes(family)) {
        assert.equal(conclusion.rel, 'rel.connected_to')
        conclusion.rel = 'rel.reachable'
      }
      // The legacy annotation omits the query's sign on a negative claim.
      // A negative verdict here does not disprove the positive proposition.
      if (family === 'framing_clause_queries' && r.expectedVerdict === 'no') continue
      rows.push({id:r.id,sourceDataset:name,sourceItemId:r.id,turns:r.turns.map(t => ({say:t.say})),
        premises,conclusion,verdict:r.expectedVerdict})
    }
  }
  return {model:'deductionVSA', batch:'relations-v1', rows, sources,
    describe: 'Generated train conversations from vsallm-everyday-v2 and vsallm-structural-v4. The isolated task gets the typed premise prefix only. The entire final question, verdict and conclusion are withheld from inference. The archived connectivity tasks ask about a path, so their supervised conclusion uses reachability. Exclude negative framing claims whose old query omits polarity. Group identical premise sets together. This tests transfer across worlds, not new generators. Unasked conclusions are unlabeled. Inputs may be insufficient and are counted separately.'}
}

function groupKey(row) {
  if (row.premises) return hash(JSON.stringify(row.premises.map(p =>
    JSON.stringify(Object.entries(p).sort())).sort())).slice(0, 24)
  return hash(JSON.stringify(wordsOf(row.say).map(({text}) =>
    Number.isFinite(Number(text)) ? '#' : text.toLowerCase()))).slice(0, 24)
}

function build({model, batch, rows, sources, describe}) {
  const rejected = {}
  const accepted = []
  for (const [group, items] of Object.entries(Object.groupBy(rows, groupKey))) {
    const reason = items.map(row => exclusionReason(row, exclusions)).find(Boolean)
    if (reason) {
      rejected[reason] = (rejected[reason] ?? 0) + items.length
      continue
    }
    const split = parseInt(group.slice(0, 8), 16) % 5 === 0 ? 'held' : 'train'
    for (const row of items) accepted.push({...row, group, split})
  }
  assert(accepted.length)
  assert.equal(new Set(accepted.map(r => r.id)).size, accepted.length)
  const train = accepted.filter(r => r.split === 'train')
  const held = accepted.filter(r => r.split === 'held')
  assert(train.length && held.length)
  const file = 'fit/train.jsonl.gz'
  const bytes = gzipSync(accepted.map(r => JSON.stringify(r) + '\n').join(''), {level:9})
  const manifest = {model, batch, status:'specialist-training-pilot', sources, generator,
    offered:rows.length, rejected, train:train.length, held:held.length,
    files:{[file]:{rows:accepted.length, sha256:hash(bytes)}},
    diversity:{before:diversity(rows), after:diversity(accepted), train:diversity(train), held:diversity(held)}}
  const root = join(batches, 'vsaLLM', model, batch)
  const readme = '# ' + model + ' / ' + batch + '\n\n' + describe + '\n\n' +
    'Astra generated this compact pilot with vsaLLM/training/build-circuit-batches.mjs. ' +
    'The existing source batches and their attribution remain unchanged. ' +
    'The manifest records source hashes, generator file hashes, exclusion counts and diversity.\n\n' +
    'The compressed file contains ' + accepted.length + ' train-source records. ' + train.length +
    ' have split=train. The remaining ' + held.length + ' have split=held and are reserved for internal diagnostics. ' +
    'The first 32 bits of each group digest modulo five assign bucket zero to held before procedure discovery. ' +
    'Never fit a policy or discover a procedure on held rows. Run node training/data/build-circuit-batches.mjs --verify in vsaLLM to compare all files.\n'
  const output = {[file]:bytes, 'manifest.json':Buffer.from(JSON.stringify(manifest,null,2)+'\n'), 'README.md':Buffer.from(readme)}
  if (mode === '--write') {
    assert(!existsSync(root), 'Refusing to overwrite ' + root)
    mkdirSync(join(root,'fit'),{recursive:true})
    for (const [path,data] of Object.entries(output)) writeFileSync(join(root,path),data,{flag:'wx'})
  }
  if (mode === '--verify') {
    for (const [path,data] of Object.entries(output)) assert.equal(hash(readFileSync(join(root,path))), hash(data),path)
  }
  console.log(JSON.stringify({model,batch,bytes:bytes.length,offered:rows.length,rejected,train:train.length,held:held.length}))
}
build(arithmetic())
build(deductions())
