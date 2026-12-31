import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {dirname, join} from 'node:path'
import test from 'node:test'
import {gzipSync} from 'node:zlib'
import {loadExclusions, exclusionReason, checkBatch} from '../training/quality/circuit-hygiene.mjs'

const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const source = {sourceDataset: 'synthetic', sourceItemId: 'case-12'}
const safe = {...source, say: 'Unrelated material from another parent.'}
const file = 'fit/train.jsonl.gz'

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), 'circuit-hygiene-'))
  t.after(() => rmSync(root, {recursive: true, force: true}))
  const cases = 'nlu-demo/benchmarks/webmeet/cases/'
  const batches = 'sop-llm-dataset/datasets/common/simulation/batches/'
  const put = (name, text) => {
    const target = join(root, name)
    mkdirSync(dirname(target), {recursive: true})
    const data = name.endsWith('.gz') ? gzipSync(text) : Buffer.from(text)
    writeFileSync(target, data)
    return sha(data)
  }
  const record = (name, row) => put(name, JSON.stringify(row) + '\n')
  record(cases + 'vsallm-dev/conversations.jsonl', {
    sourceDataset: 'synthetic', sourceItemId: 'train:7', turns: ['One two three', {say: 'four five six.'}]
  })
  record(cases + 'vsallm-dev/fact-reading-40.jsonl', {sentence: 'Exact fragment!'})
  record(cases + 'jsminibrain-dev/cases.jsonl', {prompt: 'Use this method on sequences.'})
  record(cases + 'jsminibrain-dev/repair-cases.jsonl', {id: 'repair', say: 'Trial'})
  record(cases + 'context/deep/case.jsonl.gz', {turns: [[{text: 'Nested a '}, {text: 'b c d.'}]]})
  record(cases + 'other/turns.json', [{messages: [{content: 'First abbreviated phrase.'}]}])
  const sha256 = record('eval/independent-public-unfiltered-val.jsonl', {turns: [{visitor: 'Public material'}]})
  record('eval/independent-public-unfiltered-val.manifest.json', {sha256, count: 1})
  record('eval/independent-everyday-val.jsonl', {turns: [{text: 'Daily material'}]})
  for (const [name, suffix] of [['core-v1', ''], ['generic-v6', ''], ['public-train-v7', '.gz']]) {
    const path = batches + 'vsallm-' + name + '/'
    const key = 'authored/val.jsonl' + suffix
    const hash = record(path + key, {turns: [{say: name}]})
    record(path + 'manifest.json', {files: {[key]: {rows: 1, sha256: hash}}})
  }
  const writeBatch = (examples, overrides = {}) => {
    const sha256 = put('batch/' + file, examples.map(r => JSON.stringify(r)).join('\n'))
    record('batch/manifest.json', {files: {[file]: {sha256, rows: examples.length, ...overrides}}})
  }
  return {load: () => loadExclusions({workspaceRoot: root, repoRoot: root}), put,
    writeBatch, path: join(root, 'batch'), root, cases, batches}
}

test('detect source variants, individual turns, split prompts and sliding normalized word overlaps', t => {
  const f = fixture(t)
  const excluded = f.load()
  const reason = say => exclusionReason({...source, say}, excluded)
  assert.equal(reason('One two three four.'), null)
  assert.equal(reason('New context ONE, TWO three four five!'), 'five-word-overlap')
  assert.equal(reason('Seen Nested a b c d'), 'five-word-overlap')
  assert.equal(reason('Use this method on sequences of numbers'), 'five-word-overlap')
  assert.equal(exclusionReason({...source, turns: [{say: 'New one two'}, {say: 'three four five'}]}, excluded),
    'five-word-overlap')
  for (const say of ['Public material', 'Daily material', 'First abbreviated phrase.', 'Exact fragment!',
    'core-v1', 'generic-v6', 'public-train-v7']) {
    assert.equal(reason(say), 'exact-turn-overlap')
  }
  for (const sourceItemId of ['train:7', 7, 'repair']) {
    assert.equal(exclusionReason({...safe, sourceItemId}, excluded), 'source-item-overlap')
  }
  assert.equal(exclusionReason({...safe, sourceItemId: 7, sourceDataset: 'unrelated'}, excluded), null)
  assert.equal(exclusionReason({...safe, sourceItemId: 0}, excluded), null)
  assert.equal(exclusionReason({...safe, turns: [{say: 'Trial'}]}, excluded), 'exact-turn-overlap')
  assert(!JSON.stringify(excluded).includes('Public material'))
})

test('unresolved inputs or absent provenance fail closed, including on partial turns', t => {
  const excluded = fixture(t).load()
  for (const row of [source, {...source, turns: []}, {...source, say: ' '},
    {...source, turns: [{say: 'Valid'}, {text: 'Invalid'}]}]) {
    assert.equal(exclusionReason(row, excluded), 'missing-input')
  }
  for (const row of [{...safe, sourceDataset: ''}, {...safe, sourceItemId: null}]) {
    assert.equal(exclusionReason(row, excluded), 'missing-provenance')
  }
})

test('compact training rows require a matching hash and count, report aggregate errors only', t => {
  const f = fixture(t)
  const excluded = f.load()
  const check = () => checkBatch(f.path, excluded)
  assert.throws(check, /ENOENT/)
  f.writeBatch([safe])
  assert.equal(check().ok, true)
  f.writeBatch([safe, source, {...source, turns: [{say: 'Public material'}]}])
  const result = check()
  assert.equal(result.ok, false)
  assert.deepEqual(result.rejected, {'missing-input': 1, 'exact-turn-overlap': 1})
  assert(!JSON.stringify(result).includes('Public material'))
  f.writeBatch([safe], {sha256: 'invalid'})
  assert.throws(check, /SHA-256 mismatch/)
  f.writeBatch([safe], {rows: 2})
  assert.throws(check, /Row count mismatch/)
  f.writeBatch([])
  assert.throws(check, /Empty input/)
})

test('missing or malformed exclusion sources fail without exposing the held-out text', t => {
  const f = fixture(t)
  f.put(f.cases + 'context/deep/case.jsonl.gz', '{"say":"sensitive-example"')
  assert.throws(f.load, error => error.message.includes('Invalid JSON') && !error.message.includes('sensitive-example'))
  f.put(f.cases + 'context/deep/case.jsonl.gz', '{"say":"ok"}')
  f.put(f.batches + 'vsallm-core-v1/authored/val.jsonl', '{"say":"changed"}')
  assert.throws(f.load, /SHA-256 mismatch/)
  rmSync(join(f.root, f.batches, 'vsallm-core-v1'), {recursive: true})
  assert.throws(f.load, /ENOENT/)
})
