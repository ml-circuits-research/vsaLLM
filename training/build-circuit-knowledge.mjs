// Offline projection of authored train annotations. No policy predictions,
// legacy replies or future turns are features of a lookup decision.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gunzipSync, gzipSync} from 'node:zlib'
import {REPO_ROOT, SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'
import {createBrowserCatalog, createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {wordsOf} from '../src/vendor/nlu/reader-input.mjs'
import {exclusionReason, loadExclusions} from './circuit-hygiene.mjs'

const batches = join(SOPWORLDS_ROOT, 'sop-llm-dataset/datasets/common/simulation/batches')
const names = ['vsallm-core-v1', 'vsallm-everyday-v2', 'vsallm-compositional-v3',
  'vsallm-capabilities-v5', 'vsallm-generic-v6']
const filename = 'fit/train.jsonl.gz'
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const read = path => JSON.parse(readFileSync(path))
const lines = bytes => bytes.toString().trim().split('\n').map(s => JSON.parse(s))
const parent = row => JSON.stringify([row.sourceDataset, row.sourceItemId])
const bump = (counts, reason) => { counts[reason] = (counts[reason] ?? 0) + 1 }

// Use the same domain indexes and bucket payloads as the public browser.
// A missing, corrupt or degraded shard must never supervise abstention.
export async function loadHostedKnowledge(sources = {}) {
  const assets = join(SOPWORLDS_ROOT, 'nlu-demo/docs/vsaLLM/assets')
  const base = join(assets, 'knowledge')
  const index = readFileSync(join(base, 'index.json'))
  const manifest = JSON.parse(index)
  sources['knowledge/index.json'] = hash(index)
  const data = readFileSync(join(assets, 'commonsense.json.gz'))
  sources['commonsense.json.gz'] = hash(data)
  const commonsense = await loadCommonsense(data)
  const unpack = (file, sha256) => {
    const bytes = readFileSync(join(base, file))
    assert.equal(hash(bytes), sha256, file)
    return JSON.parse(gunzipSync(bytes))
  }
  const domains = manifest.domains
  const provider = createBrowserCatalog({manifest, commonsense,
    loadDomainShard(domain) {
      const {file, sha256} = domains[domain]
      return unpack(file, sha256)
    },
    loadDomainIndex(domain) {
      const {indexFile, indexSha256} = domains[domain]
      return unpack(indexFile, indexSha256)
    },
    loadDomainBucket(domain, bucket) {
      const {file, sha256} = domains[domain].bucketFiles.find(b => b.bucket === bucket)
      return unpack(file, sha256)
    }
  })
  return createKnowledgeBase({catalog: provider, commonsense})
}

const tokens = s => wordsOf(s).map(w => w.text.toLowerCase())
const isLookup = c => c.type === 'tool.knowledge-find' || c.type === 'tool.knowledge-get'
const callsOf = t => t.calls ?? t.partCalls?.flat() ?? []

export async function knowledgeLabel(kb, sourceDataset, episode, turn) {
  const [find, get, ...rest] = callsOf(turn)
  if (turn.partCalls?.length > 1 || find?.type !== 'tool.knowledge-find' || rest.length ||
      (get && get.type !== 'tool.knowledge-get')) return {reason: 'unsupported-plan'}
  const {source, query} = find.args
  const words = tokens(turn.say), target = tokens(query)
  if (!target.length || !words.some((_, i) => target.every((t, j) => t === words[i + j]))) {
    return {reason: 'unbound-query'}
  }
  const hit = await kb.find(query, source)
  assert(!hit.degraded && ['miss', 'found'].includes(hit.status), 'Incomplete knowledge catalog')
  if (!get) {
    if (hit.status !== 'miss' || hit.records.length) return {reason: 'unverified-miss'}
    return {lookup: {query, source, field: null, direction: null}, evidenceId: null, answer: null}
  }
  const {batch, direction} = get.args
  if (!['@b1', 'batch.t1'].includes(batch) || direction !== 'direction.out') return {reason: 'unsupported-reference'}
  if (hit.status !== 'found') return {reason: 'missing-record'}
  let {field} = get.args
  // The old menu merged several relations into kb.other. Only these train
  // generators declare an unambiguous WordNet opposite as their target.
  if (field === 'kb.other') {
    if (sourceDataset !== 'vsallm-generic-v6' || source !== 'knowledge.language' ||
        !['negative_farewell_contrasts', 'adjective_antonyms_and_absent_abstain'].includes(episode.subSlice)) {
      return {reason: 'unspecified-field'}
    }
    field = 'kb.antonym'
  }
  const result = kb.get({...hit, query, source}, field, direction)
  if (result.status !== 'found' || !result.citations?.length) return {reason: 'uncited-field'}
  if (result.values.length !== 1) return {reason: 'multiple-values'}
  const answer = String(result.values[0]).trim()
  const slot = field === 'kb.antonym' ? 'opposite' : field.slice(3)
  const proof = hit.records.find(r => r.id.startsWith('k.') && r.source && answer &&
    [r.fields.name, r.fields.word].some(v => typeof v === 'string' && v.toLowerCase() === query.toLowerCase()) &&
    [r.fields[slot]].flat().some(v => v != null && String(v).trim() === answer))
  if (!proof) return {reason: 'no-direct-slot'}
  return {lookup: {query, source, field, direction}, evidenceId: proof.id, answer}
}

// Connected components keep both a whole conversation and every use of
// the same SOP source together. A miss is grouped by its requested term.
export function groupKnowledge(rows, siblings = new Map()) {
  const links = new Map()
  function root(key) {
    if (!links.has(key)) return key
    const head = root(links.get(key))
    links.set(key, head)
    return head
  }
  for (const row of rows) {
    const a = root(parent(row))
    const b = root(row.evidenceId ?? JSON.stringify(['miss', row.lookup.source, row.lookup.query.toLowerCase()]))
    if (a !== b) links.set(a < b ? b : a, a < b ? a : b)
  }
  const components = Object.groupBy(rows, row => root(parent(row)))
  for (const family of Object.values(components)) {
    const group = hash(JSON.stringify([...new Set(family.map(parent))].sort()))
    const pinned = new Set(family.map(row => siblings.get(parent(row))).filter(Boolean))
    assert(pinned.size <= 1, 'Conflicting upstream splits')
    const split = [...pinned][0] ?? (parseInt(group.slice(0, 8), 16) % 5 ? 'train' : 'held')
    for (const row of family) Object.assign(row, {group, split})
  }
  return rows
}

function sourceRows(dir, file, sources) {
  const folder = join(batches, dir)
  const spec = read(join(folder, 'manifest.json')).files[file]
  const bytes = readFileSync(join(folder, file))
  assert.equal(hash(bytes), spec.sha256, dir)
  const rows = lines(file.endsWith('.gz') ? gunzipSync(bytes) : bytes)
  assert.equal(rows.length, spec.rows, dir)
  sources[dir] = spec.sha256
  return rows
}

function coverage(rows) {
  const fields = {}, sources = {}
  for (const row of rows) {
    bump(fields, row.lookup.field ?? 'miss')
    bump(sources, row.sourceDataset)
  }
  const groups = Object.values(Object.groupBy(rows, r => r.group))
  return {rows: rows.length, fields, sources, groups: groups.length,
    largestGroup: Math.max(0, ...groups.map(g => g.length)),
    evidence: new Set(rows.map(r => r.evidenceId).filter(Boolean)).size,
    questions: new Set(rows.map(r => r.turns.at(-1).say.toLowerCase())).size}
}

async function main(mode = '--inspect') {
  assert(['--write', '--verify', '--inspect'].includes(mode) && process.argv.length <= 3)
  const model = 'vsaLLM', batch = 'knowledge-v1'
  const root = join(batches, model, model, batch)
  const sources = {}, related = {}, siblings = new Map()
  // Only relations-v1 shares any parent dataset (everyday-v2).
  for (const r of sourceRows('vsaLLM/deductionVSA/relations-v1', filename, related)) {
    siblings.set(parent(r), r.split)
  }
  const kb = await loadHostedKnowledge(sources), exclusions = loadExclusions()
  const rows = [], rejected = {}
  let offered = 0
  for (const sourceDataset of names) {
    for (const episode of sourceRows(sourceDataset, 'authored/train.jsonl', sources)) {
      const indexes = episode.turns.flatMap((t, i) => callsOf(t).some(isLookup) ? [i] : [])
      if (!indexes.length) continue
      const turns = episode.turns.map(({say}) => ({say}))
      const source = {sourceDataset, sourceItemId: episode.id}
      const excluded = exclusionReason({...source, id: episode.id, turns}, exclusions)
      for (const i of indexes) {
        offered++
        if (excluded) { bump(rejected, excluded); continue }
        const target = await knowledgeLabel(kb, sourceDataset, episode, episode.turns[i])
        if (target.reason) { bump(rejected, target.reason); continue }
        rows.push({id: episode.id + '-lookup-' + i, ...source,
          turns: turns.slice(0, i + 1), action: 'lookup', ...target})
      }
    }
  }
  groupKnowledge(rows, siblings)
  assert.equal(new Set(rows.map(r => r.id)).size, rows.length)
  const train = coverage(rows.filter(r => r.split === 'train'))
  const held = coverage(rows.filter(r => r.split === 'held'))
  assert(train.rows && held.rows)
  const gz = gzipSync(rows.map(r => JSON.stringify(r) + '\n').join(''), {level: 9})
  const generator = Object.fromEntries(['training/build-circuit-knowledge.mjs', 'training/circuit-hygiene.mjs',
    'src/kb/index.mjs', 'src/kb/catalog-browser.mjs', 'src/kb/commonsense.mjs', 'src/vendor/nlu/reader-input.mjs']
    .map(f => [f, hash(readFileSync(join(REPO_ROOT, f)))]))
  const manifest = {model, batch, status: 'knowledge-training-pilot', sources, related, generator, offered,
    rejected, train: train.rows, held: held.rows, coverage: {train, held},
    files: {[filename]: {sha256: hash(gz), rows: rows.length}}}
  const readme = `# vsaLLM / knowledge-v1

Astra projected ${train.rows} train and ${held.rows} diagnostic lookup decisions from ${offered} candidate turns. See manifest.json for coverage and exclusions. These are authored task annotations from the train splits of ${names.join(', ')}. Original wording, provenance and license notes remain with those batches and the sourced SOP records. No legacy prediction, reply or v7 example supplies a target.

Each decision sees only the visitor prefix through its current turn. The action, lookup, evidenceId, answer, group, split and source IDs are external supervision. A null answer requires an explicit find-only annotation and a verified miss. No negative fact follows. A positive requires a bound query, a single cited value and direct support in a named record's exact field. The two v6 language generators ask for WordNet opposites under the old generic field. Verify the opposite slot explicitly. Unsupported multi-request turns and indirect values without a direct record are omitted.

The browser catalog under nlu-demo/docs/vsaLLM/assets supplies the verified knowledgeBase. All consumed compressed domains and buckets are checked against knowledge/index.json. Exclude whole source conversations on overlap. Keep together connected conversations sharing the same SOP evidence ID or missing term. Follow existing parent splits where applicable. Otherwise hold bucket zero of the first 32 digest bits of the sorted parent group modulo five. Related wording and templates can still cross this split. These counts do not measure independent performance.

Verify from vsaLLM with node training/build-circuit-knowledge.mjs --verify.
`
  const output = {[filename]: gz, 'manifest.json': JSON.stringify(manifest, null, 2) + '\n', 'README.md': readme}
  if (mode === '--write') {
    assert(!existsSync(root))
    mkdirSync(join(root, 'fit'), {recursive: true})
    for (const [file, bytes] of Object.entries(output)) writeFileSync(join(root, file), bytes, {flag: 'wx'})
  }
  if (mode === '--verify') {
    for (const [file, bytes] of Object.entries(output)) assert.equal(hash(readFileSync(join(root, file))), hash(bytes), file)
  }
  console.log(JSON.stringify({offered, rejected, train, held, bytes: gz.length, sha256: hash(gz)}))
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) await main(process.argv[2])
