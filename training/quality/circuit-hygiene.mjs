// Offline pre-fit check. Never export indexed evaluation text or use it as model input.
import {createHash} from 'node:crypto'
import {readFileSync, readdirSync} from 'node:fs'
import {basename, dirname, join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gunzipSync} from 'node:zlib'
import {REPO_ROOT, SOPWORLDS_ROOT} from '../../scripts/workspace-root.mjs'

const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const isRows = path => /\.jsonl(?:\.gz)?$/.test(path)
const isValidation = path => /^(?:val|validation|dev|holdout)(?:[-.].*)?\.jsonl(?:\.gz)?$/.test(basename(path))
const trainingFile = 'fit/train.jsonl.gz'

function parse(text, filename) {
  // JSON.parse can include a snippet of the offending row in its error.
  try { return JSON.parse(text) }
  catch { throw new Error('Invalid JSON in ' + filename) }
}

function readJson(path) {
  return parse(readFileSync(path, 'utf8'), path)
}

function scanRows(path, entry, visit) {
  const bytes = readFileSync(path)
  if (entry !== undefined && entry?.sha256 !== sha(bytes)) throw new Error('SHA-256 mismatch in ' + path)
  const text = new TextDecoder('utf8', {fatal: true}).decode(path.endsWith('.gz') ? gunzipSync(bytes) : bytes)
  let rows = 0
  for (const line of text.split('\n')) {
    if (!line.trim()) continue
    const row = parse(line, path)
    if (!row || typeof row !== 'object' || Array.isArray(row)) throw new Error('Invalid record in ' + path)
    visit(row)
    rows++
  }
  if (!rows) throw new Error('Empty input file ' + path)
  if (entry !== undefined && entry?.rows !== rows) throw new Error('Row count mismatch in ' + path)
  return rows
}

function* walk(dir) {
  for (const entry of readdirSync(dir, {withFileTypes: true})) {
    if (entry.isDirectory()) yield* walk(join(dir, entry.name))
    else if (entry.isFile()) yield join(dir, entry.name)
  }
}

// Preserve both historical tokenizations: replay-and-pack splits apostrophes,
// while the vsallm-dev builder retains a contraction as one word.
const normalize = text => text.normalize('NFKC').toLowerCase().trim().replace(/\s+/g, ' ')
function* fiveWords(text) {
  const words = text.match(/[a-z0-9]+/g) ?? []
  const variants = [words]
  if (text.includes("'")) variants.push(text.match(/[a-z0-9]+(?:'[a-z0-9]+)?/g) ?? [])
  if (/[^\x00-\x7f]/.test(text)) variants.push(text.match(/[\p{L}\p{M}\p{N}]+/gu) ?? [])
  for (const group of variants) {
    for (let i = 0; i + 5 <= group.length; i++) yield group.slice(i, i + 5).join(' ')
  }
}

const inputFields = new Set(['say', 'visitor', 'text', 'sentence', 'prompt', 'request', 'user',
  'message', 'input', 'question', 'content', 'utterance', 'open', 'recall', 't1', 't2', 't3'])
const sequences = new Set(['turns', 'messages', 'texts', 'parts', 'branches', 'transcript', 'history'])

function indexInputs(value, add) {
  if (typeof value === 'string') return add(value)
  if (Array.isArray(value)) {
    for (const item of value) {
      // A WebMeet turn may be split into literal and name segments.
      if (Array.isArray(item)) add(item.map(s => typeof s === 'string' ? s : s?.text ?? '').join(''))
      else indexInputs(item, add)
    }
    return
  }
  if (!value || typeof value !== 'object') return
  for (const [key, item] of Object.entries(value)) {
    if (inputFields.has(key)) indexInputs(item, add)
    if (sequences.has(key)) {
      const parts = []
      indexInputs(item, text => parts.push(text))
      for (const text of parts) add(text)
      // The same upstream prompt can be split into turns in only one corpus.
      if (parts.length > 1) add(parts.join(' '))
    }
  }
}

function identity(value) {
  if (typeof value === 'string' || Number.isSafeInteger(value)) return String(value).trim()
  return ''
}

// The original public dev builder prefixes upstream IDs with "train:".
// Normalize this *inside* the dataset namespace to avoid conflating row 7
// from one provider with row 7 from another.
function itemKey(dataset, id) {
  return JSON.stringify([dataset.toLowerCase(), id.replace(/^train:/, '')])
}

export function loadExclusions({workspaceRoot = SOPWORLDS_ROOT, repoRoot = REPO_ROOT} = {}) {
  const cases = resolve(workspaceRoot, 'nlu-demo/benchmarks/webmeet/cases')
  const local = resolve(repoRoot, 'eval')
  const batches = resolve(workspaceRoot, 'sop-llm-dataset/datasets/common/simulation/batches')
  const sources = new Map()
  const addManifest = (dir, accept) => {
    const {files = {}} = readJson(join(dir, 'manifest.json'))
    for (const [name, spec] of Object.entries(files)) {
      if (accept(name)) sources.set(join(dir, name), spec)
    }
  }
  // Explicit requirements prevent a missing suite from silently relaxing the gate.
  for (const file of ['vsallm-dev/conversations.jsonl', 'vsallm-dev/fact-reading-40.jsonl',
    'jsminibrain-dev/cases.jsonl', 'jsminibrain-dev/repair-cases.jsonl']) {
    sources.set(join(cases, file), undefined)
  }
  for (const file of walk(cases)) {
    if (basename(file) === 'manifest.json') addManifest(dirname(file), isRows)
    if (isRows(file) && !sources.has(file)) sources.set(file, undefined)
  }
  const publicVal = readJson(join(local, 'independent-public-unfiltered-val.manifest.json'))
  sources.set(join(local, 'independent-public-unfiltered-val.jsonl'), {rows: publicVal.count, sha256: publicVal.sha256})
  sources.set(join(local, 'independent-everyday-val.jsonl'), undefined)
  for (const file of walk(local)) if (isRows(file) && !sources.has(file)) sources.set(file, undefined)
  for (const name of ['vsallm-core-v1/authored/val.jsonl', 'vsallm-generic-v6/authored/val.jsonl',
    'vsallm-public-train-v7/authored/val.jsonl.gz']) sources.set(join(batches, name), undefined)
  for (const name of readdirSync(batches)) {
    if (!/^vsallm(?:-|$)/i.test(name)) continue
    for (const file of walk(join(batches, name))) {
      if (basename(file) === 'manifest.json') addManifest(dirname(file), isValidation)
      if (isValidation(file) && !sources.has(file)) sources.set(file, undefined)
    }
  }

  const ids = new Set()
  const sourceIds = new Set()
  const turns = new Set()
  const grams = new Set()
  function add(text) {
    const n = normalize(text)
    if (!n) return
    turns.add(n)
    for (const g of fiveWords(n)) grams.add(g)
  }
  function index(row) {
    const id = identity(row?.id)
    const sourceId = identity(row?.sourceItemId)
    const dataset = identity(row?.sourceDataset)
    if (id) ids.add(id)
    if (sourceId && dataset) sourceIds.add(itemKey(dataset, sourceId))
    else if (sourceId) ids.add(sourceId)
    indexInputs(row, add)
  }
  for (const [file, spec] of sources) scanRows(file, spec, index)
  for (const file of walk(cases)) {
    if (!file.endsWith('.json') || ['manifest.json', 'sources.json'].includes(basename(file))) continue
    const data = readJson(file)
    for (const row of Array.isArray(data) ? data : [data]) index(row)
  }
  if (!grams.size) throw new Error('No five-word exclusions indexed')
  return Object.freeze({
    files: sources.size,
    check(row, texts) {
      const id = identity(row.sourceItemId)
      if (ids.has(id) || ids.has(identity(row.id)) || sourceIds.has(itemKey(identity(row.sourceDataset), id))) {
        return 'source-item-overlap'
      }
      for (const text of texts) {
        const n = normalize(text)
        if (turns.has(n)) return 'exact-turn-overlap'
        for (const g of fiveWords(n)) if (grams.has(g)) return 'five-word-overlap'
      }
      return null
    }
  })
}

// Accept resolved canonical inputs only. The producer must apply an exclusion
// to the entire source family before generating variations or splitting roles.
export function exclusionReason(row, exclusions) {
  if (!row || typeof row !== 'object' || Array.isArray(row)) return 'invalid-row'
  const texts = []
  if ('say' in row) texts.push(row.say)
  if ('turns' in row) {
    if (!Array.isArray(row.turns) || !row.turns.length) return 'missing-input'
    for (const turn of row.turns) texts.push(turn?.say)
  }
  if (!texts.length || texts.some(text => typeof text !== 'string' || !text.trim())) return 'missing-input'
  if (typeof row.sourceDataset !== 'string' || !row.sourceDataset.trim() || !identity(row.sourceItemId)) {
    return 'missing-provenance'
  }
  if (row.turns?.length > 1) texts.push(row.turns.map(t => t.say).join(' '))
  return exclusions.check(row, texts)
}

export function checkBatch(batch, exclusions) {
  const manifest = readJson(join(batch, 'manifest.json'))
  const spec = manifest.files?.[trainingFile]
  if (!spec) throw new Error('Missing manifest entry for ' + trainingFile)
  const rejected = {}
  const rows = scanRows(join(batch, trainingFile), spec, row => {
    const reason = exclusionReason(row, exclusions)
    if (reason) rejected[reason] = (rejected[reason] ?? 0) + 1
  })
  return {ok: !Object.keys(rejected).length, rows, sha256: spec.sha256, rejected}
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    if (process.argv.length !== 3) throw new Error('Usage: node training/circuit-hygiene.mjs BATCH')
    const result = checkBatch(resolve(process.argv[2]), loadExclusions())
    console.log(JSON.stringify(result))
    if (!result.ok) process.exitCode = 1
  } catch (error) {
    console.error(error.message)
    process.exitCode = 1
  }
}
