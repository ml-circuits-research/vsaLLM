// Offline projection of original user annotations, without legacy predictions.
// Only the visitor prefix through the current turn can be a model input.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gzipSync, gunzipSync} from 'node:zlib'
import {REPO_ROOT, SOPWORLDS_ROOT} from '../../scripts/workspace-root.mjs'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {exclusionReason, loadExclusions} from '../quality/circuit-hygiene.mjs'
import {dialogueDiversity} from '../quality/dialogue-diversity.mjs'

const batches = join(SOPWORLDS_ROOT, 'sop-llm-dataset/datasets/common/simulation/batches')
const model = 'vsaLLM', batch = 'updates-v1'
const root = join(batches, model, model)
const file = 'fit/train.jsonl.gz'
const prefixes = new Map([['MultiWOZ_2.2', 'multiwoz22_train_'], ['dstc8-schema-guided-dialogue', 'sgd_train_']])
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const records = bytes => bytes.toString().trim().split('\n').map(line => JSON.parse(line))
const slotKey = (source, u) => JSON.stringify([source, u.service, u.slot])
const splitOf = group => parseInt(group.slice(0, 8), 16) % 5 ? 'train' : 'held'
const bump = (counts, key) => { counts[key] = (counts[key] ?? 0) + 1 }

// Match build-circuit-dialogue.mjs, including the dataset namespace and
// original v7 train prefix. The extractor's local group omits the namespace.
function parent({sourceDataset, sourceItemId}) {
  const prefix = prefixes.get(sourceDataset)
  assert(prefix && sourceItemId.startsWith(prefix) && sourceItemId.length > prefix.length,
    'Invalid train dialogue identity')
  return hash(JSON.stringify([sourceDataset, sourceItemId]))
}

function previousParents(sources) {
  const dir = join(root, 'dialogue-v1')
  const meta = JSON.parse(readFileSync(join(dir, 'manifest.json')))
  const bytes = readFileSync(join(dir, file))
  const digest = hash(bytes)
  assert.equal(digest, meta.files[file].sha256)
  sources['vsaLLM/dialogue-v1'] = digest
  const rows = records(gunzipSync(bytes))
  assert.equal(rows.length, meta.files[file].rows)
  const used = new Map()
  for (const row of rows) {
    if (!prefixes.has(row.sourceDataset)) continue
    const group = parent(row)
    assert.equal(row.group, group, 'Sibling parent convention changed')
    assert.equal(row.split, splitOf(group), 'Sibling split convention changed')
    used.set(group, row.split)
  }
  assert(used.size, 'Missing dialogue-v1 parent identities')
  return used
}

export function projectUpdates(raw) {
  const {id, sourceDataset, sourceItemId, sourceTask} = raw
  assert(sourceTask === 'updates' && raw.updates.length >= 2)
  const group = parent(raw)
  const turns = [], remap = new Map()
  for (const [index, {say, speaker}] of raw.turns.entries()) {
    assert(speaker === 'USER' || speaker === 'SYSTEM', 'Unknown speaker')
    if (speaker !== 'USER') continue
    assert(typeof say === 'string' && say.trim(), 'Missing user utterance')
    remap.set(index, turns.length)
    turns.push({say})
  }
  // Python indexes Unicode code points. JS slice uses UTF-16 code units.
  function span({turn, start, exclusiveEnd, value}) {
    assert(remap.has(turn) && Number.isInteger(start) && Number.isInteger(exclusiveEnd))
    const say = raw.turns[turn].say
    const points = Array.from(say)
    assert(start >= 0 && start < exclusiveEnd && exclusiveEnd <= points.length)
    const first = points.slice(0, start).join('').length
    const end = points.slice(0, exclusiveEnd).join('').length
    assert(value.trim() && turns[remap.get(turn)].say.slice(first, end) === value,
      'Unverified user span')
    return {turn: remap.get(turn), start: first, exclusiveEnd: end, value}
  }
  const active = new Map()
  let gap = false, lastTurn = -1
  const updates = raw.updates.map(u => {
    const {service, slot} = u
    assert(service && slot)
    const key = slotKey(sourceDataset, u)
    const now = span(u)
    assert(now.turn >= lastTurn, 'Unordered state updates')
    lastTurn = now.turn
    const prior = active.get(key)
    const previous = u.previous ? span(u.previous) : null
    if (previous) {
      assert(previous.turn < now.turn && previous.value !== now.value &&
        JSON.stringify(previous) === JSON.stringify(prior), 'Broken replacement chain')
    } else if (prior) {
      // The annotation stopped tracking this slot in the gap. Neither
      // overwriting the old value nor assuming a reset is supported.
      gap = true
    }
    active.set(key, now)
    return {service, slot, ...now, ...(previous && {previous})}
  })
  assert.equal(lastTurn, turns.length - 1)
  return {row: {id, sourceDataset, sourceItemId, sourceTask, action: 'update', group, turns, updates}, gap}
}

function coverage(rows) {
  const bySlot = new Map(), bySource = {}
  const values = new Set(), services = new Set()
  let updates = 0, replacements = 0, replacementParents = 0, multiple = 0, exactTokenBoundaries = 0
  let turns = 0, labeled = 0
  for (const row of rows) {
    const source = row.sourceDataset
    const stats = bySource[source] ??= {parents: 0, updates: 0, replacements: 0}
    stats.parents++
    const tokens = row.turns.map(t => wordsOf(t.say))
    turns += row.turns.length
    const counts = {}
    if (row.updates.some(u => u.previous)) replacementParents++
    for (const u of row.updates) {
      const key = slotKey(source, u)
      if (!bySlot.has(key)) bySlot.set(key, {parents: new Set(), values: new Set(), updates: 0, replacements: 0})
      const slot = bySlot.get(key)
      slot.parents.add(row.group)
      slot.values.add(u.value)
      values.add(u.value)
      services.add(JSON.stringify([source, u.service]))
      bump(counts, u.turn)
      updates++
      stats.updates++
      slot.updates++
      if (u.previous) { replacements++; stats.replacements++; slot.replacements++ }
      const words = tokens[u.turn]
      if (words.some(t => t.start === u.start) && words.some(t => t.end === u.exclusiveEnd)) exactTokenBoundaries++
    }
    labeled += Object.keys(counts).length
    multiple += Object.values(counts).filter(n => n > 1).length
  }
  const slots = [...bySlot].sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0)
    .map(([key, s]) => {
      const [source, service, slot] = JSON.parse(key)
      return {source, service, slot, parents: s.parents.size, values: s.values.size,
        updates: s.updates, replacements: s.replacements}
    })
  return {parents: rows.length, turns, labeled, multiple, updates, replacements, replacementParents,
    exactTokenBoundaries, distinctValues: values.size, services: services.size, distinctSlots: slots.length,
    slotsWithReplacements: slots.filter(s => s.replacements).length, bySource, slots}
}

function build(mode) {
  assert(['--inspect', '--write', '--verify'].includes(mode))
  const pinned = readFileSync(join(batches, 'vsallm-public-train-v7/sources.json'))
  const upstream = JSON.parse(pinned)
  const sources = {'vsallm-public-train-v7/sources.json': hash(pinned)}
  const licenses = {}
  for (const {id, license, split} of upstream.sources) {
    if (!prefixes.has(id)) continue
    assert(split === 'train' && license)
    licenses[id] = license
  }
  assert.equal(Object.keys(licenses).length, prefixes.size)
  for (const [key, entry] of Object.entries(upstream.localFileHashes)) {
    if (prefixes.has(key.split(':')[0])) sources[key] = entry.sha256
  }
  const used = previousParents(sources)
  const exclusions = loadExclusions()
  const adapter = 'training/data/extract-circuit-recall.py'
  const generator = Object.fromEntries([adapter, 'training/data/build-circuit-updates.mjs',
    'training/quality/dialogue-diversity.mjs', 'training/quality/circuit-hygiene.mjs', 'src/vendor/nlu/reader-input.mjs']
    .map(path => [path, hash(readFileSync(join(REPO_ROOT, path)))]))
  const raw = records(execFileSync('python3', ['-B', join(REPO_ROOT, adapter), '--mode', 'updates'],
    {maxBuffer: 64 * 1024 * 1024, stdio: ['ignore', 'pipe', 'inherit']}))
  const offered = [], accepted = [], groups = new Set(), rejected = {}
  for (const candidate of raw) {
    const {row, gap} = projectUpdates(candidate)
    assert(!groups.has(row.group), 'Repeated upstream conversation')
    groups.add(row.group)
    offered.push(row)
    const other = used.get(row.group)
    const reason = other ? 'dialogue-v1-' + other : exclusionReason(row, exclusions) ||
      (gap ? 'unlinked-slot-reappearance' : null)
    if (reason) bump(rejected, reason)
    else accepted.push({...row, split: splitOf(row.group)})
  }
  const train = accepted.filter(r => r.split === 'train')
  const held = accepted.filter(r => r.split === 'held')
  assert(train.length && held.length)
  assert.equal(new Set(accepted.map(r => r.id)).size, accepted.length)
  const describe = rows => ({...dialogueDiversity(rows), coverage: coverage(rows)})
  const diversity = {before: describe(offered), train: describe(train), held: describe(held)}
  const seen = new Set(train.flatMap(row => row.updates.map(u => slotKey(row.sourceDataset, u))))
  const heldUnseenSlotUpdates = held.reduce((n, row) =>
    n + row.updates.filter(u => !seen.has(slotKey(row.sourceDataset, u))).length, 0)
  const gz = gzipSync(accepted.map(r => JSON.stringify(r) + '\n').join(''), {level: 9})
  const manifest = {model, batch, status: 'partial-state-supervision', sources, licenses, generator,
    exclusionFiles: exclusions.files, offered: offered.length, rejected, train: train.length, held: held.length,
    files: {[file]: {sha256: hash(gz), rows: accepted.length}}, heldUnseenSlotUpdates, diversity}
  const readme = `# vsaLLM / updates-v1

Astra projected ${train.length} train and ${held.length} diagnostic conversations from the original MultiWOZ 2.2 (MIT) and DSTC8 Schema-Guided Dialogue (CC-BY-SA-4.0) train files pinned in vsallm-public-train-v7/sources.json. Keep each row's source license and attribution. Use the original upstream annotations, without the v7 replay filter, rewritten questions or policy predictions.

Each row is one user-only conversation prefix through its last labeled update. Preserve the original utterances. At each decision show only the user turns available so far. The updates array is supervision only. Each service and slot belongs to its source dataset. Offsets are zero-based UTF-16 code units in the projected user turn, with an exclusive end. A previous span links a replacement to the latest continuously supported value for that slot. Unlinked reappearances exclude the whole conversation.

Only single-valued states with explicit user spans are supervised. SGD also requires a matching INFORM annotation. Conversations need at least two updates. Omitting system prompts can make a value ambiguous. Missing labels supply no negative examples. These are task constraints, without evidence of persistent profile traits, a recall request or authorization to reply. No answer is supplied. Dialogue diversity counts user wording and coverage reports spans, slots and replacements separately.

Parent identity is SHA-256 of JSON.stringify([sourceDataset, sourceItemId]) using the v7 prefix. Exclude both train and held parents already present in dialogue-v1 and any conversation flagged by the shared exclusion check. Bucket zero of the first 32 digest bits modulo five is held for internal diagnostics only. Verify with node training/data/build-circuit-updates.mjs --verify in vsaLLM.
`
  const output = {[file]: gz, 'manifest.json': JSON.stringify(manifest, null, 2) + '\n', 'README.md': readme}
  const dest = join(root, batch)
  if (mode === '--write') {
    assert(!existsSync(dest), 'Batch already exists')
    mkdirSync(join(dest, 'fit'), {recursive: true})
    for (const [path, data] of Object.entries(output)) writeFileSync(join(dest, path), data, {flag: 'wx'})
  }
  if (mode === '--verify') {
    for (const [path, data] of Object.entries(output)) assert.equal(hash(readFileSync(join(dest, path))), hash(data), path)
  }
  const compact = ({coverage: {slots, ...summary}, prompts}) => ({...summary, wording: prompts.normalized})
  console.log(JSON.stringify({offered: offered.length, rejected, heldUnseenSlotUpdates, bytes: gz.length,
    train: compact(diversity.train), held: compact(diversity.held)}))
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  build(process.argv[2] ?? '--inspect')
}
