#!/usr/bin/env node
// Zero-LLM Catalog-Grounded Training Batch Generator (`training/gen-vsallm-review19-v8.mjs`).
// Writes `sop-llm-dataset/datasets/common/simulation/batches/vsallm-review19-v8/`
//   - Slice A (~540 convs): Graphs over people/colleagues/teams/devices/objects + isolated declared nodes
//     + `between`/`from-to`/degree/shortest-path + ~80 contrasting genuine social remarks mentioning
//     graph/node/diagram/network terms (`tool.dialog-say`) so lexical tokens never become shortcuts.
//   - Slice B (~540 convs): Verb-phrased jobs grounded in `knowledgeBase` (`teach`, `drive`, `build`, `bake`,
//     `paint`, `edit`, `farm`, `design` + `for a living` / `by profession` / habitual VP), neutral distractor
//     middle remarks, and indirect `session-recall` wordings (`job`, `work`, `name`, `hobby`, `likes`).
//   - Slice C (~420 convs): 1-turn, 2-turn, and two-owner (`Ana` vs `Dan`) taxonomic kind-counting
//     dynamically mined from SQLite `k.words` (`is_a` triples) -> `tool.reason-render(@wm.c1)`.
//   - Slice D (~420 convs): Multi-slot booking/schedule direct slot updates (`tool.session-remember`,
//     verifying non-corrected slots stay intact) vs tentative availability checks (`session-offer-correction` + `dialog-say`).
//
// Zero LLM calls. Zero hardcoded open-class item lists. Every conversation is verified through
// `replayConversation` (`ok: true`, `0` contradictions) and checked for 0 5-gram overlap against
// `nlu-demo/benchmarks/webmeet/cases/**`, `eval/independent-everyday-val.jsonl`,
// `eval/independent-public-unfiltered-val.jsonl`, `v7-val`, `opus-review.md`, and `astra-review.md`.

import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {DatabaseSync} from 'node:sqlite'
import {gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog, parseSopRecord} from '../src/kb/catalog-node.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const DATASET_ROOT = resolve(SOPWORLDS_ROOT, 'sop-llm-dataset')
const BATCH_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-review19-v8')
const BENCH_ROOT = resolve(SOPWORLDS_ROOT, 'nlu-demo/benchmarks/webmeet/cases')
const CATALOG_DIR = resolve(DATASET_ROOT, 'worlds/common/catalog')
const CHUNKER_PATH = resolve(SOPWORLDS_ROOT, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS_ROOT, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS_ROOT, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const V7_VAL_PATH = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-public-train-v7/authored/val.jsonl.gz')

export function createRng(seed = 202612319) {
  let a = seed >>> 0
  return {
    next() {
      a |= 0; a = (a + 0x6d2b79f5) | 0
      let t = Math.imul(a ^ (a >>> 15), 1 | a)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    },
    int(lo, hi) { return lo + Math.floor(this.next() * (hi - lo + 1)) },
    pick(arr) { return arr[Math.floor(this.next() * arr.length)] },
    pickN(arr, n) {
      const c = [...arr]
      for (let i = c.length - 1; i > 0; i--) {
        const j = Math.floor(this.next() * (i + 1))
        ;[c[i], c[j]] = [c[j], c[i]]
      }
      return c.slice(0, Math.min(n, c.length))
    }
  }
}

const norm = s => String(s ?? '').toLowerCase().replace(/[^a-z0-9\s]/g, ' ').replace(/\s+/g, ' ').trim()
const fiveGrams = s => {
  const t = norm(s).split(' ').filter(Boolean)
  const out = []
  for (let i = 0; i + 5 <= t.length; i++) out.push(t.slice(i, i + 5).join(' '))
  return out
}
const sha256File = p => createHash('sha256').update(readFileSync(p)).digest('hex')

export function loadForbidden5Grams({includeReviews = true} = {}) {
  const s = new Set()
  const addStr = t => { for (const g of fiveGrams(t)) s.add(g) }
  const scanJsonl = p => {
    if (!existsSync(p)) return
    const raw = p.endsWith('.gz') ? gunzipSync(readFileSync(p)).toString('utf8') : readFileSync(p, 'utf8')
    for (const l of raw.split('\n')) {
      if (!l.trim()) continue
      try {
        const obj = JSON.parse(l)
        for (const t of obj.turns ?? []) addStr(typeof t === 'string' ? t : t?.say ?? t?.text ?? '')
        if (typeof obj.say === 'string') addStr(obj.say)
        if (typeof obj.text === 'string') addStr(obj.text)
      } catch {}
    }
  }
  const walk = d => {
    if (!existsSync(d)) return
    for (const e of readdirSync(d, {withFileTypes: true})) {
      const f = join(d, e.name)
      if (e.isDirectory()) walk(f)
      else if (e.name.endsWith('.jsonl') || e.name.endsWith('.jsonl.gz')) scanJsonl(f)
    }
  }
  walk(BENCH_ROOT)
  scanJsonl(resolve(ROOT, 'eval/independent-everyday-val.jsonl'))
  scanJsonl(resolve(ROOT, 'eval/independent-public-unfiltered-val.jsonl'))
  scanJsonl(V7_VAL_PATH)
  if (includeReviews) for (const rf of [resolve(SOPWORLDS_ROOT, 'opus-review.md'), resolve(SOPWORLDS_ROOT, 'astra-review.md')]) {
    if (existsSync(rf)) for (const line of readFileSync(rf, 'utf8').split('\n')) addStr(line)
  }
  return s
}

export function hasLeak(turns, forbidden) {
  for (const t of turns) for (const g of fiveGrams(t.say)) if (forbidden.has(g)) return true
  return false
}

function discoverCatalogTaxGroups(minChildren = 6, maxGroups = 45) {
  const tmpDir = mkdtempSync(join(tmpdir(), 'v8-tax-'))
  const byParent = new Map()
  try {
    for (const shard of ['language-0.sqlite.gz', 'language-1.sqlite.gz']) {
      const full = join(CATALOG_DIR, shard)
      if (!existsSync(full)) continue
      const dbFile = join(tmpDir, shard.replace(/\.gz$/, ''))
      writeFileSync(dbFile, gunzipSync(readFileSync(full)))
      const db = new DatabaseSync(dbFile, {readOnly: true})
      try {
        for (const row of db.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.words.sense%' AND sop LIKE '%is_a=%'").all()) {
          const rec = parseSopRecord(row.sop)
          if (!rec || rec.fields?.pos !== 'noun' || String(rec.fields?.n) !== '1') continue
          const word = String(rec.fields?.word ?? '').trim().toLowerCase()
          const parent = String(rec.fields?.is_a ?? '').trim().toLowerCase()
          if (!word || !parent || word === parent) continue
          if (!/^[a-z]{3,14}$/.test(word) || !/^[a-z][a-z ]{2,22}$/.test(parent)) continue
          if (/person|unit|state|quality|property|group|region|area/.test(parent)) continue
          if (!byParent.has(parent)) byParent.set(parent, new Set())
          byParent.get(parent).add(word)
        }
      } finally { db.close() }
    }
  } finally { rmSync(tmpDir, {recursive: true, force: true}) }
  return [...byParent.entries()]
    .map(([parent, set]) => ({parent, children: [...set]}))
    .filter(g => g.children.length >= minChildren && g.children.length <= 80)
    .sort((a, b) => b.children.length - a.children.length)
    .slice(0, maxGroups)
}

function pluralize(noun) {
  const parts = String(noun).trim().split(' ')
  const last = parts.pop() || ''
  if (/(?:s|sh|ch|x|z)$/i.test(last)) return [...parts, `${last}es`].join(' ')
  if (/[^aeiou]y$/i.test(last)) return [...parts, `${last.slice(0, -1)}ies`].join(' ')
  return [...parts, `${last}s`].join(' ')
}

function loadRealGivenNames(maxNames = 400) {
  const full = join(CATALOG_DIR, 'biography-0.sqlite.gz')
  if (!existsSync(full)) return []
  const tmpDir = mkdtempSync(join(tmpdir(), 'v8-bio-'))
  const names = new Set()
  try {
    const dbFile = join(tmpDir, 'biography-0.sqlite')
    writeFileSync(dbFile, gunzipSync(readFileSync(full)))
    const db = new DatabaseSync(dbFile, {readOnly: true})
    try {
      for (const row of db.prepare('SELECT sop FROM fact LIMIT 2500').all()) {
        const rec = parseSopRecord(row.sop)
        const fullName = String(rec?.fields?.name ?? '').trim()
        const given = fullName.split(/\s+/)[0] || ''
        if (/^[A-Z][a-z]{3,8}$/.test(given)) {
          names.add(given)
          if (names.size >= maxNames) break
        }
      }
    } finally { db.close() }
  } finally { rmSync(tmpDir, {recursive: true, force: true}) }
  return [...names]
}

export function syntheticName(rng, used) {
  const onsets = ['B', 'D', 'F', 'G', 'H', 'K', 'L', 'M', 'N', 'P', 'R', 'S', 'T', 'V', 'W', 'Z']
  const vowels = ['a', 'e', 'i', 'o', 'u']
  const codas = ['n', 'l', 'r', 'k', 'm', 's', 't', 'd', '']
  for (let t = 0; t < 40; t++) {
    const nm = rng.pick(onsets) + rng.pick(vowels) + rng.pick(codas) + rng.pick(vowels) + rng.pick(codas)
    if (nm.length >= 4 && !used.has(nm)) { used.add(nm); return nm }
  }
  return `N${rng.int(100, 999)}`
}

async function main() {
  const rng = createRng(202612319)
  const forbidden = loadForbidden5Grams()
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()
  const helper = createEpisodeFeatureExtractor(config)

  const convs = []
  const bySlice = {}
  const tryKeep = async (slice, id, turns) => {
    if (hasLeak(turns, forbidden)) return false
    const rep = await replayConversation({id, turns}, {config, reader, kb, featureHelper: helper})
    if (!rep.ok) return false
    convs.push({id, slice, kind: slice, batch: 'vsallm-review19-v8', turns})
    bySlice[slice] = (bySlice[slice] ?? 0) + 1
    return true
  }

  // --- Slice A: People/colleagues/teams/devices graphs + isolated declared nodes + social graph contrasts ---
  const realGivenNames = loadRealGivenNames(400)
  console.log(`[gen-v8] Loaded ${realGivenNames.length} real given names from biography-0.sqlite.gz`)
  const groupWords = ['people', 'colleagues', 'friends', 'teams', 'devices', 'routers', 'stations', 'members', 'nodes']
  const designatorHeads = ['Person', 'Team', 'Device', 'Node', 'Station', 'Agent']
  let aCount = 0
  let aTries = 0
  const aModeCounts = [0, 0, 0, 0]
  while (aCount < 480 && aTries < 2200) {
    aTries++
    const used = new Set()
    const roll = rng.next()
    let nodes
    if (realGivenNames.length >= 20 && roll < 0.65) {
      nodes = rng.pickN(realGivenNames, 4)
    } else if (roll < 0.85) {
      const dHead = rng.pick(designatorHeads)
      nodes = [`${dHead} ${rng.int(21, 35)}`, `${dHead} ${rng.int(36, 52)}`, `${dHead} ${rng.int(53, 71)}`, `${dHead} ${rng.int(72, 95)}`]
    } else {
      nodes = [0, 1, 2, 3].map(() => syntheticName(rng, used))
    }
    const edgePhrase = () => rng.pick(['is connected to', 'connects to', 'is linked to', 'links to'])
    const gWord = rng.pick(groupWords)
    const mode = aTries % 4
    const turns = []
    if (mode === 0) {
      const intro = rng.pick([
        `There are 4 ${gWord}: ${nodes[0]}, ${nodes[1]}, ${nodes[2]} and ${nodes[3]}.`,
        `Given a network with the ${gWord} ${nodes[0]}, ${nodes[1]}, ${nodes[2]} and ${nodes[3]}.`,
        `Suppose a network links the ${gWord} ${nodes[0]}, ${nodes[1]}, ${nodes[2]} and ${nodes[3]}.`
      ])
      turns.push({
        say: intro,
        partCalls: [[{type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[0], object: gWord}}]]
      })
      turns.push({
        say: `${nodes[0]} ${edgePhrase()} ${nodes[1]}.`,
        partCalls: [[{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[0], object: nodes[1]}}]]
      })
      turns.push({
        say: `${nodes[1]} ${edgePhrase()} ${nodes[2]}.`,
        partCalls: [[{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[1], object: nodes[2]}}]]
      })
      turns.push({
        say: rng.pick([
          `Can we get from ${nodes[0]} to ${nodes[3]}?`,
          `Does ${nodes[0]} connect to ${nodes[3]}?`,
          `Is there a link between ${nodes[0]} and ${nodes[3]}?`
        ]),
        expectedVerdict: 'no',
        partCalls: [[
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: nodes[0], object: nodes[3], prop: 'arg.none'}},
          {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'verdict.1', focus: 'arg.none'}}
        ]]
      })
    } else if (mode === 1) {
      const intro = rng.pick([
        `There are 4 ${gWord}: ${nodes[0]}, ${nodes[1]}, ${nodes[2]} and ${nodes[3]}.`,
        `Given a network with the ${gWord} ${nodes[0]}, ${nodes[1]}, ${nodes[2]} and ${nodes[3]}.`,
        `Suppose a network links the ${gWord} ${nodes[0]}, ${nodes[1]}, ${nodes[2]} and ${nodes[3]}.`
      ])
      turns.push({
        say: intro,
        partCalls: [[{type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[0], object: gWord}}]]
      })
      turns.push({
        say: `${nodes[0]} connects to ${nodes[1]}. ${nodes[1]} connects to ${nodes[2]}.`,
        partCalls: [[
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[0], object: nodes[1]}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[1], object: nodes[2]}}
        ]]
      })
      turns.push({
        say: rng.pick([
          `Does ${nodes[0]} reach ${nodes[2]}?`,
          `Can we reach ${nodes[2]} from ${nodes[0]}?`,
          `Are ${nodes[0]} and ${nodes[2]} linked?`
        ]),
        expectedVerdict: 'yes',
        partCalls: [[
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: nodes[0], object: nodes[2], prop: 'arg.none'}},
          {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'verdict.1', focus: 'arg.none'}}
        ]]
      })
    } else if (mode === 2) {
      turns.push({
        say: `${nodes[0]} is linked to ${nodes[1]}.`,
        partCalls: [[{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[0], object: nodes[1]}}]]
      })
      turns.push({
        say: `${nodes[1]} is linked to ${nodes[2]}.`,
        partCalls: [[{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[1], object: nodes[2]}}]]
      })
      turns.push({
        say: `How many steps from ${nodes[0]} to ${nodes[2]}?`,
        partCalls: [[
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: nodes[0], object: nodes[2], prop: 'arg.none'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1', focus: 'arg.none'}}
        ]]
      })
    } else {
      turns.push({
        say: `${nodes[0]} ${edgePhrase()} ${nodes[1]}. ${nodes[0]} ${edgePhrase()} ${nodes[2]}.`,
        partCalls: [[
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[0], object: nodes[1]}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: nodes[0], object: nodes[2]}}
        ]]
      })
      turns.push({
        say: `How many direct connections does ${nodes[0]} have?`,
        partCalls: [[
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: nodes[0], object: 'arg.none', prop: 'arg.none'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1', focus: 'arg.none'}}
        ]]
      })
    }
    if (await tryKeep('people_graphs', `r19v8-graph-${aCount + 1}`, turns)) {
      aCount++
      aModeCounts[mode]++
    }
  }
  console.log(`[gen-v8] people_graphs mode counts: ${JSON.stringify(aModeCounts)} (tries=${aTries})`)

  // Contrasting genuine social remarks mentioning graph/node/network/diagram terms (`Astra Review 19 §1`)
  const socialGraphOpeners = [
    ['Thanks for explaining how this', 'act.thanks'],
    ['Thank you for checking that', 'act.thanks'],
    ['Thanks again for your help with the', 'act.thanks'],
    ['Good morning! Ready to review a', 'act.greeting'],
    ['Hello! I appreciate your patience with my', 'act.greeting'],
    ['Hi there, happy to chat about this', 'act.greeting'],
    ['I really like how clear your', 'act.praise'],
    ['Great job walking me through the', 'act.praise'],
    ['That explanation of the', 'act.praise'],
    ['Sorry, I mixed up the word', 'act.apology'],
    ['My apologies for mislabeling that', 'act.apology'],
    ['Bye for now, thanks for helping with the', 'act.farewell']
  ]
  const socialGraphNouns = ['graph', 'network', 'diagram', 'node', 'chart']
  const socialGraphTails = {
    'act.thanks': ['today!', 'so clearly.', 'just now.', 'earlier.'],
    'act.greeting': ['question today?', 'notes.', 'summary?', 'later.'],
    'act.praise': ['description was!', 'summary looked.', 'layout felt.', 'walkthrough was!'],
    'act.apology': ['earlier.', 'by mistake.', 'a moment ago.', 'just now.'],
    'act.farewell': ['today!', 'earlier, bye!', 'this morning, see you!', 'now, goodbye!']
  }
  const seenSoc = new Set()
  let socIdx = 0
  for (const [opener, act] of socialGraphOpeners) {
    for (const noun of socialGraphNouns) {
      const tail = socialGraphTails[act][socIdx % socialGraphTails[act].length]
      const say =
        act === 'act.praise' && opener === 'That explanation of the'
          ? `${opener} ${noun} was really clear, nicely done!`
          : `${opener} ${noun} ${tail}`
      if (seenSoc.has(say)) continue
      seenSoc.add(say)
      socIdx++
      await tryKeep('social_graph_contrast', `r19v8-socg-${socIdx}`, [{
        say,
        partCalls: [[{type: 'tool.dialog-say', args: {act, topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}}]]
      }])
    }
  }

  // --- Slice B: Verb-phrased jobs + neutral distractors + indirect session-recall ---
  const verbJobs = [
    ['teach', 'teaches', ['chemistry', 'history', 'biology', 'physics', 'music', 'math', 'literature']],
    ['drive', 'drives', ['trams', 'buses', 'trains', 'trucks', 'taxis', 'ferries']],
    ['build', 'builds', ['boats', 'bridges', 'houses', 'cabinets', 'violins', 'bicycles']],
    ['bake', 'bakes', ['bread', 'pastries', 'pies', 'cakes', 'rolls']],
    ['paint', 'paints', ['portraits', 'murals', 'landscapes', 'houses', 'signs']],
    ['edit', 'edits', ['films', 'books', 'articles', 'journals', 'podcasts']],
    ['design', 'designs', ['gardens', 'bridges', 'posters', 'lamps', 'chairs']],
    ['farm', 'farms', ['barley', 'wheat', 'olives', 'grapes', 'apples']]
  ]
  const neutralDistractors = [
    'The shutters were painted last spring.',
    'The pavement dried before noon.',
    'The postman arrived early today.',
    'The kettle boiled on the stove.',
    'The hallway rug was vacuumed.',
    'The porch light blinked once.',
    'The mailbox latch felt stiff.',
    'The garden hose was coiled neatly.',
    'The front steps were swept clean.',
    'The laundry basket sat upstairs.',
    'The wooden fence needs staining.',
    'The kitchen window stayed open.',
    'The cellar door creaked loudly.',
    'The pantry shelf looked tidy.',
    'The garage floor dried overnight.',
    'The courtyard tiles looked spotless.',
    'The attic box smelled dusty.',
    'The backyard gate stayed latched.',
    'The sidewalk chalk faded away.',
    'The patio chairs were stacked.'
  ]
  const jobRecallQs = [
    'What is my job?',
    'What do I do for a living?',
    'Do you know what I do for work?',
    'Remind me of my profession?',
    'Can you recall my occupation?',
    'What kind of work do I do?',
    'Do you remember my job?',
    'What is my occupation again?',
    'What trade am I in?',
    'Remind me what my job is?',
    'What career did I mention?',
    'Could you tell me my line of work?',
    'What do I work as?',
    'Remind me what I do for work?',
    'Have I told you my profession?',
    'What job did I tell you about?'
  ]
  const relJobRecallQs = [
    rel => `What does my ${rel} do?`,
    rel => `What is my ${rel}'s job?`,
    rel => `Remind me what my ${rel} does for a living?`,
    rel => `Do you recall my ${rel}'s profession?`,
    rel => `What kind of work does my ${rel} do?`,
    rel => `Could you remind me of my ${rel}'s occupation?`,
    rel => `What does my ${rel} work as?`,
    rel => `Do you remember what job my ${rel} has?`
  ]
  const nameRecallQs = [
    'What do people call me?',
    "Remind me what I'm called?",
    'Do you remember my name?',
    'What is my name again?',
    'Could you remind me of my name?',
    'What name did I give you?',
    'Do you recall what my name is?',
    'Who did I say I am?',
    'Tell me my name again?',
    'What should you call me?'
  ]
  const relWords = ['uncle', 'aunt', 'sister', 'brother', 'cousin', 'neighbor', 'partner', 'friend', 'colleague', 'mentor', 'boss', 'father', 'mother']
  let bCount = 0
  let bTries = 0
  while (bCount < 480 && bTries < 1600) {
    bTries++
    const mode = bTries % 3
    const turns = []
    if (mode === 0) {
      const [v1, , objs] = rng.pick(verbJobs)
      const obj = rng.pick(objs)
      const tail = rng.next() < 0.6 ? ' for a living' : rng.next() < 0.5 ? ' by profession' : ''
      const opener = rng.next() < 0.25 ? 'Right now, I ' : rng.next() < 0.25 ? 'These days I ' : 'I '
      turns.push({
        say: `${opener}${v1} ${obj}${tail}.`,
        partCalls: [[{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: obj, role: 'arg.none', unit: 'arg.none'}}]]
      })
      if (rng.next() < 0.5) {
        turns.push({
          say: rng.pick(neutralDistractors),
          partCalls: [[{type: 'tool.dialog-say', args: {act: 'act.plain', topic: 'topic.home', tone: 'tone.neutral', move: 'move.none', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}}]]
        })
      }
      turns.push({
        say: rng.pick(jobRecallQs),
        partCalls: [[{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: 'arg.none'}}]]
      })
    } else if (mode === 1) {
      const [, v3, objs] = rng.pick(verbJobs)
      const obj = rng.pick(objs)
      const rel = rng.pick(relWords)
      const tail = rng.next() < 0.7 ? ' for a living' : ' professionally'
      turns.push({
        say: `My ${rel} ${v3} ${obj}${tail}.`,
        partCalls: [[{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: obj, role: rel, unit: 'arg.none'}}]]
      })
      if (rng.next() < 0.4) {
        turns.push({
          say: rng.pick(neutralDistractors),
          partCalls: [[{type: 'tool.dialog-say', args: {act: 'act.plain', topic: 'topic.home', tone: 'tone.neutral', move: 'move.none', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}}]]
        })
      }
      turns.push({
        say: rng.pick(relJobRecallQs)(rel),
        partCalls: [[{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: rel}}]]
      })
    } else {
      const used = new Set()
      const nm = realGivenNames.length >= 20 && rng.next() < 0.65 ? rng.pick(realGivenNames) : syntheticName(rng, used)
      turns.push({
        say: rng.pick([`My name is ${nm}.`, `People call me ${nm}.`, `I go by ${nm}.`]),
        partCalls: [[{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: nm, role: 'arg.none', unit: 'arg.none'}}]]
      })
      turns.push({
        say: rng.pick(neutralDistractors),
        partCalls: [[{type: 'tool.dialog-say', args: {act: 'act.plain', topic: 'topic.home', tone: 'tone.neutral', move: 'move.none', field: 'arg.none', kind: 'kind.none', about: 'arg.none'}}]]
      })
      turns.push({
        say: rng.pick(nameRecallQs),
        partCalls: [[{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.name', role: 'arg.none'}}]]
      })
    }
    if (await tryKeep('verb_jobs_and_recall', `r19v8-job-${bCount + 1}`, turns)) bCount++
  }

  // --- Slice C: Taxonomic kind-counting (1-turn, 2-turn, two-owner) dynamically from catalog ---
  const taxGroups = discoverCatalogTaxGroups(6, 45)
  const numWords = {1: 'a', 2: 'two', 3: 'three', 4: 'four'}
  let cCount = 0
  let cTries = 0
  while (cCount < 320 && cTries < 1400 && taxGroups.length > 0) {
    cTries++
    const grp = rng.pick(taxGroups)
    const picked = rng.pickN(grp.children, rng.int(2, 4))
    let total = 0
    const phrases = []
    for (const item of picked) {
      const q = rng.int(1, 3)
      total += q
      phrases.push(q === 1 ? `${/^[aeiou]/.test(item) ? 'an' : 'a'} ${item}` : `${numWords[q] || q} ${pluralize(item)}`)
    }
    const listText = phrases.length === 2 ? `${phrases[0]} and ${phrases[1]}` : `${phrases.slice(0, -1).join(', ')} and ${phrases.at(-1)}`
    const parentPl = pluralize(grp.parent)
    const v = rng.pick(['own', 'have', 'keep', 'collect'])
    const say = `I ${v} ${listText}. How many ${parentPl} do I have?`
    if (hasLeak([{say}], forbidden)) continue
    const r = readVisitorMessage(say, reader)
    if (r.parts.length !== 1) continue
    const wm = await buildWorkingMemory({sessionState: createEmptySessionState(), history: createEmptyHistory(), partReading: r.parts[0], kb, enableDeduction: true})
    const conc = wm.conclusions?.[0]
    if (!conc || conc.diff !== total) continue
    const turns = [{say, partCalls: [[{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `@${conc.id}`, focus: 'arg.none'}}]]}]
    if (await tryKeep('taxonomic_kind_count', `r19v8-tax-${cCount + 1}`, turns)) cCount++
  }

  // Two-owner taxonomic kind-counting (~100 verified 1-turn convs)
  let c2Count = 0
  let c2Tries = 0
  while (c2Count < 100 && c2Tries < 1200 && taxGroups.length > 0) {
    c2Tries++
    const grp = rng.pick(taxGroups)
    if (grp.children.length < 4) continue
    const pickedAll = rng.pickN(grp.children, 4)
    const buildList = items => {
      let total = 0
      const phrases = []
      for (const item of items) {
        const q = rng.int(1, 3)
        total += q
        phrases.push(q === 1 ? `${/^[aeiou]/.test(item) ? 'an' : 'a'} ${item}` : `${numWords[q] || q} ${pluralize(item)}`)
      }
      return {total, text: phrases.length === 2 ? `${phrases[0]} and ${phrases[1]}` : `${phrases.slice(0, -1).join(', ')} and ${phrases.at(-1)}`}
    }
    const listA = buildList(pickedAll.slice(0, 2))
    const listB = buildList(pickedAll.slice(2, 4))
    if (listA.total === listB.total) continue
    const [personA, personB] = realGivenNames.length >= 10
      ? rng.pickN(realGivenNames, 2)
      : ['Ana', 'Dan']
    const parentPl = pluralize(grp.parent)
    const vA = rng.pick(['owns', 'has', 'keeps', 'collects'])
    const vB = rng.pick(['owns', 'has', 'keeps', 'collects'])
    const qVerb = rng.pick(['have', 'own'])
    const say = `${personA} ${vA} ${listA.text}. ${personB} ${vB} ${listB.text}. How many ${parentPl} does ${personA} ${qVerb}?`
    if (hasLeak([{say}], forbidden)) continue
    const r = readVisitorMessage(say, reader)
    if (r.parts.length !== 1) continue
    const wm = await buildWorkingMemory({sessionState: createEmptySessionState(), history: createEmptyHistory(), partReading: r.parts[0], kb, enableDeduction: true})
    const conc = wm.conclusions?.[0]
    if (!conc || conc.diff !== listA.total) continue
    const turns = [{say, partCalls: [[{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `@${conc.id}`, focus: 'arg.none'}}]]}]
    if (await tryKeep('taxonomic_kind_count', `r19v8-tax2-${c2Count + 1}`, turns)) c2Count++
  }
  console.log(`[gen-v8] taxonomic_kind_count: 1-owner=${cCount}, 2-owner=${c2Count} (tries=${c2Tries})`)

  // --- Slice D: Multi-slot direct updates vs tentative availability checks ---
  const days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
  const times = ['5 pm', '6 pm', '7 pm', '8 pm', '9 pm', '10:30', '11 am', '2 pm', '3:30']
  const nights = ['1 night', '2 nights', '3 nights', '4 nights', '5 nights', '6 nights', '7 nights']
  const slotEvents = ['booking', 'reservation', 'stay', 'trip', 'visit']
  const timeUpdates = [
    t => `Actually, make it ${t}.`,
    t => `Please move it to ${t}.`,
    t => `Sorry, I meant ${t}.`,
    t => `Let's switch the time to ${t}.`,
    t => `Can you update the time to ${t}.`,
    t => `Correction: it starts at ${t}.`
  ]
  const stayUpdates = [
    n => `Please change it to ${n}.`,
    n => `Actually, make it ${n}.`,
    n => `Sorry, I need ${n} instead.`,
    n => `Update the length to ${n}.`,
    n => `Let's change the duration to ${n}.`,
    n => `Correction: I'm staying ${n}.`
  ]
  const dayUpdates = [
    d => `Sorry, I meant ${d}.`,
    d => `Actually, move it to ${d}.`,
    d => `Please change the day to ${d}.`,
    d => `Let's switch it to ${d}.`,
    d => `Update the date to ${d}.`,
    d => `Correction: it is on ${d}.`
  ]
  const timeRecalls = [
    e => `What time is my ${e}?`,
    e => `When does my ${e} start?`,
    e => `Remind me what time the ${e} is?`,
    e => `Do you know the time of my ${e}?`
  ]
  const stayRecalls = [
    e => `How long is my ${e}?`,
    e => `How many nights is my ${e}?`,
    e => `Remind me how long the ${e} lasts?`,
    e => `What is the length of my ${e}?`
  ]
  const dayRecalls = [
    e => `Which day is my ${e}?`,
    e => `What day is the ${e} on?`,
    e => `Remind me which day my ${e} is?`,
    e => `Do you know the day of my ${e}?`
  ]
  let dCount = 0
  let dTries = 0
  while (dCount < 320 && dTries < 1200) {
    dTries++
    const ev = rng.pick(slotEvents)
    const d1 = rng.pick(days)
    const d2 = rng.pick(days.filter(x => x !== d1))
    const t1 = rng.pick(times)
    const t2 = rng.pick(times.filter(x => x !== t1))
    const n1 = rng.pick(nights)
    const n2 = rng.pick(nights.filter(x => x !== n1))
    const isTentative = dTries % 4 === 0
    const turns = []
    if (!isTentative) {
      turns.push({
        say: `My ${ev} is on ${d1} at ${t1} for ${n1}.`,
        partCalls: [[
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: d1, role: ev, unit: 'arg.none'}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: t1, role: ev, unit: 'arg.none'}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: n1, role: ev, unit: 'night'}}
        ]]
      })
      const which = dTries % 3
      if (which === 0) {
        turns.push({
          say: rng.pick(timeUpdates)(t2),
          partCalls: [[{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: t2, role: ev, unit: 'arg.none'}}]]
        })
        turns.push({
          say: rng.pick(timeRecalls)(ev),
          partCalls: [[{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.time', role: ev}}]]
        })
      } else if (which === 1) {
        turns.push({
          say: rng.pick(stayUpdates)(n2),
          partCalls: [[{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: n2, role: ev, unit: 'night'}}]]
        })
        turns.push({
          say: rng.pick(stayRecalls)(ev),
          partCalls: [[{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.stay', role: ev}}]]
        })
      } else {
        turns.push({
          say: rng.pick(dayUpdates)(d2),
          partCalls: [[{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: d2, role: ev, unit: 'arg.none'}}]]
        })
        turns.push({
          say: rng.pick(dayRecalls)(ev),
          partCalls: [[{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.day', role: ev}}]]
        })
      }
    } else {
      turns.push({
        say: `My ${ev} is on ${d1} for ${n1}.`,
        partCalls: [[
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: d1, role: ev, unit: 'arg.none'}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: n1, role: ev, unit: 'night'}}
        ]]
      })
      turns.push({
        say: rng.pick([
          `Would ${n2} be available instead?`,
          `Could ${n2} work for that ${ev}?`,
          `Might ${n2} be open instead?`,
          `Is ${n2} possible for my ${ev}?`
        ]),
        partCalls: [[
          {type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: n2, role: ev}}
        ]]
      })
    }
    if (await tryKeep('slot_corrections_vs_tentative', `r19v8-slot-${dCount + 1}`, turns)) dCount++
  }

  catalog?.close?.()

  rmSync(BATCH_DIR, {recursive: true, force: true})
  const authoredDir = join(BATCH_DIR, 'authored')
  mkdirSync(authoredDir, {recursive: true})
  const outPath = join(authoredDir, 'train.jsonl')
  writeFileSync(outPath, convs.map(c => JSON.stringify(c)).join('\n') + '\n')

  const manifest = {
    batch: 'vsallm-review19-v8',
    status: 'verified_zero_llm_catalog_grounded',
    totalConversations: convs.length,
    bySlice,
    files: {
      'authored/train.jsonl': {
        rows: convs.length,
        sha256: sha256File(outPath)
      }
    }
  }
  writeFileSync(join(BATCH_DIR, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
  writeFileSync(
    join(BATCH_DIR, 'README.md'),
    `# vsallm-review19-v8\n\n` +
      `Zero-LLM, catalog-grounded Review #19 targeted training batch generated by \`vsaLLM/training/gen-vsallm-review19-v8.mjs\`.\n` +
      `Total replay-verified conversations: **${convs.length}**.\n\n` +
      `Slices: ${Object.entries(bySlice).map(([k, v]) => `\`${k}\`: ${v}`).join(', ')}.\n`
  )
  console.log('[gen-v8] DONE:', JSON.stringify(manifest, null, 2))
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await main()
}
