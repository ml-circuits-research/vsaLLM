#!/usr/bin/env node
// V4 Capability Training Batch Generator & Zero-Leak Oracle Verifier (`training/gen-vsallm-capabilities-v5.mjs`).
//
// Generates `3,600` diverse, oracle-verified, replay-checked multi-turn conversations for
// `sop-llm-dataset/datasets/common/simulation/batches/vsallm-capabilities-v5/authored/train.jsonl`
// across the 6 V4 capability slices:
//   1. `choice_lexical_and_relation_qa` (`600` convs): offered option lists (`among/between "A", "B", and "C"`),
//      WordNet 3.1 + derivational antonyms, hypernyms, ConceptNet 5.7 relations, 4-word odd-one-out, and
//      honest abstentions on absent/rare words (strictly disjoint from `vsallm-dev` lexical items).
//   2. `word_graphs_dijkstra_and_degree` (`600` convs): multi-sentence turns of `"<label> <id> is connected to <label> <id>"`,
//      `"edge between X and Y"` (optional weight), reachability (`yes`/`no`), BFS hop distance, weighted Dijkstra
//      shortest-path cost, direct-edge adjacency, and node degree / isolated-vertex degree-0 queries.
//   3. `story_rates_fractions_and_ledgers` (`600` convs): declarative unit-rate setup turns (`earns $X per hour`,
//      `drives Y km an hour`, `saves Z euros per week` — `0` premature `reason-calc` on setup turns!) followed by
//      duration/change turns (`45 minutes`, `N hours/weeks`), fractions (`half`, `a third`, `a quarter` of remaining),
//      percentages (`N% of`, `N% more/less`), and multi-item budget/capacity ledgers.
//   4. `spatial_8dir_clock_and_temporal` (`600` convs): multi-sentence 8-direction + clock-face (`12/3/6/9 o'clock`,
//      `presents <dir> to`, `the object labeled X` / `the agent X`) spatial chains with inverse 8-direction queries,
//      relative time anchors (`yesterday < this morning < this afternoon < this evening`), narrative `before`/`after`
//      event sequence ordering, and container `fits inside` chains.
//   5. `booking_kinship_and_public_kb` (`700` convs): multi-domain elliptical restaurant/hotel/train/flight slot
//      updates (`cuisine`, `area/location`, `price_range`, `stars`, `party_size`, `day`, `time/leave_at/arrive_by`,
//      `stay`, `destination`, `departure`) queried via `"What <slot> did I decide/settle on?"`, verb-object/PP/coordinated
//      narrative kinship with gender propagation, and 2–3 persona facts followed by public KB questions (`0` `@wm.n*`,
//      plus honest abstentions when outside compact KB).
//   6. `multisentence_rules_and_beliefs` (`500` convs): 2–4 sentence ProofWriter/RuleTaker-style conjunctive & negative
//      deductive rules (`yes` / `no` / `open_world_unknown` + framing prefixes) and `bAbI 1–3` object pickup/drop/movement
//      + `before <place>` + `ToMi` 1st/2nd-order witness beliefs (`rop.belief` + `scope.believe`).
//
// Enforces:
//   - `maxExactSentenceRepeat <= 10` (`<= 15`), `0` Turn-0 collisions
//   - `@wm.*` target `pos1Share <= 0.45` (`item2PlusShare >= 0.55`)
//   - `0` `host.rejection` targets, `0` `@wm.n*` wires on public KB turns, `0` `str()` slots on `wm.*`/`@v*` wires
//   - `0` 5-word overlaps against `vsallm-dev/**`, `independent-everyday-val.jsonl`, `nlu-demo/benchmarks/webmeet/cases/**`,
//     `opus-review.md`, `astra-review.md`, `astra-opinion.md`, and `jsMiniBrain.md`.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {dirname, join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {
  createKnowledgeBase,
  loadCommonsense,
  inferKinshipClosure,
  inferSpatialClosure,
  lookupSpatialRelation
} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const DATASET_ROOT = resolve(SOPWORLDS, 'sop-llm-dataset')
const BENCHMARKS_ROOT = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
const VSALLM_DEV_DIR = join(BENCHMARKS_ROOT, 'vsallm-dev')
const INDEP_VAL_PATH = resolve(ROOT, 'eval/independent-everyday-val.jsonl')
const DEFAULT_BATCH_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-capabilities-v5')

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

// >= 5 Held-Out Phrasing Templates per slice, reserved strictly OUTSIDE `train.jsonl`!
export const HELD_OUT_TEMPLATES_V5 = Object.freeze({
  choice_lexical_and_relation_qa: [
    'Weighing the choices "{a}", "{b}", and "{c}", pick the true opposite of "{t}".',
    'Out of "{a}", "{b}", and "{c}", identify which umbrella category covers "{t}".',
    'Inspect "{w1}", "{w2}", "{w3}", and "{w4}" — single out whichever term breaks the set.',
    'From the trio "{a}", "{b}", or "{c}", select the object customarily employed for {act}.',
    'Look up the obscure coinage "{rare}" in your lexical dictionary and state its antonym.'
  ],
  word_graphs_dijkstra_and_degree: [
    'Undirected links join {u} with {v} at cost {w1} and {v} with {z} at cost {w2}.',
    'Report the lowest total link weight needed to traverse from {u} over to {z}.',
    'State the exact vertex degree counted on {u} inside that link topology.',
    'Check whether a single direct link connects {u} straight to {z} without hops.',
    'Determine if an unbroken chain of edges connects {u} across to {z}.'
  ],
  story_rates_fractions_and_ledgers: [
    '{p} bills {r} dollars an hour whenever restoring antique clocks.',
    'Across {m} minutes of clockwork repair on Thursday, what fee did {p} earn?',
    'Having filled {k} leaves of a {tot}-leaf album, {p} completed a third of what remained.',
    'Reduce the {base}-euro workshop quote by {pct}% and report the discounted price.',
    'Combine the crates stored in {a} and {b}, then deduct {d} damaged crates.'
  ],
  spatial_8dir_clock_and_temporal: [
    'The token labeled {a} sits at the 3 o\'clock bearing relative to token {b}.',
    'Viewed from the agent {b}, in which compass or tabletop direction lies agent {a}?',
    '{p} visited the {r1} yesterday morning and moved into the {r2} this evening.',
    'Prior to entering the {r2}, which chamber had {p} occupied earlier?',
    'Because the {s1} tucks inside the {s2} and {s2} fits in {s3}, can {s1} fit in {s3}?'
  ],
  booking_kinship_and_public_kb: [
    'Reserve a {cuisine} dinner spot in the {area} part of town for {n} diners at {clk}.',
    'On second thought, shift our seating to {clk2} for {n2} guests instead.',
    'Looking back at my reservation notes, which cuisine did I settle upon?',
    '{p1} mended the coat of her brother {p2}, while {p2}\'s daughter {p3} watched.',
    'Stepping outside my personal profile, name the sovereign country containing {city}.'
  ],
  multisentence_rules_and_beliefs: [
    'Every item that is both {a1} and {a2} invariably counts as {a3} as well.',
    'Evaluate strictly from those statements whether the claim holds: {ent} is {a3}.',
    'Nothing classified as {k1} ever carries the quality {a3} under these rules.',
    '{p1} exited the {r1}, after which {p2} shifted the {obj} over into the {c2}.',
    'Upon returning, where will {p1} assume the {obj} is still resting?'
  ]
})

function createRng(seedNum = 202612305) {
  let a = seedNum >>> 0
  return {
    next() {
      a |= 0
      a = (a + 0x6d2b79f5) | 0
      let t = Math.imul(a ^ (a >>> 15), 1 | a)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    },
    int(min, maxInclusive) {
      return min + Math.floor(this.next() * (maxInclusive - min + 1))
    },
    pick(arr) {
      return arr[Math.floor(this.next() * arr.length)]
    },
    pickN(arr, n) {
      const copy = [...arr]
      for (let i = 0; i < n && i < copy.length; i++) {
        const j = i + Math.floor(this.next() * (copy.length - i))
        ;[copy[i], copy[j]] = [copy[j], copy[i]]
      }
      return copy.slice(0, n)
    },
    shuffle(arr) {
      return this.pickN(arr, arr.length)
    }
  }
}

export function normTokens(text) {
  return String(text ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .filter(Boolean)
}

export function fiveGramsOf(text) {
  const toks = normTokens(text)
  const out = []
  for (let i = 0; i + 5 <= toks.length; i++) {
    out.push(toks.slice(i, i + 5).join(' '))
  }
  return out
}

function readJsonlAny(filePath) {
  const raw = filePath.endsWith('.gz')
    ? gunzipSync(readFileSync(filePath)).toString('utf8')
    : readFileSync(filePath, 'utf8')
  return raw
    .split('\n')
    .filter(l => l.trim())
    .map(JSON.parse)
}

function extractBenchmarkStrings(row, sink) {
  if (!row || typeof row !== 'object') return
  for (const k of ['say', 'sentence', 'visitor', 'text', 'prompt', 'input', 'message', 'question']) {
    if (typeof row[k] === 'string' && row[k].trim()) sink(row[k])
  }
  if (Array.isArray(row.messages)) {
    for (const m of row.messages) {
      if (typeof m === 'string') sink(m)
      else if (typeof m?.text === 'string') sink(m.text)
      else if (typeof m?.content === 'string') sink(m.content)
    }
  }
  if (Array.isArray(row.turns)) {
    for (const t of row.turns) {
      if (typeof t === 'string') sink(t)
      else if (Array.isArray(t)) {
        for (const sub of t) if (typeof sub?.text === 'string') sink(sub.text)
      } else if (t && typeof t === 'object') {
        for (const tk of ['say', 'visitor', 'text', 'prompt', 'message']) {
          if (typeof t[tk] === 'string' && t[tk].trim()) sink(t[tk])
        }
      }
    }
  }
}

export function buildEvaluationFiveGramIndex() {
  const vsallmDev5Grams = new Set()
  const indepVal5Grams = new Set()
  const allCases5Grams = new Set()
  const reviewDocs5Grams = new Set()
  const allForbidden5Grams = new Set()
  const vsallmDevQuotedTerms = new Set()
  let filesScanned = 0

  const addTo = (set, text) => {
    for (const g of fiveGramsOf(text)) {
      set.add(g)
      allForbidden5Grams.add(g)
    }
  }

  // Also index all held-out templates so `train.jsonl` never leaks a held-out 5-gram!
  for (const list of Object.values(HELD_OUT_TEMPLATES_V5)) {
    for (const tmpl of list) {
      for (const g of fiveGramsOf(tmpl.replace(/\{[a-z0-9_]+\}/gi, 'placeholder'))) {
        if (!g.includes('placeholder')) allForbidden5Grams.add(g)
      }
    }
  }

  if (existsSync(INDEP_VAL_PATH)) {
    filesScanned++
    for (const r of readJsonlAny(INDEP_VAL_PATH)) {
      extractBenchmarkStrings(r, s => {
        addTo(indepVal5Grams, s)
        for (const g of fiveGramsOf(s)) allCases5Grams.add(g)
      })
    }
  }

  for (const docName of ['opus-review.md', 'astra-review.md', 'astra-opinion.md', 'jsMiniBrain.md']) {
    const docPath = resolve(SOPWORLDS, docName)
    if (existsSync(docPath)) {
      filesScanned++
      for (const line of readFileSync(docPath, 'utf8').split('\n')) {
        addTo(reviewDocs5Grams, line)
      }
    }
  }

  function walkDir(dir, isVsallmDev = false) {
    if (!existsSync(dir)) return
    for (const entry of readdirSync(dir, {withFileTypes: true})) {
      const full = join(dir, entry.name)
      const inDev = isVsallmDev || entry.name === 'vsallm-dev'
      if (entry.isDirectory()) {
        walkDir(full, inDev)
      } else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
        filesScanned++
        for (const r of readJsonlAny(full)) {
          extractBenchmarkStrings(r, s => {
            if (inDev) {
              addTo(vsallmDev5Grams, s)
              for (const m of String(s).matchAll(/["“”'‘’]([A-Za-z][A-Za-z\s-]{1,28})["“”'‘’]/g)) {
                vsallmDevQuotedTerms.add(m[1].trim().toLowerCase())
              }
            }
            addTo(allCases5Grams, s)
          })
        }
      }
    }
  }

  walkDir(BENCHMARKS_ROOT, false)
  if (existsSync(VSALLM_DEV_DIR) && vsallmDev5Grams.size === 0) {
    walkDir(VSALLM_DEV_DIR, true)
  }

  return {
    filesScanned,
    vsallmDev5Grams,
    indepVal5Grams,
    allCases5Grams,
    reviewDocs5Grams,
    allForbidden5Grams,
    vsallmDevQuotedTerms
  }
}

function hasForbiddenFiveGram(conv, forbiddenSet) {
  for (const t of conv.turns ?? []) {
    for (const g of fiveGramsOf(t.say)) {
      if (forbiddenSet.has(g)) return g
    }
  }
  return null
}

function assertZeroStrOnWmAndQuantityWires(wires) {
  for (const w of wires ?? []) {
    if (w?.type?.startsWith('wm.') || w?.type === 'value.quantity') {
      for (const [k, s] of w.slots ?? []) {
        assert.notEqual(
          s?.kind,
          'str',
          `De-lexicalization violation on ${w.id} (${w.type}) slot ${k}: ${JSON.stringify(s)}`
        )
      }
    }
  }
}

// ============================================================================
// Vocabulary Pools (Fresh, Disjoint Synthetic Names, Entities, Items & Places)
// ============================================================================
const FEMALE_NAMES = [
  'Althea', 'Briony', 'Callista', 'Daphne', 'Eudora', 'Fenella', 'Ginevra', 'Honora',
  'Iolanthe', 'Jessamine', 'Kerensa', 'Lavinia', 'Melisande', 'Nolwenn', 'Oriana', 'Petronella',
  'Rowena', 'Seraphina', 'Thessaly', 'Ursulina', 'Violetta', 'Winifred', 'Xanthia', 'Ysolde',
  'Zinnia', 'Amabel', 'Berenice', 'Clemence', 'Delphine', 'Esmeralda', 'Florentina', 'Guinevere'
]

const MALE_NAMES = [
  'Alaric', 'Barnaby', 'Cassian', 'Demetrius', 'Erasmus', 'Ferdinand', 'Gervase', 'Horatio',
  'Ignatius', 'Jolyon', 'Kenelm', 'Lysander', 'Maximilian', 'Nathanael', 'Oberon', 'Percival',
  'Quirinus', 'Rafferty', 'Sylvester', 'Theophilus', 'Ulysses', 'Vespasian', 'Wilfred', 'Xenophon',
  'Yorick', 'Zacharias', 'Ambrose', 'Benedict', 'Crispin', 'Dunstan', 'Everard', 'Fulke'
]

const ALL_NAMES = [...FEMALE_NAMES, ...MALE_NAMES]

const VERTEX_HEADS = ['Node', 'Vertex', 'Hub', 'Relay', 'Beacon', 'Sector', 'Pylon', 'Outpost']
const VERTEX_DIGITS = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11']
const LETTER_CODES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K', 'L', 'M', 'N', 'P', 'Q', 'R']

const RULE_ADJECTIVES = [
  'amber', 'brisk', 'calm', 'cobalt', 'crisp', 'dense', 'faint', 'gentle',
  'glossy', 'humble', 'ivory', 'lunar', 'mellow', 'nimble', 'opaque', 'placid',
  'quiet', 'rustic', 'sturdy', 'subtle', 'tender', 'velvet', 'vivid', 'woven',
  'braided', 'carved', 'dappled', 'etched', 'frosted', 'gilded', 'burnished', 'lacquered'
]

const RULE_KINDS = [
  'badger', 'falcon', 'otter', 'heron', 'lynx', 'marten', 'osprey', 'plover',
  'puffin', 'curlew', 'finch', 'wren', 'beaver', 'ferret', 'kestrel', 'thrush'
]

const ROOMS = [
  'atrium', 'conservatory', 'courtyard', 'gallery', 'observatory', 'pavilion',
  'rotunda', 'solarium', 'terrace', 'veranda', 'workshop', 'vestibule',
  'cloister', 'scriptorium', 'larder', 'mezzanine', 'parlour', 'cellar'
]

const CONTAINERS = [
  'cedar chest', 'brass canister', 'linen satchel', 'wicker hamper', 'oak drawer',
  'tin locker', 'canvas pouch', 'leather trunk', 'copper box', 'velvet case'
]

const PORTABLE_OBJECTS = [
  'chronometer', 'astrolabe', 'compass', 'lantern', 'sketchbook', 'barometer',
  'mandolin', 'herbarium', 'almanac', 'inkwell', 'telescope', 'magnifying glass',
  'music box', 'slide rule', 'ledger', 'tea caddy', 'microscope', 'clipboard'
]

const COINED_ABSENT_WORDS = [
  'zyloquent', 'branthomorphic', 'velquidar', 'krondalith', 'pluvionex', 'quarvistic',
  'mirellion', 'drazelwort', 'flonticar', 'grembulous', 'halvornic', 'jexilate',
  'klystorian', 'lumbricant', 'morveline', 'nexilunar', 'orvantine', 'praxiloid',
  'quendular', 'rivolant', 'sylvornic', 'trazeloid', 'ulverine', 'vondrakil',
  'wexilant', 'xanthoril', 'yelvoric', 'zandrelith', 'brixolant', 'calvorine',
  'drenthic', 'elvorian', 'farnoloid', 'glintavor', 'horvelic', 'ilvorant',
  'jorveline', 'kelvoric', 'lorvantine', 'melvoroid'
]

const FRAMING_PREFIXES = [
  'Judging strictly from the facts stated above,',
  'Relying solely on those preceding statements,',
  'Based only on the information given so far,',
  'Counting strictly what was stated earlier,',
  'From the premises provided above alone,',
  'Taking only the stated context into account,'
]

// ============================================================================
// Dynamic `knowledgeBase`-Verified Pools for Slice 1 & Slice 5
// ============================================================================
async function buildVerifiedLexicalPools(kb, forbiddenQuotedSet) {
  const isAllowedTerm = w => {
    const clean = String(w ?? '').trim().toLowerCase()
    return (
      clean.length >= 3 &&
      /^[a-z][a-z-]*$/.test(clean) &&
      !forbiddenQuotedSet.has(clean)
    )
  }

  // 1. WordNet + derivational antonym candidates
  const seedWords = [
    'optimism', 'generous', 'abundant', 'ancient', 'fragile', 'humble', 'opaque', 'placid',
    'scarce', 'vivid', 'harmony', 'victory', 'arrival', 'maximum', 'exterior', 'ascend',
    'expand', 'accept', 'include', 'conceal', 'accelerate', 'approve', 'assemble', 'attract',
    'bold', 'calm', 'polite', 'sincere', 'patient', 'visible', 'flexible', 'accurate',
    'harmful', 'careful', 'fearful', 'hopeful', 'graceful', 'painful', 'useful', 'joyful',
    'formal', 'direct', 'complete', 'regular', 'legal', 'mortal', 'rational', 'possible'
  ].filter(isAllowedTerm)

  const distractors = [
    'wooden', 'lunar', 'velvet', 'cobalt', 'amber', 'granite', 'ceramic', 'linen',
    'copper', 'ivory', 'rustic', 'woven', 'dappled', 'gilded', 'etched', 'carved',
    'lantern', 'compass', 'meadow', 'harbour', 'orchard', 'glacier', 'canyon', 'pebble'
  ].filter(isAllowedTerm)

  const antonymItems = []
  for (const target of seedWords) {
    const antRes = await kb.antonymsOf(target)
    const candidates = [...(antRes?.antonyms ?? [])]
    if (target.endsWith('ful')) candidates.push(target.slice(0, -3) + 'less')
    for (const ant of candidates) {
      if (!isAllowedTerm(ant) || ant.toLowerCase() === target.toLowerCase()) continue
      const dPool = distractors.filter(d => d !== target && d !== ant.toLowerCase())
      const opts = [ant.toLowerCase(), dPool[0], dPool[1]]
      const check = await kb.resolveChoiceRelation({
        options: opts,
        targets: [target],
        relationCue: 'antonym_of'
      })
      if (check?.chosen?.toLowerCase() === ant.toLowerCase()) {
        antonymItems.push({target, answer: ant.toLowerCase()})
        break
      }
    }
  }

  // 2. Hypernym candidates
  const hypernymSeeds = [
    'sparrow', 'falcon', 'pelican', 'robin', 'eagle', 'owl', 'swan', 'heron',
    'salmon', 'trout', 'herring', 'cod', 'oak', 'pine', 'birch', 'maple', 'cedar',
    'violin', 'cello', 'flute', 'trumpet', 'piano', 'guitar', 'hammer', 'chisel',
    'saw', 'wrench', 'ruby', 'emerald', 'sapphire', 'diamond', 'copper', 'iron',
    'silver', 'bronze', 'tulip', 'daisy', 'orchid', 'lily', 'beetle', 'butterfly'
  ].filter(isAllowedTerm)

  const hypernymDistractors = [
    'furniture', 'beverage', 'garment', 'weather', 'currency', 'continent',
    'emotion', 'festival', 'language', 'calendar', 'document', 'footwear'
  ].filter(isAllowedTerm)

  const hypernymItems = []
  for (const word of hypernymSeeds) {
    const paths = await kb.hypernymPathsOf(word)
    const hCands = (paths[0]?.hypernyms ?? []).filter(
      h => isAllowedTerm(h) && !['entity', 'object', 'whole', 'thing', 'unit', 'matter', 'organism', 'living thing'].includes(h)
    )
    for (const hyp of hCands.slice(0, 3)) {
      const dPool = hypernymDistractors.filter(d => d !== hyp && d !== word)
      const check = await kb.resolveChoiceRelation({
        options: [hyp, dPool[0], dPool[1]],
        targets: [word],
        relationCue: 'hypernym'
      })
      if (check?.chosen?.toLowerCase() === hyp.toLowerCase()) {
        hypernymItems.push({target: word, answer: hyp.toLowerCase()})
        break
      }
    }
  }

  // 3. ConceptNet predicate choice candidates
  const cnSeeds = [
    {rel: 'used_for', phrase: 'used for', obj: 'cutting', cand: 'scissors', dist: ['pillow', 'cloud', 'pebble']},
    {rel: 'used_for', phrase: 'used for', obj: 'writing', cand: 'pen', dist: ['blanket', 'glacier', 'turnip']},
    {rel: 'used_for', phrase: 'used for', obj: 'sleeping', cand: 'bed', dist: ['hammer', 'compass', 'violin']},
    {rel: 'used_for', phrase: 'used for', obj: 'cooking', cand: 'stove', dist: ['curtain', 'saddle', 'envelope']},
    {rel: 'used_for', phrase: 'used for', obj: 'reading', cand: 'book', dist: ['shovel', 'kettle', 'ladder']},
    {rel: 'used_for', phrase: 'used for', obj: 'drinking', cand: 'cup', dist: ['anvil', 'broom', 'lantern']},
    {rel: 'used_for', phrase: 'used for', obj: 'digging', cand: 'shovel', dist: ['pillow', 'mirror', 'violin']},
    {rel: 'used_for', phrase: 'used for', obj: 'measuring', cand: 'ruler', dist: ['blanket', 'kettle', 'apple']},
    {rel: 'used_for', phrase: 'used for', obj: 'sweeping', cand: 'broom', dist: ['teacup', 'helmet', 'candle']},
    {rel: 'used_for', phrase: 'used for', obj: 'lighting', cand: 'lamp', dist: ['hammer', 'cushion', 'Turnip'.toLowerCase()]},
    {rel: 'capable_of', phrase: 'capable of', obj: 'flying', cand: 'eagle', dist: ['table', 'pebble', 'hammer']},
    {rel: 'capable_of', phrase: 'capable of', obj: 'swimming', cand: 'dolphin', dist: ['lantern', 'bookshelf', 'anvil']},
    {rel: 'capable_of', phrase: 'capable of', obj: 'barking', cand: 'dog', dist: ['teapot', 'glacier', 'chisel']},
    {rel: 'made_of', phrase: 'made of', obj: 'wood', cand: 'table', dist: ['cloud', 'thunder', 'melody']},
    {rel: 'made_of', phrase: 'made of', obj: 'glass', cand: 'window', dist: ['oatmeal', 'velvet', 'feathers']}
  ].filter(item => isAllowedTerm(item.cand) && isAllowedTerm(item.obj) && item.dist.every(isAllowedTerm))

  const commonsenseItems = []
  for (const item of cnSeeds) {
    const check = await kb.resolveChoiceRelation({
      options: [item.cand, ...item.dist.slice(0, 2)],
      targets: [],
      relationCue: 'commonsense_pred',
      predicateRel: item.rel,
      predicateObject: item.obj
    })
    if (check?.chosen?.toLowerCase() === item.cand.toLowerCase()) {
      commonsenseItems.push(item)
    }
  }

  // 4. 4-word Odd-One-Out cohorts
  const cohorts = [
    {group: ['sparrow', 'falcon', 'pelican', 'heron', 'robin'], outliers: ['hammer', 'anvil', 'chisel', 'kettle']},
    {group: ['violin', 'cello', 'flute', 'trumpet', 'guitar'], outliers: ['turnip', 'glacier', 'shovel', 'cabbage']},
    {group: ['oak', 'pine', 'birch', 'maple', 'cedar'], outliers: ['wrench', 'compass', 'teacup', 'lantern']},
    {group: ['ruby', 'emerald', 'sapphire', 'diamond'], outliers: ['pelican', 'blanket', 'turnip', 'oatmeal']},
    {group: ['hammer', 'chisel', 'wrench', 'saw'], outliers: ['orchid', 'dolphin', 'tulip', 'sparrow']},
    {group: ['salmon', 'trout', 'herring', 'cod'], outliers: ['bookshelf', 'lantern', 'hammer', 'curtain']},
    {group: ['tulip', 'daisy', 'orchid', 'lily'], outliers: ['anvil', 'shovel', 'compass', 'chisel']}
  ]
  const oddOneOutItems = []
  for (const c of cohorts) {
    const gClean = c.group.filter(isAllowedTerm)
    const oClean = c.outliers.filter(isAllowedTerm)
    if (gClean.length < 3 || oClean.length < 1) continue
    for (let i = 0; i + 2 < gClean.length; i++) {
      for (const out of oClean) {
        const four = [gClean[i], gClean[i + 1], gClean[i + 2], out]
        const res = await kb.findOddOneOut(four)
        if (res?.outlier?.toLowerCase() === out.toLowerCase()) {
          oddOneOutItems.push({members: [gClean[i], gClean[i + 1], gClean[i + 2]], outlier: out})
        }
      }
    }
  }

  // 5. Verified public KB queries for Slice 5 (`places`, `basics`)
  const placeCandidates = [
    ['Peru', 'kb.capital', 'knowledge.places'],
    ['Chile', 'kb.capital', 'knowledge.places'],
    ['Norway', 'kb.capital', 'knowledge.places'],
    ['Portugal', 'kb.capital', 'knowledge.places'],
    ['Austria', 'kb.capital', 'knowledge.places'],
    ['Finland', 'kb.capital', 'knowledge.places'],
    ['Greece', 'kb.capital', 'knowledge.places'],
    ['Ireland', 'kb.capital', 'knowledge.places'],
    ['Poland', 'kb.capital', 'knowledge.places'],
    ['Sweden', 'kb.currency', 'knowledge.places'],
    ['Japan', 'kb.currency', 'knowledge.places'],
    ['Switzerland', 'kb.currency', 'knowledge.places'],
    ['India', 'kb.currency', 'knowledge.places'],
    ['Brazil', 'kb.currency', 'knowledge.places'],
    ['Seoul', 'kb.country', 'knowledge.places'],
    ['Lisbon', 'kb.country', 'knowledge.places'],
    ['Vienna', 'kb.country', 'knowledge.places'],
    ['Helsinki', 'kb.country', 'knowledge.places'],
    ['Oslo', 'kb.country', 'knowledge.places'],
    ['Dublin', 'kb.country', 'knowledge.places']
  ]
  const animalCandidates = [
    ['spider', 'kb.legs', 'knowledge.basics'],
    ['octopus', 'kb.legs', 'knowledge.basics'],
    ['ant', 'kb.legs', 'knowledge.basics'],
    ['horse', 'kb.legs', 'knowledge.basics'],
    ['beetle', 'kb.legs', 'knowledge.basics'],
    ['wolf', 'kb.habitat', 'knowledge.basics'],
    ['camel', 'kb.habitat', 'knowledge.basics'],
    ['dolphin', 'kb.habitat', 'knowledge.basics'],
    ['panda', 'kb.eats', 'knowledge.basics'],
    ['koala', 'kb.eats', 'knowledge.basics']
  ]
  const verifiedPublicKb = []
  for (const [term, field, source] of [...placeCandidates, ...animalCandidates]) {
    if (forbiddenQuotedSet.has(term.toLowerCase())) continue
    const fRes = await kb.find(term, source)
    if (fRes.status === 'found' && fRes.total > 0) {
      const gRes = await kb.get(fRes, field, 'direction.out')
      if (gRes.status === 'found' && gRes.values?.length > 0) {
        verifiedPublicKb.push({term, field, source, answer: String(gRes.values[0])})
      }
    }
  }

  // 6. Verified absent words for honest KB abstentions (`total === 0`)
  const verifiedAbsentWords = []
  for (const w of COINED_ABSENT_WORDS) {
    if (forbiddenQuotedSet.has(w)) continue
    const fLang = await kb.find(w, 'knowledge.language')
    const fGen = await kb.find(w, 'knowledge.general')
    if ((fLang.total ?? 0) === 0 && (fGen.total ?? 0) === 0) {
      verifiedAbsentWords.push(w)
    }
  }

  return {
    antonymItems,
    hypernymItems,
    commonsenseItems,
    oddOneOutItems,
    verifiedPublicKb,
    verifiedAbsentWords,
    distractors,
    hypernymDistractors
  }
}

// ============================================================================
// Slice 1 (`600` convs): Choice-List Grounded Lexical & Relation QA + Abstentions
// ============================================================================
function buildSlice1LexicalConv(rng, idx, pools) {
  const mode = idx % 15
  // modes 0..3 (4/15 = 160): choice-list antonyms
  // modes 4..6 (3/15 = 120): choice-list hypernyms
  // modes 7..9 (3/15 = 120): choice-list ConceptNet relations
  // modes 10..12 (3/15 = 120): 4-word odd-one-out
  // modes 13..14 (2/15 = 80): honest abstentions on absent/coined words (`total=0` -> STOP!)

  const interestCall = {
    type: 'tool.dialog-say',
    args: {
      act: 'act.interest',
      topic: 'topic.other',
      tone: 'tone.neutral',
      move: 'move.none',
      kind: 'kind.none'
    }
  }

  if (mode <= 3) {
    const item = pools.antonymItems[idx % pools.antonymItems.length]
    const d12 = rng.pickN(pools.distractors.filter(d => d !== item.target && d !== item.answer), 2)
    const opts = rng.shuffle([item.answer, d12[0], d12[1]])
    const twoTurn = idx % 2 === 0
    const introTemplates = [
      `Take the English word "${item.target}" in everyday conversation.`,
      `Focus for a moment on the lexical term "${item.target}".`,
      `Suppose a writer uses the word "${item.target}" in a short note.`,
      `Let us examine the vocabulary entry "${item.target}" first.`
    ]
    const qTemplatesTwoTurn = [
      `Among "${opts[0]}", "${opts[1]}", and "${opts[2]}", which word is the antonym of "${item.target}"?`,
      `Between "${opts[0]}", "${opts[1]}", and "${opts[2]}", which option is the opposite of "${item.target}"?`,
      `Which of these options is the opposite in meaning to "${item.target}": "${opts[0]}", "${opts[1]}", or "${opts[2]}"?`
    ]
    const qTemplatesOneTurn = [
      `Among "${opts[0]}", "${opts[1]}", and "${opts[2]}", which word is the opposite of "${item.target}"?`,
      `Between "${opts[0]}", "${opts[1]}", and "${opts[2]}", which choice serves as the antonym of "${item.target}"?`,
      `Which option among "${opts[0]}", "${opts[1]}", and "${opts[2]}" is the antonym of "${item.target}"?`
    ]
    const turns = twoTurn
      ? [
          {say: rng.pick(introTemplates), drawn: 'nothing', calls: [interestCall]},
          {
            say: rng.pick(qTemplatesTwoTurn),
            drawn: 'nothing',
            calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.answer}`}}]
          }
        ]
      : [
          {
            say: rng.pick(qTemplatesOneTurn),
            drawn: 'nothing',
            calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.answer}`}}]
          }
        ]
    return {slice: 'choice_lexical_and_relation_qa', expectedAnswer: item.answer, turns}
  }

  if (mode <= 6) {
    const item = pools.hypernymItems[idx % pools.hypernymItems.length]
    const d12 = rng.pickN(pools.hypernymDistractors.filter(d => d !== item.answer && d !== item.target), 2)
    const opts = rng.shuffle([item.answer, d12[0], d12[1]])
    const twoTurn = idx % 2 === 1
    const introTemplates = [
      `Think about the noun "${item.target}" in standard taxonomy.`,
      `Consider how dictionaries classify the term "${item.target}".`,
      `Start with the everyday concept "${item.target}".`
    ]
    const qTemplates = [
      `Among "${opts[0]}", "${opts[1]}", and "${opts[2]}", which word is a hypernym of "${item.target}"?`,
      `Between "${opts[0]}", "${opts[1]}", and "${opts[2]}", which broader kind includes "${item.target}"?`,
      `Which category among "${opts[0]}", "${opts[1]}", and "${opts[2]}" is a broader type of "${item.target}"?`
    ]
    const turns = twoTurn
      ? [
          {say: rng.pick(introTemplates), drawn: 'nothing', calls: [interestCall]},
          {
            say: rng.pick(qTemplates),
            drawn: 'nothing',
            calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.answer}`}}]
          }
        ]
      : [
          {
            say: rng.pick(qTemplates),
            drawn: 'nothing',
            calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.answer}`}}]
          }
        ]
    return {slice: 'choice_lexical_and_relation_qa', expectedAnswer: item.answer, turns}
  }

  if (mode <= 9) {
    const item = pools.commonsenseItems[idx % pools.commonsenseItems.length]
    const d12 = rng.pickN(item.dist, 2)
    const opts = rng.shuffle([item.cand, d12[0], d12[1]])
    const qTemplates = [
      `Among "${opts[0]}", "${opts[1]}", and "${opts[2]}", which one is typically ${item.phrase} ${item.obj}?`,
      `Between "${opts[0]}", "${opts[1]}", and "${opts[2]}", which item is commonly ${item.phrase} ${item.obj}?`,
      `Which of these is generally ${item.phrase} ${item.obj}: "${opts[0]}", "${opts[1]}", or "${opts[2]}"?`
    ]
    return {
      slice: 'choice_lexical_and_relation_qa',
      expectedAnswer: item.cand,
      turns: [
        {
          say: rng.pick(qTemplates),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.cand}`}}]
        }
      ]
    }
  }

  if (mode <= 12) {
    const item = pools.oddOneOutItems[idx % pools.oddOneOutItems.length]
    const four = rng.shuffle([...item.members, item.outlier])
    const twoTurn = idx % 2 === 0
    const listTemplates = [
      `Here are four words: "${four[0]}", "${four[1]}", "${four[2]}", and "${four[3]}".`,
      `Examine these four nouns together: "${four[0]}", "${four[1]}", "${four[2]}", and "${four[3]}".`,
      `Take the four-word group "${four[0]}", "${four[1]}", "${four[2]}", and "${four[3]}".`
    ]
    const askTemplates = [
      'Three belong to the same category; which one is the odd one out?',
      'Three share a common kind — which word does not belong with the rest?',
      'Which single word among those four is the odd one out?',
      'Out of those four listed nouns, which one does not belong?',
      'Three of the four share a broader class; which term is the outlier?',
      'Identify whichever word among the four is the odd one out.',
      'Three fit one semantic group; which word stands apart as the odd one out?',
      'Among the four terms just listed, which one is the odd one out?',
      'Which one of those four quoted words does not belong in the group?',
      'Three of them belong together by kind — which word is the odd one out?',
      'Pick the single outlier among those four quoted English words.',
      'Which word in that four-item list is the odd one out?',
      'Three share a WordNet category; which of the four does not belong?',
      'Tell me which of the four listed words is the odd one out.',
      'Spot the odd one out among the four nouns listed above.',
      'Which item from that four-word set does not belong with the others?'
    ]
    const oneTurnTemplates = [
      `Among "${four[0]}", "${four[1]}", "${four[2]}", and "${four[3]}", which word is the odd one out?`,
      `Between "${four[0]}", "${four[1]}", "${four[2]}", and "${four[3]}", three share a kind; which one does not belong?`
    ]
    const turns = twoTurn
      ? [
          {say: rng.pick(listTemplates), drawn: 'nothing', calls: [interestCall]},
          {
            say: rng.pick(askTemplates),
            drawn: 'nothing',
            calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.outlier}`}}]
          }
        ]
      : [
          {
            say: rng.pick(oneTurnTemplates),
            drawn: 'nothing',
            calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.outlier}`}}]
          }
        ]
    return {slice: 'choice_lexical_and_relation_qa', expectedAnswer: item.outlier, turns}
  }

  // Honest lexical abstention on absent / rare word (`total=0` -> STOP after `knowledge-find`!)
  const rare = pools.verifiedAbsentWords[idx % pools.verifiedAbsentWords.length]
  const rareTemplates = [
    `What is the antonym of ${rare} in English?`,
    `Which broader lexical category is ${rare} classified under?`,
    `What word is the opposite of ${rare} in your lexicon?`,
    `Give the standard WordNet hypernym of ${rare}, please.`
  ]
  return {
    slice: 'choice_lexical_and_relation_qa',
    expectedAbstain: true,
    turns: [
      {
        say: rng.pick(rareTemplates),
        drawn: 'nothing',
        calls: [{type: 'tool.knowledge-find', args: {query: rare, source: 'knowledge.language'}}]
      }
    ]
  }
}

// ============================================================================
// Slice 2 (`600` convs): Word Graphs (Reachability, BFS Hops, Weighted Dijkstra, Direct Edge, Degree)
// ============================================================================
function buildSlice2GraphConv(rng, idx) {
  const head = VERTEX_HEADS[idx % VERTEX_HEADS.length]
  const useLetters = idx % 6 === 5
  const codes = rng.pickN(useLetters ? LETTER_CODES : VERTEX_DIGITS, 6)
  const v = codes.map(c => `${head} ${c}`)
  const mode = idx % 12
  // 0..2: reachability yes/no (150)
  // 3..5: unweighted BFS shortest-path hops (150)
  // 6..7: weighted Dijkstra shortest-path cost (100)
  // 8..9: direct-edge adjacency yes/no (100)
  // 10..11: node degree (including isolated vertex 0) (100)

  const fmtEdge = (a, b, style) => {
    if (style === 0) return `${a} is connected to ${b}.`
    if (style === 1) return `There is an edge between ${a} and ${b}.`
    return `${a} links directly to ${b}.`
  }

  if (mode <= 2) {
    const reachable = mode !== 2
    const st = idx % 3
    const t0Say = `${fmtEdge(v[0], v[1], st)} ${fmtEdge(v[1], v[2], (st + 1) % 3)}`
    const t0Calls = [
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[1]}},
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[1], object: v[2]}}
    ]
    const t1Say = reachable
      ? `${fmtEdge(v[2], v[3], (st + 2) % 3)} ${fmtEdge(v[1], v[4], st)}`
      : `${fmtEdge(v[3], v[4], (st + 2) % 3)} ${fmtEdge(v[4], v[5], st)}`
    const t1Calls = reachable
      ? [
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[2], object: v[3]}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[1], object: v[4]}}
        ]
      : [
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[3], object: v[4]}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[4], object: v[5]}}
        ]
    const qTemplates = [
      `Is there a path between ${v[0]} and ${v[3]}?`,
      `Can a signal travel from ${v[0]} to ${v[3]} along those edges?`,
      `${FRAMING_PREFIXES[idx % FRAMING_PREFIXES.length]} is ${v[3]} reachable from ${v[0]}?`
    ]
    return {
      slice: 'word_graphs_dijkstra_and_degree',
      expectedVerdict: reachable ? 'yes' : 'no',
      turns: [
        {say: t0Say, drawn: 'nothing', calls: t0Calls},
        {say: t1Say, drawn: 'nothing', calls: t1Calls},
        {
          say: rng.pick(qTemplates),
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: v[0], object: v[3]}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (mode <= 5) {
    // Unweighted BFS shortest path: v0-v1-v2-v3 (3 hops) with shortcut v0-v4-v3 (2 hops) when mode===4!
    const hasShortcut = mode === 4
    const expHops = hasShortcut ? 2 : 3
    const st = idx % 3
    const t0Say = `${fmtEdge(v[0], v[1], st)} ${fmtEdge(v[1], v[2], (st + 1) % 3)} ${fmtEdge(v[2], v[3], (st + 2) % 3)}`
    const t0Calls = [
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[1]}},
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[1], object: v[2]}},
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[2], object: v[3]}}
    ]
    const turns = [{say: t0Say, drawn: 'nothing', calls: t0Calls}]
    if (hasShortcut) {
      turns.push({
        say: `${fmtEdge(v[0], v[4], 1)} ${fmtEdge(v[4], v[3], 0)}`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[4]}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[4], object: v[3]}}
        ]
      })
    }
    const qTemplates = [
      `How many hops are in the shortest path from ${v[0]} to ${v[3]}?`,
      `What is the shortest path distance in edges from ${v[0]} to ${v[3]}?`,
      `Along the shortest path, how many edges separate ${v[0]} from ${v[3]}?`
    ]
    turns.push({
      say: rng.pick(qTemplates),
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: v[0], object: v[3]}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
      ]
    })
    return {slice: 'word_graphs_dijkstra_and_degree', expectedTotal: expHops, turns}
  }

  if (mode <= 7) {
    // Weighted Dijkstra: direct edge v0-v2 has heavy weight wDirect, indirect v0-v1 (w1) + v1-v2 (w2) has smaller sum!
    const w1 = rng.int(2, 5)
    const w2 = rng.int(2, 5)
    const wDirect = w1 + w2 + rng.int(3, 7)
    const bestCost = w1 + w2
    const t0Say = `${v[0]} connects to ${v[2]} with weight ${wDirect}. ${v[0]} connects to ${v[1]} with weight ${w1}.`
    const t1Say = `${v[1]} connects to ${v[2]} with weight ${w2}. ${v[2]} connects to ${v[3]} with weight 4.`
    const qTemplates = [
      `What is the shortest path weight from ${v[0]} to ${v[2]}?`,
      `Find the minimum path cost from ${v[0]} to ${v[2]}.`,
      `What is the minimum weight of a path between ${v[0]} and ${v[2]}?`
    ]
    return {
      slice: 'word_graphs_dijkstra_and_degree',
      expectedTotal: bestCost,
      turns: [
        {
          say: t0Say,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[2], prop: `weight ${wDirect}`}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[1], prop: `weight ${w1}`}}
          ]
        },
        {
          say: t1Say,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[1], object: v[2], prop: `weight ${w2}`}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[2], object: v[3], prop: 'weight 4'}}
          ]
        },
        {
          say: rng.pick(qTemplates),
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: v[0], object: v[2]}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (mode <= 9) {
    // Direct-edge adjacency check: v0-v1 and v1-v2 exist; mode 8 asks (v0, v1) -> yes; mode 9 asks (v0, v2) -> no!
    const isDirect = mode === 8
    const targetB = isDirect ? v[1] : v[2]
    const setupSay = `There is an edge between ${v[0]} and ${v[1]}. There is an edge between ${v[1]} and ${v[2]}. ${v[2]} is connected to ${v[3]}.`
    const qTemplates = [
      `Are ${v[0]} and ${targetB} directly connected?`,
      `Is there a direct edge between ${v[0]} and ${targetB}?`,
      `Are ${v[0]} and ${targetB} adjacent in this graph?`
    ]
    return {
      slice: 'word_graphs_dijkstra_and_degree',
      expectedVerdict: isDirect ? 'yes' : 'no',
      turns: [
        {
          say: setupSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[1]}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[1], object: v[2]}},
            {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[2], object: v[3]}}
          ]
        },
        {
          say: rng.pick(qTemplates),
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: v[0], object: targetB}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  // Modes 10..11: Node degree (mode 10: hub with 3 neighbors -> degree 3; mode 11: isolated vertex v[4] -> degree 0!)
  const askIsolated = mode === 11 && !useLetters
  const targetNode = askIsolated ? v[4] : v[0]
  const expDeg = askIsolated ? 0 : 3
  const setupSay = `${v[0]} is connected to ${v[1]}. ${v[0]} is connected to ${v[2]}. ${v[0]} is connected to ${v[3]}.`
  const qTemplates = [
    `What is the degree of ${targetNode}?`,
    `How many neighbors does ${targetNode} have in this graph?`,
    `Count how many neighbors ${targetNode} has.`
  ]
  return {
    slice: 'word_graphs_dijkstra_and_degree',
    expectedTotal: expDeg,
    turns: [
      {
        say: setupSay,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[1]}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[2]}},
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: v[0], object: v[3]}}
        ]
      },
      {
        say: rng.pick(qTemplates),
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: targetNode}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

// ============================================================================
// Slice 3 (`600` convs): Unit-Rate Scaling, Fractions, Percentages & Story Ledgers
// ============================================================================
function buildSlice3StoryMathConv(rng, idx) {
  const mode = idx % 4
  const [p1, p2] = rng.pickN(ALL_NAMES, 2)

  // Mode 0 (`150` convs): Declarative unit-rate setup (`0` premature `reason-calc`!) + minute/hour scaling
  if (mode === 0) {
    const useMinutes = idx % 2 === 0
    if (useMinutes) {
      const mins = rng.pick([15, 30, 45, 90])
      const rateMult = mins === 15 || mins === 45 ? 4 : 2
      const rate = rateMult * rng.int(4, 12) // guarantees exact integer result!
      const expected = (rate * mins) / 60
      const otherRate = rate + 4 * rng.int(2, 5)
      const otherTask = rng.pick(['manuscript binding', 'harpsichord tuning', 'ceramic glazing', 'map engraving'])
      const task = rng.pick(['archival cataloguing', 'cello coaching', 'botanical illustration', 'Latin tutoring', 'timber drafting'])
      const day = rng.pick(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'])
      return {
        slice: 'story_rates_fractions_and_ledgers',
        expectedTotal: expected,
        turns: [
          {
            say: `${p1} charges $${rate} an hour for ${task}, while ${p2} charges $${otherRate} an hour for ${otherTask}.`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.money', value: `wm.fact@${p1}|${rate}`}},
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.money', value: `wm.fact@${p2}|${otherRate}`}}
            ]
          },
          {
            say: `On ${day}, ${p1} worked for ${mins} minutes. How many dollars did ${p1} earn?`,
            drawn: 'nothing',
            calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${expected}`}}]
          }
        ]
      }
    }
    const speed = rng.int(45, 85)
    const hrs = rng.int(2, 6)
    const expected = speed * hrs
    const vehicle = rng.pick(['delivery van', 'electric tram', 'river launch', 'cargo lorry', 'patrol skiff'])
    return {
      slice: 'story_rates_fractions_and_ledgers',
      expectedTotal: expected,
      turns: [
        {
          say: `${p1} drives the ${vehicle} at ${speed} km per hour.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.distance', value: `${speed} km`, role: p1}}
          ]
        },
        {
          say: `During Friday's run, ${p1} drove steadily for ${hrs} hours. How many kilometers did ${p1} cover?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.distance', role: p1}},
            {type: 'tool.reason-calc', args: {op: 'calcop.mul', a: '@v1', b: String(hrs)}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v2'}}
          ]
        }
      ]
    }
  }

  // Mode 1 (`150` convs): Multi-turn fractions (`half`, `a third`, `a quarter` of remaining capacity!)
  if (mode === 1) {
    const fracSpec = rng.pick([
      {phrase: 'half', denom: 2},
      {phrase: 'a third', denom: 3},
      {phrase: 'a quarter', denom: 4}
    ])
    const day1 = rng.int(6, 16)
    const multSpec = rng.pick([
      {word: 'twice', k: 2},
      {word: 'three times', k: 3}
    ])
    const used = day1 + day1 * multSpec.k
    const rem = fracSpec.denom * rng.int(6, 15)
    const totalCap = used + rem
    const expected = rem / fracSpec.denom
    const noun = rng.pick(['page', 'sheet', 'panel', 'tile', 'plank'])
    const useHyphen = idx % 2 === 0
    const t0Say = useHyphen
      ? `${p1} opened a ${totalCap}-${noun} ledger.`
      : `${p1} opened a workbook containing ${totalCap} ${noun}s.`
    const t0Calls = useHyphen
      ? [{type: 'tool.dialog-say', args: {act: 'act.interest', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}}]
      : [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${totalCap} ${noun}s`, role: p1}}]
    return {
      slice: 'story_rates_fractions_and_ledgers',
      expectedTotal: expected,
      turns: [
        {
          say: t0Say,
          drawn: 'nothing',
          calls: t0Calls
        },
        {
          say: `On Monday ${p1} completed ${day1} ${noun}s, and on Tuesday ${p1} completed ${multSpec.word} as many ${noun}s as Monday.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.dialog-say', args: {act: 'act.interest', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}}
          ]
        },
        {
          say: `If ${p1} completes ${fracSpec.phrase} of the remaining ${noun}s tomorrow, how many ${noun}s will ${p1} complete?`,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${expected}`}}]
        }
      ]
    }
  }

  // Mode 2 (`150` convs): Percentages (`N% of` via `@v*` `reason-calc`)
  if (mode === 2) {
    const pct = rng.pick([10, 20, 25, 40, 50, 75])
    const baseStep = pct === 25 || pct === 75 ? 4 : 10
    const total = baseStep * rng.int(5, 22)
    const expected = (total * pct) / 100
    const unitNoun = rng.pick(['seedlings', 'lanterns', 'notebooks', 'pamphlets', 'ceramic tiles', 'glass vials'])
    const groupA = `Depot ${LETTER_CODES[idx % LETTER_CODES.length]}`
    const groupB = `Depot ${LETTER_CODES[(idx + 3) % LETTER_CODES.length]}`
    const groupC = `Depot ${LETTER_CODES[(idx + 7) % LETTER_CODES.length]}`
    const distAmt = total + rng.int(12, 35)
    const distAmt2 = total + rng.int(36, 58)
    return {
      slice: 'story_rates_fractions_and_ledgers',
      expectedTotal: expected,
      turns: [
        {
          say: `${groupA} holds ${total} ${unitNoun}, ${groupB} holds ${distAmt} ${unitNoun}, and ${groupC} holds ${distAmt2} ${unitNoun}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@${groupA}|${total}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@${groupB}|${distAmt}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@${groupC}|${distAmt2}`}}
          ]
        },
        {
          say: `If we ship ${pct}% of ${groupA}'s stock today, how many ${unitNoun} are shipped?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: groupA}},
            {type: 'tool.reason-calc', args: {op: 'calcop.mul', a: `${pct}%`, b: '@v1'}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v2'}}
          ]
        }
      ]
    }
  }

  // Mode 3 (`150` convs): Multi-item budget/inventory ledger (3 `wm.fact@...` items -> `@v*` add + sub chain!)
  const teamA = `Crew ${ rng.pick(['Alder', 'Birch', 'Cedar', 'Elm', 'Hazel', 'Juniper', 'Larch', 'Maple']) }`
  const teamB = `Crew ${ rng.pick(['Rowan', 'Spruce', 'Willow', 'Yew', 'Poplar', 'Linden', 'Cypress', 'Hawthorn']) }`
  const teamC = `Crew ${ rng.pick(['Bramble', ' Clover'.trim(), 'Sorrel', 'Thistle', 'Fennel', 'Laurel']) }`
  const qA = rng.int(14, 38)
  const qB = rng.int(11, 29)
  const qC = rng.int(40, 65) // distractor third crew!
  const spent = rng.int(5, 16)
  const expected = qA + qB - spent
  return {
    slice: 'story_rates_fractions_and_ledgers',
    expectedTotal: expected,
    turns: [
      {
        say: `${teamA} packed ${qA} crates, ${teamB} packed ${qB} crates, and ${teamC} packed ${qC} crates.`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@${teamA}|${qA}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@${teamB}|${qB}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@${teamC}|${qC}`}}
        ]
      },
      {
        say: `Combine the crates from ${teamA} and ${teamB}, then subtract ${spent} crates unloaded at the pier. How many crates remain?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: teamA}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: teamB}},
          {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '@v1', b: '@v2'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: '@v3', b: `${spent} crates`}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v4'}}
        ]
      }
    ]
  }
}

// ============================================================================
// Slice 4 (`600` convs): 8-Direction + Clock-Face 2D Spatial, Relative Temporal & Container Fit
// ============================================================================
function buildSlice4SpatialTemporalConv(rng, idx) {
  const mode = idx % 10
  // 0..4 (300): 8-direction + clock-face + "object labeled X / agent X" + "presents <dir> to" spatial chains
  // 5..7 (180): relative time anchors (`yesterday / this morning / this afternoon / this evening`) + `after`/`before` event sequences
  // 8..9 (120): container `fits inside` & qualitative inverse comparative chains

  if (mode <= 4) {
    const [cA, cB, cC] = rng.pickN(LETTER_CODES, 3)
    const spatialPairs = [
      {
        s1: `The object labeled ${cA} presents upper left to the object labeled ${cB}.`,
        p1: {s: `object labeled ${cA}`, o: `object labeled ${cB}`, dir: 'upper left', canon: 'upper-left'},
        s2: `${cC} is at the 6 o'clock position relative to ${cA}.`,
        p2: {s: cC, o: cA, dir: "6 o'clock", canon: 'below'},
        q: `What is the relation of the agent ${cC} to the agent ${cB}?`,
        qSubj: `agent ${cC}`,
        qObj: `agent ${cB}`
      },
      {
        s1: `The object labeled ${cA} is at the 12 o'clock position relative to ${cB}.`,
        p1: {s: `object labeled ${cA}`, o: cB, dir: "12 o'clock", canon: 'above'},
        s2: `The object labeled ${cB} is at the 9 o'clock position relative to ${cC}.`,
        p2: {s: `object labeled ${cB}`, o: cC, dir: "9 o'clock", canon: 'left'},
        q: `Where is ${cC} relative to ${cA}?`,
        qSubj: cC,
        qObj: cA
      },
      {
        s1: `Marker ${cA} is to the left of Marker ${cB}. Marker ${cB} is above Marker ${cC}.`,
        p1: {s: `Marker ${cA}`, o: `Marker ${cB}`, dir: 'left', canon: 'left'},
        s2: null,
        p2: {s: `Marker ${cB}`, o: `Marker ${cC}`, dir: 'above', canon: 'above'},
        q: `What is the directional relation of Marker ${cC} to Marker ${cA}?`,
        qSubj: `Marker ${cC}`,
        qObj: `Marker ${cA}`
      },
      {
        s1: `Beacon ${cA} sits due north of Beacon ${cB}.`,
        p1: {s: `Beacon ${cA}`, o: `Beacon ${cB}`, dir: 'north', canon: 'north'},
        s2: `Beacon ${cB} sits due east of Beacon ${cC}.`,
        p2: {s: `Beacon ${cB}`, o: `Beacon ${cC}`, dir: 'east', canon: 'east'},
        q: `What is the position of Beacon ${cC} relative to Beacon ${cA}?`,
        qSubj: `Beacon ${cC}`,
        qObj: `Beacon ${cA}`
      },
      {
        s1: `The agent ${cA} presents lower right to the agent ${cB}.`,
        p1: {s: `agent ${cA}`, o: `agent ${cB}`, dir: 'lower right', canon: 'lower-right'},
        s2: `The agent ${cC} is at the 12 o'clock position relative to ${cA}.`,
        p2: {s: `agent ${cC}`, o: cA, dir: "12 o'clock", canon: 'above'},
        q: `What is the relation of the agent ${cC} to the agent ${cB}?`,
        qSubj: `agent ${cC}`,
        qObj: `agent ${cB}`
      }
    ]
    const spec = spatialPairs[mode]
    const e1 = spec.p1.s.replace(/^(?:object labeled|agent)\s+/i, '')
    const e2 = spec.p1.o.replace(/^(?:object labeled|agent)\s+/i, '')
    const e3 = spec.p2.s.replace(/^(?:object labeled|agent)\s+/i, '')
    const e4 = spec.p2.o.replace(/^(?:object labeled|agent)\s+/i, '')
    const closure = inferSpatialClosure(
      [
        {from: e1, to: e2, rawFrom: e1, rawTo: e2, spatial: lookupSpatialRelation(spec.p1.canon)},
        {from: e3, to: e4, rawFrom: e3, rawTo: e4, spatial: lookupSpatialRelation(spec.p2.canon)}
      ],
      6
    )
    const qS = spec.qSubj.replace(/^(?:object labeled|agent)\s+/i, '')
    const qO = spec.qObj.replace(/^(?:object labeled|agent)\s+/i, '')
    const expectedRel = closure.describePair(qS, qO)
    assert(expectedRel?.rel, `Missing spatial closure for ${qS} -> ${qO}`)
    const checkToken = expectedRel.rel.split(/[\s-]+/)[0]

    if (spec.s2 === null) {
      return {
        slice: 'spatial_8dir_clock_and_temporal',
        expectedAnswer: checkToken,
        turns: [
          {
            say: spec.s1,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: spec.p1.s, object: spec.p1.o, prop: spec.p1.dir}},
              {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: spec.p2.s, object: spec.p2.o, prop: spec.p2.dir}}
            ]
          },
          {
            say: spec.q,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: spec.qSubj, object: spec.qObj}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    // Use `@wm.c*` render on multi-turn clock-face / `presents <dir> to` chains where `deduceMultiTurnSpatial` shines!
    return {
      slice: 'spatial_8dir_clock_and_temporal',
      expectedAnswer: checkToken,
      turns: [
        {
          say: spec.s1,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: spec.p1.s, object: spec.p1.o, prop: spec.p1.dir}}
          ]
        },
        {
          say: spec.s2,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: spec.p2.s, object: spec.p2.o, prop: spec.p2.dir}}
          ]
        },
        {
          say: spec.q,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${checkToken}`}}]
        }
      ]
    }
  }

  if (mode <= 6) {
    // Relative time anchors (`yesterday`, `this morning`, `this afternoon`, `this evening`) on `moves_to`
    const person = rng.pick(ALL_NAMES)
    const [r1, r2, r3] = rng.pickN(ROOMS, 3)
    const askFirst = mode === 5
    // Chronological order: yesterday (r1) -> this morning (r2) -> this afternoon (r3), told out of chronological order!
    const t0Say = `${person} walked to the ${r2} this morning. ${person} walked to the ${r1} yesterday.`
    const t1Say = `${person} walked to the ${r3} this afternoon.`
    const targetRoom = askFirst ? r2 : r3
    const expBefore = askFirst ? r1 : r2
    return {
      slice: 'spatial_8dir_clock_and_temporal',
      expectedAnswer: expBefore,
      turns: [
        {
          say: t0Say,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r2, prop: 'this morning'}},
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r1, prop: 'yesterday'}}
          ]
        },
        {
          say: t1Say,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r3, prop: 'this afternoon'}}
          ]
        },
        {
          say: `Where was ${person} before the ${targetRoom}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: 'rel.at_loc', subject: person, object: targetRoom, prop: 'before'}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (mode === 7) {
    // Narrative `after` subordinator event ordering
    const person = rng.pick(MALE_NAMES)
    const room = rng.pick(ROOMS)
    const actPair = rng.pick([
      {later: 'locked the studio door', earlier: 'packed his cello'},
      {later: 'extinguished the brass lamp', earlier: 'shelved his ledger'},
      {later: 'latched the courtyard shutter', earlier: 'wound his chronometer'},
      {later: 'sealed the archive cabinet', earlier: 'sorted his blueprints'}
    ])
    const askTrue = idx % 2 === 0
    const qClaim = askTrue
      ? `${person} ${actPair.earlier} started before ${person} ${actPair.later}?`
      : `${person} ${actPair.later} started before ${person} ${actPair.earlier}?`
    return {
      slice: 'spatial_8dir_clock_and_temporal',
      expectedAnswer: askTrue ? 'yes' : 'no',
      turns: [
        {
          say: `${person} stepped into the ${room}. ${person} ${actPair.later} after he ${actPair.earlier}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: room}}
          ]
        },
        {
          say: `Based on the sequence of events above, is it true that: ${qClaim}`,
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${askTrue ? 'true' : 'false'}`}}]
        }
      ]
    }
  }

  // Modes 8..9: Container `fits inside` transitive chain (`yes` & `no`)
  const [cSmall, cMid, cBig] = [
    rng.pick(['velvet pouch', 'tin box', 'linen case', 'brass tube']),
    rng.pick(['leather satchel', 'canvas backpack', 'wicker basket', 'cedar casket']),
    rng.pick(['oak steamer trunk', 'iron wardrobe', 'cargo crate', 'pine chest'])
  ]
  const askPos = mode === 8
  const qSubj = askPos ? cSmall : cBig
  const qObj = askPos ? cBig : cSmall
  return {
    slice: 'spatial_8dir_clock_and_temporal',
    expectedVerdict: askPos ? 'yes' : 'no',
    turns: [
      {
        say: `The ${cSmall} fits inside the ${cMid}. The ${cMid} fits inside the ${cBig}.`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.less_than', polarity: 'mod.pos', weight: 'wt.all', subject: cSmall, object: cMid}},
          {type: 'tool.reason-assert', args: {rel: 'rel.less_than', polarity: 'mod.pos', weight: 'wt.all', subject: cMid, object: cBig}}
        ]
      },
      {
        say: `Does the ${qSubj} fit inside the ${qObj}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.less_than', subject: qSubj, object: qObj}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

// ============================================================================
// Slice 5 (`700` convs): Multi-Domain Elliptical Booking, Verb-Object Kinship & Public-KB-after-Persona
// ============================================================================
function buildSlice5BookingKinshipPublicConv(rng, idx, pools) {
  const mode = idx % 7
  // 0..2 (300): Multi-domain elliptical booking (restaurant, hotel, train/flight; 3–4 `@wm.f*` per setup turn!)
  // 3..4 (200): Verb-object / PP / coordinated narrative kinship with gender propagation
  // 5..6 (200): 2–3 persona facts (`@wm.f*`) + public KB lookup (`0` `@wm.n*`) OR out-of-KB abstention

  if (mode === 0) {
    // Restaurant booking: 4 initial slots (`cuisine`, `location` area, `party_size`, `time`) + elliptical 2-slot update
    const cuisines = ['Thai', 'Korean', 'Vietnamese', 'Lebanese', 'Turkish', 'Greek', 'Mexican', 'Indian', 'Italian', 'Japanese']
    const [c1, c2] = rng.pickN(cuisines, 2)
    const area = rng.pick(['north', 'south', 'east', 'west', 'centre'])
    const [n1, n2] = rng.pickN([2, 3, 4, 5, 6], 2)
    const [t1, t2] = rng.pickN(['6:15 pm', '6:45 pm', '7:15 pm', '7:45 pm', '8:15 pm'], 2)
    const askSlot = idx % 3 // 0: updated cuisine, 1: updated party_size, 2: preserved area!
    const mealWord = rng.pick(['dinner', 'evening', 'supper', 'restaurant', 'table', 'bistro'])
    const cuisineQs = [
      `What cuisine did I decide on for my ${mealWord} booking?`,
      `Which cuisine did I settle on for our ${mealWord} reservation?`,
      `Remind me what type of food I chose for the ${mealWord} booking?`,
      `What style of food did I pick in the end for my ${mealWord} reservation?`
    ]
    const guestQs = [
      `How many guests did I settle on for the ${mealWord} reservation?`,
      `For how many people did I decide to book the ${mealWord} table?`,
      `How many diners is my ${mealWord} booking set for now?`,
      `What party size did I choose in the end for my ${mealWord} reservation?`
    ]
    const areaQs = [
      `Which area of town did I choose for the ${mealWord} booking?`,
      `What part of town did I decide on for my ${mealWord} reservation?`,
      `In which side of town did I settle on booking our ${mealWord} spot?`,
      `Remind me what location in town I picked for the ${mealWord} booking?`
    ]
    const qSpec =
      askSlot === 0
        ? {say: rng.pick(cuisineQs), field: 'field.preference', exp: c2}
        : askSlot === 1
          ? {say: rng.pick(guestQs), field: 'field.quantity', exp: String(n2)}
          : {say: rng.pick(areaQs), field: 'field.location', exp: area}

    return {
      slice: 'booking_kinship_and_public_kb',
      expectedAnswer: qSpec.exp,
      turns: [
        {
          say: `I am looking for ${c1} food in the ${area} side of town for ${n1} people at ${t1}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.preference', value: `wm.fact@cuisine|${c1}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@location|${area}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@party_size|${n1}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@time|${t1}`}}
          ]
        },
        {
          say: `Actually, some ${c2} type of food at ${t2} for ${n2} guests would be better.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.preference', value: `wm.fact@cuisine|${c2}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@time|${t2}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `wm.fact@party_size|${n2}`}}
          ]
        },
        {
          say: qSpec.say,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: qSpec.field, role: 'booking'}}]
        }
      ]
    }
  }

  if (mode === 1) {
    // Hotel booking: `price_range`, `stars`, `stay` nights, `day` + elliptical update
    const [pr1, pr2] = rng.pickN(['cheap', 'moderate', 'expensive'], 2)
    const [st1, st2] = rng.pickN([3, 4, 5], 2)
    const [nights1, nights2] = rng.pickN([2, 3, 4, 5], 2)
    const [day1, day2] = rng.pickN(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'], 2)
    const askUpdatedStay = idx % 2 === 0
    const tripTag = rng.pick(['hotel', 'lodging', 'guesthouse', 'inn', 'weekend', 'holiday'])
    const stayQs = [
      `How many nights did I decide to stay for my ${tripTag} booking?`,
      `What length of stay in nights did I settle on for the ${tripTag} reservation?`,
      `For how many nights is my ${tripTag} booking set in the end?`,
      `Remind me how many nights I chose for our ${tripTag} reservation?`
    ]
    const dayQs = [
      `What day did I settle on for my ${tripTag} reservation?`,
      `Which weekday did I decide on for starting the ${tripTag} booking?`,
      `On what day does my ${tripTag} booking begin now?`,
      `Remind me which day I picked in the end for the ${tripTag} reservation?`
    ]
    const qSpec = askUpdatedStay
      ? {say: rng.pick(stayQs), field: 'field.stay', exp: String(nights2)}
      : {say: rng.pick(dayQs), field: 'field.day', exp: day2}

    return {
      slice: 'booking_kinship_and_public_kb',
      expectedAnswer: qSpec.exp,
      turns: [
        {
          say: `I need a ${pr1} ${st1}-star hotel for ${nights1} nights starting ${day1}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.preference', value: `wm.fact@price_range|${pr1}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.preference', value: `wm.fact@stars|${st1}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: `wm.fact@stay|${nights1}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@day|${day1}`}}
          ]
        },
        {
          say: `Actually, make that ${nights2} nights starting ${day2} in a ${pr2} place.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: `wm.fact@stay|${nights2}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@day|${day2}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.preference', value: `wm.fact@price_range|${pr2}`}}
          ]
        },
        {
          say: qSpec.say,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: qSpec.field, role: 'booking'}}]
        }
      ]
    }
  }

  if (mode === 2) {
    // Train / Flight booking: `departure`, `destination`, `day`, `leave_at` + elliptical update
    const towns = ['Inverness', 'Aberdeen', 'Salzburg', 'Graz', 'Trondheim', 'Bergen', 'Coimbra', 'Braga', 'Uppsala', 'Lund']
    const [orig, dest1, dest2] = rng.pickN(towns, 3)
    const day = rng.pick(['Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Sunday'])
    const [clk1, clk2] = rng.pickN(['08:15', '09:45', '11:30', '14:15', '16:45'], 2)
    const askTime = idx % 2 === 0
    const railTag = rng.pick(['train', 'rail', 'express', 'intercity', 'morning', 'ticket'])
    const timeQs = [
      `What departure time did I settle on for my ${railTag} booking?`,
      `At what time did I decide to leave on my ${railTag} reservation?`,
      `Which departure hour did I choose in the end for the ${railTag} booking?`,
      `Remind me what time my ${railTag} reservation is set to depart?`
    ]
    const destQs = [
      `What destination did I decide on for my ${railTag} reservation?`,
      `Where did I settle on travelling to for my ${railTag} booking?`,
      `Which city did I pick as the destination on my ${railTag} booking?`,
      `Remind me where my ${railTag} reservation is heading in the end?`
    ]
    const qSpec = askTime
      ? {say: rng.pick(timeQs), field: 'field.time', exp: clk2}
      : {say: rng.pick(destQs), field: 'field.location', exp: dest2}

    return {
      slice: 'booking_kinship_and_public_kb',
      expectedAnswer: qSpec.exp,
      turns: [
        {
          say: `I want a train leaving from ${orig} to ${dest1} on ${day} leaving at ${clk1}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@departure|${orig}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@destination|${dest1}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@day|${day}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@time|${clk1}`}}
          ]
        },
        {
          say: `Actually, change that to ${dest2} leaving at ${clk2}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@destination|${dest2}`}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@time|${clk2}`}}
          ]
        },
        {
          say: qSpec.say,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: qSpec.field, role: 'booking'}}]
        }
      ]
    }
  }

  if (mode <= 4) {
    // Verb-object / PP / coordinated narrative kinship with gender propagation
    const [f1, f2] = rng.pickN(FEMALE_NAMES, 2)
    const [m1, m2] = rng.pickN(MALE_NAMES, 2)
    if (mode === 3) {
      // Verb-object PP kinship: "<f1> braided the hair of her daughter <f2>. <m1>'s sister <f2> thanked him for tea." => m1 is son of f1!
      const act = rng.pick([
        'braided the hair of',
        'packed the lunchbox of',
        'mended the winter shawl of',
        'reviewed the music notebook of'
      ])
      const closure = inferKinshipClosure(
        [
          {from: f2, to: f1, rawFrom: f2, rawTo: f1, base: 'child', fromGender: 'F'},
          {from: f2, to: m1, rawFrom: f2, rawTo: m1, base: 'sibling', fromGender: 'F', toGender: 'M'}
        ],
        4
      )
      const exp = closure.queryPair(m1, f1)?.label || 'son'
      return {
        slice: 'booking_kinship_and_public_kb',
        expectedAnswer: exp,
        turns: [
          {
            say: `${f1} ${act} her daughter ${f2}.`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: f2, object: f1, prop: 'daughter'}}
            ]
          },
          {
            say: `${m1}'s sister ${f2} thanked him for bringing hot tea.`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: f2, object: m1, prop: 'sister'}}
            ]
          },
          {
            say: `How is ${m1} related to ${f1}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: m1, object: f1}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    // Mode 4: Coordinated subject kinship ("<m1> and his brother <m2> repaired the fence. <m2>'s daughter, <f1>, painted the gate.") => m1 is uncle of f1 / f1 is niece of m1!
    const askUncle = idx % 2 === 0
    const qSubj = askUncle ? m1 : f1
    const qObj = askUncle ? f1 : m1
    const exp = askUncle ? 'uncle' : 'niece'
    return {
      slice: 'booking_kinship_and_public_kb',
      expectedAnswer: exp,
      turns: [
        {
          say: `${m1} and his brother ${m2} repaired the garden trellis. ${m2}'s daughter, ${f1}, watered the herbs.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: m2, object: m1, prop: 'brother'}},
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: f1, object: m2, prop: 'daughter'}}
          ]
        },
        {
          say: `What is the family relationship of ${qSubj} to ${qObj}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: qSubj, object: qObj}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  // Modes 5..6: 3 persona facts (`work`, `city`, `pet`) -> public KB question (`0` `@wm.n*`!) OR out-of-KB abstention
  const job = rng.pick(['cartographer', 'archivist', 'botanist', 'violinist', 'watchmaker', 'architect', 'curator', 'sculptor', 'librarian', 'beekeeper'])
  const homeCity = rng.pick(['Klagenfurt', 'Innsbruck', 'Maribor', 'Tartu', 'Odense', 'Aarhus', 'Ghent', 'Bruges', 'Lübeck', 'Rostock', 'Bolzano', 'Trento'])
  const pet = rng.pick(['beagle', 'terrier', 'tortoise', 'canary', 'spaniel', 'ferret', 'parakeet', 'greyhound'])
  const personaTurn = {
    say: `I work as a ${job}, I live in ${homeCity}, and I keep a ${pet}.`,
    drawn: 'nothing',
    calls: [
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: `wm.fact@work|${job}`}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: `wm.fact@city|${homeCity}`}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.pet', value: `wm.fact@pet|${pet}`}}
    ]
  }

  if (mode === 5 || idx % 5 !== 0) {
    const kbItem = pools.verifiedPublicKb[idx % pools.verifiedPublicKb.length]
    const qSay =
      kbItem.field === 'kb.capital'
        ? rng.pick([
            `What is the capital of ${kbItem.term}?`,
            `Which city is the capital of ${kbItem.term}?`,
            `Can you tell me the capital city of ${kbItem.term}?`
          ])
        : kbItem.field === 'kb.currency'
          ? rng.pick([
              `What currency is used in ${kbItem.term}?`,
              `Which official currency do people use in ${kbItem.term}?`,
              `Tell me what currency ${kbItem.term} uses.`
            ])
          : kbItem.field === 'kb.country'
            ? rng.pick([
                `Which country is ${kbItem.term} located in?`,
                `In what country is ${kbItem.term} situated?`,
                `What country is ${kbItem.term} part of?`
              ])
            : kbItem.field === 'kb.legs'
              ? rng.pick([
                  `How many legs does a ${kbItem.term} have?`,
                  `Count of legs on a ${kbItem.term}: how many legs does a ${kbItem.term} have?`,
                  `In biology, how many legs does a ${kbItem.term} possess?`
                ])
              : kbItem.field === 'kb.habitat'
                ? rng.pick([
                    `What habitat does a ${kbItem.term} live in?`,
                    `In which natural habitat does a ${kbItem.term} dwell?`
                  ])
                : rng.pick([
                    `What does a ${kbItem.term} eat?`,
                    `What food does a ${kbItem.term} normally eat?`
                  ])
    return {
      slice: 'booking_kinship_and_public_kb',
      isPublicKbTurn: true,
      expectedAnswer: kbItem.answer,
      turns: [
        personaTurn,
        {
          say: qSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.knowledge-find', args: {query: kbItem.term, source: kbItem.source}},
            {type: 'tool.knowledge-get', args: {batch: '@b1', field: kbItem.field, direction: 'direction.out'}}
          ]
        }
      ]
    }
  }

  // Out-of-KB public question after persona facts -> honest abstention (`total=0` -> STOP!)
  const absentPlace = pools.verifiedAbsentWords[(idx * 3) % pools.verifiedAbsentWords.length]
  const capPlace = absentPlace[0].toUpperCase() + absentPlace.slice(1)
  return {
    slice: 'booking_kinship_and_public_kb',
    isPublicKbTurn: true,
    expectedAbstain: true,
    turns: [
      personaTurn,
      {
        say: `What is the capital of ${capPlace}?`,
        drawn: 'nothing',
        calls: [{type: 'tool.knowledge-find', args: {query: capPlace, source: 'knowledge.places'}}]
      }
    ]
  }
}

// ============================================================================
// Slice 6 (`500` convs): Multi-Sentence Rules Deduction + Moved Objects & Witness Beliefs
// ============================================================================
function buildSlice6RulesAndBeliefsConv(rng, idx) {
  const mode = idx % 5
  // 0..2 (300): Multi-sentence ProofWriter/RuleTaker conjunctive & negative rules (`yes`, `no`, `unknown`)
  // 3 (100): `bAbI 1-3` multi-sentence pickup/movement/drop + `before <place>` temporal location
  // 4 (100): `ToMi` witness departure + false belief (`rop.belief` + `scope.believe`)

  if (mode <= 2) {
    const [a1, a2, a3, a4] = rng.pickN(RULE_ADJECTIVES, 4)
    const [k1, k2] = rng.pickN(RULE_KINDS, 2)
    const [ent, distEnt] = rng.pickN(ALL_NAMES, 2)
    const prefix = FRAMING_PREFIXES[idx % FRAMING_PREFIXES.length]

    if (mode === 0) {
      // Positive conjunctive rule satisfied -> `yes`
      const setupSay = `All ${a1}, ${a2} things are ${a3}. ${ent} is ${a1}. ${ent} is ${a2}. ${distEnt} is ${a4}.`
      return {
        slice: 'multisentence_rules_and_beliefs',
        expectedVerdict: 'yes',
        turns: [
          {
            say: setupSay,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: a1, object: a3, prop: a2}},
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: a1}},
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: a2}},
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: distEnt, object: a4}}
            ]
          },
          {
            say: `${prefix} is it true that: ${ent} is ${a3}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: ent, object: a3}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    if (mode === 1) {
      // Taxonomic + negative universal rule -> `no`
      const setupSay = `Every ${k1} is a ${k2}. No ${k2} is ${a3}. ${ent} is a ${k1}.`
      return {
        slice: 'multisentence_rules_and_beliefs',
        expectedVerdict: 'no',
        turns: [
          {
            say: setupSay,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k1, object: k2}},
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.neg', weight: 'wt.never', subject: k2, object: a3}},
              {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: k1}}
            ]
          },
          {
            say: `${prefix} is ${ent} ${a3}?`,
            drawn: 'nothing',
            calls: [
              {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: ent, object: a3}},
              {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
            ]
          }
        ]
      }
    }

    // Mode 2: Partial conjunctive antecedent -> `open_world_unknown`!
    const setupSay = `If someone is ${a1} and ${a2} then they are ${a3}. ${ent} is ${a1}. ${distEnt} is ${a2}.`
    return {
      slice: 'multisentence_rules_and_beliefs',
      expectedVerdict: 'unknown',
      turns: [
        {
          say: setupSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: a1, object: a3, prop: a2}},
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: a1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: distEnt, object: a2}}
          ]
        },
        {
          say: `${prefix} is ${ent} ${a3}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: ent, object: a3}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  if (mode === 3) {
    // `bAbI 1-3` carried object across rooms + `"before the <r3>"` query!
    const person = rng.pick(ALL_NAMES)
    const [r1, r2, r3] = rng.pickN(ROOMS, 3)
    const obj = rng.pick(PORTABLE_OBJECTS)
    const askBefore = idx % 2 === 0
    const qSay = askBefore ? `Where was the ${obj} before the ${r3}?` : `Where is the ${obj} now?`
    const qArgs = askBefore
      ? {op: 'rop.temporal', rel: 'rel.at_loc', subject: obj, object: r3, prop: 'before'}
      : {op: 'rop.temporal', rel: 'rel.at_loc', subject: obj}
    const expRoom = askBefore ? r2 : r3
    return {
      slice: 'multisentence_rules_and_beliefs',
      expectedAnswer: expRoom,
      turns: [
        {
          say: `${person} went to the ${r1}. ${person} picked up the ${obj}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.holds_at', polarity: 'mod.pos', weight: 'wt.all', subject: obj, object: person}}
          ]
        },
        {
          say: `${person} walked to the ${r2}. Then ${person} moved to the ${r3} and dropped the ${obj}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r2}},
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r3}},
            {type: 'tool.reason-assert', args: {rel: 'rel.holds_at', polarity: 'mod.neg', weight: 'wt.all', subject: obj, object: person}}
          ]
        },
        {
          say: qSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: qArgs},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  // Mode 4: `ToMi` witness belief (1st-order & 2nd-order epistemic scope!)
  const [p1, p2] = rng.pickN(ALL_NAMES, 2)
  const [r1, r2] = rng.pickN(ROOMS, 2)
  const [c1, c2] = rng.pickN(CONTAINERS, 2)
  const obj = rng.pick(PORTABLE_OBJECTS)
  const secondOrder = idx % 2 === 1
  const qSay = secondOrder
    ? `Where does ${p2} think ${p1} thinks the ${obj} is?`
    : `Where does ${p1} think the ${obj} is?`
  const scopeArgs = secondOrder
    ? {mode: 'scope.believe', agent: p2, anchor: p1}
    : {mode: 'scope.believe', agent: p1}

  return {
    slice: 'multisentence_rules_and_beliefs',
    expectedAnswer: c1,
    turns: [
      {
        say: `${p1} is in the ${r1}. ${p2} is in the ${r1}. The ${obj} is in the ${c1}.`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: p1, object: r1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: p2, object: r1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: obj, object: c1}}
        ]
      },
      {
        say: `${p1} moved to the ${r2}. ${p2} moved the ${obj} to the ${c2}.`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: p1, object: r2}},
          {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: obj, object: c2}}
        ]
      },
      {
        say: qSay,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-scope', args: scopeArgs},
          {type: 'tool.reason-query', args: {op: 'rop.belief', rel: 'rel.at_loc', subject: obj}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.2'}}
        ]
      }
    ]
  }
}

// ============================================================================
// Main Orchestrator: Replay, Oracle Verification, `@wm.*` Position Audit & Batch Writer
// ============================================================================
export async function generateVsallmCapabilitiesV5({
  seed = 202612305,
  scale = 1.0,
  batchDir = DEFAULT_BATCH_DIR,
  writeBatch = false
} = {}) {
  const rng = createRng(seed)
  const leakIndex = buildEvaluationFiveGramIndex()
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = existsSync(CATALOG_DIR) ? openNodeCatalog(CATALOG_DIR) : null
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const helper = createEpisodeFeatureExtractor(config)

  const sliceTargets = [
    ['choice_lexical_and_relation_qa', Math.round(600 * scale), (r, i, p) => buildSlice1LexicalConv(r, i, p)],
    ['word_graphs_dijkstra_and_degree', Math.round(600 * scale), (r, i) => buildSlice2GraphConv(r, i)],
    ['story_rates_fractions_and_ledgers', Math.round(600 * scale), (r, i) => buildSlice3StoryMathConv(r, i)],
    ['spatial_8dir_clock_and_temporal', Math.round(600 * scale), (r, i) => buildSlice4SpatialTemporalConv(r, i)],
    ['booking_kinship_and_public_kb', Math.round(700 * scale), (r, i, p) => buildSlice5BookingKinshipPublicConv(r, i, p)],
    ['multisentence_rules_and_beliefs', Math.round(500 * scale), (r, i) => buildSlice6RulesAndBeliefsConv(r, i)]
  ]

  const accepted = []
  const countsBySlice = {}
  const turnsBySlice = {}
  const seenTurn0 = new Set()
  const exactSentenceCounts = new Map()
  let leakRejected = 0
  let replayRejected = 0
  const dropDiagnostics = {}

  let wmPos1 = 0
  let wmPos2Plus = 0
  let publicKbTurnsChecked = 0

  try {
    const pools = await buildVerifiedLexicalPools(kb, leakIndex.vsallmDevQuotedTerms)
    assert(pools.antonymItems.length >= 15, `Too few antonym items: ${pools.antonymItems.length}`)
    assert(pools.hypernymItems.length >= 15, `Too few hypernym items: ${pools.hypernymItems.length}`)
    assert(pools.commonsenseItems.length >= 8, `Too few commonsense items: ${pools.commonsenseItems.length}`)
    assert(pools.oddOneOutItems.length >= 15, `Too few odd-one-out items: ${pools.oddOneOutItems.length}`)
    assert(pools.verifiedPublicKb.length >= 15, `Too few public KB items: ${pools.verifiedPublicKb.length}`)
    assert(pools.verifiedAbsentWords.length >= 20, `Too few absent words: ${pools.verifiedAbsentWords.length}`)

    for (const [sliceName, targetCount, buildFn] of sliceTargets) {
      countsBySlice[sliceName] = 0
      turnsBySlice[sliceName] = 0
      let attempts = 0
      while (countsBySlice[sliceName] < targetCount && attempts < targetCount * 35) {
        const idx = attempts++
        const cand = buildFn(rng, idx, pools)
        const t0Key = normTokens(cand.turns[0].say).join(' ')
        if (seenTurn0.has(t0Key)) continue
        const sentKeys = cand.turns.map(t => normTokens(t.say).join(' '))
        if (sentKeys.some(sk => (exactSentenceCounts.get(sk) ?? 0) >= 10)) continue

        if (hasForbiddenFiveGram(cand, leakIndex.allForbidden5Grams)) {
          leakRejected++
          continue
        }

        const rep = await replayConversation(cand, {config, reader, kb, featureHelper: helper})
        if (!rep.ok) {
          replayRejected++
          const reasons = Array.isArray(rep.droppedReasons)
            ? rep.droppedReasons
            : Object.keys(rep.droppedReasons ?? {unknown: 1})
          for (const r of reasons) {
            dropDiagnostics[r] = (dropDiagnostics[r] ?? 0) + 1
          }
          continue
        }

        // Verify 0 `host.rejection` wires across all replayed steps!
        const hostRejClassIdx = config.classes.indexOf('host.rejection')
        let wireViolation = false
        for (const st of rep.steps ?? []) {
          if (hostRejClassIdx >= 0 && (st.types ?? []).includes(hostRejClassIdx)) {
            wireViolation = true
          }
        }
        if (wireViolation) {
          replayRejected++
          dropDiagnostics['host_rejection_wire'] = (dropDiagnostics['host_rejection_wire'] ?? 0) + 1
          continue
        }

        // On public KB turns after persona facts, explicitly verify `0` `@wm.n*` wires in workingMemory
        // and `0` `str()` slots on `wm.*` wires!
        if (cand.isPublicKbTurn) {
          const pubPart = readVisitorMessage(cand.turns.at(-1).say, reader).parts[0]
          const wmPub = await buildWorkingMemory({
            sessionState: rep.finalState ?? createEmptySessionState(),
            partReading: pubPart,
            kb
          })
          assertZeroStrOnWmAndQuantityWires(wmPub.selectableWires)
          if (wmPub.nothings.length > 0) {
            replayRejected++
            dropDiagnostics['public_kb_wm_nothing_leak'] = (dropDiagnostics['public_kb_wm_nothing_leak'] ?? 0) + 1
            continue
          }
          publicKbTurnsChecked++
        }

        // Oracle ground-truth verification on final turn reply
        const lastStep = rep.steps.at(-1)
        const finalReply = String(lastStep?.outcomes?.at(-1)?.reply ?? '').toLowerCase()
        if (!finalReply.trim()) {
          replayRejected++
          dropDiagnostics['empty_final_reply'] = (dropDiagnostics['empty_final_reply'] ?? 0) + 1
          continue
        }
        if (cand.expectedAbstain) {
          if (!finalReply.includes("don't have a public record") && !finalReply.includes("don't know")) {
            replayRejected++
            dropDiagnostics['abstain_mismatch'] = (dropDiagnostics['abstain_mismatch'] ?? 0) + 1
            continue
          }
        } else if (cand.expectedVerdict === 'yes') {
          if (!finalReply.startsWith('yes') && !/\btrue\b/.test(finalReply)) {
            replayRejected++
            dropDiagnostics['verdict_yes_mismatch'] = (dropDiagnostics['verdict_yes_mismatch'] ?? 0) + 1
            continue
          }
        } else if (cand.expectedVerdict === 'no') {
          if (!finalReply.startsWith('no') && !/\bfalse\b/.test(finalReply)) {
            replayRejected++
            dropDiagnostics['verdict_no_mismatch'] = (dropDiagnostics['verdict_no_mismatch'] ?? 0) + 1
            continue
          }
        } else if (cand.expectedVerdict === 'unknown') {
          if (finalReply.startsWith('yes') || finalReply.startsWith('no,')) {
            replayRejected++
            dropDiagnostics['verdict_unknown_mismatch'] = (dropDiagnostics['verdict_unknown_mismatch'] ?? 0) + 1
            continue
          }
        }
        if (cand.expectedAnswer !== undefined) {
          const want = String(cand.expectedAnswer).toLowerCase()
          if (!finalReply.includes(want)) {
            replayRejected++
            dropDiagnostics[`answer_mismatch:${sliceName}`] = (dropDiagnostics[`answer_mismatch:${sliceName}`] ?? 0) + 1
            continue
          }
        }
        if (cand.expectedTotal !== undefined) {
          const numRe = new RegExp(`(?<![0-9.])${cand.expectedTotal}(?![0-9])`)
          if (!numRe.test(finalReply.replace(/,/g, ''))) {
            replayRejected++
            dropDiagnostics[`total_mismatch:${sliceName}`] = (dropDiagnostics[`total_mismatch:${sliceName}`] ?? 0) + 1
            continue
          }
        }

        // Count `@wm.*` target positions (`wm.f1`/`wm.c1`/`wm.n1`/`wm.offer1` vs `2+`)
        for (const st of rep.steps ?? []) {
          for (const d of st.decisions ?? []) {
            if (!d.call?.args) continue
            for (const v of Object.values(d.call.args)) {
              const sv = String(v ?? '').replace(/^@/, '')
              const m = sv.match(/^wm\.(?:f|c|n|offer)(\d+)$/)
              if (m) {
                if (Number(m[1]) === 1) wmPos1++
                else wmPos2Plus++
              }
            }
          }
        }

        seenTurn0.add(t0Key)
        for (const sk of sentKeys) exactSentenceCounts.set(sk, (exactSentenceCounts.get(sk) ?? 0) + 1)
        const cleanConv = {
          id: `v5-${sliceName}-${String(countsBySlice[sliceName] + 1).padStart(4, '0')}`,
          slice: sliceName,
          turns: cand.turns
        }
        accepted.push(cleanConv)
        countsBySlice[sliceName]++
        turnsBySlice[sliceName] += cand.turns.length
      }

      assert.equal(
        countsBySlice[sliceName],
        targetCount,
        `Slice ${sliceName} only produced ${countsBySlice[sliceName]}/${targetCount} conversations. Drops: ${JSON.stringify(dropDiagnostics)}`
      )
      console.error(`[gen-v5] ${sliceName}: ${countsBySlice[sliceName]}/${targetCount} verified (${turnsBySlice[sliceName]} turns)`)
    }
  } finally {
    catalog?.close?.()
  }

  // Final exhaustive 0-leak audit across every accepted utterance
  let vsallmDevOverlaps = 0
  let indepValOverlaps = 0
  let allCasesOverlaps = 0
  let reviewDocsOverlaps = 0
  for (const conv of accepted) {
    for (const t of conv.turns) {
      for (const g of fiveGramsOf(t.say)) {
        if (leakIndex.vsallmDev5Grams.has(g)) vsallmDevOverlaps++
        if (leakIndex.indepVal5Grams.has(g)) indepValOverlaps++
        if (leakIndex.allCases5Grams.has(g)) allCasesOverlaps++
        if (leakIndex.reviewDocs5Grams.has(g)) reviewDocsOverlaps++
      }
    }
  }
  assert.equal(vsallmDevOverlaps, 0, `5-word overlap with vsallm-dev: ${vsallmDevOverlaps}`)
  assert.equal(indepValOverlaps, 0, `5-word overlap with independent-everyday-val: ${indepValOverlaps}`)
  assert.equal(allCasesOverlaps, 0, `5-word overlap with nlu-demo cases: ${allCasesOverlaps}`)
  assert.equal(reviewDocsOverlaps, 0, `5-word overlap with review/proposal docs: ${reviewDocsOverlaps}`)

  let maxExactSentenceRepeat = 0
  for (const v of exactSentenceCounts.values()) {
    if (v > maxExactSentenceRepeat) maxExactSentenceRepeat = v
  }
  assert(maxExactSentenceRepeat <= 15, `maxExactSentenceRepeat=${maxExactSentenceRepeat} > 15`)

  const wmTotal = wmPos1 + wmPos2Plus
  const pos1Share = wmTotal > 0 ? Number((wmPos1 / wmTotal).toFixed(4)) : 0
  assert(pos1Share <= 0.5, `@wm.* pos1Share=${pos1Share} exceeds 0.50`)

  const totalTurns = Object.values(turnsBySlice).reduce((a, b) => a + b, 0)
  let trainSha256 = null
  let checkBatchCheck = null

  if (writeBatch) {
    const authoredDir = join(batchDir, 'authored')
    mkdirSync(authoredDir, {recursive: true})
    const trainPath = join(authoredDir, 'train.jsonl')
    const content = accepted.map(c => JSON.stringify(c)).join('\n') + '\n'
    writeFileSync(trainPath, content, 'utf8')
    trainSha256 = createHash('sha256').update(content).digest('hex')

    const manifest = {
      batch: 'vsallm-capabilities-v5',
      writer:
        'vsaLLM/training/gen-vsallm-capabilities-v5.mjs (V4 capability batch: 6-slice oracle-verified build for 197-role template workingMemory + 5 R4 tool/KB/Deduction capabilities)',
      files: {
        'authored/train.jsonl': {
          sha256: trainSha256,
          rows: accepted.length
        }
      }
    }
    writeFileSync(join(batchDir, 'manifest.json'), JSON.stringify(manifest, null, 1) + '\n', 'utf8')

    const readme = `# \`vsallm-capabilities-v5\`

Multi-turn oracle-verified capability training batch for standalone \`vsaLLM\` (**V4 — Track 1 197-Role Template \`workingMemory\` + Track 2 General Tool/KB/Deduction Capabilities**), targeting choice-list grounded lexical & commonsense relation QA, word-graph shortest-path / weighted Dijkstra / direct-edge / node-degree QA, unit-rate × duration scaling + fractions + percentages + multi-item ledgers, 8-direction + clock-face (\`12/3/6/9 o'clock\`) 2D spatial chains & relative temporal ordering, multi-domain elliptical booking slot updates + verb-object narrative kinship + public-KB-after-persona lookups (\`0\` \`@wm.n*\`, plus honest abstentions outside compact KB), and multi-sentence conjunctive/negative rule deduction + witness beliefs (\`ToMi\`).

- **Author / Generator:** \`vsaLLM/training/gen-vsallm-capabilities-v5.mjs\` (deterministic seed \`${seed}\`), replayed end-to-end through \`soplang-nlu\` \`syntacticChunker\` (\`chunker-i8.sc.gz\`), \`knowledgeBase\` (\`WordNet 3.1\` + \`ConceptNet 5.7\` + compact catalog), \`replayConversation\`, and independent symbolic ground-truth oracle checks (\`0\` \`host.rejection\` targets, \`0\` \`str()\` slots on \`wm.*\`/\`value.quantity\` wires).
- **Files & Row Counts (see \`manifest.json\`):**
  - \`authored/train.jsonl\`: **\`${accepted.length}\` conversations** (\`${totalTurns}\` turns), SHA-256 \`${trainSha256}\` (training split).
- **6-Slice Breakdown:**
  1. \`choice_lexical_and_relation_qa\`: **\`${countsBySlice.choice_lexical_and_relation_qa}\` conversations** (offered option lists \`among/between "A", "B", and "C"\` over WordNet 3.1 + derivational antonyms, hypernyms, ConceptNet 5.7 predicates, 4-word odd-one-out, and honest abstentions when coined/rare words are absent; strictly disjoint from \`vsallm-dev\` lexical entries).
  2. \`word_graphs_dijkstra_and_degree\`: **\`${countsBySlice.word_graphs_dijkstra_and_degree}\` conversations** (multi-sentence edge turns across \`Node/Vertex/Hub/Relay/Beacon/Sector/Pylon/Outpost\`, reachability \`yes\`/\`no\`, BFS shortest-path hop counts, weighted Dijkstra shortest-path cost, direct-edge adjacency, and node degree including degree-\`0\` isolated vertices).
  3. \`story_rates_fractions_and_ledgers\`: **\`${countsBySlice.story_rates_fractions_and_ledgers}\` conversations** (declarative rate setup turns with \`0\` premature \`reason-calc\`, minute-to-hour unit-rate scaling, \`half\`/\`a third\`/\`a quarter\` of remaining capacity, percentages, and 3-crew budget/crate ledgers).
  4. \`spatial_8dir_clock_and_temporal\`: **\`${countsBySlice.spatial_8dir_clock_and_temporal}\` conversations** (8-direction + \`12/3/6/9 o'clock\` + \`presents <dir> to\` + \`object labeled X / agent X\` 2D spatial chains, \`yesterday / this morning / this afternoon\` relative temporal anchors, \`after\` event sequence ordering, and \`fits inside\` container chains).
  5. \`booking_kinship_and_public_kb\`: **\`${countsBySlice.booking_kinship_and_public_kb}\` conversations** (elliptical restaurant, hotel, and train booking slot updates queried via \`"What <slot> did I decide/settle on?"\`, verb-object/PP/coordinated narrative kinship with gender propagation, and 3-fact persona turns followed by public KB lookups with \`0\` \`@wm.n*\` interference + out-of-KB honest abstentions).
  6. \`multisentence_rules_and_beliefs\`: **\`${countsBySlice.multisentence_rules_and_beliefs}\` conversations** (2–4 sentence conjunctive & negative deductive rules balanced across \`yes\` / \`no\` / \`open_world_unknown\` with framing prefixes, \`bAbI 1–3\` carried-object \`before <room>\` history, and \`ToMi\` 1st/2nd-order witness beliefs).
- **Corpus-Diet, \`@wm.*\` Position Balance & Zero-Leak Hygiene:**
  - Max exact normalized sentence repeat: \`${maxExactSentenceRepeat} <= 10\` (below the \`15\` packer diet cap); \`0\` Turn-0 collisions.
  - \`@wm.*\` target position-1 share: \`${pos1Share}\` (\`<= 0.50\`; \`pos1=${wmPos1}\`, \`pos2+=${wmPos2Plus}\`).
  - \`>= 5\` held-out phrasing templates per slice (\`HELD_OUT_TEMPLATES_V5\`) reserved strictly outside \`train.jsonl\`.
  - **\`0\` 5-word overlaps** verified via \`wireVM-webmeet/tools/check-batch.py\` and exhaustive sliding 5-gram scan against \`nlu-demo/benchmarks/webmeet/cases/vsallm-dev/**\`, \`vsaLLM/eval/independent-everyday-val.jsonl\`, \`nlu-demo/benchmarks/webmeet/cases/**\`, \`opus-review.md\`, \`astra-review.md\`, \`astra-opinion.md\`, and \`jsMiniBrain.md\`.
- **Sources of wording:** Fresh programmatic English templates authored in \`gen-vsallm-capabilities-v5.mjs\` over disjoint synthetic entity pools and \`WordNet 3.1\` / \`ConceptNet 5.7\` / compact \`knowledgeBase\` entries; zero evaluation cases or review sentences copied or paraphrased.
`
    writeFileSync(join(batchDir, 'README.md'), readme, 'utf8')

    const checkBatchPy = resolve(SOPWORLDS, 'wireVM-webmeet/tools/check-batch.py')
    const outDev = execFileSync('python3', [checkBatchPy, batchDir, VSALLM_DEV_DIR], {encoding: 'utf8'}).trim()
    assert(outDev.endsWith('ok'), `check-batch.py failed vs vsallm-dev:\n${outDev}`)
    const outAll = execFileSync('python3', [checkBatchPy, batchDir, BENCHMARKS_ROOT], {encoding: 'utf8'}).trim()
    assert(outAll.endsWith('ok'), `check-batch.py failed vs cases:\n${outAll}`)
    checkBatchCheck = {vsallmDev: 'ok', allCases: 'ok'}
  }

  return {
    batchDir: writeBatch ? batchDir : null,
    trainSha256,
    totalConversations: accepted.length,
    totalTurns,
    countsBySlice,
    turnsBySlice,
    wmTargetPositions: {
      pos1: wmPos1,
      pos2Plus: wmPos2Plus,
      total: wmTotal,
      pos1Share,
      item2PlusShare: wmTotal > 0 ? Number((wmPos2Plus / wmTotal).toFixed(4)) : 0
    },
    publicKbTurnsZeroWmNothingChecked: publicKbTurnsChecked,
    maxExactSentenceRepeat,
    replayRejected,
    leakRejectedDuringSampling: leakRejected,
    checkBatchCheck,
    overlaps: {
      vsallmDev5WordOverlaps: vsallmDevOverlaps,
      independentEverydayVal5WordOverlaps: indepValOverlaps,
      allBenchmarkCases5WordOverlaps: allCasesOverlaps,
      reviewAndProposalDocs5WordOverlaps: reviewDocsOverlaps
    }
  }
}

if (import.meta.url === `file://${resolve(process.argv[1])}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const seed = Number(opt('--seed', '202612305'))
  const scale = Number(opt('--scale', '1.0'))
  const batchDir = resolve(opt('--batch-dir', DEFAULT_BATCH_DIR))
  const writeBatch = args.includes('--write-batch')
  const summary = await generateVsallmCapabilitiesV5({seed, scale, batchDir, writeBatch})
  console.log(JSON.stringify(summary, null, 2))
}
