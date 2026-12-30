// V3 Structural Augmentation Companion Generator & Zero-Leak Verifier (`training/gen-vsallm-v3-aug.mjs`).
// Stays strictly inside `vsaLLM-v3` and writes to `/tmp/vsallm-v3-aug-preview.jsonl` (or `--out <path>`)
// without touching `sop-llm-dataset`, `nlu-demo`, or `wireVM-webmeet`.
//
// Covers the 6 structural phenomena diagnosed from V1 live traces:
//   1. `multi_sentence_assertions`: 2–4 declarative sentences per turn with `tool.reason-assert` per sentence
//   2. `indexed_entity_designators`: `Entity 0`, `Station 3`, `Item 4`, `Point 2`, `Unit B`, `Relay 5`, `Beacon 6`
//   3. `narrative_embedded_kinship`: CLUTRR-style NP appositions (`"<X>'s <kin>, <Y>, ..."`, `"<X> and his/her <kin> <Y>..."`)
//   4. `conjunctive_deduction_rules`: `"All <adj1>, <adj2> things are <adj3>."` (both full-match `yes` & partial-match `unknown`)
//   5. `declarative_rate_story_arithmetic`: declarative rate/stock setup turns (`session-remember` ONLY, zero premature `reason-calc`!) + follow-up calc turn
//   6. `framing_clause_queries`: meta-framed truth/reachability queries (`"...evaluate whether this claim holds: <S> is <P>."`)
//
// Every generated conversation is replayed through `replayConversation` (real `syntacticChunker` + `knowledgeBase`),
// oracle-checked against symbolic ground truth, and verified for **0 5-word overlaps** against:
//   - `nlu-demo/benchmarks/webmeet/cases/vsallm-dev/**`
//   - `eval/independent-everyday-val.jsonl`
//   - `nlu-demo/benchmarks/webmeet/cases/**`

import assert from 'node:assert/strict'
import {existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {dirname, join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createKnowledgeBase, loadCommonsense, inferKinshipClosure} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const BENCHMARKS_ROOT = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
const VSALLM_DEV_DIR = join(BENCHMARKS_ROOT, 'vsallm-dev')
const INDEP_VAL_PATH = resolve(ROOT, 'eval/independent-everyday-val.jsonl')

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

function createRng(seedNum = 202612303) {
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
      for (let i = 0; i < n; i++) {
        const j = i + Math.floor(this.next() * (copy.length - i))
        ;[copy[i], copy[j]] = [copy[j], copy[i]]
      }
      return copy.slice(0, n)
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
    .map(l => JSON.parse(l))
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
  let filesScanned = 0

  const addTo = (set, text) => {
    for (const g of fiveGramsOf(text)) {
      set.add(g)
      allForbidden5Grams.add(g)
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
            if (inDev) addTo(vsallmDev5Grams, s)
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
    allForbidden5Grams
  }
}

// Distinct synthetic vocabulary (strictly disjoint from vsallm-dev entity names)
const PERSON_NAMES_F = [
  'Adelina', 'Bettina', 'Corinna', 'Damaris', 'Elowen', 'Fabiola', 'Gisela', 'Helena',
  'Imogen', 'Jovanka', 'Kalista', 'Lorena', 'Marisol', 'Nerissa', 'Odette', 'Paloma',
  'Rosalind', 'Sabrina', 'Tamsin', 'Valeria', 'Zoraida', 'Miriam', 'Celeste', 'Veronica'
]
const PERSON_NAMES_M = [
  'Anselm', 'Bastian', 'Cyprian', 'Dorian', 'Evander', 'Florian', 'Gideon', 'Hadrian',
  'Isidore', 'Julian', 'Kaspar', 'Leander', 'Marius', 'Nikolai', 'Octavio', 'Peregrine',
  'Quentin', 'Roderick', 'Silvano', 'Thaddeus', 'Ulrich', 'Valentin', 'Wendell', 'Xavier'
]
const ALL_PEOPLE = [...PERSON_NAMES_F, ...PERSON_NAMES_M]

const DESIGNATOR_HEADS = ['Entity', 'Station', 'Item', 'Point', 'Relay', 'Beacon', 'Sector', 'Vault']
const DESIGNATOR_CODES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', 'A', 'B', 'C', 'D']

const ADJECTIVES = [
  'brisk', 'calm', 'crisp', 'dense', 'faint', 'gentle', 'glossy', 'humble',
  'lunar', 'mellow', 'nimble', 'opaque', 'placid', 'quiet', 'rustic', 'sturdy',
  'subtle', 'tender', 'velvet', 'vivid', 'woven', 'amber', 'cobalt', 'ivory'
]

const KIND_CHAINS = [
  ['spaniel', 'hound', 'canine'],
  ['finch', 'songbird', 'vertebrate'],
  ['skiff', 'vessel', 'watercraft'],
  ['lute', 'chordophone', 'instrument'],
  ['cedar', 'conifer', 'plant'],
  ['chalet', 'dwelling', 'structure'],
  ['brooch', 'ornament', 'artifact'],
  ['turnip', 'rootcrop', 'vegetable']
]

const PLACES = [
  'atrium', 'courtyard', 'conservatory', 'gallery', 'pavilion', 'terrace',
  'veranda', 'workshop', 'observatory', 'solarium', 'annex', 'rotunda'
]

const RATE_ACTIVITIES = [
  {verb: 'charges', activity: 'archival indexing', unit: 'euros', singUnit: 'euro', timeWord: 'hour', followVerb: 'indexed records'},
  {verb: 'earns', activity: 'translation work', unit: 'francs', singUnit: 'franc', timeWord: 'hour', followVerb: 'translated documents'},
  {verb: 'receives', activity: 'pottery mentoring', unit: 'dollars', singUnit: 'dollar', timeWord: 'hour', followVerb: 'mentored apprentices'},
  {verb: 'collects', activity: 'violin coaching', unit: 'euros', singUnit: 'euro', timeWord: 'hour', followVerb: 'coached students'},
  {verb: 'bills', activity: 'timber drafting', unit: 'francs', singUnit: 'franc', timeWord: 'hour', followVerb: 'drafted blueprints'}
]

const NARRATIVE_TAILS = [
  'watered the herb planter before noon.',
  'arranged the ceramic bowls on a shelf.',
  'carried a lantern across the courtyard.',
  'sketched a hillside near the orchard.',
  'folded linen napkins beside the stove.',
  'tuned an acoustic guitar on the porch.',
  'catalogued botanical postcards in a binder.',
  'polished a brass compass by the window.'
]

const FRAMING_PREFIXES = [
  'Judging strictly from those premises, state yes, no, or unknown:',
  'Relying solely on the preceding statements, evaluate whether this claim holds:',
  'According strictly to the stated premises, determine whether:',
  'Under the premises stated earlier, check if this claim holds:',
  'Counting solely the statements given earlier, decide whether:'
]

function hasForbiddenFiveGram(conv, forbiddenSet) {
  for (const t of conv.turns ?? []) {
    for (const g of fiveGramsOf(t.say)) {
      if (forbiddenSet.has(g)) return g
    }
  }
  return null
}

function buildMultiSentenceAssertionConv(rng, idx) {
  const mode = idx % 2
  if (mode === 0) {
    const [k1, k2, k3] = rng.pick(KIND_CHAINS)
    const [p1, p2] = rng.pickN(ADJECTIVES, 2)
    const ent = rng.pick(ALL_PEOPLE)
    const askPos = idx % 4 !== 3
    const setupSay = `Every ${k1} is a ${k2}. Every ${k2} is a ${k3}. All ${k3}s are ${p1}. ${ent} is a ${k1}.`
    const qProp = askPos ? p1 : p2
    return {
      id: `v3-aug-multisent-${idx}`,
      slice: 'multi_sentence_assertions',
      expectedVerdict: askPos ? 'yes' : 'unknown',
      turns: [
        {
          say: setupSay,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k1, object: k2}},
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: k2, object: k3}},
            {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: `${k3}s`, object: p1}},
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: k1}}
          ]
        },
        {
          say: `Is ${ent} ${qProp}?`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: ent, object: qProp}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    }
  }

  const [pl1, pl2, pl3] = rng.pickN(PLACES, 3)
  const person = rng.pick(ALL_PEOPLE)
  const item = rng.pick([
    'satchel', 'ledger', 'microscope', 'telescope', 'sketchbook', 'lantern', 'compass', 'binder',
    'thermos', 'kettle', 'violin', 'mandolin', 'chronometer', 'portfolio', 'clipboard', 'magnifying glass',
    'barometer', 'almanac', 'inkwell', 'music box', 'herbarium', 'tea caddy', 'slide rule', 'astrolabe'
  ])
  const setupSay = `${person} is in the ${pl1}. The ${item} is in the ${pl1}. ${person} moves to the ${pl2}. The ${item} moves to the ${pl3}.`
  const qTemplates = [
    `Where is the ${item} now?`,
    `Which room is the ${item} in now?`,
    `Where is the ${item} located now?`
  ]
  return {
    id: `v3-aug-multisent-${idx}`,
    slice: 'multi_sentence_assertions',
    expectedAnswer: pl3,
    turns: [
      {
        say: setupSay,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: pl1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: item, object: pl1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: pl2}},
          {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: item, object: pl3}}
        ]
      },
      {
        say: rng.pick(qTemplates),
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: 'rel.at_loc', subject: item}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

function buildDesignatorConv(rng, idx) {
  const head = DESIGNATOR_HEADS[idx % DESIGNATOR_HEADS.length]
  const useUnitLetters = idx % 5 === 4
  const pool = useUnitLetters ? ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'] : ['0', '1', '2', '3', '4', '5', '6', '7', '8']
  const [c1, c2, c3, c4] = rng.pickN(pool, 4)
  const effectiveHead = useUnitLetters ? 'Unit' : head
  const d1 = `${effectiveHead} ${c1}`
  const d2 = `${effectiveHead} ${c2}`
  const d3 = `${effectiveHead} ${c3}`
  const d4 = `${effectiveHead} ${c4}`

  const reachable = idx % 3 !== 2
  const setupSay = reachable
    ? `${d1} connects to ${d2}. ${d2} connects to ${d3}. ${d1} connects to ${d4}.`
    : `${d1} connects to ${d2}. ${d3} connects to ${d4}.`
  const calls1 = reachable
    ? [
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: d1, object: d2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: d2, object: d3}},
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: d1, object: d4}}
      ]
    : [
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: d1, object: d2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: d3, object: d4}}
      ]

  const qTemplates = [
    `Does a route exist between ${d1} and ${d3}?`,
    `Can traffic pass from ${d1} to ${d3}?`,
    `Is ${d1} linked by a path to ${d3}?`
  ]
  return {
    id: `v3-aug-designator-${idx}`,
    slice: 'indexed_entity_designators',
    expectedVerdict: reachable ? 'yes' : 'no',
    turns: [
      {say: setupSay, drawn: 'nothing', calls: calls1},
      {
        say: qTemplates[idx % qTemplates.length],
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: d1, object: d3}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

function buildEmbeddedKinshipConv(rng, idx) {
  const [f1, f2] = rng.pickN(PERSON_NAMES_F, 2)
  const [m1, m2] = rng.pickN(PERSON_NAMES_M, 2)
  const tail1 = rng.pick(NARRATIVE_TAILS)
  const tail2 = rng.pick(NARRATIVE_TAILS.filter(t => t !== tail1))

  const pattern = idx % 3
  let pA, pB, pC, kin1, kin2, g1, g2, b1, b2, sent1, sent2
  if (pattern === 0) {
    // f1's daughter, f2, ... f2 and her brother m1 ... => m1 is son of f1
    pA = f1; pB = f2; pC = m1
    kin1 = 'daughter'; g1 = 'F'; b1 = 'child'
    kin2 = 'brother'; g2 = 'M'; b2 = 'sibling'
    sent1 = `${pA}'s ${kin1}, ${pB}, ${tail1}`
    sent2 = `${pB} and her ${kin2} ${pC} ${tail2}`
  } else if (pattern === 1) {
    // m1's sister, f1, ... f1's son m2 ... => f1 is mother of m2, m1 is uncle of m2 / m2 is nephew of m1
    pA = m1; pB = f1; pC = m2
    kin1 = 'sister'; g1 = 'F'; b1 = 'sibling'
    kin2 = 'son'; g2 = 'M'; b2 = 'child'
    sent1 = `${pA}'s ${kin1}, ${pB}, ${tail1}`
    sent2 = `${pB}'s ${kin2}, ${pC}, ${tail2}`
  } else {
    // f1's mother, f2, ... f2 and her husband m1 ... => f2 is mother of f1, m1 is father of f1 / grandfather etc.
    pA = m1; pB = f1; pC = f2
    kin1 = 'daughter'; g1 = 'F'; b1 = 'child'
    kin2 = 'daughter'; g2 = 'F'; b2 = 'child'
    sent1 = `${pA}'s ${kin1}, ${pB}, ${tail1}`
    sent2 = `${pB}'s ${kin2}, ${pC}, ${tail2}`
  }

  const closure = inferKinshipClosure(
    [
      {from: pB, to: pA, rawFrom: pB, rawTo: pA, base: b1, fromGender: g1},
      {from: pC, to: pB, rawFrom: pC, rawTo: pB, base: b2, fromGender: g2}
    ],
    3
  )
  const expectedRel = closure.queryPair(pC, pA)
  assert(expectedRel?.label, `Expected valid kinship closure for ${pC} -> ${pA}`)

  return {
    id: `v3-aug-kinship-${idx}`,
    slice: 'narrative_embedded_kinship',
    expectedAnswer: expectedRel.label,
    turns: [
      {
        say: `${sent1} ${sent2}`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: pB, object: pA, prop: kin1}},
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: pC, object: pB, prop: kin2}}
        ]
      },
      {
        say: `How is ${pC} related to ${pA}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: pC, object: pA}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

function buildConjunctiveRuleConv(rng, idx) {
  const [a1, a2, a3, a4] = rng.pickN(ADJECTIVES, 4)
  const [entA, entB] = rng.pickN(ALL_PEOPLE, 2)
  const bothHold = idx % 2 === 0
  const useIfForm = idx % 4 >= 2
  const ruleSay = useIfForm
    ? `If someone is ${a1} and ${a2} then they are ${a3}.`
    : `All ${a1}, ${a2} things are ${a3}.`

  const setupSay = bothHold
    ? `${ruleSay} ${entA} is ${a1}. ${entA} is ${a2}. ${entB} is ${a4}.`
    : `${ruleSay} ${entA} is ${a2}. ${entB} is ${a1}.`
  const setupCalls = bothHold
    ? [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: a1, object: a3, prop: a2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: a1}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: a2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: entB, object: a4}}
      ]
    : [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: a1, object: a3, prop: a2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: entA, object: a2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: entB, object: a1}}
      ]

  return {
    id: `v3-aug-conjrule-${idx}`,
    slice: 'conjunctive_deduction_rules',
    expectedVerdict: bothHold ? 'yes' : 'unknown',
    turns: [
      {say: setupSay, drawn: 'nothing', calls: setupCalls},
      {
        say: `Is ${entA} ${a3}?`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: entA, object: a3}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

function buildRateStoryArithmeticConv(rng, idx) {
  const person = rng.pick(ALL_PEOPLE)
  const spec = RATE_ACTIVITIES[idx % RATE_ACTIVITIES.length]
  const rate = rng.int(14, 32)
  const hours = rng.int(2, 6)
  const expectedTotal = rate * hours
  const day = rng.pick(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'])

  // Turn 1 is strictly a declarative single-number rate setup turn: `session-remember` ONLY (zero `reason-calc`!)
  const setupSay = `${person} ${spec.verb} ${rate} ${spec.unit} per ${spec.timeWord} for ${spec.activity}.`
  const askSay = `On ${day} ${person} ${spec.followVerb} for ${hours} hours. How many ${spec.unit} did ${person} make?`

  return {
    id: `v3-aug-ratestory-${idx}`,
    slice: 'declarative_rate_story_arithmetic',
    expectedTotal,
    turns: [
      {
        say: setupSay,
        drawn: 'nothing',
        calls: [
          {
            type: 'tool.session-remember',
            args: {
              subject: 'party.user',
              field: 'field.money',
              value: `${rate} ${spec.unit}`,
              role: person
            }
          }
        ]
      },
      {
        say: askSay,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.money', role: person}},
          {type: 'tool.reason-calc', args: {op: 'calcop.mul', a: '@v1', b: String(hours)}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v2'}}
        ]
      }
    ]
  }
}

function buildFramingClauseQueryConv(rng, idx) {
  const prefix = FRAMING_PREFIXES[idx % FRAMING_PREFIXES.length]
  const [a1, a2, a3] = rng.pickN(ADJECTIVES, 3)
  const ent = rng.pick(ALL_PEOPLE)
  const variant = idx % 3
  // variant 0: both hold, positive claim -> yes
  // variant 1: both hold, negated claim -> no
  // variant 2: only 1 antecedent holds -> unknown
  const bothHold = variant !== 2
  const negatedClaim = variant === 1

  const setupSay = bothHold
    ? `All ${a1}, ${a2} things are ${a3}. ${ent} is ${a1}. ${ent} is ${a2}.`
    : `All ${a1}, ${a2} things are ${a3}. ${ent} is ${a1}.`
  const setupCalls = bothHold
    ? [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: a1, object: a3, prop: a2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: a1}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: a2}}
      ]
    : [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: a1, object: a3, prop: a2}},
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: ent, object: a1}}
      ]

  const claimText = negatedClaim ? `${ent} is not ${a3}.` : `${ent} is ${a3}.`
  const expectedVerdict = variant === 0 ? 'yes' : variant === 1 ? 'no' : 'unknown'

  return {
    id: `v3-aug-framing-${idx}`,
    slice: 'framing_clause_queries',
    expectedVerdict,
    turns: [
      {say: setupSay, drawn: 'nothing', calls: setupCalls},
      {
        say: `${prefix} ${claimText}`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: ent, object: a3}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

export async function generateAndVerifyV3Augmentation({
  perSlice = 40,
  seed = 202612303,
  outPath = '/tmp/vsallm-v3-aug-preview.jsonl'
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

  const builders = [
    ['multi_sentence_assertions', buildMultiSentenceAssertionConv],
    ['indexed_entity_designators', buildDesignatorConv],
    ['narrative_embedded_kinship', buildEmbeddedKinshipConv],
    ['conjunctive_deduction_rules', buildConjunctiveRuleConv],
    ['declarative_rate_story_arithmetic', buildRateStoryArithmeticConv],
    ['framing_clause_queries', buildFramingClauseQueryConv]
  ]

  const accepted = []
  const countsBySlice = {}
  const seenTurn0 = new Set()
  const exactSentenceCounts = new Map()
  let leakRejected = 0
  let replayRejected = 0

  try {
    for (const [sliceName, buildFn] of builders) {
      countsBySlice[sliceName] = 0
      let attempts = 0
      while (countsBySlice[sliceName] < perSlice && attempts < perSlice * 25) {
        const idx = attempts++
        const cand = buildFn(rng, idx)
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
          continue
        }

        // Oracle ground-truth verification on final turn outcome
        const lastStep = rep.steps.at(-1)
        const finalReply = (lastStep?.outcomes?.at(-1)?.reply ?? '').toLowerCase()
        if (cand.expectedVerdict === 'yes' && !finalReply.startsWith('yes')) {
          replayRejected++
          continue
        }
        if (cand.expectedVerdict === 'no' && !finalReply.startsWith('no')) {
          replayRejected++
          continue
        }
        if (cand.expectedVerdict === 'unknown' && (finalReply.startsWith('yes') || finalReply.startsWith('no,'))) {
          replayRejected++
          continue
        }
        if (cand.expectedAnswer && !finalReply.includes(String(cand.expectedAnswer).toLowerCase())) {
          replayRejected++
          continue
        }
        if (cand.expectedTotal !== undefined && !finalReply.includes(String(cand.expectedTotal))) {
          replayRejected++
          continue
        }

        seenTurn0.add(t0Key)
        for (const sk of sentKeys) exactSentenceCounts.set(sk, (exactSentenceCounts.get(sk) ?? 0) + 1)
        cand.id = `v3-aug-${sliceName}-${countsBySlice[sliceName] + 1}`
        accepted.push(cand)
        countsBySlice[sliceName]++
      }
      assert.equal(
        countsBySlice[sliceName],
        perSlice,
        `Slice ${sliceName} produced ${countsBySlice[sliceName]}/${perSlice} verified conversations`
      )
    }
  } finally {
    catalog?.close?.()
  }

  // Final exhaustive 0-leak audit across every accepted utterance against vsallm-dev, independent-everyday-val, review docs, and all nlu-demo cases!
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
  assert.equal(vsallmDevOverlaps, 0, `Expected 0 5-word overlaps with vsallm-dev, got ${vsallmDevOverlaps}`)
  assert.equal(indepValOverlaps, 0, `Expected 0 5-word overlaps with independent-everyday-val, got ${indepValOverlaps}`)
  assert.equal(allCasesOverlaps, 0, `Expected 0 5-word overlaps with nlu-demo/benchmarks/webmeet/cases, got ${allCasesOverlaps}`)
  assert.equal(reviewDocsOverlaps, 0, `Expected 0 5-word overlaps with opus/astra/jsMiniBrain docs, got ${reviewDocsOverlaps}`)

  let maxExactSentenceRepeat = 0
  for (const v of exactSentenceCounts.values()) {
    if (v > maxExactSentenceRepeat) maxExactSentenceRepeat = v
  }

  if (outPath) {
    mkdirSync(dirname(resolve(outPath)), {recursive: true})
    writeFileSync(resolve(outPath), accepted.map(c => JSON.stringify(c)).join('\n') + '\n')
  }

  return {
    outPath: outPath ? resolve(outPath) : null,
    totalConversations: accepted.length,
    countsBySlice,
    maxExactSentenceRepeat,
    replayRejected,
    leakRejectedDuringSampling: leakRejected,
    benchmarkFilesScanned: leakIndex.filesScanned,
    forbiddenFiveGramsIndexed: {
      vsallmDev: leakIndex.vsallmDev5Grams.size,
      independentEverydayVal: leakIndex.indepVal5Grams.size,
      allBenchmarkCases: leakIndex.allCases5Grams.size,
      reviewAndProposalDocs: leakIndex.reviewDocs5Grams.size
    },
    overlaps: {
      vsallmDev5WordOverlaps: vsallmDevOverlaps,
      independentEverydayVal5WordOverlaps: indepValOverlaps,
      allBenchmarkCases5WordOverlaps: allCasesOverlaps,
      reviewAndProposalDocs5WordOverlaps: reviewDocsOverlaps
    }
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const perSlice = Number(opt('--per-slice', '40'))
  const seed = Number(opt('--seed', '202612303'))
  const outPath = opt('--out', '/tmp/vsallm-v3-aug-preview.jsonl')
  const summary = await generateAndVerifyV3Augmentation({perSlice, seed, outPath})
  console.log(JSON.stringify(summary, null, 2))
}
