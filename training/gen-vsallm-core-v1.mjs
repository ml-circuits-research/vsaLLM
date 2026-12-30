// Deterministic Generator & Independent Ground-Truth Verifier for `vsallm-core-v1` (`training/gen-vsallm-core-v1.mjs`).
// Authors:
//   - `sop-llm-dataset/datasets/common/simulation/batches/vsallm-core-v1/authored/train.jsonl` (2,600 conversations)
//   - `sop-llm-dataset/datasets/common/simulation/batches/vsallm-core-v1/authored/val.jsonl`   (400 scenario- & wording-isolated validation conversations)
//
// Enforces ALL Opus Review 12 (§1.1–§1.5) & Astra Review 12 (§1–§3) requirements:
//   1. Domain plausibility & natural everyday English:
//      - Month-scoped stays fit inside a single month (`<= 21` days total, never "8 weeks in July").
//      - Strict kinship-gender agreement (`aunt` + female name, `uncle` + male name, never "aunt Ruben").
//      - Natural everyday English noun phrases ("the black cord", "the cedar crate"), ZERO invented Capitalized-Noun+Modifier names.
//      - Past lived-stay & current-job tense fidelity (zero "planned"/"booked" as lived stays; zero "trained as" as current job).
//      - All 8/8 incompatible physical-dimension pairs (`liters vs km`, `hours vs kg`, etc.) with realistic nouns.
//   2. Multi-candidate `workingMemory` & shuffled `@wm.*` references (`pos1Share <= 0.48`, `item >= 2` share `>= 0.52`).
//   3. All 3 Opus §1.5 comparative question forms: polar ("Is the box heavier than the bag?"), difference WH ("How much farther..."),
//      and alternative counted comparisons ("Do I have more apples or pears?"), plus 3-item A/B/C entity-scoped comparisons.
//   4. Mixed `told quantities -> public knowledgeBase question (asserting 0 @wm.n* marks!) -> told question/correction` slice.
//   5. Varied turn length (1–7 turns), interleaved remarks, two kinds per conversation, uniform "not established" turn distribution.
//   6. Independent ground-truth reply, unit, difference, polar verdict, and final `sessionState` fact verification (`0` rejections).
//   7. Zero Riga/Oslo, zero 5-gram overlap between `train.jsonl` and `val.jsonl`, and zero 5-gram overlap with benchmarks or holdouts.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createKnowledgeBase, loadCommonsense, convertQuantity, humanizeQuantity} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {activeSessionFacts} from '../src/tools/session-facts.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const DATASET_ROOT = resolve(SOPWORLDS, 'sop-llm-dataset')
const BENCHMARKS_ROOT = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
const BATCH_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-core-v1')

function createRng(seedNum = 20261231) {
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
    pickDistinctPair(arr) {
      const i = Math.floor(this.next() * arr.length)
      let j = Math.floor(this.next() * (arr.length - 1))
      if (j >= i) j++
      return [arr[i], arr[j]]
    },
    pickDistinctTriple(arr) {
      const copy = [...arr]
      for (let i = 0; i < 3; i++) {
        const j = i + Math.floor(this.next() * (copy.length - i))
        ;[copy[i], copy[j]] = [copy[j], copy[i]]
      }
      return [copy[0], copy[1], copy[2]]
    }
  }
}

function normTokens(text) {
  return String(text ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .filter(Boolean)
}

function fiveGramsOf(text) {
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
  const rows = []
  for (const line of raw.split('\n')) {
    if (line.trim()) rows.push(JSON.parse(line))
  }
  return rows
}

function buildForbiddenIndex() {
  const forbidden5Grams = new Set()
  const forbiddenUtterances = new Set()

  const addSentence = s => {
    if (typeof s !== 'string' || !s.trim()) return
    const toks = normTokens(s)
    if (toks.length >= 3) forbiddenUtterances.add(toks.join(' '))
    for (const g of fiveGramsOf(s)) forbidden5Grams.add(g)
  }

  for (const s of [
    'I spent two nights in Riga and five in Oslo.',
    'How did the two trips compare?',
    'Which one did I stay in longer?',
    'Oslo. Five nights there, compared with two in Riga.',
    'Sorry, I got them backwards.',
    'Do you mean five nights in Riga and two in Oslo?',
    'Yes. So which was longer?',
    'No. So which was longer?',
    'Riga, by three nights.',
    'Oslo, by three nights.',
    'And where was I happier?',
    'You told me how long you stayed, but not which trip you enjoyed more.'
  ]) {
    addSentence(s)
  }

  function walkCases(dir) {
    if (!existsSync(dir)) return
    for (const entry of readdirSync(dir, {withFileTypes: true})) {
      const full = join(dir, entry.name)
      if (entry.isDirectory()) walkCases(full)
      else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
        try {
          for (const r of readJsonlAny(full)) {
            for (const cand of [
              r.say,
              r.text,
              r.prompt,
              r.input,
              r.message,
              ...(Array.isArray(r.messages) ? r.messages : []),
              ...(Array.isArray(r.turns)
                ? r.turns.map(t =>
                    typeof t === 'string'
                      ? t
                      : Array.isArray(t)
                        ? t.map(x => x?.text ?? '').join('')
                        : t?.say ?? t?.text ?? ''
                  )
                : [])
            ]) {
              addSentence(cand)
            }
          }
        } catch {}
      }
    }
  }
  walkCases(BENCHMARKS_ROOT)

  for (const rel of [
    'datasets/common/simulation/batches/reasoning185/fit/holdout-r185.jsonl',
    'datasets/common/simulation/batches/smalltalk181/fit/holdout.jsonl.gz'
  ]) {
    const p = join(DATASET_ROOT, rel)
    if (existsSync(p)) {
      for (const r of readJsonlAny(p)) {
        for (const t of r.turns ?? []) addSentence(t?.say)
      }
    }
  }

  // Also forbid 100% of utterances & 5-grams from cross-hand independent-everyday-val.jsonl and reviews!
  const indepValPath = resolve(ROOT, 'eval/independent-everyday-val.jsonl')
  if (existsSync(indepValPath)) {
    for (const r of readJsonlAny(indepValPath)) {
      for (const t of r.turns ?? []) addSentence(t?.visitor ?? t?.say)
    }
  }
  for (const docPath of [
    resolve(SOPWORLDS, 'opus-review.md'),
    resolve(SOPWORLDS, 'astra-review.md'),
    resolve(SOPWORLDS, 'astra-opinion.md')
  ]) {
    if (existsSync(docPath)) {
      for (const line of readFileSync(docPath, 'utf8').split('\n')) addSentence(line)
    }
  }

  return {forbidden5Grams, forbiddenUtterances, addSentence}
}

const INVENTED_TWO_WORD_NAME_RE =
  /\b(?:Cord|Wire|Cable|Note|Parcel|Box|Crate|Pitcher|Jug|Carafe|Plank|Rod|Ribbon|Entry|Record|Item|Reading|Label|Flask|Pot|Bowl|Kettle|Tin|Sack|Course|Camp|Stint|Workshop|Film|Session|Episode|Chapter)\s+[A-Z][a-z]+\b/

function isCleanAndPlausibleConversation(conv, forbiddenIndex) {
  for (const t of conv.turns ?? []) {
    const s = String(t?.say ?? '')
    if (/\briga\b/i.test(s) || /\boslo\b/i.test(s)) return false
    if (INVENTED_TWO_WORD_NAME_RE.test(s)) return false
    if (/\b(?:planned|booked|trained as)\b/i.test(s)) return false
    const norm = normTokens(s).join(' ')
    if (normTokens(s).length >= 4 && forbiddenIndex.forbiddenUtterances.has(norm)) return false
    for (const g of fiveGramsOf(s)) {
      if (forbiddenIndex.forbidden5Grams.has(g)) return false
    }
  }
  return true
}

// Disjoint Train vs Validation entity pools (zero Riga/Oslo!)
const TRAIN_PLACES = [
  'Bergen', 'Malaga', 'Gdansk', 'Cork', 'Split', 'Granada', 'Verona', 'Salzburg',
  'Ghent', 'Bruges', 'Ljubljana', 'Tallinn', 'Tartu', 'Turku', 'Tampere', 'Aarhus',
  'Odense', 'Uppsala', 'Lund', 'Trondheim', 'Stavanger', 'Innsbruck', 'Graz', 'Linz',
  'Trieste', 'Bologna', 'Siena', 'Lucca', 'Parma', 'Ravenna', 'Coimbra', 'Braga',
  'Faro', 'Evora', 'Oviedo', 'Bilbao', 'Burgos', 'Toledo', 'Nantes', 'Rennes',
  'Dijon', 'Annecy', 'Colmar', 'Metz', 'Freiburg', 'Heidelberg', 'Lubeck', 'Rostock'
]
const VAL_PLACES = [
  'Weimar', 'Erfurt', 'Krakow', 'Wroclaw', 'Poznan', 'Torun', 'Kosice', 'Zadar',
  'Sibiu', 'Brasov', 'Oradea', 'Plovdiv', 'Nafplio', 'Chania', 'Corfu', 'Valletta'
]

// Strictly gender-partitioned given names for kinship agreement (Opus §1.4)
const TRAIN_FEMALE_NAMES = [
  'Greta', 'Clara', 'Priya', 'Nadia', 'Mirela', 'Farah', 'Camila', 'Celine',
  'Sabine', 'Astrid', 'Leila', 'Noemi', 'Petra', 'Selma', 'Vera', 'Zora'
]
const VAL_FEMALE_NAMES = ['Alina', 'Elena', 'Marta', 'Linnea', 'Ingrid', 'Sonia']

const TRAIN_MALE_NAMES = [
  'Mateo', 'Henrik', 'Tomas', 'Soren', 'Julian', 'Lukas', 'Darius', 'Elias',
  'Bram', 'Rami', 'Gideon', 'Milan', 'Ruben', 'Tarek', 'Yannis', 'Anton'
]
const VAL_MALE_NAMES = ['Oskar', 'Felix', 'Milo', 'Jonas', 'Pietro', 'Tariq']

const KINSHIP_SPECS = [
  {rel: 'aunt', gender: 'F'},
  {rel: 'sister', gender: 'F'},
  {rel: 'niece', gender: 'F'},
  {rel: 'mother', gender: 'F'},
  {rel: 'grandmother', gender: 'F'},
  {rel: 'uncle', gender: 'M'},
  {rel: 'brother', gender: 'M'},
  {rel: 'nephew', gender: 'M'},
  {rel: 'father', gender: 'M'},
  {rel: 'grandfather', gender: 'M'},
  {rel: 'cousin', gender: 'ANY'},
  {rel: 'neighbour', gender: 'ANY'},
  {rel: 'colleague', gender: 'ANY'},
  {rel: 'mentor', gender: 'ANY'},
  {rel: 'roommate', gender: 'ANY'},
  {rel: 'coach', gender: 'ANY'},
  {rel: 'friend', gender: 'ANY'}
]

const OCCUPATIONS = [
  'pharmacist', 'carpenter', 'librarian', 'geologist', 'optician', 'florist',
  'paramedic', 'violinist', 'surveyor', 'beekeeper', 'archivist', 'ceramist',
  'locksmith', 'midwife', 'translator', 'botanist', 'tailor', 'electrician',
  'watchmaker', 'agronomist', 'bookbinder', 'dietitian', 'cartographer'
]
const HOBBIES = [
  'pottery', 'birdwatching', 'origami', 'kayaking', 'calligraphy', 'archery',
  'gardening', 'embroidery', 'watercolor', 'astronomy', 'backgammon', 'fencing'
]

const PROSE_NUMS = [
  [1, 'one'], [2, 'two'], [3, 'three'], [4, 'four'], [5, 'five'], [6, 'six'],
  [7, 'seven'], [8, 'eight'], [9, 'nine'], [10, 'ten'], [11, 'eleven'], [12, 'twelve']
]

// Month-scoped openers carry `maxTotalDays: 21` (never "8 weeks in July"!); general past openers carry `maxTotalDays: 35`.
// Zero "planned" or "booked" (lived stays only — Astra §2)!
const TRAIN_STAY_OPENERS = [
  {maxDays: 35, fn: (vA, pA, vB, pB) => `I spent ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `I stayed ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `Last spring I spent ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `During autumn I passed ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `My trip included ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `We stayed for ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 21, fn: (vA, pA, vB, pB) => `In June I spent ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `Earlier this year I stayed ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 21, fn: (vA, pA, vB, pB) => `Back in May I rested ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `Over summer I lodged ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 21, fn: (vA, pA, vB, pB) => `Last month I visited for ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `That tour gave me ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `In winter I stopped ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `Along the coast I stayed ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 21, fn: (vA, pA, vB, pB) => `During April I camped ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `On that rail journey I had ${vA} in ${pA} and ${vB} in ${pB}.`}
]
// >= 5 held-out wordings reserved exclusively for `val.jsonl` (Opus §1.4)!
const VAL_STAY_OPENERS = [
  {maxDays: 35, fn: (vA, pA, vB, pB) => `On my coastal holiday I stayed ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 21, fn: (vA, pA, vB, pB) => `During September I lodged ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `Last autumn our tour spent ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 21, fn: (vA, pA, vB, pB) => `In October I passed ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `Before heading home we stayed ${vA} in ${pA} and ${vB} in ${pB}.`},
  {maxDays: 35, fn: (vA, pA, vB, pB) => `Across those two stops I spent ${vA} in ${pA} and ${vB} in ${pB}.`}
]

const TRAIN_SWAP_PHRASINGS = [
  'Sorry, I had those backwards.',
  'Sorry, I mixed them up.',
  'Wait, swap those two.',
  'Actually, it was the other way around.',
  'No, reverse the numbers.',
  'Oops, I stated them backwards.',
  'Hold on, I gave those in reverse.',
  'Wait, flip those two around.',
  'My mistake, swap the two numbers.',
  'Sorry, those two were reversed.',
  'Wait a second, I swapped the two.',
  'Actually I told you those in reverse order.',
  'Pardon me, switch those two values around.',
  'Oh, I put the numbers on the wrong ones.',
  'Sorry, reverse those last two details.',
  'Oops, swap the two figures please.'
]
const VAL_SWAP_PHRASINGS = [
  'Wait, I mixed up the two amounts.',
  'Actually, trade those two numbers around.',
  'My bad, I had the pair reversed.',
  'Hold up, invert those two figures.',
  'Sorry about that, switch them around.',
  'No wait, the two numbers were swapped.'
]

const YES_CONFIRM_PREFIXES = ['Yes.', 'Yeah.', 'Right.', 'Correct.']
const NO_REJECT_PREFIXES = ['No.', 'Nope.']

// Everyday natural noun phrases (ZERO invented `Noun Modifier` names!), partitioned disjointly between Train (`labels`) and Val (`valLabels`)!
const QUANTITY_DOMAINS = [
  {domain: 'parcel_mass', field: 'quantity', scale: 'mass', units: ['kg', 'kilograms', 'grams', 'pounds'], labels: ['the pine box', 'the cedar crate', 'the brown parcel', 'the grey carton', 'the mail package', 'the canvas sack'], valLabels: ['the oak box', 'the tin canister', 'the jute parcel'], compsUp: ['heavier', 'larger'], compsDown: ['lighter', 'smaller'], headNoun: 'box', subjPreds: ['looked neater', 'had nicer wrapping', 'felt sturdier']},
  {domain: 'hiking_trail', field: 'quantity', scale: 'length', units: ['km', 'kilometers', 'miles', 'meters'], labels: ['the ridge trail', 'the creek path', 'the pine loop', 'the meadow walk', 'the summit track', 'the valley route'], valLabels: ['the lake trail', 'the forest path', 'the cliff walk'], compsUp: ['longer', 'farther'], compsDown: ['shorter', 'closer'], headNoun: 'trail', subjPreds: ['felt more peaceful', 'had better scenery', 'felt breezier']},
  {domain: 'pitcher_volume', field: 'quantity', scale: 'volume', units: ['liters', 'ml', 'cups', 'pints'], labels: ['the blue pitcher', 'the green pitcher', 'the glass jug', 'the ceramic carafe', 'the stoneware jug', 'the enamel pitcher'], valLabels: ['the clay pitcher', 'the amber carafe', 'the pewter jug'], compsUp: ['larger', 'fuller', 'bigger'], compsDown: ['smaller', 'less'], headNoun: 'pitcher', subjPreds: ['tasted fresher', 'poured more cleanly', 'tasted sweeter']},
  {domain: 'cable_length', field: 'quantity', scale: 'length', units: ['meters', 'cm', 'feet'], labels: ['the black cord', 'the grey cord', 'the braided cable', 'the white wire', 'the copper wire', 'the desk cable'], valLabels: ['the navy cord', 'the silver wire', 'the lamp cable'], compsUp: ['longer', 'bigger'], compsDown: ['shorter', 'smaller'], headNoun: 'cord', subjPreds: ['bent more smoothly', 'felt more flexible', 'had thicker rubber']},
  {domain: 'luggage_bag', field: 'quantity', scale: 'mass', units: ['kg', 'pounds'], labels: ['the duffel bag', 'the cabin suitcase', 'the leather rucksack', 'the canvas tote', 'the rolling bag', 'the weekend bag'], valLabels: ['the hiking pack', 'the linen satchel', 'the travel case'], compsUp: ['heavier', 'bigger'], compsDown: ['lighter', 'smaller'], headNoun: 'bag', subjPreds: ['felt comfier', 'looked more stylish', 'had better pockets']},
  {domain: 'soup_pot', field: 'quantity', scale: 'volume', units: ['liters', 'cups', 'ml'], labels: ['the lentil soup', 'the pumpkin broth', 'the mushroom stew', 'the tomato soup', 'the barley stew', 'the bean pot'], valLabels: ['the carrot soup', 'the leek broth', 'the turnip stew'], compsUp: ['larger', 'bigger', 'more'], compsDown: ['smaller', 'less'], headNoun: 'soup', subjPreds: ['tasted richer', 'had better seasoning', 'smelled nicer']},
  {domain: 'garden_bed', field: 'quantity', scale: 'length', units: ['meters', 'feet', 'yards'], labels: ['the herb bed', 'the berry patch', 'the tomato row', 'the tulip border', 'the carrot bed', 'the lavender row'], valLabels: ['the sage bed', 'the mint patch', 'the rose border'], compsUp: ['longer', 'wider'], compsDown: ['shorter', 'narrower'], headNoun: 'bed', subjPreds: ['looked brighter', 'smelled fresher', 'had richer soil']},
  {domain: 'bridge_span', field: 'quantity', scale: 'length', units: ['meters', 'feet'], labels: ['the stone bridge', 'the timber footbridge', 'the harbour bridge', 'the canal crossing', 'the arch bridge', 'the river footbridge'], valLabels: ['the brick bridge', 'the park footbridge', 'the mill crossing'], compsUp: ['longer', 'higher'], compsDown: ['shorter', 'lower'], headNoun: 'bridge', subjPreds: ['had a nicer view', 'looked grander', 'felt quieter']},
  {domain: 'harvest_basket', field: 'quantity', scale: 'mass', units: ['kg', 'pounds', 'grams'], labels: ['the plum basket', 'the pear crate', 'the cherry pail', 'the walnut sack', 'the apple basket', 'the fig crate'], valLabels: ['the peach basket', 'the apricot crate', 'the almond sack'], compsUp: ['heavier', 'larger'], compsDown: ['lighter', 'smaller'], headNoun: 'basket', subjPreds: ['tasted sweeter', 'smelled riper', 'looked fresher']},
  {domain: 'aquarium_tank', field: 'quantity', scale: 'volume', units: ['liters', 'gallons'], labels: ['the reef tank', 'the plant tank', 'the corner aquarium', 'the glass basin', 'the hallway tank', 'the patio basin'], valLabels: ['the moss tank', 'the study aquarium', 'the porch basin'], compsUp: ['larger', 'bigger'], compsDown: ['smaller', 'less'], headNoun: 'tank', subjPreds: ['looked livelier', 'had clearer glass', 'looked calmer']},
  {domain: 'fabric_bolt', field: 'quantity', scale: 'length', units: ['meters', 'yards', 'cm'], labels: ['the linen cloth', 'the velvet roll', 'the canvas sheet', 'the cotton bolt', 'the wool bolt', 'the denim roll'], valLabels: ['the silk cloth', 'the tweed roll', 'the flannel bolt'], compsUp: ['longer', 'wider'], compsDown: ['shorter', 'narrower'], headNoun: 'cloth', subjPreds: ['felt softer', 'had a finer weave', 'had a warmer colour']},
  {domain: 'cheese_wheel', field: 'quantity', scale: 'mass', units: ['grams', 'kg', 'ounces'], labels: ['the cheddar wedge', 'the gouda wheel', 'the brie round', 'the goat cheese', 'the swiss block', 'the sheep cheese'], valLabels: ['the gruyere wedge', 'the edam wheel', 'the feta block'], compsUp: ['heavier', 'bigger'], compsDown: ['lighter', 'smaller'], headNoun: 'cheese', subjPreds: ['tasted sharper', 'felt creamier', 'smelled stronger']}
]

const COUNTED_NOUN_PAIRS = [
  ['apples', 'pears'],
  ['lemons', 'plums'],
  ['chairs', 'stools'],
  ['notebooks', 'folders'],
  ['mugs', 'glasses'],
  ['spoons', 'forks'],
  ['towels', 'blankets'],
  ['pencils', 'markers'],
  ['postcards', 'stamps'],
  ['cushions', 'pillows']
]

const RUN_DAYS = [
  ['Monday', 'Friday'],
  ['Tuesday', 'Saturday'],
  ['Wednesday', 'Sunday'],
  ['Monday', 'Thursday'],
  ['Tuesday', 'Friday'],
  ['Thursday', 'Sunday']
]

const TRAIN_QTY_TEMPLATES = [
  (a, va, b, vb, v) => `${cap(a)} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `Right now ${a} ${v} ${va} while ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `In my notes, ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `Today ${a} ${v} ${va} whereas ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `On the bench, ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `From my log, ${a} ${v} ${va} and ${b} ${v} ${vb}.`
]
const VAL_QTY_TEMPLATES = [
  (a, va, b, vb, v) => `According to my checklist, ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `At home, ${a} ${v} ${va} while ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `In the workshop, ${a} ${v} ${va} whereas ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `When we checked, ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `Down in the storage room, ${a} ${v} ${va} and ${b} ${v} ${vb}.`
]

// All 8 / 8 incompatible physical-dimension pairs with domain-plausible nouns, disjoint between Train and Val!
const INCOMPATIBLE_SPECS = [
  {key: 'hours_vs_kilograms', roleA: 'the train ride', valRoleA: 'the evening lecture', verbA: 'lasted', unitA: 'hours', fieldA: 'duration', scaleA: 'duration', roleB: 'the tool crate', valRoleB: 'the parcel crate', verbB: 'weighed', unitB: 'kilograms', fieldB: 'quantity', scaleB: 'mass', comp: 'larger'},
  {key: 'liters_vs_kilometers', roleA: 'the water jug', valRoleA: 'the juice pitcher', verbA: 'holds', unitA: 'liters', fieldA: 'quantity', scaleA: 'volume', roleB: 'the bike route', valRoleB: 'the forest route', verbB: 'spans', unitB: 'kilometers', fieldB: 'quantity', scaleB: 'length', comp: 'bigger'},
  {key: 'grams_vs_minutes', roleA: 'the coffee tin', valRoleA: 'the cocoa jar', verbA: 'weighs', unitA: 'grams', fieldA: 'quantity', scaleA: 'mass', roleB: 'the ferry crossing', valRoleB: 'the tram ride', verbB: 'took', unitB: 'minutes', fieldB: 'duration', scaleB: 'duration', comp: 'more'},
  {key: 'meters_vs_gallons', roleA: 'the garden hose', valRoleA: 'the rope line', verbA: 'measures', unitA: 'meters', fieldA: 'quantity', scaleA: 'length', roleB: 'the rain barrel', valRoleB: 'the storage tub', verbB: 'holds', unitB: 'gallons', fieldB: 'quantity', scaleB: 'volume', comp: 'larger'},
  {key: 'days_vs_liters', roleA: 'the camping trip', valRoleA: 'the field outing', verbA: 'lasted', unitA: 'days', fieldA: 'duration', scaleA: 'duration', roleB: 'the soup pot', valRoleB: 'the stock kettle', verbB: 'holds', unitB: 'liters', fieldB: 'quantity', scaleB: 'volume', comp: 'bigger'},
  {key: 'miles_vs_pounds', roleA: 'the coastal walk', valRoleA: 'the harbour walk', verbA: 'covers', unitA: 'miles', fieldA: 'quantity', scaleA: 'length', roleB: 'the wool blanket', valRoleB: 'the canvas tent', verbB: 'weighs', unitB: 'pounds', fieldB: 'quantity', scaleB: 'mass', comp: 'larger'},
  {key: 'weeks_vs_grams', roleA: 'the language course', valRoleA: 'the art seminar', verbA: 'lasted', unitA: 'weeks', fieldA: 'duration', scaleA: 'duration', roleB: 'the spice jar', valRoleB: 'the herb tin', verbB: 'weighs', unitB: 'grams', fieldB: 'quantity', scaleB: 'mass', comp: 'more'},
  {key: 'cups_vs_hours', roleA: 'the oat batter', valRoleA: 'the pancake mix', verbA: 'uses', unitA: 'cups', fieldA: 'quantity', scaleA: 'volume', roleB: 'the choir rehearsal', valRoleB: 'the band practice', verbB: 'lasted', unitB: 'hours', fieldB: 'duration', scaleB: 'duration', comp: 'bigger'}
]

const MIXED_UNIT_SPECS = [
  {scale: 'length', field: 'quantity', uBig: 'km', uSmall: 'meters', mult: 1000, bigRange: [1, 5], smallRange: [400, 4400], step: 100, labels: ['the cedar trail', 'the birch path', 'the east track', 'the river walk'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'length', field: 'quantity', uBig: 'meters', uSmall: 'cm', mult: 100, bigRange: [1, 5], smallRange: [60, 480], step: 20, labels: ['the red ribbon', 'the blue ribbon', 'the pine plank', 'the oak board'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'mass', field: 'quantity', uBig: 'kg', uSmall: 'grams', mult: 1000, bigRange: [1, 5], smallRange: [300, 4600], step: 100, labels: ['the brown box', 'the canvas bag', 'the flour sack', 'the grain pouch'], compUp: 'heavier', compDown: 'lighter'},
  {scale: 'duration', field: 'duration', uBig: 'weeks', uSmall: 'days', mult: 7, bigRange: [1, 3], smallRange: [3, 19], step: 1, labels: ['the pottery workshop', 'the summer camp', 'the field course', 'the sailing trip'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'duration', field: 'duration', uBig: 'hours', uSmall: 'minutes', mult: 60, bigRange: [1, 4], smallRange: [25, 220], step: 5, labels: ['the morning lecture', 'the lab seminar', 'the string rehearsal', 'the film screening'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'volume', field: 'quantity', uBig: 'liters', uSmall: 'ml', mult: 1000, bigRange: [1, 4], smallRange: [250, 3600], step: 50, labels: ['the glass flask', 'the copper jug', 'the ceramic pitcher', 'the water bottle'], compUp: 'larger', compDown: 'smaller'},
  {scale: 'volume', field: 'quantity', uBig: 'liters', uSmall: 'cups', mult: 4, bigRange: [1, 4], smallRange: [2, 15], step: 1, labels: ['the clay bowl', 'the steel kettle', 'the red pot', 'the enamel pan'], compUp: 'fuller', compDown: 'smaller'}
]

const SCHEDULE_ITEMS = [
  {role: 'dentist', noun: 'The dentist', times: ['Thursday', 'Tuesday', 'Friday', 'Monday', 'Wednesday'], q: 'When is the dentist scheduled?', q2: 'What day is the dentist on now?'},
  {role: 'train', noun: 'My train', times: ['seven', 'eight', 'six', 'nine', '7:15', '8:30', '6:45'], prep: 'at', verb: 'leaves', q: 'When does my train leave?', q2: 'What time is my train now?'},
  {role: 'flight', noun: 'Our flight', times: ['nine', 'six', 'eleven', 'seven', '9:20', '6:40', '10:15'], prep: 'at', verb: 'departs', q: 'What time does our flight depart?', q2: 'When is our flight departing now?'},
  {role: 'piano lesson', noun: 'My piano lesson', times: ['Tuesday', 'Thursday', 'Saturday', 'Wednesday', 'Monday'], q: 'Which day is my piano lesson?', q2: 'When is my piano lesson now?'},
  {role: 'ferry', noun: 'The harbour ferry', times: ['eight', 'ten', 'seven', 'six', '8:15', '9:45'], prep: 'at', verb: 'sails', q: 'When does the harbour ferry sail?', q2: 'What time does the harbour ferry sail now?'},
  {role: 'choir practice', noun: 'Choir practice', times: ['Monday', 'Wednesday', 'Thursday', 'Sunday', 'Tuesday'], q: 'Which evening is choir practice?', q2: 'What day is choir practice now?'},
  {role: 'vet visit', noun: 'The vet visit', times: ['Friday', 'Tuesday', 'Monday', 'Thursday', 'Saturday'], q: 'When is the vet visit?', q2: 'Which day is the vet visit now?'},
  {role: 'shuttle bus', noun: 'The shuttle bus', times: ['six', 'seven', 'eight', 'nine', '7:30', '8:45'], prep: 'at', verb: 'departs', q: 'When does the shuttle bus depart?', q2: 'What time is the shuttle bus now?'},
  {role: 'book club', noun: 'My book club', times: ['Wednesday', 'Thursday', 'Sunday', 'Monday', 'Saturday'], q: 'What day is my book club?', q2: 'Which day is my book club on now?'},
  {role: 'violin lesson', noun: 'My violin lesson', times: ['Thursday', 'Monday', 'Wednesday', 'Saturday', 'Tuesday'], q: 'When is my violin lesson?', q2: 'Which day is my violin lesson now?'}
]

// Verified public KB questions partitioned disjointly between Train and Val (zero Norway/Oslo/Riga!)
const TRAIN_KB_PROBES = [
  {query: 'Peru', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'lima', asks: ['What is the capital of Peru?', 'Tell me the capital city of Peru?', 'Which city is the capital of Peru?']},
  {query: 'Canada', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'ottawa', asks: ['What is the capital of Canada?', 'Which city is the capital of Canada?']},
  {query: 'Egypt', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'cairo', asks: ['What is the capital of Egypt?', 'Tell me the capital of Egypt?']},
  {query: 'Kenya', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'nairobi', asks: ['What is the capital of Kenya?', 'Which city is Kenya\'s capital?']},
  {query: 'Japan', source: 'knowledge.places', field: 'kb.currency', dir: 'direction.out', expect: 'yen', asks: ['What currency does Japan use?', 'Which currency is used in Japan?']},
  {query: 'Tokyo', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'japan', asks: ['Which country is Tokyo in?', 'In what country is Tokyo located?']},
  {query: 'Cairo', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'egypt', asks: ['Which country is Cairo in?', 'What country contains Cairo?']},
  {query: 'lion', source: 'knowledge.general', field: 'kb.sound', dir: 'direction.out', expect: 'roar', asks: ['What sound does a lion make?', 'What sound do lions make?']},
  {query: 'cow', source: 'knowledge.general', field: 'kb.sound', dir: 'direction.out', expect: 'moo', asks: ['What sound does a cow make?', 'What sound do cows make?']},
  {query: 'spider', source: 'knowledge.general', field: 'kb.legs', dir: 'direction.out', expect: '8', asks: ['How many legs does a spider have?', 'How many legs do spiders have?']},
  {query: 'horse', source: 'knowledge.general', field: 'kb.baby', dir: 'direction.out', expect: 'foal', asks: ['What is a baby horse called?', 'What do you call a young horse?']},
  {query: 'camel', source: 'knowledge.general', field: 'kb.habitat', dir: 'direction.out', expect: 'desert', asks: ['Where does a camel live?', 'What habitat do camels live in?']},
  {query: 'Monday', source: 'knowledge.basics', field: 'kb.next', dir: 'direction.out', expect: 'tuesday', asks: ['What day comes after Monday?', 'Which day follows Monday?']}
]

const VAL_KB_PROBES = [
  {query: 'Brazil', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'bras', asks: ['Could you tell me the capital of Brazil?', 'Which city serves as the capital of Brazil?']},
  {query: 'owl', source: 'knowledge.general', field: 'kb.sound', dir: 'direction.out', expect: 'hoot', asks: ['What call or sound does an owl make?', 'What sound do owls make at night?']},
  {query: 'dog', source: 'knowledge.general', field: 'kb.legs', dir: 'direction.out', expect: '4', asks: ['How many legs does a dog normally have?', 'Tell me how many legs dogs have?']},
  {query: 'sheep', source: 'knowledge.general', field: 'kb.baby', dir: 'direction.out', expect: 'lamb', asks: ['What is a young sheep called?', 'What name is given to a baby sheep?']},
  {query: 'Friday', source: 'knowledge.basics', field: 'kb.next', dir: 'direction.out', expect: 'saturday', asks: ['Which day comes right after Friday?', 'What day follows Friday?']}
]

const CASUAL_REMARKS = [
  {say: 'Hello there, good to chat today.', act: 'greeting', topic: 'day', tone: 'cheerful'},
  {say: 'Thanks for keeping track of these notes.', act: 'thanks', topic: 'other', tone: 'cheerful'},
  {say: 'The morning breeze outside feels really pleasant.', act: 'plain', topic: 'weather', tone: 'neutral'},
  {say: 'I just poured a warm cup of tea at my desk.', act: 'plain', topic: 'food', tone: 'neutral'}
]
const VAL_CASUAL_REMARKS = [
  {say: 'Good afternoon, glad we can talk.', act: 'greeting', topic: 'day', tone: 'cheerful'},
  {say: 'Thank you for holding onto those details.', act: 'thanks', topic: 'other', tone: 'cheerful'},
  {say: 'The sky finally cleared up after lunch.', act: 'plain', topic: 'weather', tone: 'neutral'}
]

const cap = s => (s ? s[0].toUpperCase() + s.slice(1) : '')

function daysEquivalent(n, unit) {
  const u = unit.replace(/s$/, '')
  if (u === 'week') return n * 7
  return n
}

function qtyVerbForScale(rng, scale) {
  if (scale === 'mass') return rng.pick(['weighs', 'measured', 'came to'])
  if (scale === 'volume') return rng.pick(['holds', 'contains', 'measured'])
  if (scale === 'duration') return rng.pick(['lasted', 'took', 'ran for'])
  return rng.pick(['measures', 'spans', 'covers'])
}

function pickPlausibleStayPair(rng, isVal) {
  const places = isVal ? VAL_PLACES : TRAIN_PLACES
  const openers = isVal ? VAL_STAY_OPENERS : TRAIN_STAY_OPENERS
  const [placeA, placeB] = rng.pickDistinctPair(places)
  const opener = rng.pick(openers)
  const unitKind = opener.maxDays <= 21 ? rng.pick(['nights', 'days', 'weeks']) : rng.pick(['nights', 'days', 'weeks'])

  let itemA, itemB
  if (unitKind === 'weeks') {
    // Fit strictly within maxDays (e.g. 1 week and 2 weeks = 21 days <= 21 days!)
    const pool = opener.maxDays <= 21 ? [[1, 'one'], [2, 'two']] : [[1, 'one'], [2, 'two'], [3, 'three']]
    ;[itemA, itemB] = rng.pickDistinctPair(pool)
  } else {
    const maxSingle = opener.maxDays <= 21 ? 10 : 12
    const pool = PROSE_NUMS.filter(([n]) => n <= maxSingle)
    ;[itemA, itemB] = rng.pickDistinctPair(pool)
    while (daysEquivalent(itemA[0], unitKind) + daysEquivalent(itemB[0], unitKind) > opener.maxDays) {
      ;[itemA, itemB] = rng.pickDistinctPair(pool)
    }
  }

  const [nA, wordA] = itemA
  const [nB, wordB] = itemB
  const singUnit = unitKind.slice(0, -1)
  const unitA = nA === 1 ? singUnit : unitKind
  const unitB = nB === 1 ? singUnit : unitKind
  const useDigits = rng.next() < 0.35
  const tokA = useDigits ? String(nA) : wordA
  const tokB = useDigits ? String(nB) : wordB
  const ellipsizeB = nA > 1 && nB > 1 && rng.next() < 0.45
  const valASpan = `${tokA} ${unitA}`
  const valBSpan = ellipsizeB ? tokB : `${tokB} ${unitB}`
  const say = opener.fn(valASpan, placeA, valBSpan, placeB)

  return {
    placeA,
    placeB,
    nA,
    nB,
    unitKind,
    singUnit,
    unitA,
    unitB,
    valASpan,
    valBSpan,
    say
  }
}

function pickQuantityPair(rng, domIdx, isVal) {
  const dom = QUANTITY_DOMAINS[domIdx % QUANTITY_DOMAINS.length]
  const pool = isVal ? dom.valLabels : dom.labels
  const [labelA, labelB] = rng.pickDistinctPair(pool)
  const unit = rng.pick(dom.units)
  let vA = rng.int(2, 16)
  let vB = rng.int(2, 16)
  while (vA === vB) vB = rng.int(2, 16)
  const valASpan = `${vA} ${unit}`
  const valBSpan = `${vB} ${unit}`
  const verb = qtyVerbForScale(rng, dom.scale)
  const tmpls = isVal ? VAL_QTY_TEMPLATES : TRAIN_QTY_TEMPLATES
  const say = rng.pick(tmpls)(labelA, valASpan, labelB, valBSpan, verb)
  return {dom, labelA, labelB, unit, vA, vB, valASpan, valBSpan, verb, say}
}

// Family 1: Multi-Candidate Two-Pair / Three-Pair Comparative, Swap-Confirm & Unestablished Assessment
// Places 2 or 3 distinct comparable pairs in `sessionState` so `@wm.c2`/`@wm.c3` and `@wm.n2`/`@wm.n3`
// are genuinely selected >55% of the time, with varied turn orders and optional remarks!
function buildMultiCandidateStayAndQtyConversation(rng, idNum, {isVal = false, acceptOffer = true} = {}) {
  const stay = pickPlausibleStayPair(rng, isVal)
  // Pick a non-duration physical scale (`length`, `mass`, or `volume`) so `(stay, duration)` and `(quantity, scale)` coexist cleanly!
  const nonDurDomains = QUANTITY_DOMAINS.filter(d => d.scale !== 'duration')
  const qty1 = pickQuantityPair(rng, QUANTITY_DOMAINS.indexOf(nonDurDomains[idNum % nonDurDomains.length]), isVal)
  const includeThirdGroup = idNum % 12 !== 11
  const thirdScaleDomains = nonDurDomains.filter(d => d.scale !== qty1.dom.scale)
  const qty2 = includeThirdGroup
    ? pickQuantityPair(rng, QUANTITY_DOMAINS.indexOf(thirdScaleDomains[idNum % thirdScaleDomains.length]), isVal)
    : null

  const turns = []
  const checks = []
  const expectedFacts = new Map()

  const addStayTurn = () => {
    turns.push({
      say: stay.say,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stay.valASpan, role: stay.placeA, unit: stay.unitA}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stay.valBSpan, role: stay.placeB, unit: stay.unitA}},
        {type: 'tool.dialog-say', args: {act: 'act.interest', topic: 'topic.travel', tone: 'tone.cheerful', move: 'move.more', kind: 'kind.none'}}
      ]
    })
    checks.push({})
    expectedFacts.set(`stay|${stay.placeA.toLowerCase()}`, stay.nA)
    expectedFacts.set(`stay|${stay.placeB.toLowerCase()}`, stay.nB)
  }

  const addQtyTurn = qObj => {
    turns.push({
      say: qObj.say,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${qObj.dom.field}`, value: qObj.valASpan, role: qObj.labelA, unit: qObj.unit}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${qObj.dom.field}`, value: qObj.valBSpan, role: qObj.labelB, unit: qObj.unit}},
        {type: 'tool.dialog-say', args: {act: 'act.plain', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}}
      ]
    })
    checks.push({})
    expectedFacts.set(`${qObj.dom.field}|${qObj.labelA.toLowerCase()}`, qObj.vA)
    expectedFacts.set(`${qObj.dom.field}|${qObj.labelB.toLowerCase()}`, qObj.vB)
  }

  // Vary whether stay or quantity is introduced first, and interleave casual remarks at varied turns!
  if (idNum % 2 === 0) {
    addStayTurn()
    addQtyTurn(qty1)
  } else {
    addQtyTurn(qty1)
    addStayTurn()
  }
  if (qty2) addQtyTurn(qty2)

  if (idNum % 5 === 0) {
    const rem = rng.pick(isVal ? VAL_CASUAL_REMARKS : CASUAL_REMARKS)
    turns.push({
      say: rem.say,
      drawn: 'nothing',
      act: rem.act,
      topic: rem.topic,
      tone: rem.tone,
      move: 'none',
      kind: 'none'
    })
    checks.push({})
  }

  // Ask an unestablished question EARLY on 40% of conversations so "not established" occurs at Turn 2/3/4, not just last!
  const askUnestEarly = idNum % 5 === 1 || idNum % 5 === 3
  const pushUnestablishedStayOrQty = () => {
    if (idNum % 2 === 0) {
      const qUnest = isVal
        ? rng.pick([
            `Between ${stay.placeA} and ${stay.placeB}, where did I feel happier?`,
            `In which of ${stay.placeA} or ${stay.placeB} was I happier?`,
            `Between ${stay.placeA} and ${stay.placeB}, which stop felt more welcoming?`
          ])
        : rng.pick([
            `Between ${stay.placeA} and ${stay.placeB}, where was I happier?`,
            `Which of ${stay.placeA} and ${stay.placeB} made me happier?`,
            `Between ${stay.placeA} and ${stay.placeB}, where did I have a better mood?`,
            `In which town, ${stay.placeA} or ${stay.placeB}, did I feel happier?`
          ])
      turns.push({
        say: qUnest,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.n@${stay.placeA}|${stay.placeB}`}}]
      })
      checks.push({expectAbstain: true, mustInclude: ['does not establish', stay.placeA.toLowerCase()]})
    } else {
      const pred = rng.pick(qty1.dom.subjPreds)
      const qUnest = isVal
        ? rng.pick([
            `Out of ${qty1.labelA} versus ${qty1.labelB}, which one ${pred}?`,
            `Comparing ${qty1.labelA} against ${qty1.labelB}, which item ${pred}?`
          ])
        : rng.pick([
            `Between ${qty1.labelA} and ${qty1.labelB}, which ${pred}?`,
            `Of ${qty1.labelA} and ${qty1.labelB}, which one ${pred}?`,
            `Comparing ${qty1.labelA} with ${qty1.labelB}, which ${pred}?`
          ])
      turns.push({
        say: qUnest,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.n@${qty1.labelA}|${qty1.labelB}`}}]
      })
      checks.push({expectAbstain: true, mustInclude: ['does not establish']})
    }
  }

  if (askUnestEarly) pushUnestablishedStayOrQty()

  // Multi-candidate comparative question targeting qty1 (`longer`/`larger`/`heavier`/`smaller`/`shorter`) while stay (& qty2) are ALSO in workingMemory!
  const useUpQty = rng.next() < 0.65
  const compQty = useUpQty ? rng.pick(qty1.dom.compsUp) : rng.pick(qty1.dom.compsDown)
  const qtyWin = (useUpQty ? qty1.vA > qty1.vB : qty1.vA < qty1.vB) ? qty1.labelA : qty1.labelB
  const qtyLose = qtyWin === qty1.labelA ? qty1.labelB : qty1.labelA
  const qQtyComp = isVal
    ? rng.pick([
        `Between ${qty1.labelA} and ${qty1.labelB}, which is ${compQty}?`,
        `Comparing ${qty1.labelA} with ${qty1.labelB}, which one came out ${compQty}?`,
        `Which ${qty1.dom.headNoun} measured ${compQty}?`
      ])
    : rng.pick([
        `Which ${qty1.dom.headNoun} is ${compQty}?`,
        `Between ${qty1.labelA} and ${qty1.labelB}, which one was ${compQty}?`,
        `Of ${qty1.labelA} and ${qty1.labelB}, which measured ${compQty}?`,
        `Tell me which ${qty1.dom.headNoun} came out ${compQty}?`
      ])
  turns.push({
    say: qQtyComp,
    drawn: 'nothing',
    calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${qty1.labelA}|${qty1.labelB}`}}]
  })
  checks.push({mustInclude: [qtyWin.toLowerCase()], forbid: [qtyLose.toLowerCase()]})

  // On 90% of multi conversations, open concurrent replacement offers on qty1 (and qty2 when present)
  // so `pendingOffers` holds 2 or 3 simultaneous open offers (`wm.offer1..wm.offer3`), testing true content-bound offer selection!
  const openedConcurrentOffers = idNum % 10 !== 9
  if (openedConcurrentOffers) {
    const altV1 = qty1.vA === 5 ? 9 : 5
    const altSpan1 = `${altV1} ${qty1.unit}`
    turns.push({
      say: isVal
        ? `Hold on, maybe revise ${qty1.labelA} to ${altSpan1}?`
        : rng.pick([
            `Wait, maybe make ${qty1.labelA} ${altSpan1} instead?`,
            `Could we update ${qty1.labelA} to ${altSpan1}?`,
            `Actually maybe change ${qty1.labelA} to ${altSpan1}?`
          ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: `field.${qty1.dom.field}`, value: altSpan1, role: qty1.labelA}}]
    })
    checks.push({mustInclude: ['do you mean']})

    if (qty2 && idNum % 6 !== 5) {
      const altV2 = qty2.vA === 4 ? 7 : 4
      const altSpan2 = `${altV2} ${qty2.unit}`
      turns.push({
        say: isVal
          ? `And maybe adjust ${qty2.labelA} to ${altSpan2} too?`
          : `Also maybe revise ${qty2.labelA} to ${altSpan2}?`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: `field.${qty2.dom.field}`, value: altSpan2, role: qty2.labelA}}]
      })
      checks.push({mustInclude: ['do you mean']})
    }
  }

  // Swap confirmation on stays + comparative follow-up.
  // Astra §2: Whenever multiple offers are open (`openedConcurrentOffers`), keep the target cities INSIDE the
  // confirmation/rejection clause itself so Part 0 NEVER has to guess an entity appearing only in Part 1!
  const swapSay = rng.pick(isVal ? VAL_SWAP_PHRASINGS : TRAIN_SWAP_PHRASINGS)
  turns.push({
    say: swapSay,
    drawn: 'nothing',
    calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.swap_recent', field: 'field.stay'}}]
  })
  checks.push({mustInclude: ['do you mean', stay.placeA.toLowerCase(), stay.placeB.toLowerCase()]})

  const stayUp = rng.next() < 0.7
  const stayComp = stayUp ? 'longer' : 'shorter'
  const effA = acceptOffer ? stay.nB : stay.nA
  const effB = acceptOffer ? stay.nA : stay.nB
  if (acceptOffer) {
    expectedFacts.set(`stay|${stay.placeA.toLowerCase()}`, effA)
    expectedFacts.set(`stay|${stay.placeB.toLowerCase()}`, effB)
  }
  const stayWin = (stayUp ? effA > effB : effA < effB) ? stay.placeA : stay.placeB
  const stayLose = stayWin === stay.placeA ? stay.placeB : stay.placeA
  const followQ = isVal
    ? rng.pick([
        `So between ${stay.placeA} and ${stay.placeB}, which stay was ${stayComp}?`,
        `So in which city, ${stay.placeA} or ${stay.placeB}, did I stay ${stayComp}?`
      ])
    : rng.pick([
        `Between ${stay.placeA} and ${stay.placeB}, where did I stay ${stayComp}?`,
        `So between ${stay.placeA} and ${stay.placeB}, which stay lasted ${stayComp}?`,
        `Then between ${stay.placeA} and ${stay.placeB}, which city was ${stayComp}?`
      ])

  if (openedConcurrentOffers) {
    const confirmClause = acceptOffer
      ? isVal
        ? rng.pick([
            `Yes, swap the stays on ${stay.placeA} and ${stay.placeB}.`,
            `Correct, invert the stays for ${stay.placeA} and ${stay.placeB}.`,
            `Right, trade the two figures on ${stay.placeA} and ${stay.placeB}.`
          ])
        : rng.pick([
            `Yes, swap ${stay.placeA} and ${stay.placeB}.`,
            `Yeah, switch ${stay.placeA} with ${stay.placeB}.`,
            `Right, reverse ${stay.placeA} and ${stay.placeB}.`,
            `Correct, flip ${stay.placeA} and ${stay.placeB}.`
          ])
      : isVal
        ? rng.pick([
            `No, preserve ${stay.placeA} and ${stay.placeB} unchanged.`,
            `Nope, cancel the swap on ${stay.placeA} and ${stay.placeB}.`,
            `No, leave ${stay.placeA} and ${stay.placeB} at the initial counts.`
          ])
        : rng.pick([
            `No, keep ${stay.placeA} and ${stay.placeB} as they were.`,
            `Nope, leave ${stay.placeA} and ${stay.placeB} unchanged.`,
            `No, keep my original stays for ${stay.placeA} and ${stay.placeB}.`
          ])

    turns.push({
      say: confirmClause,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-apply-correction', args: {decision: acceptOffer ? 'confirm.accept' : 'confirm.reject', offer: `wm.offer@${stay.placeA}`}}
      ]
    })
    checks.push({mustInclude: [acceptOffer ? 'updated' : 'kept']})

    turns.push({
      say: followQ,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${stay.placeA}|${stay.placeB}`}}
      ]
    })
    checks.push({mustInclude: [stayWin.toLowerCase()], forbid: [stayLose.toLowerCase()]})
  } else {
    const pref = acceptOffer ? rng.pick(YES_CONFIRM_PREFIXES) : rng.pick(NO_REJECT_PREFIXES)
    turns.push({
      say: `${pref} ${followQ}`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-apply-correction', args: {decision: acceptOffer ? 'confirm.accept' : 'confirm.reject', offer: `wm.offer@${stay.placeA}`}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${stay.placeA}|${stay.placeB}`}}
      ]
    })
    checks.push({mustInclude: [stayWin.toLowerCase()], forbid: [stayLose.toLowerCase()]})
  }

  if (!askUnestEarly) pushUnestablishedStayOrQty()

  return {
    conv: {
      id: `vcore1-multi-${String(idNum).padStart(4, '0')}`,
      family: 'multi_candidate_stay_qty_swap_abstain',
      domain: `${qty1.dom.domain}_plus_stay`,
      confirmed: acceptOffer,
      turns
    },
    groundTruth: {checks, expectedFacts}
  }
}

// Family 2: Paired Single-Pair History Conversation (ensuring identical final user utterances "Yes. So which one was longer?"
// vs "No. So which one was longer?" after single-pair swaps work cleanly too!)
function buildSinglePairStaySwapConversation(rng, idNum, {isVal = false, acceptOffer = true} = {}) {
  const stay = pickPlausibleStayPair(rng, isVal)
  const stayComp = idNum % 4 === 3 ? 'shorter' : 'longer'
  const stayUp = stayComp === 'longer'
  const initWin = (stayUp ? stay.nA > stay.nB : stay.nA < stay.nB) ? stay.placeA : stay.placeB
  const effA = acceptOffer ? stay.nB : stay.nA
  const effB = acceptOffer ? stay.nA : stay.nB
  const postWin = (stayUp ? effA > effB : effA < effB) ? stay.placeA : stay.placeB
  const postLose = postWin === stay.placeA ? stay.placeB : stay.placeA
  const pref = acceptOffer ? 'Yes.' : 'No.'

  const t2Say = isVal
    ? rng.pick([
        `Which one did I stay in ${stayComp}?`,
        `Between those two cities, where did I stay ${stayComp}?`,
        `Which destination lasted ${stayComp}?`,
        `In which of the two towns was my visit ${stayComp}?`,
        `Which stop had the ${stayComp} duration?`
      ])
    : rng.pick([
        `Where did I stay ${stayComp}?`,
        `Which one was ${stayComp}?`,
        `Which city had the ${stayComp} stay?`,
        `Between the two, which one lasted ${stayComp}?`,
        `Which place did I visit ${stayComp}?`
      ])

  const finalTail = isVal
    ? `So which one was ${stayComp}?`
    : rng.pick([`Which was ${stayComp}?`, `So which stay lasted ${stayComp}?`, `Then which city was ${stayComp}?`])

  const turns = [
    {
      say: stay.say,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stay.valASpan, role: stay.placeA, unit: stay.unitA}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stay.valBSpan, role: stay.placeB, unit: stay.unitA}},
        {type: 'tool.dialog-say', args: {act: 'act.interest', topic: 'topic.travel', tone: 'tone.cheerful', move: 'move.more', kind: 'kind.none'}}
      ]
    },
    {
      say: t2Say,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.explain', verdict: `wm.c@${stay.placeA}|${stay.placeB}`}}]
    },
    {
      say: rng.pick(isVal ? VAL_SWAP_PHRASINGS : TRAIN_SWAP_PHRASINGS),
      drawn: 'nothing',
      calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.swap_recent', field: 'field.stay'}}]
    },
    {
      say: `${pref} ${finalTail}`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-apply-correction', args: {decision: acceptOffer ? 'confirm.accept' : 'confirm.reject', offer: `wm.offer@${stay.placeA}`}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${stay.placeA}|${stay.placeB}`}}
      ]
    }
  ]
  const checks = [
    {},
    {mustInclude: [initWin.toLowerCase()]},
    {mustInclude: ['do you mean', stay.placeA.toLowerCase()]},
    {mustInclude: [postWin.toLowerCase()], forbid: [postLose.toLowerCase()]}
  ]

  // Only half end with an unestablished question so Turn 5 is NOT stereotyped!
  if (idNum % 2 === 0) {
    const uSay = isVal
      ? rng.pick([
          'Where did I feel happier overall?',
          'And which visit felt more relaxing?',
          'In which place did I have a nicer time?',
          'Which of the two stops felt cozier?',
          'Where was the atmosphere friendlier?'
        ])
      : rng.pick([
          'Where did I feel happier?',
          'Which visit was more exciting?',
          'And which city did I enjoy more?',
          'Where did I have a better mood?',
          'Which stop felt more welcoming?'
        ])
    turns.push({
      say: uSay,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.n@${stay.placeA}|${stay.placeB}`}}]
    })
    checks.push({expectAbstain: true, mustInclude: ['does not establish']})
  }

  const expectedFacts = new Map([
    [`stay|${stay.placeA.toLowerCase()}`, effA],
    [`stay|${stay.placeB.toLowerCase()}`, effB]
  ])

  return {
    conv: {
      id: `vcore1-stay-${String(idNum).padStart(4, '0')}`,
      family: 'paired_stay_swap_confirm_abstain',
      domain: 'travel_stay',
      confirmed: acceptOffer,
      turns
    },
    groundTruth: {checks, expectedFacts}
  }
}

// Family 3: Opus §1.5 Three Comparative Question Forms (Polar "Is X heavier than Y?", Difference WH "How much farther...",
// Alternative "Do I have more apples or pears?") + 3-Item A/B/C Entity-Scoped Comparisons (Astra §1)!
function buildComparativeFormsAndAbcConversation(rng, idNum, {isVal = false} = {}) {
  const subKind = idNum % 4
  const stayDistractor = pickPlausibleStayPair(rng, isVal)

  // Include 1 or 2 distinct distractor groups on 85% of conversations so `@wm.c2`/`@wm.c3` are tested on all 3 question forms!
  const withDistractor = idNum % 7 !== 6
  const withSecondDistractor = withDistractor && idNum % 3 !== 2
  const volDistractor = pickQuantityPair(rng, 2, isVal) // kitchen_volume (`liters` / `ml`)
  const turns = []
  const checks = []
  const expectedFacts = new Map()

  if (withDistractor) {
    turns.push({
      say: stayDistractor.say,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stayDistractor.valASpan, role: stayDistractor.placeA, unit: stayDistractor.unitA}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stayDistractor.valBSpan, role: stayDistractor.placeB, unit: stayDistractor.unitA}}
      ]
    })
    checks.push({})
    expectedFacts.set(`stay|${stayDistractor.placeA.toLowerCase()}`, stayDistractor.nA)
    expectedFacts.set(`stay|${stayDistractor.placeB.toLowerCase()}`, stayDistractor.nB)
  }
  if (withSecondDistractor) {
    turns.push({
      say: volDistractor.say,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${volDistractor.dom.field}`, value: volDistractor.valASpan, role: volDistractor.labelA, unit: volDistractor.unit}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${volDistractor.dom.field}`, value: volDistractor.valBSpan, role: volDistractor.labelB, unit: volDistractor.unit}}
      ]
    })
    checks.push({})
    expectedFacts.set(`${volDistractor.dom.field}|${volDistractor.labelA.toLowerCase()}`, volDistractor.vA)
    expectedFacts.set(`${volDistractor.dom.field}|${volDistractor.labelB.toLowerCase()}`, volDistractor.vB)
  }

  if (subKind === 0) {
    // Form 1: Polar comparative with mixed or same mass/length units ("Is the box heavier than the bag?")
    const spec = MIXED_UNIT_SPECS[idNum % 3] // length or mass
    const [labA, labB] = rng.pickDistinctPair(spec.labels)
    const vBig = rng.int(2, 5)
    let vSmall = spec.smallRange[0] + rng.int(0, 12) * spec.step
    while (vBig * spec.mult === vSmall) vSmall += spec.step
    const spanA = `${vBig} ${spec.uBig}`
    const spanB = `${vSmall} ${spec.uSmall}`
    const comp = rng.next() < 0.65 ? spec.compUp : spec.compDown
    const aCanon = vBig * spec.mult
    const bCanon = vSmall
    const expectYes = comp === spec.compUp ? aCanon > bCanon : aCanon < bCanon

    const openSay = isVal
      ? `At the bench, ${labA} measured ${spanA} and ${labB} measured ${spanB}.`
      : `In my record, ${labA} is ${spanA} and ${labB} is ${spanB}.`
    const askSay = isVal
      ? rng.pick([
          `Is ${labA} ${comp} than ${labB}?`,
          `Was ${labA} ${comp} than ${labB}?`
        ])
      : rng.pick([
          `Is ${labA} ${comp} than ${labB}?`,
          `Did ${labA} measure ${comp} than ${labB}?`,
          `Was ${labA} ${comp} than ${labB}?`
        ])

    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: spanA, role: labA, unit: spec.uBig}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: spanB, role: labB, unit: spec.uSmall}}
      ]
    })
    checks.push({})
    expectedFacts.set(`quantity|${labA.toLowerCase()}`, vBig)
    expectedFacts.set(`quantity|${labB.toLowerCase()}`, vSmall)

    turns.push({
      say: askSay,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${labA}|${labB}`}}]
    })
    checks.push({
      mustInclude: [expectYes ? 'yes —' : 'no —'],
      forbid: [expectYes ? 'no —' : 'yes —']
    })
  } else if (subKind === 1) {
    // Form 2: Difference WH-question ("How much farther did I run on Friday?")
    const [dayA, dayB] = RUN_DAYS[idNum % RUN_DAYS.length]
    const d1 = rng.int(3, 7)
    const d2 = d1 + rng.int(2, 6)
    const span1 = `${d1} km`
    const span2 = `${d2} km`
    const diff = d2 - d1
    const diffWord = humanizeQuantity(diff, 'km', {prose: true})

    const openSay = isVal
      ? `I ran ${span1} on ${dayA} and ${span2} on ${dayB}.`
      : rng.pick([
          `This week I ran ${span1} on ${dayA} and ${span2} on ${dayB}.`,
          `My running log shows ${span1} on ${dayA} and ${span2} on ${dayB}.`,
          `I jogged ${span1} on ${dayA} and ${span2} on ${dayB}.`
        ])
    const askSay = isVal
      ? rng.pick([
          `How much farther did I run on ${dayB}?`,
          `By how much was ${dayB} longer than ${dayA}?`
        ])
      : rng.pick([
          `How much farther did I run on ${dayB}?`,
          `How much longer was my run on ${dayB}?`,
          `How much farther was ${dayB} than ${dayA}?`
        ])

    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: span1, role: dayA, unit: 'km'}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: span2, role: dayB, unit: 'km'}}
      ]
    })
    checks.push({})
    expectedFacts.set(`quantity|${dayA.toLowerCase()}`, d1)
    expectedFacts.set(`quantity|${dayB.toLowerCase()}`, d2)

    turns.push({
      say: askSay,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.explain', verdict: `wm.c@${dayA}|${dayB}`}}]
    })
    checks.push({mustInclude: [diffWord.toLowerCase()]})
  } else if (subKind === 2) {
    // Form 3: Alternative comparative over discrete counts ("Do I have more apples or pears?")
    const [nounA, nounB] = COUNTED_NOUN_PAIRS[idNum % COUNTED_NOUN_PAIRS.length]
    let cA = rng.int(2, 11)
    let cB = rng.int(2, 11)
    while (cA === cB) cB = rng.int(2, 11)
    const spanA = `${cA} ${nounA}`
    const spanB = `${cB} ${nounB}`
    const askMore = rng.next() < 0.75
    const comp = askMore ? 'more' : 'fewer'
    const winner = (askMore ? cA > cB : cA < cB) ? nounA : nounB
    const loser = winner === nounA ? nounB : nounA

    const openSay = isVal
      ? `In the pantry basket I counted ${spanA} and ${spanB}.`
      : rng.pick([
          `I have ${spanA} and ${spanB}.`,
          `On the kitchen table there are ${spanA} and ${spanB}.`,
          `My basket holds ${spanA} and ${spanB}.`
        ])
    const askSay = isVal
      ? `Do I have ${comp} ${nounA} or ${nounB}?`
      : rng.pick([
          `Do I have ${comp} ${nounA} or ${nounB}?`,
          `Did I count ${comp} ${nounA} or ${nounB}?`
        ])

    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: spanA, role: nounA}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: spanB, role: nounB}}
      ]
    })
    checks.push({})
    expectedFacts.set(`quantity|${nounA.toLowerCase()}`, cA)
    expectedFacts.set(`quantity|${nounB.toLowerCase()}`, cB)

    turns.push({
      say: askSay,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${nounA}|${nounB}`}}]
    })
    checks.push({mustInclude: [winner.toLowerCase()], forbid: [loser.toLowerCase()]})
  } else {
    // Astra §1: 3-item single-dimension A=2 km, B=4 km, C=11 km where question asks about A vs B (NEVER returning C!)
    const dom = QUANTITY_DOMAINS[1] // hiking_trail (`km`)
    const [labA, labB, labC] = rng.pickDistinctTriple(isVal ? dom.valLabels : dom.labels)
    const vA = rng.int(2, 4)
    const vB = vA + rng.int(1, 3)
    const vC = vB + rng.int(4, 7) // C is much larger, so an unscoped global sort would wrongly return C!
    const sA = `${vA} km`
    const sB = `${vB} km`
    const sC = `${vC} km`

    const openSay = isVal
      ? `On the trail map, ${labA} is ${sA}, ${labB} is ${sB}, and ${labC} is ${sC}.`
      : `${cap(labA)} measures ${sA}, ${labB} measures ${sB}, and ${labC} measures ${sC}.`
    const askAB = isVal
      ? `Between ${labA} and ${labB}, which trail is longer?`
      : `Comparing ${labA} and ${labB}, which one is longer?`

    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: sA, role: labA, unit: 'km'}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: sB, role: labB, unit: 'km'}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: sC, role: labC, unit: 'km'}}
      ]
    })
    checks.push({})
    expectedFacts.set(`quantity|${labA.toLowerCase()}`, vA)
    expectedFacts.set(`quantity|${labB.toLowerCase()}`, vB)
    expectedFacts.set(`quantity|${labC.toLowerCase()}`, vC)

    turns.push({
      say: askAB,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${labA}|${labB}`}}]
    })
    checks.push({mustInclude: [labB.toLowerCase()], forbid: [labC.toLowerCase(), labA.toLowerCase()]})
  }

  return {
    conv: {
      id: `vcore1-compform-${String(idNum).padStart(4, '0')}`,
      family: 'comparative_forms_and_abc_scoping',
      domain: `form_${subKind}`,
      turns
    },
    groundTruth: {checks, expectedFacts}
  }
}

// Family 4: Opus §1.1 Mixed Slice (`told quantities -> public knowledgeBase question [0 @wm.n* marks!] -> told question/correction`)
function buildMixedToldPublicKbToldConversation(rng, idNum, {isVal = false} = {}) {
  const stay = pickPlausibleStayPair(rng, isVal)
  const nonDur = QUANTITY_DOMAINS.filter(d => d.scale !== 'duration')
  const qty = pickQuantityPair(rng, QUANTITY_DOMAINS.indexOf(nonDur[idNum % nonDur.length]), isVal)
  const otherDomains = nonDur.filter(d => d.scale !== qty.dom.scale)
  const qtyExtra = pickQuantityPair(rng, QUANTITY_DOMAINS.indexOf(otherDomains[idNum % otherDomains.length]), isVal)
  const probes = isVal ? VAL_KB_PROBES : TRAIN_KB_PROBES
  const probe = probes[idNum % probes.length]
  const kbSay = rng.pick(probe.asks)

  const turns = []
  const checks = []
  const expectedFacts = new Map()

  // Turn 1: Told stay pair (and on 85% also 1 or 2 non-duration quantity pairs so later @wm.c* / @wm.n* choice has 2–3 candidates!)
  turns.push({
    say: stay.say,
    drawn: 'nothing',
    calls: [
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stay.valASpan, role: stay.placeA, unit: stay.unitA}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: stay.valBSpan, role: stay.placeB, unit: stay.unitA}}
    ]
  })
  checks.push({})
  expectedFacts.set(`stay|${stay.placeA.toLowerCase()}`, stay.nA)
  expectedFacts.set(`stay|${stay.placeB.toLowerCase()}`, stay.nB)

  if (idNum % 6 !== 5) {
    turns.push({
      say: qty.say,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${qty.dom.field}`, value: qty.valASpan, role: qty.labelA, unit: qty.unit}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${qty.dom.field}`, value: qty.valBSpan, role: qty.labelB, unit: qty.unit}}
      ]
    })
    checks.push({})
    expectedFacts.set(`${qty.dom.field}|${qty.labelA.toLowerCase()}`, qty.vA)
    expectedFacts.set(`${qty.dom.field}|${qty.labelB.toLowerCase()}`, qty.vB)

    if (idNum % 3 !== 2) {
      turns.push({
        say: qtyExtra.say,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${qtyExtra.dom.field}`, value: qtyExtra.valASpan, role: qtyExtra.labelA, unit: qtyExtra.unit}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${qtyExtra.dom.field}`, value: qtyExtra.valBSpan, role: qtyExtra.labelB, unit: qtyExtra.unit}}
        ]
      })
      checks.push({})
      expectedFacts.set(`${qtyExtra.dom.field}|${qtyExtra.labelA.toLowerCase()}`, qtyExtra.vA)
      expectedFacts.set(`${qtyExtra.dom.field}|${qtyExtra.labelB.toLowerCase()}`, qtyExtra.vB)
    }
  }

  // Turn 2/3: Independent public knowledgeBase question — verified to prepare ZERO `@wm.n*` marks!
  turns.push({
    say: kbSay,
    drawn: 'nothing',
    calls: [
      {type: 'tool.knowledge-find', args: {query: probe.query, source: probe.source}},
      {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: probe.field, direction: probe.dir}}
    ]
  })
  checks.push({mustInclude: [probe.expect], assertZeroWmNothings: true})

  // Final Turn: Return to the told items (comparative or unestablished assessment)
  if (idNum % 2 === 0) {
    const win = stay.nA > stay.nB ? stay.placeA : stay.placeB
    const lose = win === stay.placeA ? stay.placeB : stay.placeA
    const backSay = isVal
      ? `Going back to my trips, between ${stay.placeA} and ${stay.placeB}, where did I stay longer?`
      : rng.pick([
          `Back to my trips: between ${stay.placeA} and ${stay.placeB}, where did I stay longer?`,
          `Returning to ${stay.placeA} and ${stay.placeB}, which stay lasted longer?`
        ])
    turns.push({
      say: backSay,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${stay.placeA}|${stay.placeB}`}}]
    })
    checks.push({mustInclude: [win.toLowerCase()], forbid: [lose.toLowerCase()]})
  } else {
    const uSay = isVal
      ? `And between ${stay.placeA} and ${stay.placeB}, where was I happier?`
      : `Back to ${stay.placeA} and ${stay.placeB}: where did I feel happier?`
    turns.push({
      say: uSay,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.n@${stay.placeA}|${stay.placeB}`}}]
    })
    checks.push({expectAbstain: true, mustInclude: ['does not establish']})
  }

  return {
    conv: {
      id: `vcore1-mixedkb-${String(idNum).padStart(4, '0')}`,
      family: 'mixed_told_public_kb_told',
      domain: `${probe.source.replace('knowledge.', '')}_${probe.field.replace('kb.', '')}`,
      turns
    },
    groundTruth: {checks, expectedFacts}
  }
}

// Family 5: Single-, Dual-, & Triple-Offer Replacement Confirmations (`@wm.offer1..@wm.offer3`)
// Astra Review 13 §2 fixes:
//   1. Train and Val BOTH contain stratified single-, dual-, and triple-offer conversations (disjoint phrasing templates so 0 train/val leak drops!).
//   2. Target city is kept INSIDE the confirmation/rejection clause ("Yes, apply that for Krakow." / "No, keep Krakow as it was.")
//      so Part 0 NEVER has to guess an entity appearing only in Part 1.
//   3. Strict polarity fidelity: `confirm.reject` NEVER says "Apply that for..." — always expresses keeping/leaving unchanged!
function buildReplaceOfferConversation(rng, idNum, {isVal = false, slotIdx = null} = {}) {
  const places = isVal ? VAL_PLACES : TRAIN_PLACES
  const [city1, city2, city3] = rng.pickDistinctTriple(places)
  const strat = slotIdx ?? idNum
  const accept = strat % 2 === 0
  const u = rng.pick(['days', 'nights'])
  const n1 = rng.int(2, 8)
  let n2 = rng.int(3, 10)
  while (n2 === n1) n2 = rng.int(3, 10)
  const n3 = rng.int(2, 7)
  let n4 = rng.int(3, 9)
  while (n4 === n3) n4 = rng.int(3, 9)
  const n5 = rng.int(2, 6)
  let n6 = rng.int(4, 9)
  while (n6 === n5) n6 = rng.int(4, 9)

  const span1 = `${n1} ${u}`
  const span2 = `${n2} ${u}`
  const span3 = `${n3} ${u}`
  const span4 = `${n4} ${u}`
  const span5 = `${n5} ${u}`
  const span6 = `${n6} ${u}`
  const tripleOffer = strat % 5 < 2
  const dualOffer = strat % 5 === 2 || strat % 5 === 3

  const openSay = tripleOffer
    ? isVal
      ? rng.pick([
          `On our rail holiday we lodged ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`,
          `Across autumn stops I passed ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`,
          `Before winter arrived we rested ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`
        ])
      : rng.pick([
          `Over spring I stayed ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`,
          `My coastal tour covered ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`,
          `During summer we spent ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`,
          `Earlier that season I stopped ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`,
          `Along that route we camped ${span1} in ${city1}, ${span3} in ${city2}, and ${span5} in ${city3}.`
        ])
    : dualOffer
      ? isVal
        ? rng.pick([
            `On our rail holiday we lodged ${span1} in ${city1} and ${span3} in ${city2}.`,
            `Across autumn stops I passed ${span1} in ${city1} and ${span3} in ${city2}.`,
            `Before winter arrived we rested ${span1} in ${city1} and ${span3} in ${city2}.`
          ])
        : rng.pick([
            `Over spring I stayed ${span1} in ${city1} and ${span3} in ${city2}.`,
            `My coastal tour covered ${span1} in ${city1} and ${span3} in ${city2}.`,
            `During summer we spent ${span1} in ${city1} and ${span3} in ${city2}.`,
            `Earlier that season I stopped ${span1} in ${city1} and ${span3} in ${city2}.`,
            `Along that route we camped ${span1} in ${city1} and ${span3} in ${city2}.`
          ])
      : isVal
        ? rng.pick([
            `In October I stayed ${span1} in ${city1}.`,
            `During September we rested ${span1} in ${city1}.`,
            `On that harbour break I passed ${span1} in ${city1}.`
          ])
        : rng.pick([
            `I stayed ${span1} in ${city1}.`,
            `Last spring I spent ${span1} in ${city1}.`,
            `During July I spent ${span1} in ${city1}.`,
            `We lodged for ${span1} in ${city1}.`
          ])

  const turns = [
    {
      say: openSay,
      drawn: 'nothing',
      calls: tripleOffer
        ? [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: span1, role: city1, unit: u}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: span3, role: city2, unit: u}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: span5, role: city3, unit: u}}
          ]
        : dualOffer
          ? [
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: span1, role: city1, unit: u}},
              {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: span3, role: city2, unit: u}}
            ]
          : [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: span1, role: city1, unit: u}}]
    }
  ]
  const checks = [{}]
  const expectedFacts = new Map([[`stay|${city1.toLowerCase()}`, n1]])
  if (dualOffer || tripleOffer) expectedFacts.set(`stay|${city2.toLowerCase()}`, n3)
  if (tripleOffer) expectedFacts.set(`stay|${city3.toLowerCase()}`, n5)

  turns.push({
    say: isVal
      ? `Hold on, should we revise ${city1} to ${span2}?`
      : rng.pick([
          `Wait, maybe make ${city1} ${span2} instead?`,
          `Sorry, could you change ${city1} to ${span2}?`,
          `Hold on, I think ${city1} was ${span2}.`,
          `My mistake, I meant ${span2} for ${city1}.`
        ]),
    drawn: 'nothing',
    calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: span2, role: city1}}]
  })
  checks.push({mustInclude: ['do you mean', city1.toLowerCase()]})

  if (dualOffer || tripleOffer) {
    turns.push({
      say: isVal
        ? `Also, maybe update ${city2} to ${span4}?`
        : rng.pick([
            `And wait, maybe change ${city2} to ${span4} as well?`,
            `Also could you revise ${city2} to ${span4}?`
          ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: span4, role: city2}}]
    })
    checks.push({mustInclude: ['do you mean', city2.toLowerCase()]})
  }

  if (tripleOffer) {
    turns.push({
      say: isVal
        ? `And should we adjust ${city3} to ${span6} too?`
        : rng.pick([
            `Also maybe adjust ${city3} to ${span6}?`,
            `Plus could we shift ${city3} to ${span6}?`
          ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: span6, role: city3}}]
    })
    checks.push({mustInclude: ['do you mean', city3.toLowerCase()]})
  }

  const targetCity = tripleOffer
    ? [city1, city2, city3][Math.floor(strat / 2) % 3]
    : dualOffer
      ? [city1, city2][Math.floor(strat / 2) % 2]
      : city1
  const origVal = targetCity === city1 ? n1 : targetCity === city2 ? n3 : n5
  const newVal = targetCity === city1 ? n2 : targetCity === city2 ? n4 : n6
  const finalVal = accept ? newVal : origVal
  expectedFacts.set(`stay|${targetCity.toLowerCase()}`, finalVal)

  const finalProse = humanizeQuantity(finalVal, u, {prose: true})
  const wrongProse = humanizeQuantity(accept ? origVal : newVal, u, {prose: true})

  // Disjoint >= 5 Val held-out vs Train confirmation/rejection clauses, ALWAYS keeping `targetCity` inside the clause!
  const confirmOnlyClause = accept
    ? isVal
      ? rng.pick([
          `Yes, put that revision through on ${targetCity}`,
          `Correct, record that adjustment on ${targetCity}`,
          `Right, accept the proposed stay on ${targetCity}`,
          `Yeah, save that updated figure on ${targetCity}`,
          `Yes, commit that change on ${targetCity}`
        ])
      : rng.pick([
          `Yes, apply that for ${targetCity}`,
          `Yeah, update ${targetCity} to that`,
          `Right, go ahead with ${targetCity}`,
          `Correct, change ${targetCity} to that`,
          `Yes, make that update for ${targetCity}`,
          `Right, apply that change to ${targetCity}`
        ])
    : isVal
      ? rng.pick([
          `No, preserve the initial stay on ${targetCity}`,
          `Nope, discard that revision on ${targetCity}`,
          `No, hold onto the earlier count on ${targetCity}`,
          `Nope, cancel that adjustment on ${targetCity}`,
          `No, let ${targetCity} remain untouched`
        ])
      : rng.pick([
          `No, keep ${targetCity} as it was`,
          `Nope, leave ${targetCity} unchanged`,
          `No, keep my earlier figure for ${targetCity}`,
          `Nope, drop that update for ${targetCity}`,
          `No, leave the original stay for ${targetCity}`,
          `No, keep ${targetCity} at what I first told you`
        ])

  const recallAsk = isVal
    ? rng.pick([
        `What duration do you have recorded for ${targetCity} now?`,
        `How many ${u} are logged for ${targetCity} at this point?`,
        `Which stay length is stored for ${targetCity} currently?`,
        `What count of ${u} is on file for ${targetCity} now?`,
        `Could you check the stay recorded for ${targetCity} now?`
      ])
    : rng.pick([
        `How long did I stay in ${targetCity}?`,
        `Remind me how long my stay in ${targetCity} was?`,
        `What stay do you have for ${targetCity} now?`,
        `How many ${u} did I spend in ${targetCity}?`,
        `Tell me how long I stayed in ${targetCity}?`
      ])

  const useTwoTurns = Math.floor(strat / 5) % 2 === 0
  if (useTwoTurns) {
    turns.push({
      say: `${confirmOnlyClause}.`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-apply-correction', args: {decision: accept ? 'confirm.accept' : 'confirm.reject', offer: `wm.offer@${targetCity}`}}
      ]
    })
    checks.push({mustInclude: [accept ? 'updated' : 'kept']})

    turns.push({
      say: recallAsk,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.stay', role: targetCity}}
      ]
    })
    checks.push({mustInclude: [targetCity.toLowerCase(), finalProse.toLowerCase()], forbid: [wrongProse.toLowerCase()]})
  } else {
    const tailAsk = recallAsk[0].toLowerCase() + recallAsk.slice(1)
    turns.push({
      say: `${confirmOnlyClause}, and ${tailAsk}`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-apply-correction', args: {decision: accept ? 'confirm.accept' : 'confirm.reject', offer: `wm.offer@${targetCity}`}},
        {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.stay', role: targetCity}}
      ]
    })
    checks.push({mustInclude: [targetCity.toLowerCase(), finalProse.toLowerCase()], forbid: [wrongProse.toLowerCase()]})
  }

  return {
    conv: {
      id: `vcore1-repl-${String(idNum).padStart(4, '0')}`,
      family: 'single_and_dual_replace_offer',
      domain: tripleOffer ? 'triple_stay_replace' : dualOffer ? 'dual_stay_replace' : 'single_stay_replace',
      confirmed: accept,
      turns
    },
    groundTruth: {checks, expectedFacts}
  }
}

// Family 6: Gender-Matched Third-Party People & Schedules (zero "aunt Ruben", zero "trained as"!)
function buildPersonAndScheduleConversation(rng, idNum, {isVal = false} = {}) {
  const kin = KINSHIP_SPECS[idNum % KINSHIP_SPECS.length]
  const fPool = isVal ? VAL_FEMALE_NAMES : TRAIN_FEMALE_NAMES
  const mPool = isVal ? VAL_MALE_NAMES : TRAIN_MALE_NAMES
  const name =
    kin.gender === 'F'
      ? rng.pick(fPool)
      : kin.gender === 'M'
        ? rng.pick(mPool)
        : rng.next() < 0.5
          ? rng.pick(fPool)
          : rng.pick(mPool)

  const mode = idNum % 3
  const turns = []
  const checks = []
  const expectedFacts = new Map()

  if (mode === 0) {
    const [job1, job2] = rng.pickDistinctPair(OCCUPATIONS)
    turns.push({
      say: isVal
        ? `My ${kin.rel} ${name} works full-time as a ${job1}.`
        : rng.pick([
            `My ${kin.rel} ${name} is a ${job1}.`,
            `My ${kin.rel} ${name} works as a ${job1}.`,
            `Our ${kin.rel} ${name} earns a living as a ${job1}.`,
            `These days my ${kin.rel} ${name} practices as a ${job1}.`
          ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: job1, role: name}}]
    })
    checks.push({})

    // Ask unstated age at Turn 2 on half of them so abstention happens early too!
    if (idNum % 2 === 0) {
      turns.push({
        say: isVal ? `Do you know how old ${name} is?` : `How old is ${name}?`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.age', role: name}}]
      })
      checks.push({expectAbstain: true, mustInclude: ["haven't told me"]})
    }

    turns.push({
      say: isVal ? `What occupation does ${name} hold?` : `What is ${name}'s job?`,
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: name}}]
    })
    checks.push({mustInclude: [job1]})

    turns.push({
      say: isVal ? `Update that: ${name} is a ${job2} now.` : `Actually ${name} changed careers to ${job2}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: job2, role: name}}]
    })
    checks.push({})
    expectedFacts.set(`work|${name.toLowerCase()}`, job2)

    turns.push({
      say: isVal ? `Which profession is ${name} in now?` : `What is ${name}'s job now?`,
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: name}}]
    })
    checks.push({mustInclude: [job2], forbid: [job1]})
  } else if (mode === 1) {
    const places = isVal ? VAL_PLACES : TRAIN_PLACES
    const [c1, c2] = rng.pickDistinctPair(places)
    const hob = rng.pick(HOBBIES)
    turns.push({
      say: isVal
        ? `Our ${kin.rel} ${name} resides in ${c1} and enjoys ${hob}.`
        : `My ${kin.rel} ${name} lives in ${c1} and practices ${hob}.`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: c1, role: name}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: hob, role: name}}
      ]
    })
    checks.push({})

    turns.push({
      say: isVal ? `Where does ${name} reside?` : `Which city does ${name} live in?`,
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.city', role: name}}]
    })
    checks.push({mustInclude: [c1.toLowerCase()]})

    turns.push({
      say: isVal ? `Actually ${name} moved to ${c2} last month.` : `Wait, ${name} relocated to ${c2}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: c2, role: name}}]
    })
    checks.push({})
    expectedFacts.set(`city|${name.toLowerCase()}`, c2)
    expectedFacts.set(`hobby|${name.toLowerCase()}`, hob)

    turns.push({
      say: isVal ? `Which city is ${name} based in now?` : `Where does ${name} live now?`,
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.city', role: name}}]
    })
    checks.push({mustInclude: [c2.toLowerCase()], forbid: [c1.toLowerCase()]})
  } else {
    const [itemA, itemB] = rng.pickDistinctPair(SCHEDULE_ITEMS)
    const [tA1, tA2] = rng.pickDistinctPair(itemA.times)
    const tB = rng.pick(itemB.times)
    const sA = itemA.prep === 'at' ? `${itemA.noun} ${itemA.verb} at ${tA1}.` : `${itemA.noun} is on ${tA1}.`
    const sB = itemB.prep === 'at' ? `${itemB.noun} ${itemB.verb} at ${tB}.` : `${itemB.noun} is on ${tB}.`
    const uA = itemA.prep === 'at'
      ? `Actually ${itemA.noun.toLowerCase()} moved to ${tA2}.`
      : `Actually ${itemA.noun.toLowerCase()} was rescheduled to ${tA2}.`

    turns.push({
      say: sA,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: tA1, role: itemA.role}}]
    })
    checks.push({})
    turns.push({
      say: sB,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: tB, role: itemB.role}}]
    })
    checks.push({})
    turns.push({
      say: itemA.q,
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.schedule', role: itemA.role}}]
    })
    checks.push({mustInclude: [tA1.toLowerCase()]})
    turns.push({
      say: uA,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: tA2, role: itemA.role}}]
    })
    checks.push({})
    turns.push({
      say: itemA.q2,
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.schedule', role: itemA.role}}]
    })
    checks.push({mustInclude: [tA2.toLowerCase()], forbid: [tA1.toLowerCase()]})

    expectedFacts.set(`schedule|${itemA.role.toLowerCase()}`, tA2)
    expectedFacts.set(`schedule|${itemB.role.toLowerCase()}`, tB)
  }

  return {
    conv: {
      id: `vcore1-personsched-${String(idNum).padStart(4, '0')}`,
      family: 'third_party_people_and_schedules',
      domain: mode === 2 ? 'schedule' : `kin_${kin.rel}`,
      turns
    },
    groundTruth: {checks, expectedFacts}
  }
}

// Family 7: Mixed-Unit Session & Direct `reason-calc` Conversions (including `time_add` & `time_diff`)
function buildUnitConversionAndCalcConversation(rng, idNum, {isVal = false} = {}) {
  const spec = MIXED_UNIT_SPECS[idNum % MIXED_UNIT_SPECS.length]
  const vBig = rng.int(spec.bigRange[0], spec.bigRange[1])
  let vSmall = spec.smallRange[0] + rng.int(0, Math.floor((spec.smallRange[1] - spec.smallRange[0]) / spec.step)) * spec.step
  while (vBig * spec.mult === vSmall) vSmall += spec.step
  const bigUnit = vBig === 1 ? spec.uBig.replace(/s$/, '') : spec.uBig
  const bigSpan = `${vBig} ${bigUnit}`
  const smallSpan = `${vSmall} ${spec.uSmall}`

  if (idNum % 2 === 0) {
    const [labA, labB] = rng.pickDistinctPair(spec.labels)
    const comp = rng.next() < 0.6 ? spec.compUp : spec.compDown
    const aCanon = vBig * spec.mult
    const bCanon = vSmall
    const win = (comp === spec.compUp ? aCanon > bCanon : aCanon < bCanon) ? labA : labB
    const lose = win === labA ? labB : labA

    const turns = []
    const checks = []
    const expectedFacts = new Map()

    // Add a stay pair alongside the mixed-unit pair on 2/3 of cases so `@wm.c2` is exercised on mixed units too!
    if (idNum % 3 !== 0) {
      const st = pickPlausibleStayPair(rng, isVal)
      turns.push({
        say: st.say,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: st.valASpan, role: st.placeA, unit: st.unitA}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: st.valBSpan, role: st.placeB, unit: st.unitA}}
        ]
      })
      checks.push({})
      expectedFacts.set(`stay|${st.placeA.toLowerCase()}`, st.nA)
      expectedFacts.set(`stay|${st.placeB.toLowerCase()}`, st.nB)
    }

    turns.push({
      say: isVal
        ? `When we measured both, ${labA} came to ${bigSpan} and ${labB} came to ${smallSpan}.`
        : `In my log, ${labA} measures ${bigSpan} and ${labB} measures ${smallSpan}.`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${spec.field}`, value: bigSpan, role: labA, unit: bigUnit}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${spec.field}`, value: smallSpan, role: labB, unit: spec.uSmall}}
      ]
    })
    checks.push({})
    expectedFacts.set(`${spec.field}|${labA.toLowerCase()}`, vBig)
    expectedFacts.set(`${spec.field}|${labB.toLowerCase()}`, vSmall)

    turns.push({
      say: isVal
        ? `Between ${labA} and ${labB}, which one is ${comp} once converted?`
        : `Comparing ${labA} and ${labB}, which one measured ${comp}?`,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.explain', verdict: `wm.c@${labA}|${labB}`}}]
    })
    checks.push({mustStartWith: win.toLowerCase(), mustInclude: [win.toLowerCase()]})

    return {
      conv: {
        id: `vcore1-unit-${String(idNum).padStart(4, '0')}`,
        family: 'unit_conversion_and_calc',
        domain: `${spec.scale}_session`,
        turns
      },
      groundTruth: {checks, expectedFacts}
    }
  }

  // Direct `tool.reason-calc` (`add`, `compare`, or `time_add`)
  const useAdd = idNum % 4 === 1
  const expectedSum = vBig * spec.mult + vSmall
  const say = useAdd
    ? isVal
      ? `If you add ${bigSpan} and ${smallSpan} together, what is the combined total?`
      : rng.pick([
          `What do ${bigSpan} plus ${smallSpan} add up to?`,
          `Combine ${bigSpan} with ${smallSpan}: what is the sum?`,
          `Add ${bigSpan} to ${smallSpan}.`
        ])
    : isVal
      ? `Convert and compare ${bigSpan} against ${smallSpan}: which quantity is greater?`
      : rng.pick([
          `Compare ${bigSpan} against ${smallSpan}: which quantity is greater?`,
          `Between ${bigSpan} and ${smallSpan}, which measurement is larger?`,
          `Check ${bigSpan} versus ${smallSpan}: which amount is more?`
        ])

  const gtNum = useAdd ? String(expectedSum) : String(Math.abs(vBig * spec.mult - vSmall))
  return {
    conv: {
      id: `vcore1-unit-${String(idNum).padStart(4, '0')}`,
      family: 'unit_conversion_and_calc',
      domain: `${spec.scale}_calc`,
      turns: [
        {
          say,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-calc', args: {op: useAdd ? 'calcop.add' : 'calcop.compare', a: bigSpan, b: smallSpan}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
          ]
        }
      ]
    },
    groundTruth: {checks: [{mustInclude: [useAdd ? gtNum : spec.uSmall.replace(/s$/, '')]}], expectedFacts: new Map()}
  }
}

// Family 8: All 8 / 8 Incompatible Physical Dimension Refusals + Unobserved Private Property Abstentions
function buildIncompatibleAndAbstainConversation(rng, idNum, {isVal = false, specIndex = null} = {}) {
  if (idNum % 2 === 0) {
    // Deterministically cycle through ALL 8 incompatible physical-dimension pairs (`0 .. 7`)!
    const spec = INCOMPATIBLE_SPECS[(specIndex ?? Math.floor(idNum / 2)) % INCOMPATIBLE_SPECS.length]
    const rA = isVal ? spec.valRoleA : spec.roleA
    const rB = isVal ? spec.valRoleB : spec.roleB
    const nA = rng.int(2, 24)
    const nB = rng.int(3, 28)
    const spanA = `${nA} ${spec.unitA}`
    const spanB = `${nB} ${spec.unitB}`

    const turns = []
    const checks = []
    const expectedFacts = new Map()

    // On 2/3 of them, also add a regular 2-item group earlier so `@wm.n*` has multiple candidates & unique Turn-0!
    if ((specIndex ?? idNum) % 3 !== 0) {
      const st = pickPlausibleStayPair(rng, isVal)
      turns.push({
        say: st.say,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: st.valASpan, role: st.placeA, unit: st.unitA}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: st.valBSpan, role: st.placeB, unit: st.unitA}}
        ]
      })
      checks.push({})
      expectedFacts.set(`stay|${st.placeA.toLowerCase()}`, st.nA)
      expectedFacts.set(`stay|${st.placeB.toLowerCase()}`, st.nB)
    }

    const openSay = isVal
      ? `In my notebook, ${rA} ${spec.verbA} ${spanA} and ${rB} ${spec.verbB} ${spanB}.`
      : rng.pick([
          `${cap(rA)} ${spec.verbA} ${spanA} and ${rB} ${spec.verbB} ${spanB}.`,
          `Today ${rA} ${spec.verbA} ${spanA} while ${rB} ${spec.verbB} ${spanB}.`,
          `On my sheet, ${rA} ${spec.verbA} ${spanA} and ${rB} ${spec.verbB} ${spanB}.`,
          `Right now ${rA} ${spec.verbA} ${spanA} whereas ${rB} ${spec.verbB} ${spanB}.`
        ])
    const askSay = isVal
      ? `Between ${rA} and ${rB}, which one is ${spec.comp}?`
      : rng.pick([
          `Comparing ${rA} and ${rB}, which is ${spec.comp}?`,
          `Between ${rA} and ${rB}, which came out ${spec.comp}?`,
          `Can you tell which is ${spec.comp}, ${rA} or ${rB}?`
        ])

    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${spec.fieldA}`, value: spanA, role: rA, unit: spec.unitA}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${spec.fieldB}`, value: spanB, role: rB, unit: spec.unitB}}
      ]
    })
    checks.push({})
    expectedFacts.set(`${spec.fieldA}|${rA.toLowerCase()}`, nA)
    expectedFacts.set(`${spec.fieldB}|${rB.toLowerCase()}`, nB)

    turns.push({
      say: askSay,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.n@${rA}|${rB}`}}]
    })
    checks.push({expectAbstain: true, mustInclude: ['incompatible']})

    return {
      conv: {
        id: `vcore1-incompat-${String(idNum).padStart(4, '0')}`,
        family: 'incompatible_units_and_unobserved_abstention',
        domain: spec.key,
        turns
      },
      groundTruth: {checks, expectedFacts}
    }
  }

  // Unobserved private-object abstention at Turn 1 or Turn 2 (`act.no-answer`)
  const objects = isVal
    ? ['my hallway satchel', 'our pantry cupboard', 'that brass cookie tin', 'my winter parka pocket', 'the locked desk box', 'my weekend duffel']
    : [
        'my left coat pocket', 'our hallway drawer', 'my closed backpack', 'that wooden lunchbox',
        'my desk notebook', 'the upstairs wardrobe', 'my canvas pouch', 'our garden toolchest',
        'my leather briefcase', 'our attic trunk', 'my gym locker', 'that closed sewing box',
        'my raincoat pocket', 'our cellar crate', 'my violin case', 'that latched glovebox'
      ]
  const obj = rng.pick(objects)
  const ask = isVal
    ? rng.pick([
        `How many brass keys are sitting inside ${obj} right now?`,
        `What exact serial code is stamped inside ${obj}?`,
        `Which receipt is folded at the bottom of ${obj}?`,
        `How many mints remain inside ${obj} this afternoon?`,
        `What secret note did I tuck into ${obj} yesterday?`
      ])
    : rng.pick([
        `How many coins are sitting inside ${obj} right now?`,
        `What exact colour sticker is pasted inside ${obj}?`,
        `How many paperclips did I leave in ${obj} yesterday?`,
        `Which postcard is hidden at the bottom of ${obj}?`,
        `How many buttons are stored inside ${obj}?`,
        `Which bookmark did I slip into ${obj} last night?`
      ])

  if (idNum % 4 === 1) {
    return {
      conv: {
        id: `vcore1-abstain-${String(idNum).padStart(4, '0')}`,
        family: 'incompatible_units_and_unobserved_abstention',
        domain: 'private_unobserved_turn1',
        turns: [{say: ask, drawn: 'nothing', act: 'no-answer', topic: 'other', tone: 'neutral', move: 'none', kind: 'none'}]
      },
      groundTruth: {checks: [{expectAbstain: true}], expectedFacts: new Map()}
    }
  }

  const city = rng.pick(isVal ? VAL_PLACES : TRAIN_PLACES)
  return {
    conv: {
      id: `vcore1-abstain-${String(idNum).padStart(4, '0')}`,
      family: 'incompatible_units_and_unobserved_abstention',
      domain: 'private_unobserved_turn2',
      turns: [
        {
          say: isVal ? `These days I live in ${city}.` : `My home city is ${city}.`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: city}}]
        },
        {say: ask, drawn: 'nothing', act: 'no-answer', topic: 'other', tone: 'neutral', move: 'none', kind: 'none'}
      ]
    },
    groundTruth: {
      checks: [{}, {expectAbstain: true}],
      expectedFacts: new Map([['city|', city.toLowerCase()]])
    }
  }
}

const EXPLICIT_REPLY_ORIGINS = new Set([
  'tool.reason-render',
  'tool.knowledge-get',
  'tool.session-offer-correction',
  'tool.session-recall',
  'tool.dialog-say'
])

// Stamp concrete `@wm.*` wire IDs (`wm.c2`, `wm.n2`, `wm.offer1`, ...) resolved during `replayConversation`
// directly into `conv.turns` AND verify 100% independent ground-truth reply & final `sessionState` match!
function stampConcreteWmHandlesAndVerify(conv, rep, groundTruth, config) {
  // Group `rep.steps` by `turnIndex`
  const stepsByTurn = new Map()
  for (const step of rep.steps) {
    if (!stepsByTurn.has(step.turnIndex)) stepsByTurn.set(step.turnIndex, [])
    stepsByTurn.get(step.turnIndex).push(step)
  }

  for (let ti = 0; ti < conv.turns.length; ti++) {
    const turn = conv.turns[ti]
    const tSteps = stepsByTurn.get(ti) ?? []
    const check = groundTruth.checks[ti] ?? {}

    // 1. Assert zero rejected outcomes & zero duplicate conclusions/nothings
    const explicitReplies = []
    const receiptReplies = []
    for (const st of tSteps) {
      for (const o of st.outcomes ?? []) {
        if (o.status === 'rejected') {
          return {ok: false, reason: `rejected-outcome-turn-${ti}`}
        }
        if (o.reply) {
          if (EXPLICIT_REPLY_ORIGINS.has(o.origin)) explicitReplies.push(o.reply)
          else receiptReplies.push(o.reply)
        }
      }
      if (check.assertZeroWmNothings) {
        const clsNothing = config.classes.indexOf('wm.nothing')
        const nConst = config.constants
        const hasNothingCell = st.packed.cells.some(
          (c, ci) => !c.gone && st.types[nConst + ci] === clsNothing
        )
        if (hasNothingCell) {
          return {ok: false, reason: `public-kb-turn-emitted-wm-nothing-at-turn-${ti}`}
        }
      }

      // Astra §2 verification:
      // (a) When >= 2 `wm.offer*` cells are active in this step and `session-apply-correction` is predicted,
      //     the current part's words MUST explicitly contain the target city/role (never orphan "Yes." / "No."!).
      // (b) When `confirm.reject` is predicted, `turn.say` must NEVER contain positive-apply wording ("apply that", "put that revision through").
      const clsOffer = config.classes.indexOf('wm.offer')
      const nConst = config.constants
      const offerCellCount = st.packed.cells.filter(
        (c, ci) => !c.gone && st.types[nConst + ci] === clsOffer
      ).length
      for (const dec of st.decisions) {
        if (dec.call?.type === 'tool.session-apply-correction') {
          if (dec.call.args?.decision === 'confirm.reject') {
            if (/\b(?:apply that|put that revision through|accept the proposed|commit that change)\b/i.test(turn.say)) {
              return {ok: false, reason: `reject-polarity-contradiction-turn-${ti}:${turn.say}`}
            }
          }
          if (offerCellCount >= 2) {
            const rawOfferSel = (turn.calls ?? []).find(c => c.type === 'tool.session-apply-correction')?.args?.offer ?? ''
            const targetHint = rawOfferSel.includes('@') ? rawOfferSel.split('@')[1].toLowerCase() : ''
            const stepWordsLow = (st.words ?? []).map(w => String(w).toLowerCase())
            if (targetHint && !stepWordsLow.some(w => w.includes(targetHint))) {
              return {ok: false, reason: `multi-offer-part-missing-target-entity:${targetHint}:words=${stepWordsLow.join(' ')}`}
            }
          }
        }
      }
    }

    const chosenReplies = explicitReplies.length ? explicitReplies : receiptReplies
    const joinedReply = chosenReplies.join(' ').trim().toLowerCase()
    const stripLeadArt = s => String(s ?? '').toLowerCase().replace(/^(?:the|a|an)\s+/u, '').trim()
    if (
      check.mustStartWith &&
      !joinedReply.startsWith(String(check.mustStartWith).toLowerCase()) &&
      !joinedReply.startsWith(stripLeadArt(check.mustStartWith))
    ) {
      return {ok: false, reason: `ground-truth-prefix-mismatch-turn-${ti}:wanted="${check.mustStartWith}",got="${joinedReply}"`}
    }
    for (const reqSub of check.mustInclude ?? []) {
      const lowReq = String(reqSub).toLowerCase()
      const artFreeReq = stripLeadArt(reqSub)
      if (!joinedReply.includes(lowReq) && (!artFreeReq || !joinedReply.includes(artFreeReq))) {
        return {ok: false, reason: `ground-truth-reply-mismatch-turn-${ti}:wanted="${reqSub}",got="${joinedReply}"`}
      }
    }
    for (const badSub of check.forbid ?? []) {
      const lowBad = String(badSub).toLowerCase()
      const artFreeBad = stripLeadArt(badSub)
      if (joinedReply.includes(lowBad) || (artFreeBad && artFreeBad.length >= 3 && joinedReply.includes(artFreeBad))) {
        return {ok: false, reason: `ground-truth-forbidden-hit-turn-${ti}:forbid="${badSub}",got="${joinedReply}"`}
      }
    }

    // 2. Replace any `wm.*@...` semantic selector in `turn.calls` with the exact concrete `wm.c2` / `wm.n2` / `wm.offer2` wire ID!
    if (Array.isArray(turn.calls)) {
      const boundCallsFlat = tSteps.flatMap(s => s.decisions.map(d => d.call).filter(Boolean))
      let cursor = 0
      for (const rawCall of turn.calls) {
        while (cursor < boundCallsFlat.length && boundCallsFlat[cursor].type !== rawCall.type) cursor++
        const bound = boundCallsFlat[cursor++]
        if (!bound) continue
        for (const [k, v] of Object.entries(rawCall.args ?? {})) {
          if (typeof v === 'string' && v.startsWith('wm.') && v.includes('@')) {
            rawCall.args[k] = bound.args[k]
          }
        }
      }
    }
  }

  // 3. Verify final `sessionState` facts against independently computed `expectedFacts`!
  const finalMap = activeSessionFacts(rep.finalState)
  for (const [slotKey, expVal] of groundTruth.expectedFacts.entries()) {
    const [field, role] = slotKey.split('|')
    const cleanR = String(role ?? '').replace(/^(?:the|a|an)\s+/iu, '').trim()
    const actual = finalMap.get(`user|${field}|${role}`) ?? finalMap.get(`user|${field}|${cleanR}`)
    if (!actual) {
      return {ok: false, reason: `missing-final-fact:${slotKey}`}
    }
    if (typeof expVal === 'number') {
      if (actual.numValue !== expVal) {
        return {ok: false, reason: `wrong-final-num:${slotKey}:expected=${expVal},got=${actual.numValue}`}
      }
    } else if (!String(actual.value).toLowerCase().includes(String(expVal).toLowerCase())) {
      return {ok: false, reason: `wrong-final-val:${slotKey}:expected=${expVal},got=${actual.value}`}
    }
  }

  return {ok: true}
}

function countWmPositions(conversations) {
  const counts = {pos1: 0, pos2: 0, pos3Plus: 0, total: 0}
  const abstainByTurn = {}
  for (const c of conversations) {
    for (const [ti, t] of (c.turns ?? []).entries()) {
      if (t.act === 'no-answer') abstainByTurn[ti + 1] = (abstainByTurn[ti + 1] ?? 0) + 1
      for (const call of t.calls ?? []) {
        for (const val of Object.values(call.args ?? {})) {
          if (typeof val !== 'string') continue
          const m = val.match(/^wm\.(?:c|n|offer|f|d)(\d+)$/)
          if (m) {
            const idx = Number(m[1])
            counts.total++
            if (idx === 1) counts.pos1++
            else if (idx === 2) counts.pos2++
            else counts.pos3Plus++
            if (val.startsWith('wm.n')) abstainByTurn[ti + 1] = (abstainByTurn[ti + 1] ?? 0) + 1
          }
        }
      }
    }
  }
  const pos1Share = counts.total ? Number((counts.pos1 / counts.total).toFixed(4)) : 0
  const item2PlusShare = counts.total ? Number(((counts.pos2 + counts.pos3Plus) / counts.total).toFixed(4)) : 0
  return {...counts, pos1Share, item2PlusShare, abstainByTurn}
}

async function generateVerifiedSplit({specs, isVal, forbiddenIndex, config, reader, kb, helper}) {
  const out = []
  const seenTurn0 = new Set()
  let leakDrops = 0
  let replayDrops = 0
  let gtDrops = 0

  for (const [gIdx, group] of specs.entries()) {
    let accepted = 0
    let attempts = 0
    let slotAttempts = 0
    let lastReason = null
    while (accepted < group.count) {
      attempts++
      slotAttempts++
      if (slotAttempts > 200) {
        throw Error(
          `Exceeded generation attempts in ${isVal ? 'VAL' : 'TRAIN'} group ${gIdx} after ${accepted}/${group.count} (last=${JSON.stringify(lastReason)})`
        )
      }
      const {conv, groundTruth} = group.make(attempts, accepted)
      conv.id = `${isVal ? 'vcore1val' : 'vcore1'}-${group.tag}-${String(accepted + 1).padStart(4, '0')}`
      const t0Key = normTokens(conv.turns[0]?.say).join(' ')
      if (!isVal && seenTurn0.has(t0Key)) continue
      if (isVal && !group.allowPairedTurn0 && seenTurn0.has(t0Key)) continue

      if (!isCleanAndPlausibleConversation(conv, forbiddenIndex)) {
        leakDrops++
        continue
      }

      const rep1 = await replayConversation(conv, {config, reader, kb, featureHelper: helper})
      if (!rep1.ok) {
        replayDrops++
        lastReason = rep1.droppedReasons
        continue
      }

      const stamped = stampConcreteWmHandlesAndVerify(conv, rep1, groundTruth, config)
      if (!stamped.ok) {
        gtDrops++
        lastReason = stamped.reason
        continue
      }

      // Re-replay concrete stamped JSON to verify 100% standalone replay without any `@` selectors!
      const rep2 = await replayConversation(conv, {config, reader, kb, featureHelper: helper})
      if (!rep2.ok) {
        replayDrops++
        lastReason = rep2.droppedReasons
        continue
      }

      seenTurn0.add(t0Key)
      out.push(conv)
      accepted++
      slotAttempts = 0
    }
  }
  return {conversations: out, leakDrops, replayDrops, gtDrops}
}

async function main() {
  const rngTrain = createRng(20261231)
  const rngVal = createRng(20270109)
  const forbiddenIndex = buildForbiddenIndex()

  const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
  const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  const csPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
  const catalogDir = join(DATASET_ROOT, 'worlds/common/catalog')

  assert(existsSync(chunkerPath), `Real syntacticChunker required at ${chunkerPath}`)
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {
    wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null
  })
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = openNodeCatalog(catalogDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const helper = createEpisodeFeatureExtractor(config)

  // 1. Generate Validation Split (`400` scenario- & wording-isolated conversations) FIRST,
  //    then register ALL its utterances and 5-grams into `forbiddenIndex` BEFORE generating `train.jsonl`!
  const valSpecs = [
    {tag: 'multi', count: 126, make: (att, acc) => buildMultiCandidateStayAndQtyConversation(rngVal, att, {isVal: true, acceptOffer: acc % 2 === 0})},
    {tag: 'stay', count: 24, allowPairedTurn0: false, make: (att, acc) => buildSinglePairStaySwapConversation(rngVal, att, {isVal: true, acceptOffer: acc % 2 === 0})},
    {tag: 'compform', count: 60, make: att => buildComparativeFormsAndAbcConversation(rngVal, att, {isVal: true})},
    {tag: 'mixedkb', count: 50, make: att => buildMixedToldPublicKbToldConversation(rngVal, att, {isVal: true})},
    {tag: 'repl', count: 40, make: (att, acc) => buildReplaceOfferConversation(rngVal, att, {isVal: true, slotIdx: acc})},
    {tag: 'personsched', count: 40, make: att => buildPersonAndScheduleConversation(rngVal, att, {isVal: true})},
    {tag: 'unit', count: 36, make: att => buildUnitConversionAndCalcConversation(rngVal, att, {isVal: true})},
    {tag: 'incompat', count: 24, make: (att, acc) => buildIncompatibleAndAbstainConversation(rngVal, acc % 2 === 0 ? att * 2 : att * 2 + 1, {isVal: true, specIndex: Math.floor(acc / 2)})}
  ]

  const valRes = await generateVerifiedSplit({
    specs: valSpecs,
    isVal: true,
    forbiddenIndex,
    config,
    reader,
    kb,
    helper
  })

  // Index 100% of `val.jsonl` utterances and 5-grams into `forbiddenIndex` so `train.jsonl` has ZERO 5-gram overlap!
  const val5Grams = new Set()
  for (const c of valRes.conversations) {
    for (const t of c.turns) {
      forbiddenIndex.addSentence(t.say)
      for (const g of fiveGramsOf(t.say)) val5Grams.add(g)
    }
  }

  // 2. Generate Training Split (`2,600` conversations) with 0 5-gram overlap with `val.jsonl`, benchmarks, or PROPOSAL §4!
  const trainSpecs = [
    {tag: 'multi', count: 900, make: (att, acc) => buildMultiCandidateStayAndQtyConversation(rngTrain, att, {isVal: false, acceptOffer: acc % 2 === 0})},
    {tag: 'stay', count: 100, make: (att, acc) => buildSinglePairStaySwapConversation(rngTrain, att, {isVal: false, acceptOffer: acc % 2 === 0})},
    {tag: 'compform', count: 350, make: att => buildComparativeFormsAndAbcConversation(rngTrain, att, {isVal: false})},
    {tag: 'mixedkb', count: 300, make: att => buildMixedToldPublicKbToldConversation(rngTrain, att, {isVal: false})},
    {tag: 'repl', count: 250, make: (att, acc) => buildReplaceOfferConversation(rngTrain, att, {isVal: false, slotIdx: acc})},
    {tag: 'personsched', count: 300, make: att => buildPersonAndScheduleConversation(rngTrain, att, {isVal: false})},
    {tag: 'unit', count: 240, make: att => buildUnitConversionAndCalcConversation(rngTrain, att, {isVal: false})},
    {tag: 'incompat', count: 160, make: (att, acc) => buildIncompatibleAndAbstainConversation(rngTrain, acc % 2 === 0 ? att * 2 : att * 2 + 1, {isVal: false, specIndex: Math.floor(acc / 2)})}
  ]

  const trainRes = await generateVerifiedSplit({
    specs: trainSpecs,
    isVal: false,
    forbiddenIndex,
    config,
    reader,
    kb,
    helper
  })

  catalog.close()

  assert.equal(trainRes.conversations.length, 2600)
  assert.equal(valRes.conversations.length, 400)

  // Verify 0 5-gram overlap between `train.jsonl` and `val.jsonl`
  let trainVal5GramOverlaps = 0
  for (const c of trainRes.conversations) {
    for (const t of c.turns) {
      for (const g of fiveGramsOf(t.say)) {
        if (val5Grams.has(g)) trainVal5GramOverlaps++
      }
    }
  }
  assert.equal(trainVal5GramOverlaps, 0, `Expected 0 5-gram overlaps between train and val, got ${trainVal5GramOverlaps}`)

  // Verify all 8 / 8 incompatible physical dimension pairs appear in BOTH train and val!
  for (const spec of INCOMPATIBLE_SPECS) {
    assert(
      trainRes.conversations.some(c => c.domain === spec.key),
      `Missing incompatible pair ${spec.key} in train.jsonl`
    )
    assert(
      valRes.conversations.some(c => c.domain === spec.key),
      `Missing incompatible pair ${spec.key} in val.jsonl`
    )
  }

  // Verify multi-offer parity in `single_and_dual_replace_offer` across BOTH train and val (Astra Review 13 §2)!
  for (const dom of ['single_stay_replace', 'dual_stay_replace', 'triple_stay_replace']) {
    const trCnt = trainRes.conversations.filter(c => c.domain === dom).length
    const vaCnt = valRes.conversations.filter(c => c.domain === dom).length
    assert(trCnt >= 40, `Expected >= 40 ${dom} in train.jsonl, got ${trCnt}`)
    assert(vaCnt >= 8, `Expected >= 8 ${dom} in val.jsonl, got ${vaCnt}`)
  }

  const trainWmStats = countWmPositions(trainRes.conversations)
  const valWmStats = countWmPositions(valRes.conversations)
  assert(
    trainWmStats.pos1Share <= 0.48,
    `Expected train @wm.* position #1 share <= 0.48, got ${trainWmStats.pos1Share} (${JSON.stringify(trainWmStats)})`
  )
  assert(
    valWmStats.pos1Share <= 0.50,
    `Expected val @wm.* position #1 share <= 0.50, got ${valWmStats.pos1Share} (${JSON.stringify(valWmStats)})`
  )

  const trainJsonl = trainRes.conversations.map(c => JSON.stringify(c)).join('\n') + '\n'
  const valJsonl = valRes.conversations.map(c => JSON.stringify(c)).join('\n') + '\n'
  assert(!/\briga\b/i.test(trainJsonl + valJsonl), 'Forbidden token Riga detected!')
  assert(!/\boslo\b/i.test(trainJsonl + valJsonl), 'Forbidden token Oslo detected!')
  assert(!INVENTED_TWO_WORD_NAME_RE.test(trainJsonl + valJsonl), 'Invented two-word Capitalized-Noun+Modifier name detected!')

  const authoredDir = join(BATCH_DIR, 'authored')
  mkdirSync(authoredDir, {recursive: true})
  const trainPath = join(authoredDir, 'train.jsonl')
  const valPath = join(authoredDir, 'val.jsonl')
  writeFileSync(trainPath, trainJsonl, 'utf8')
  writeFileSync(valPath, valJsonl, 'utf8')

  const trainSha = createHash('sha256').update(readFileSync(trainPath)).digest('hex')
  const valSha = createHash('sha256').update(readFileSync(valPath)).digest('hex')

  const manifest = {
    batch: 'vsallm-core-v1',
    writer: 'vsaLLM/training/gen-vsallm-core-v1.mjs (Review #12 + Review #13 Astra §2 multi-offer same-clause & polarity-verified build)',
    files: {
      'authored/train.jsonl': {
        sha256: trainSha,
        rows: trainRes.conversations.length
      },
      'authored/val.jsonl': {
        sha256: valSha,
        rows: valRes.conversations.length
      }
    }
  }
  writeFileSync(join(BATCH_DIR, 'manifest.json'), JSON.stringify(manifest, null, 1) + '\n', 'utf8')

  const trainTurns = trainRes.conversations.reduce((s, c) => s + c.turns.length, 0)
  const valTurns = valRes.conversations.reduce((s, c) => s + c.turns.length, 0)

  const trainReplBreakdown = ['single_stay_replace', 'dual_stay_replace', 'triple_stay_replace']
    .map(d => `${d}=${trainRes.conversations.filter(c => c.domain === d).length}`)
    .join(', ')
  const valReplBreakdown = ['single_stay_replace', 'dual_stay_replace', 'triple_stay_replace']
    .map(d => `${d}=${valRes.conversations.filter(c => c.domain === d).length}`)
    .join(', ')

  const readme = `# \`vsallm-core-v1\`

Oracle-verified & independent-ground-truth-checked multi-turn core reasoning, multi-candidate \`workingMemory\` reference selection, session memory, correction-confirmation, unit-conversion, mixed public-\`knowledgeBase\`, and justified-abstention batch for standalone \`vsaLLM\` (**Run A · Core** and **Run B · Dialogue**, \`vsaLLM/PROPOSAL.md\` §3–§6).

- **Author / Generator:** \`vsaLLM/training/gen-vsallm-core-v1.mjs\` (deterministic seeds \`20261231\` train / \`20270109\` validation), executed and verified **100%** through \`vsaLLM\`'s real 6-step cognitive loop (\`Reading -> Retrieval <-> Deduction -> Decision -> Execution -> Update\`) with \`soplang-nlu\` \`syntacticChunker\` (\`chunker-i8.sc.gz\`), \`knowledgeBase\`, and independent ground-truth reply + final \`sessionState\` verification (\`0\` rejected steps).
- **Splits & Row Counts (see \`manifest.json\`):**
  - \`authored/train.jsonl\`: **\`2,600\` conversations** (\`${trainTurns}\` turns), SHA-256 \`${trainSha}\` (training split).
  - \`authored/val.jsonl\`: **\`400\` conversations** (\`${valTurns}\` turns), SHA-256 \`${valSha}\` (**held-out validation split for choosing candidates** — scenario-isolated entity pools + \`>= 5\` held-out phrasing templates per family, **\`0\`** sliding 5-gram overlaps with \`train.jsonl\`).
- **Multi-Offer Clause-Split & Polarity Repair (Astra Review 13 §2):**
  - Stratified multi-offer parity in \`single_and_dual_replace_offer\`: \`train.jsonl\` (\`${trainReplBreakdown}\`) and \`val.jsonl\` (\`${valReplBreakdown}\`).
  - Whenever \`>= 2\` offers are open simultaneously, the target entity/city is kept **inside the same confirmation/rejection clause** (\`"Yes, apply that for ..."\` / \`"No, keep ... as it was."\`), verified so Part 0 never has to guess an entity appearing only in Part 1, with \`0\` reject-polarity contradictions.
- **Multi-Candidate \`workingMemory\` Balance (Opus Review 12 §1.2 & Astra Review 12 §1):**
  - \`train.jsonl\`: \`pos1 = ${trainWmStats.pos1}\`, \`pos2 = ${trainWmStats.pos2}\`, \`pos3+ = ${trainWmStats.pos3Plus}\` (\`total = ${trainWmStats.total}\` \`@wm.*\` choices; **position #1 share = \`${(trainWmStats.pos1Share * 100).toFixed(1)}%\`**, **item \`>= 2\` share = \`${(trainWmStats.item2PlusShare * 100).toFixed(1)}%\`**).
  - \`val.jsonl\`: \`pos1 = ${valWmStats.pos1}\`, \`pos2 = ${valWmStats.pos2}\`, \`pos3+ = ${valWmStats.pos3Plus}\` (\`total = ${valWmStats.total}\` \`@wm.*\` choices; **position #1 share = \`${(valWmStats.pos1Share * 100).toFixed(1)}%\`**, **item \`>= 2\` share = \`${(valWmStats.item2PlusShare * 100).toFixed(1)}%\`**).
- **Domain Plausibility & Leak Hygiene (Opus Review 12 §1.1, §1.3, §1.4 & Astra Review 12 §2, §3):**
  - Month-scoped stays fit strictly inside a single month (\`<= 21\` days total); kinship relations agree 100% with given-name gender; everyday natural English noun phrases (\`"the black cord"\`, \`"the cedar crate"\`, \`0\` invented two-word Capitalized-Noun+Modifier names); all **\`8 / 8\`** incompatible physical-dimension pairs covered; past lived stays and current occupations keep exact tense/aspect fidelity.
  - Mixed \`told -> public knowledgeBase -> told\` slice verifies **\`0\`** \`@wm.n*\` marks on public KB questions after told quantities.
  - Strictly **\`0\`** mentions of \`Riga\` or \`Oslo\`, **\`0\`** 5-gram overlaps with \`vsaLLM/PROPOSAL.md\` §4, **\`0\`** 5-gram overlaps between \`train.jsonl\` and \`val.jsonl\`, and **\`0\`** \`check-batch.py\` overlaps against \`nlu-demo/benchmarks/webmeet/cases/**\`.
- **Sources of wording:** Original everyday English phrasing authored in \`gen-vsallm-core-v1.mjs\`; zero evaluation cases read or paraphrased.
`
  writeFileSync(join(BATCH_DIR, 'README.md'), readme, 'utf8')

  console.log(
    JSON.stringify(
      {
        batch: 'vsallm-core-v1',
        train: {
          rows: trainRes.conversations.length,
          turns: trainTurns,
          sha256: trainSha,
          wmPositions: trainWmStats,
          dropsDuringGen: {leak: trainRes.leakDrops, replay: trainRes.replayDrops, gt: trainRes.gtDrops}
        },
        val: {
          rows: valRes.conversations.length,
          turns: valTurns,
          sha256: valSha,
          wmPositions: valWmStats,
          dropsDuringGen: {leak: valRes.leakDrops, replay: valRes.replayDrops, gt: valRes.gtDrops}
        },
        trainVal5GramOverlaps
      },
      null,
      2
    )
  )
}

await main()
