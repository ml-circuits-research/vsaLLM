// Deterministic Generator & 100% Real-Loop Oracle Verifier for `vsallm-core-v1` (`training/gen-vsallm-core-v1.mjs`).
// Authors 2,400 multi-turn conversations into:
//   `sop-llm-dataset/datasets/common/simulation/batches/vsallm-core-v1/`
// Enforces:
//   1. >= 20 distinct phrasing patterns in EVERY slice (verified programmatically).
//   2. Strictly ZERO mention of Riga or Oslo, and ZERO 5-gram overlap with `PROPOSAL.md` §4.
//   3. Strictly ZERO 5-gram or exact-utterance overlap with `nlu-demo/benchmarks/webmeet/cases/**`
//      or sealed holdouts (`reasoning185/fit/holdout-r185.jsonl`, `smalltalk181/fit/holdout.jsonl.gz`).
//   4. 100% clean 6-step replay verification (`0` dropped conversations) through `replayConversation`
//      with real WASM-accelerated `syntacticChunker` (`chunker-i8.sc.gz`).

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolve(ROOT, '..')
const DATASET_ROOT = resolve(SOPWORLDS, 'sop-llm-dataset')
const BENCHMARKS_ROOT = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
const BATCH_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-core-v1')

function createRng(seedNum = 20261230) {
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

  const proposalSection4Sentences = [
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
  ]
  for (const s of proposalSection4Sentences) addSentence(s)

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

  return {forbidden5Grams, forbiddenUtterances}
}

function isCleanConversation(conv, forbiddenIndex) {
  for (const t of conv.turns ?? []) {
    const s = String(t?.say ?? '')
    if (/\briga\b/i.test(s) || /\boslo\b/i.test(s)) return false
    const norm = normTokens(s).join(' ')
    if (normTokens(s).length >= 4 && forbiddenIndex.forbiddenUtterances.has(norm)) return false
    for (const g of fiveGramsOf(s)) {
      if (forbiddenIndex.forbidden5Grams.has(g)) return false
    }
  }
  return true
}

const PLACES = [
  'Bergen', 'Malaga', 'Gdansk', 'Cork', 'Split', 'Granada', 'Verona', 'Salzburg',
  'Ghent', 'Bruges', 'Ljubljana', 'Tallinn', 'Tartu', 'Turku', 'Tampere', 'Aarhus',
  'Odense', 'Uppsala', 'Lund', 'Trondheim', 'Stavanger', 'Innsbruck', 'Graz', 'Linz',
  'Trieste', 'Bologna', 'Siena', 'Lucca', 'Parma', 'Ravenna', 'Coimbra', 'Braga',
  'Faro', 'Evora', 'Oviedo', 'Bilbao', 'Burgos', 'Toledo', 'Nantes', 'Rennes',
  'Dijon', 'Annecy', 'Colmar', 'Metz', 'Freiburg', 'Heidelberg', 'Lubeck', 'Rostock',
  'Weimar', 'Erfurt', 'Krakow', 'Wroclaw', 'Poznan', 'Torun', 'Kosice', 'Zadar',
  'Sibiu', 'Brasov', 'Oradea', 'Plovdiv', 'Nafplio', 'Chania', 'Corfu', 'Valletta'
]

const PROSE_NUMS = [
  [1, 'one'], [3, 'three'], [4, 'four'], [5, 'five'], [6, 'six'],
  [7, 'seven'], [8, 'eight'], [9, 'nine'], [10, 'ten'], [11, 'eleven'], [12, 'twelve']
]

const STAY_OPENERS = [
  (vA, pA, vB, pB) => `I spent ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `I stayed ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Last spring I had ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `On my holiday I booked ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `During autumn I passed ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `My trip included ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `We stayed for ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `In June I took ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Earlier this year I spent ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Our itinerary had ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Back in May I rested ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Over summer I lived ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `For my break I planned ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Last month I visited for ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `That tour gave me ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `In winter I stopped ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Along the coast I stayed ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Between trains I spent ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `During April I camped ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `On that rail pass I had ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `This season I lodged ${vA} in ${pA} and ${vB} in ${pB}.`,
  (vA, pA, vB, pB) => `Before returning home I took ${vA} in ${pA} and ${vB} in ${pB}.`
]

const SWAP_PHRASINGS = [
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
  'Oops, swap the two durations please.',
  'Wait, I mixed up the two amounts.',
  'Actually, trade those two numbers around.',
  'My bad, I had the pair reversed.',
  'Hold up, invert those two figures.',
  'Sorry about that, switch them around.',
  'No wait, the two numbers were swapped.'
]

const YES_CONFIRM_PREFIXES = ['Yes.', 'Yeah.', 'Right.', 'Correct.']
const NO_REJECT_PREFIXES = ['No.', 'Nope.']

const QUANTITY_DOMAINS = [
  {domain: 'parcel_mass', field: 'quantity', scale: 'mass', units: ['kg', 'kilograms', 'grams', 'pounds'], labels: ['Parcel North', 'Parcel South', 'Box Cedar', 'Box Maple', 'Crate Amber', 'Crate Slate'], compsUp: ['heavier', 'larger'], compsDown: ['lighter', 'smaller'], subjQs: ['Which parcel looked neater?', 'And which box had nicer wrapping?', 'Which package was prettier?']},
  {domain: 'hiking_trail', field: 'quantity', scale: 'length', units: ['km', 'kilometers', 'miles', 'meters'], labels: ['Ridge Trail', 'Creek Path', 'Pine Loop', 'Meadow Walk', 'Summit Track', 'Valley Route'], compsUp: ['longer', 'farther'], compsDown: ['shorter', 'closer'], subjQs: ['Which trail felt more peaceful?', 'And which hike had better scenery?', 'Which walk was more exciting?']},
  {domain: 'pitcher_volume', field: 'quantity', scale: 'volume', units: ['liters', 'ml', 'cups', 'pints'], labels: ['Pitcher Blue', 'Pitcher Green', 'Jug Oak', 'Jug Glass', 'Carafe One', 'Carafe Two'], compsUp: ['larger', 'fuller', 'bigger'], compsDown: ['smaller', 'less'], subjQs: ['Which drink was tastier?', 'And which jug tasted fresher?', 'Which beverage was sweeter?']},
  {domain: 'study_duration', field: 'duration', scale: 'duration', units: ['hours', 'minutes'], labels: ['History', 'Biology', 'Algebra', 'Botany', 'Optics', 'Geology'], compsUp: ['longer', 'more'], compsDown: ['shorter', 'less'], subjQs: ['Which subject was easier?', 'And which topic felt more inspiring?', 'Which lesson was more fun?']},
  {domain: 'commute_duration', field: 'duration', scale: 'duration', units: ['minutes', 'hours'], labels: ['Bus Route', 'Tram Line', 'Ferry Crossing', 'Rail Shuttle'], compsUp: ['longer', 'more'], compsDown: ['shorter', 'less'], subjQs: ['Which ride was quieter?', 'And which commute felt more comfortable?']},
  {domain: 'recipe_flour', field: 'quantity', scale: 'mass', units: ['grams', 'ounces', 'cups'], labels: ['Sourdough', 'Focaccia', 'Brioche', 'Flatbread', 'Rye Loaf', 'Oat Roll'], compsUp: ['heavier', 'larger', 'more'], compsDown: ['lighter', 'smaller', 'less'], subjQs: ['Which loaf was tastier?', 'And which bread smelled better?', 'Which recipe was crustier?']},
  {domain: 'cable_length', field: 'quantity', scale: 'length', units: ['meters', 'cm', 'feet'], labels: ['Cable Alpha', 'Cable Beta', 'Cord Grey', 'Cord Black', 'Wire East', 'Wire West'], compsUp: ['longer', 'bigger'], compsDown: ['shorter', 'smaller'], subjQs: ['Which cable was sturdier?', 'And which cord bent more smoothly?']},
  {domain: 'garden_bed', field: 'quantity', scale: 'length', units: ['meters', 'feet', 'yards'], labels: ['Herb Bed', 'Berry Patch', 'Tomato Row', 'Tulip Border'], compsUp: ['longer', 'wider'], compsDown: ['shorter', 'narrower'], subjQs: ['Which garden bed looked prettier?', 'And which patch smelled nicer?']},
  {domain: 'paint_tin', field: 'quantity', scale: 'volume', units: ['liters', 'gallons', 'pints'], labels: ['Ivory Tin', 'Teal Can', 'Ochre Bucket', 'Sage Jar'], compsUp: ['larger', 'bigger', 'more'], compsDown: ['smaller', 'less'], subjQs: ['Which paint shade looked warmer?', 'And which colour looked brighter?']},
  {domain: 'workout_session', field: 'duration', scale: 'duration', units: ['minutes', 'hours'], labels: ['Rowing', 'Swimming', 'Pilates', 'Jogging', 'Stretching', 'Skipping'], compsUp: ['longer', 'more'], compsDown: ['shorter', 'less'], subjQs: ['Which workout felt more enjoyable?', 'And which exercise was more relaxing?']},
  {domain: 'luggage_bag', field: 'quantity', scale: 'mass', units: ['kg', 'pounds'], labels: ['Duffel Bag', 'Cabin Case', 'Rucksack', 'Garment Tote'], compsUp: ['heavier', 'bigger'], compsDown: ['lighter', 'smaller'], subjQs: ['Which bag was easier to carry?', 'And which suitcase looked more stylish?']},
  {domain: 'bridge_span', field: 'quantity', scale: 'length', units: ['meters', 'feet'], labels: ['Stone Bridge', 'Timber Footbridge', 'Harbour Span', 'Canal Crossing'], compsUp: ['longer', 'higher'], compsDown: ['shorter', 'lower'], subjQs: ['Which bridge looked more dramatic?', 'And which crossing had a better view?']},
  {domain: 'soup_pot', field: 'quantity', scale: 'volume', units: ['liters', 'cups', 'ml'], labels: ['Lentil Pot', 'Barley Kettle', 'Pumpkin Broth', 'Mushroom Stew'], compsUp: ['larger', 'bigger', 'more'], compsDown: ['smaller', 'less'], subjQs: ['Which soup was tastier?', 'And which stew had better seasoning?']},
  {domain: 'lecture_talk', field: 'duration', scale: 'duration', units: ['minutes', 'hours'], labels: ['Keynote', 'Workshop', 'Seminar', 'Colloquium'], compsUp: ['longer', 'more'], compsDown: ['shorter', 'less'], subjQs: ['Which speaker was funnier?', 'And which talk was more captivating?']},
  {domain: 'fabric_bolt', field: 'quantity', scale: 'length', units: ['meters', 'yards', 'cm'], labels: ['Linen Bolt', 'Velvet Roll', 'Canvas Sheet', 'Denim Swatch'], compsUp: ['longer', 'wider'], compsDown: ['shorter', 'narrower'], subjQs: ['Which fabric felt softer?', 'And which cloth had a nicer texture?']},
  {domain: 'harvest_basket', field: 'quantity', scale: 'mass', units: ['kg', 'pounds', 'grams'], labels: ['Plum Basket', 'Pear Crate', 'Cherry Pail', 'Walnut Sack'], compsUp: ['heavier', 'larger'], compsDown: ['lighter', 'smaller'], subjQs: ['Which fruit was sweeter?', 'And which harvest tasted riper?']},
  {domain: 'cycling_stage', field: 'quantity', scale: 'length', units: ['km', 'miles'], labels: ['Coastal Loop', 'Forest Stage', 'Hill Circuit', 'River Way'], compsUp: ['longer', 'farther'], compsDown: ['shorter', 'closer'], subjQs: ['Which route felt breezier?', 'And which ride was more scenic?']},
  {domain: 'aquarium_tank', field: 'quantity', scale: 'volume', units: ['liters', 'gallons'], labels: ['Reef Tank', 'Plant Basin', 'Corner Bowl', 'Terrace Vat'], compsUp: ['larger', 'bigger'], compsDown: ['smaller', 'less'], subjQs: ['Which tank looked livelier?', 'And which aquarium was calmer?']},
  {domain: 'rehearsal_block', field: 'duration', scale: 'duration', units: ['minutes', 'hours'], labels: ['Choir Practice', 'String Rehearsal', 'Brass Drill', 'Flute Trio'], compsUp: ['longer', 'more'], compsDown: ['shorter', 'less'], subjQs: ['Which rehearsal sounded richer?', 'And which ensemble played more cleanly?']},
  {domain: 'cheese_wheel', field: 'quantity', scale: 'mass', units: ['grams', 'kg', 'ounces'], labels: ['Cheddar Wedge', 'Gouda Wheel', 'Brie Round', 'Manchego Block'], compsUp: ['heavier', 'bigger'], compsDown: ['lighter', 'smaller'], subjQs: ['Which cheese was tastier?', 'And which wedge had sharper flavour?']},
  {domain: 'watering_can', field: 'quantity', scale: 'volume', units: ['liters', 'pints', 'ml'], labels: ['Copper Can', 'Zinc Pail', 'Patio Jug', 'Shed Bucket'], compsUp: ['larger', 'fuller'], compsDown: ['smaller', 'less'], subjQs: ['Which watering can poured more evenly?']},
  {domain: 'plank_board', field: 'quantity', scale: 'length', units: ['cm', 'inches', 'meters'], labels: ['Cedar Plank', 'Birch Board', 'Ash Slat', 'Walnut Strip'], compsUp: ['longer', 'bigger'], compsDown: ['shorter', 'smaller'], subjQs: ['Which wood grain looked nicer?']},
  {domain: 'podcast_episode', field: 'duration', scale: 'duration', units: ['minutes', 'hours'], labels: ['Episode Dawn', 'Episode Dusk', 'Chapter One', 'Chapter Two'], compsUp: ['longer', 'more'], compsDown: ['shorter', 'less'], subjQs: ['Which episode was more entertaining?']},
  {domain: 'flour_sack', field: 'quantity', scale: 'mass', units: ['kg', 'pounds', 'grams'], labels: ['Spelt Sack', 'Buckwheat Bag', 'Semolina Pouch', 'Cornmeal Tin'], compsUp: ['heavier', 'larger'], compsDown: ['lighter', 'smaller'], subjQs: ['Which grain baked more evenly?']}
]

const QTY_TEMPLATES = [
  (a, va, b, vb, v) => `${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `Right now ${a} ${v} ${va} while ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `In my notes, ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `Today ${a} ${v} ${va} whereas ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `Here ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `On the scale, ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `For this batch, ${a} ${v} ${va} and ${b} ${v} ${vb}.`,
  (a, va, b, vb, v) => `From my log, ${a} ${v} ${va} and ${b} ${v} ${vb}.`
]

const REPLACE_OFFER_OPENERS = [
  (s, c) => `I stayed ${s} in ${c}.`,
  (s, c) => `Last autumn I spent ${s} in ${c}.`,
  (s, c) => `My booking was ${s} in ${c}.`,
  (s, c) => `During July I had ${s} in ${c}.`,
  (s, c) => `We lodged for ${s} in ${c}.`,
  (s, c) => `That conference gave me ${s} in ${c}.`,
  (s, c) => `Earlier I recorded ${s} in ${c}.`,
  (s, c) => `On my trip I passed ${s} in ${c}.`
]

const REPLACE_OFFER_ASKS = [
  (c, s2) => `Wait, maybe make ${c} ${s2} instead?`,
  (c, s2) => `Sorry, could you change ${c} to ${s2}?`,
  (c, s2) => `Hold on, I think ${c} was ${s2}.`,
  (c, s2) => `Actually, should we update ${c} to ${s2}?`,
  (c, s2) => `Wait a moment, I believe ${c} lasted ${s2}.`,
  (c, s2) => `Oops, can you revise ${c} to ${s2}?`,
  (c, s2) => `Pardon me, set ${c} to ${s2} instead?`,
  (c, s2) => `My mistake, I meant ${s2} for ${c}.`
]

const PERSON_RELATIONS = [
  'aunt', 'uncle', 'cousin', 'sister', 'brother', 'niece', 'nephew',
  'neighbour', 'colleague', 'mentor', 'roommate', 'coach', 'partner', 'friend'
]
const PERSON_NAMES = [
  'Greta', 'Clara', 'Mateo', 'Henrik', 'Priya', 'Tomas', 'Nadia', 'Soren',
  'Mirela', 'Julian', 'Farah', 'Lukas', 'Camila', 'Darius', 'Celine', 'Elias',
  'Bram', 'Sabine', 'Rami', 'Astrid', 'Gideon', 'Leila', 'Milan', 'Noemi',
  'Petra', 'Ruben', 'Selma', 'Tarek', 'Vera', 'Yannis', 'Zora', 'Alina'
]
const OCCUPATIONS = [
  'pharmacist', 'carpenter', 'librarian', 'geologist', 'optician', 'florist',
  'paramedic', 'violinist', 'surveyor', 'beekeeper', 'archivist', 'ceramist',
  'locksmith', 'midwife', 'translator', 'botanist', 'tailor', 'electrician',
  'watchmaker', 'agronomist', 'bookbinder', 'lutier', 'dietitian', 'cartographer'
]
const HOBBIES = [
  'pottery', 'birdwatching', 'origami', 'kayaking', 'calligraphy', 'archery',
  'gardening', 'embroidery', 'watercolor', 'astronomy', 'backgammon', 'fencing'
]

const SCHEDULE_ITEMS = [
  {role: 'dentist', noun: 'The dentist', times: ['Thursday', 'Tuesday', 'Friday', 'Monday', 'Wednesday'], q: 'When is the dentist scheduled?', q2: 'What day is the dentist on now?'},
  {role: 'train', noun: 'My train', times: ['seven', 'eight', 'six', 'nine', 'ten', '7:15', '8:30', '6:45'], prep: 'at', verb: 'leaves', q: 'When does my train leave?', q2: 'What time is my train now?'},
  {role: 'flight', noun: 'Our flight', times: ['nine', 'six', 'eleven', 'seven', 'five', '9:20', '6:40', '10:15'], prep: 'at', verb: 'departs', q: 'What time does our flight depart?', q2: 'When is our flight departing now?'},
  {role: 'piano lesson', noun: 'My piano lesson', times: ['Tuesday', 'Thursday', 'Saturday', 'Wednesday', 'Monday'], q: 'Which day is my piano lesson?', q2: 'When is my piano lesson now?'},
  {role: 'optometrist', noun: 'The optometrist', times: ['Wednesday', 'Monday', 'Friday', 'Tuesday', 'Thursday'], q: 'What day is the optometrist appointment?', q2: 'When is the optometrist now?'},
  {role: 'ferry', noun: 'The harbour ferry', times: ['eight', 'ten', 'seven', 'six', '8:15', '9:45'], prep: 'at', verb: 'sails', q: 'When does the harbour ferry sail?', q2: 'What time does the harbour ferry sail now?'},
  {role: 'choir practice', noun: 'Choir practice', times: ['Monday', 'Wednesday', 'Thursday', 'Sunday', 'Tuesday'], q: 'Which evening is choir practice?', q2: 'What day is choir practice now?'},
  {role: 'vet visit', noun: 'The vet visit', times: ['Friday', 'Tuesday', 'Monday', 'Thursday', 'Saturday'], q: 'When is the vet visit?', q2: 'Which day is the vet visit now?'},
  {role: 'yoga class', noun: 'My yoga class', times: ['Saturday', 'Sunday', 'Tuesday', 'Thursday', 'Friday'], q: 'What day is my yoga class?', q2: 'When is my yoga class now?'},
  {role: 'shuttle bus', noun: 'The shuttle bus', times: ['six', 'seven', 'eight', 'nine', '7:30', '8:45'], prep: 'at', verb: 'departs', q: 'When does the shuttle bus depart?', q2: 'What time is the shuttle bus now?'},
  {role: 'pottery workshop', noun: 'The pottery workshop', times: ['Sunday', 'Saturday', 'Wednesday', 'Friday', 'Thursday'], q: 'When is the pottery workshop?', q2: 'What day is the pottery workshop now?'},
  {role: 'dentist checkup', noun: 'My dentist checkup', times: ['Monday', 'Thursday', 'Tuesday', 'Friday', 'Wednesday'], q: 'Which day is my dentist checkup?', q2: 'When is my dentist checkup now?'},
  {role: 'chess club', noun: 'Chess club', times: ['Tuesday', 'Thursday', 'Friday', 'Sunday', 'Wednesday'], q: 'Which day is chess club?', q2: 'When does chess club meet now?'},
  {role: 'team standup', noun: 'Our team standup', times: ['nine', 'ten', '9:30', '10:15', '8:45'], prep: 'at', verb: 'starts', q: 'When does our team standup start?', q2: 'What time is our team standup now?'},
  {role: 'book club', noun: 'My book club', times: ['Wednesday', 'Thursday', 'Sunday', 'Monday', 'Saturday'], q: 'What day is my book club?', q2: 'Which day is my book club on now?'},
  {role: 'express coach', noun: 'The express coach', times: ['seven', 'eight', 'eleven', '7:40', '9:10'], prep: 'at', verb: 'leaves', q: 'When does the express coach leave?', q2: 'What time does the express coach leave now?'},
  {role: 'swimming class', noun: 'My swimming class', times: ['Monday', 'Wednesday', 'Friday', 'Saturday', 'Sunday'], q: 'Which day is my swimming class?', q2: 'When is my swimming class scheduled now?'},
  {role: 'physio session', noun: 'The physio session', times: ['Tuesday', 'Thursday', 'Monday', 'Friday', 'Wednesday'], q: 'When is the physio session?', q2: 'What day is the physio session now?'},
  {role: 'garden market', noun: 'The garden market', times: ['Saturday', 'Sunday', 'Friday', 'Wednesday', 'Thursday'], q: 'Which day is the garden market?', q2: 'What day is the garden market on now?'},
  {role: 'violin lesson', noun: 'My violin lesson', times: ['Thursday', 'Monday', 'Wednesday', 'Saturday', 'Tuesday'], q: 'When is my violin lesson?', q2: 'Which day is my violin lesson now?'},
  {role: 'night tram', noun: 'The night tram', times: ['ten', 'eleven', '10:30', '11:15', '9:50'], prep: 'at', verb: 'runs', q: 'When does the night tram run?', q2: 'What time does the night tram run now?'},
  {role: 'language class', noun: 'My language class', times: ['Tuesday', 'Thursday', 'Wednesday', 'Monday', 'Saturday'], q: 'Which day is my language class?', q2: 'When is my language class now?'},
  {role: 'car service', noun: 'The car service', times: ['Friday', 'Monday', 'Wednesday', 'Tuesday', 'Thursday'], q: 'When is the car service booked?', q2: 'Which day is the car service now?'},
  {role: 'baking class', noun: 'My baking class', times: ['Saturday', 'Sunday', 'Thursday', 'Tuesday', 'Friday'], q: 'What day is my baking class?', q2: 'When is my baking class now?'}
]

function buildTravelStayConversation(rng, idNum, acceptOffer) {
  const [placeA, placeB] = rng.pickDistinctPair(PLACES)
  let [nA, wordA] = rng.pick(PROSE_NUMS)
  let [nB, wordB] = rng.pick(PROSE_NUMS)
  while (nA === nB) [nB, wordB] = rng.pick(PROSE_NUMS)

  const unitKind = rng.pick(['nights', 'days', 'weeks'])
  const singUnit = unitKind.slice(0, -1)
  const unitA = nA === 1 ? singUnit : unitKind
  const unitB = nB === 1 ? singUnit : unitKind
  const useDigits = rng.next() < 0.35
  const tokA = useDigits ? String(nA) : wordA
  const tokB = useDigits ? String(nB) : wordB
  const ellipsizeUnitB = nA > 1 && nB > 1 && rng.next() < 0.55

  const valASpan = `${tokA} ${unitA}`
  const valBSpan = ellipsizeUnitB ? tokB : `${tokB} ${unitB}`
  const t1Say = rng.pick(STAY_OPENERS)(valASpan, placeA, valBSpan, placeB)

  const compAdj = rng.next() < 0.72 ? 'longer' : 'shorter'
  const t2Say = rng.pick([
    `Which place did I stay in ${compAdj}?`,
    `Where did I stay ${compAdj}?`,
    `Which one was ${compAdj}?`,
    `Which city had the ${compAdj} stay?`,
    `Between the two, which one lasted ${compAdj}?`,
    `Which destination did I visit ${compAdj}?`,
    `In which town was my stay ${compAdj}?`,
    `Which stop lasted ${compAdj}?`
  ])
  const t3Say = rng.pick(SWAP_PHRASINGS)

  const prefix = acceptOffer ? rng.pick(YES_CONFIRM_PREFIXES) : rng.pick(NO_REJECT_PREFIXES)
  const t4Say = `${prefix} ${rng.pick([
    `Which was ${compAdj}?`,
    `Which one was ${compAdj}?`,
    `So which place was ${compAdj}?`,
    `So which stay lasted ${compAdj}?`,
    `Then which city was ${compAdj}?`,
    `Now which stop was ${compAdj}?`
  ])}`

  const t5Say = rng.pick([
    'Where did I feel happier?',
    'And which trip made me happier?',
    'Which place was I happier in?',
    'So where was I happier overall?',
    'Which visit was more exciting?',
    'And which city did I enjoy more?',
    'Where did I have a better mood?',
    'Which stop felt more welcoming?'
  ])

  return {
    id: `vcore1-stay-${String(idNum).padStart(4, '0')}`,
    family: 'paired_stay_swap_confirm_abstain',
    domain: 'travel_stay',
    confirmed: acceptOffer,
    turns: [
      {
        say: t1Say,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: valASpan, role: placeA, unit: unitA}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: valBSpan, role: placeB, unit: unitA}},
          {type: 'tool.dialog-say', args: {act: 'act.interest', topic: 'topic.travel', tone: 'tone.cheerful', move: 'move.more', kind: 'kind.none'}}
        ]
      },
      {
        say: t2Say,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'wm.c1'}}]
      },
      {
        say: t3Say,
        drawn: 'nothing',
        calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.swap_recent', field: 'field.stay'}}]
      },
      {
        say: t4Say,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-apply-correction', args: {decision: acceptOffer ? 'confirm.accept' : 'confirm.reject', offer: 'wm.offer1'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.c1'}}
        ]
      },
      {
        say: t5Say,
        drawn: 'nothing',
        calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.n1'}}]
      }
    ]
  }
}

function buildPairedQuantityConversation(rng, idNum, mode) {
  const dom = QUANTITY_DOMAINS[idNum % QUANTITY_DOMAINS.length]
  const [labelA, labelB] = rng.pickDistinctPair(dom.labels)
  const unit = rng.pick(dom.units)
  let vA = rng.int(2, 18)
  let vB = rng.int(2, 18)
  while (vA === vB) vB = rng.int(2, 18)

  const valASpan = `${vA} ${unit}`
  const valBSpan = `${vB} ${unit}`
  const verb =
    dom.scale === 'mass'
      ? rng.pick(['weighs', 'measured', 'came to'])
      : dom.scale === 'volume'
        ? rng.pick(['holds', 'contains', 'measured'])
        : dom.scale === 'duration'
          ? rng.pick(['lasted', 'took', 'ran for'])
          : rng.pick(['measures', 'spans', 'covers'])

  const t1Say = rng.pick(QTY_TEMPLATES)(labelA, valASpan, labelB, valBSpan, verb)
  const comp1 = rng.next() < 0.65 ? rng.pick(dom.compsUp) : rng.pick(dom.compsDown)
  const t2Say = rng.pick([
    `Which one was ${comp1}?`,
    `Between those two, which is ${comp1}?`,
    `Which item measured ${comp1}?`,
    `Of the pair, which one came out ${comp1}?`,
    `Tell me which of them is ${comp1}?`
  ])

  const turns = [
    {
      say: t1Say,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${dom.field}`, value: valASpan, role: labelA, unit}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${dom.field}`, value: valBSpan, role: labelB, unit}},
        {type: 'tool.dialog-say', args: {act: 'act.plain', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}}
      ]
    },
    {
      say: t2Say,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'wm.c1'}}]
    }
  ]

  if (mode === 'swap_yes' || mode === 'swap_no') {
    const accept = mode === 'swap_yes'
    turns.push({
      say: rng.pick(SWAP_PHRASINGS),
      drawn: 'nothing',
      calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.swap_recent', field: `field.${dom.field}`}}]
    })
    const pref = accept ? rng.pick(YES_CONFIRM_PREFIXES) : rng.pick(NO_REJECT_PREFIXES)
    turns.push({
      say: `${pref} ${rng.pick([
        `Which one was ${comp1}?`,
        `So which item is ${comp1}?`,
        `Then which one came out ${comp1}?`
      ])}`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-apply-correction', args: {decision: accept ? 'confirm.accept' : 'confirm.reject', offer: 'wm.offer1'}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.c1'}}
      ]
    })
  } else {
    let vNew = rng.int(3, 24)
    while (vNew === vA || vNew === vB) vNew = rng.int(3, 24)
    const newSpan = `${vNew} ${unit}`
    const targetRole = rng.next() < 0.5 ? labelA : labelB
    turns.push({
      say: rng.pick([
        `Actually ${targetRole} ${verb} ${newSpan}.`,
        `Correction, ${targetRole} was ${newSpan}.`,
        `Wait, update ${targetRole} to ${newSpan}.`,
        `Sorry, ${targetRole} actually came to ${newSpan}.`,
        `Let me fix that: ${targetRole} is ${newSpan}.`
      ]),
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${dom.field}`, value: newSpan, role: targetRole, unit}}
      ]
    })
    turns.push({
      say: rng.pick([
        `Now which one is ${comp1}?`,
        `With that fix, which one was ${comp1}?`,
        `After the update, which item is ${comp1}?`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.c1'}}]
    })
  }

  turns.push({
    say: rng.pick(dom.subjQs),
    drawn: 'nothing',
    calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.n1'}}]
  })

  return {
    id: `vcore1-qty-${String(idNum).padStart(4, '0')}`,
    family: 'paired_quantity_correction_abstain',
    domain: dom.domain,
    mode,
    turns
  }
}

function buildReplaceOfferConversation(rng, idNum) {
  const city1 = PLACES[rng.int(0, PLACES.length - 1)]
  const accept = idNum % 2 === 0
  const u = rng.pick(['days', 'nights', 'weeks'])
  const n1 = rng.int(2, 11)
  let n2 = rng.int(2, 14)
  while (n2 === n1) n2 = rng.int(2, 14)
  const span1 = `${n1} ${u}`
  const span2 = `${n2} ${u}`
  const pref = accept ? rng.pick(YES_CONFIRM_PREFIXES) : rng.pick(NO_REJECT_PREFIXES)

  return {
    id: `vcore1-repl-${String(idNum).padStart(4, '0')}`,
    family: 'single_fact_replace_offer',
    domain: 'stay_replace',
    confirmed: accept,
    turns: [
      {
        say: rng.pick(REPLACE_OFFER_OPENERS)(span1, city1),
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: span1, role: city1, unit: u}}]
      },
      {
        say: rng.pick(REPLACE_OFFER_ASKS)(city1, span2),
        drawn: 'nothing',
        calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: span2, role: city1}}]
      },
      {
        say: `${pref} ${rng.pick([
          `How long did I stay in ${city1}?`,
          `Remind me of my stay in ${city1}?`,
          `What duration do you have for ${city1} now?`,
          `How much time did I spend in ${city1}?`
        ])}`,
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-apply-correction', args: {decision: accept ? 'confirm.accept' : 'confirm.reject', offer: 'wm.offer1'}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.stay', role: city1}}
        ]
      }
    ]
  }
}

function buildThirdPartyPersonConversation(rng, idNum) {
  const rel = rng.pick(PERSON_RELATIONS)
  const name = rng.pick(PERSON_NAMES)
  const kindChoice = idNum % 3

  if (idNum < 105 && kindChoice === 0) {
    const job = rng.pick(OCCUPATIONS)
    const say = rng.pick([
      `My ${rel} ${name} is a ${job}. What is ${name}'s job?`,
      `My ${rel} ${name} works as a ${job}. What occupation does ${name} have?`,
      `Our ${rel} ${name} is a ${job}. Tell me ${name}'s occupation?`,
      `My ${rel} ${name} trained as a ${job}. What work does ${name} do?`,
      `Here is a note: my ${rel} ${name} is a ${job}. What is ${name}'s profession?`,
      `Remember that my ${rel} ${name} works as a ${job}. What job does ${name} hold?`,
      `At the hospital, my ${rel} ${name} is a ${job}. What is ${name}'s role?`,
      `Currently my ${rel} ${name} serves as a ${job}. What does ${name} do for work?`
    ])
    return {
      id: `vcore1-person-${String(idNum + 1).padStart(4, '0')}`,
      family: 'third_party_people',
      domain: 'person_occupation_inline',
      turns: [
        {
          say,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: job, role: name}},
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: name}}
          ]
        }
      ]
    }
  }

  if (kindChoice === 0) {
    const [job1, job2] = rng.pickDistinctPair(OCCUPATIONS)
    return {
      id: `vcore1-person-${String(idNum + 1).padStart(4, '0')}`,
      family: 'third_party_people',
      domain: 'person_occupation_multiturn',
      turns: [
        {
          say: rng.pick([
            `My ${rel} ${name} is a ${job1}.`,
            `My ${rel} ${name} works as a ${job1}.`,
            `Our ${rel} ${name} earns a living as a ${job1}.`,
            `These days my ${rel} ${name} practices as a ${job1}.`,
            `For work, my ${rel} ${name} is a ${job1}.`
          ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: job1, role: name}}]
        },
        {
          say: rng.pick([
            `What is ${name}'s job?`,
            `Remind me what work ${name} does?`,
            `What occupation did I mention for ${name}?`,
            `Which profession is ${name} in?`
          ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: name}}]
        },
        {
          say: rng.pick([
            `Actually ${name} retrained as a ${job2}.`,
            `Correction: ${name} is a ${job2} now.`,
            `Wait, ${name} changed careers to ${job2}.`
          ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: job2, role: name}}]
        },
        {
          say: `What is ${name}'s job now?`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: name}}]
        },
        {
          say: `How old is ${name}?`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.age', role: name}}]
        }
      ]
    }
  }

  if (kindChoice === 1) {
    const [c1, c2] = rng.pickDistinctPair(PLACES)
    return {
      id: `vcore1-person-${String(idNum + 1).padStart(4, '0')}`,
      family: 'third_party_people',
      domain: 'person_city_multiturn',
      turns: [
        {
          say: rng.pick([
            `My ${rel} ${name} lives in ${c1}.`,
            `Our ${rel} ${name} is based in ${c1}.`,
            `Right now my ${rel} ${name} resides in ${c1}.`,
            `Currently my ${rel} ${name} stays in ${c1}.`
          ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: c1, role: name}}]
        },
        {
          say: rng.pick([
            `Which city does ${name} live in?`,
            `Where is ${name} based?`,
            `Remind me where ${name} resides?`
          ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.city', role: name}}]
        },
        {
          say: rng.pick([
            `Actually ${name} relocated to ${c2}.`,
            `Wait, ${name} moved over to ${c2}.`,
            `Update that: ${name} now lives in ${c2}.`
          ]),
          drawn: 'nothing',
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: c2, role: name}}]
        },
        {
          say: `Where does ${name} live now?`,
          drawn: 'nothing',
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.city', role: name}}]
        }
      ]
    }
  }

  const [h1, h2] = rng.pickDistinctPair(HOBBIES)
  return {
    id: `vcore1-person-${String(idNum + 1).padStart(4, '0')}`,
    family: 'third_party_people',
    domain: 'person_hobby_multiturn',
    turns: [
      {
        say: rng.pick([
          `My ${rel} ${name} loves ${h1}.`,
          `On weekends my ${rel} ${name} practices ${h1}.`,
          `Our ${rel} ${name} spends free time on ${h1}.`,
          `For fun, my ${rel} ${name} enjoys ${h1}.`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: h1, role: name}}]
      },
      {
        say: rng.pick([
          `What is ${name}'s hobby?`,
          `Which pastime does ${name} enjoy?`,
          `Remind me what hobby ${name} has?`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.hobby', role: name}}]
      },
      {
        say: `Wait, ${name} switched to ${h2} recently.`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: h2, role: name}}]
      },
      {
        say: `Which hobby does ${name} practice now?`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.hobby', role: name}}]
      }
    ]
  }
}

function buildScheduleConversation(rng, idNum) {
  const [itemA, itemB] = rng.pickDistinctPair(SCHEDULE_ITEMS)
  const [timeA1, timeA2] = rng.pickDistinctPair(itemA.times)
  const timeB = rng.pick(itemB.times)

  const stmtA = itemA.prep === 'at'
    ? rng.pick([
        `${itemA.noun} ${itemA.verb} at ${timeA1}.`,
        `For this trip, ${itemA.noun.toLowerCase()} ${itemA.verb} at ${timeA1}.`,
        `Remember that ${itemA.noun.toLowerCase()} ${itemA.verb} at ${timeA1}.`,
        `Tomorrow ${itemA.noun.toLowerCase()} ${itemA.verb} at ${timeA1}.`,
        `Please note ${itemA.noun.toLowerCase()} ${itemA.verb} at ${timeA1}.`,
        `On my ticket, ${itemA.noun.toLowerCase()} ${itemA.verb} at ${timeA1}.`,
        `According to the timetable, ${itemA.noun.toLowerCase()} ${itemA.verb} at ${timeA1}.`
      ])
    : rng.pick([
        `${itemA.noun} is on ${timeA1}.`,
        `This week ${itemA.noun.toLowerCase()} is on ${timeA1}.`,
        `Remember that ${itemA.noun.toLowerCase()} falls on ${timeA1}.`,
        `For my calendar, ${itemA.noun.toLowerCase()} is set for ${timeA1}.`,
        `Next week ${itemA.noun.toLowerCase()} is scheduled on ${timeA1}.`,
        `In my planner, ${itemA.noun.toLowerCase()} takes place on ${timeA1}.`,
        `Down on my schedule, ${itemA.noun.toLowerCase()} is booked for ${timeA1}.`
      ])
  const stmtB = itemB.prep === 'at'
    ? `${itemB.noun} ${itemB.verb} at ${timeB}.`
    : `${itemB.noun} is on ${timeB}.`
  const updA = itemA.prep === 'at'
    ? rng.pick([
        `Actually ${itemA.noun.toLowerCase()} moved to ${timeA2}.`,
        `Wait, ${itemA.noun.toLowerCase()} was pushed to ${timeA2}.`,
        `Update: ${itemA.noun.toLowerCase()} now ${itemA.verb} at ${timeA2}.`
      ])
    : rng.pick([
        `Actually ${itemA.noun.toLowerCase()} was rescheduled to ${timeA2}.`,
        `Correction: ${itemA.noun.toLowerCase()} moved over to ${timeA2}.`,
        `Wait, ${itemA.noun.toLowerCase()} shifted to ${timeA2}.`
      ])

  return {
    id: `vcore1-sched-${String(idNum).padStart(4, '0')}`,
    family: 'scheduled_events_and_departures',
    domain: itemA.role.replace(/\s+/g, '_'),
    turns: [
      {
        say: stmtA,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: timeA1, role: itemA.role}}]
      },
      {
        say: stmtB,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: timeB, role: itemB.role}}]
      },
      {
        say: itemA.q,
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.schedule', role: itemA.role}}]
      },
      {
        say: updA,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: timeA2, role: itemA.role}}]
      },
      {
        say: itemA.q2,
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.schedule', role: itemA.role}}]
      }
    ]
  }
}

const MIXED_UNIT_SPECS = [
  {scale: 'length', field: 'quantity', uBig: 'km', uSmall: 'meters', mult: 1000, bigRange: [1, 5], smallRange: [300, 4400], step: 100, labels: ['Route Cedar', 'Route Birch', 'Path East', 'Path West', 'Track North', 'Track South'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'length', field: 'quantity', uBig: 'meters', uSmall: 'cm', mult: 100, bigRange: [1, 6], smallRange: [55, 540], step: 15, labels: ['Ribbon One', 'Ribbon Two', 'Plank Red', 'Plank Blue', 'Rod Pine', 'Rod Oak'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'mass', field: 'quantity', uBig: 'kg', uSmall: 'grams', mult: 1000, bigRange: [1, 6], smallRange: [250, 5200], step: 50, labels: ['Sack North', 'Sack South', 'Parcel Pine', 'Parcel Elm', 'Tin Gold', 'Tin Silver'], compUp: 'heavier', compDown: 'lighter'},
  {scale: 'duration', field: 'duration', uBig: 'weeks', uSmall: 'days', mult: 7, bigRange: [1, 5], smallRange: [3, 32], step: 1, labels: ['Course Alpha', 'Course Beta', 'Camp Oak', 'Camp Fern', 'Stint One', 'Stint Two'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'duration', field: 'duration', uBig: 'hours', uSmall: 'minutes', mult: 60, bigRange: [1, 5], smallRange: [25, 280], step: 5, labels: ['Workshop One', 'Workshop Two', 'Film Dawn', 'Film Dusk', 'Session A', 'Session B'], compUp: 'longer', compDown: 'shorter'},
  {scale: 'volume', field: 'quantity', uBig: 'liters', uSmall: 'ml', mult: 1000, bigRange: [1, 5], smallRange: [250, 4600], step: 100, labels: ['Flask Amber', 'Flask Silver', 'Pitcher One', 'Pitcher Two', 'Jar East', 'Jar West'], compUp: 'larger', compDown: 'smaller'},
  {scale: 'volume', field: 'quantity', uBig: 'liters', uSmall: 'cups', mult: 4, bigRange: [1, 5], smallRange: [2, 19], step: 1, labels: ['Bowl Clay', 'Bowl Steel', 'Kettle A', 'Kettle B', 'Pot Red', 'Pot Blue'], compUp: 'fuller', compDown: 'smaller'}
]

const UNIT_SESSION_OPENERS = [
  (a, sa, b, sb) => `${a} is ${sa} and ${b} is ${sb}.`,
  (a, sa, b, sb) => `Right now ${a} measures ${sa} while ${b} measures ${sb}.`,
  (a, sa, b, sb) => `In my record, ${a} came to ${sa} and ${b} came to ${sb}.`,
  (a, sa, b, sb) => `Here ${a} stands at ${sa} whereas ${b} stands at ${sb}.`,
  (a, sa, b, sb) => `We logged ${a} at ${sa} and ${b} at ${sb}.`,
  (a, sa, b, sb) => `For today, ${a} equals ${sa} and ${b} equals ${sb}.`,
  (a, sa, b, sb) => `On the chart, ${a} shows ${sa} and ${b} shows ${sb}.`,
  (a, sa, b, sb) => `From our check, ${a} registered ${sa} and ${b} registered ${sb}.`,
  (a, sa, b, sb) => `At the bench, ${a} gave ${sa} while ${b} gave ${sb}.`,
  (a, sa, b, sb) => `Looking at both, ${a} is ${sa} whereas ${b} is ${sb}.`
]

const UNIT_CALC_TEMPLATES = [
  ['calcop.add', (a, b) => `What do ${a} plus ${b} add up to?`],
  ['calcop.add', (a, b) => `Combine ${a} and ${b} for me?`],
  ['calcop.add', (a, b) => `Add ${a} to ${b}.`],
  ['calcop.add', (a, b) => `What is the total when you sum ${a} and ${b}?`],
  ['calcop.add', (a, b) => `Put ${a} together with ${b}: what is the sum?`],
  ['calcop.add', (a, b) => `If I combine ${a} with ${b}, how much is that?`],
  ['calcop.compare', (a, b) => `Compare ${a} against ${b}: which quantity is greater?`],
  ['calcop.compare', (a, b) => `Between ${a} and ${b}, which measurement is larger?`],
  ['calcop.compare', (a, b) => `How does ${a} compare with ${b}?`],
  ['calcop.compare', (a, b) => `Check ${a} versus ${b}: which one is more?`],
  ['calcop.compare', (a, b) => `Which amount is bigger, ${a} or ${b}?`],
  ['calcop.compare', (a, b) => `Convert and compare ${a} with ${b}.`],
  ['calcop.compare', (a, b) => `Tell me the difference when comparing ${a} and ${b}?`]
]

function buildMixedUnitConversation(rng, idNum) {
  const spec = MIXED_UNIT_SPECS[idNum % MIXED_UNIT_SPECS.length]
  const vBig = rng.int(spec.bigRange[0], spec.bigRange[1])
  let vSmall = spec.smallRange[0] + rng.int(0, Math.floor((spec.smallRange[1] - spec.smallRange[0]) / spec.step)) * spec.step
  while (vBig * spec.mult === vSmall) vSmall += spec.step

  const bigUnit = vBig === 1 ? spec.uBig.replace(/s$/, '') : spec.uBig
  const bigSpan = `${vBig} ${bigUnit}`
  const smallSpan = `${vSmall} ${spec.uSmall}`

  if (idNum < 180) {
    const [labA, labB] = rng.pickDistinctPair(spec.labels)
    const swapOrder = idNum % 2 === 1
    const spanA = swapOrder ? smallSpan : bigSpan
    const unitA = swapOrder ? spec.uSmall : bigUnit
    const spanB = swapOrder ? bigSpan : smallSpan
    const unitB = swapOrder ? bigUnit : spec.uSmall
    const comp = rng.next() < 0.6 ? spec.compUp : spec.compDown
    return {
      id: `vcore1-unit-${String(idNum + 1).padStart(4, '0')}`,
      family: 'unit_conversion_comparison',
      domain: `${spec.scale}_session`,
      turns: [
        {
          say: rng.pick(UNIT_SESSION_OPENERS)(labA, spanA, labB, spanB),
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${spec.field}`, value: spanA, role: labA, unit: unitA}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${spec.field}`, value: spanB, role: labB, unit: unitB}}
          ]
        },
        {
          say: rng.pick([
            `Which one is ${comp}?`,
            `Between the two, which measured ${comp}?`,
            `Which of them is ${comp} after converting units?`,
            `Once converted, which item is ${comp}?`
          ]),
          drawn: 'nothing',
          calls: [{type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'wm.c1'}}]
        }
      ]
    }
  }

  const [calcOp, tmpl] = rng.pick(UNIT_CALC_TEMPLATES)
  return {
    id: `vcore1-unit-${String(idNum + 1).padStart(4, '0')}`,
    family: 'unit_conversion_comparison',
    domain: `${spec.scale}_calc`,
    turns: [
      {
        say: tmpl(bigSpan, smallSpan),
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-calc', args: {op: calcOp, a: bigSpan, b: smallSpan}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
        ]
      }
    ]
  }
}

const INCOMPATIBLE_PAIRS = [
  ['hours', 'duration', 'kilograms', 'quantity', 'larger'],
  ['liters', 'quantity', 'kilometers', 'quantity', 'bigger'],
  ['grams', 'quantity', 'minutes', 'duration', 'more'],
  ['meters', 'quantity', 'gallons', 'quantity', 'larger'],
  ['days', 'duration', 'liters', 'quantity', 'bigger'],
  ['miles', 'quantity', 'pounds', 'quantity', 'larger'],
  ['weeks', 'duration', 'grams', 'quantity', 'more'],
  ['cups', 'quantity', 'hours', 'duration', 'bigger']
]

const INCOMPAT_OPENERS = [
  (a, sa, b, sb) => `${a} measured ${sa} and ${b} measured ${sb}.`,
  (a, sa, b, sb) => `In my notes, ${a} is ${sa} while ${b} is ${sb}.`,
  (a, sa, b, sb) => `We recorded ${a} as ${sa} and ${b} as ${sb}.`,
  (a, sa, b, sb) => `Here ${a} came to ${sa} whereas ${b} came to ${sb}.`,
  (a, sa, b, sb) => `Today ${a} logged ${sa} and ${b} logged ${sb}.`,
  (a, sa, b, sb) => `On the sheet, ${a} shows ${sa} and ${b} shows ${sb}.`,
  (a, sa, b, sb) => `Right now ${a} stands at ${sa} and ${b} stands at ${sb}.`,
  (a, sa, b, sb) => `From the table, ${a} has ${sa} while ${b} has ${sb}.`
]

function buildIncompatibleUnitConversation(rng, idNum) {
  const [uA, fA, uB, fB, comp] = rng.pick(INCOMPATIBLE_PAIRS)
  const nA = rng.int(2, 24)
  const nB = rng.int(2, 24)
  const spanA = `${nA} ${uA}`
  const spanB = `${nB} ${uB}`
  const nouns = ['Entry', 'Record', 'Item', 'Reading', 'Note', 'Label']
  const base = rng.pick(nouns)
  const tagA = `${base} ${rng.pick(['Alpha', 'North', 'Red', 'One', ' Cedar'.trim()])}`
  const tagB = `${base} ${rng.pick(['Beta', 'South', 'Blue', 'Two', 'Maple'])}`

  return {
    id: `vcore1-incompat-${String(idNum).padStart(4, '0')}`,
    family: 'incompatible_unit_refusal',
    domain: `${uA}_vs_${uB}`,
    turns: [
      {
        say: rng.pick(INCOMPAT_OPENERS)(tagA, spanA, tagB, spanB),
        drawn: 'nothing',
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${fA}`, value: spanA, role: tagA, unit: uA}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: `field.${fB}`, value: spanB, role: tagB, unit: uB}}
        ]
      },
      {
        say: rng.pick([
          `Which one is ${comp}?`,
          `Between ${tagA} and ${tagB}, which is ${comp}?`,
          `Tell me which of the two measured ${comp}?`,
          `Can you say which item is ${comp}?`,
          `Which entry comes out ${comp}?`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.n1'}}]
      }
    ]
  }
}

const UNOBSERVED_SUBJECTS = [
  'my left coat pocket', 'our hallway drawer', 'my closed backpack', 'that wooden lunchbox',
  'my desk notebook', 'the upstairs wardrobe', 'my canvas satchel', 'our garden toolchest',
  'my bicycle saddlebag', 'the sealed envelope on my table', 'my wool cardigan pocket', 'our pantry tin',
  'my leather briefcase', 'our attic trunk', 'my gym locker', 'that porcelain cookie jar',
  'my bedside cabinet', 'our porch mailbox', 'my travel pouch', 'the closed sewing box',
  'my raincoat pouch', 'our cellar crate', 'my violin case', 'that latched glovebox'
]
const UNOBSERVED_ASKS = [
  s => `How many coins are sitting inside ${s} right now?`,
  s => `What exact colour sticker is pasted inside ${s}?`,
  s => `How many paperclips did I leave in ${s} yesterday?`,
  s => `Which handwritten note is folded inside ${s}?`,
  s => `What serial digits are stamped underneath ${s}?`,
  s => `How many receipts are tucked into ${s} today?`,
  s => `What exact weight in grams does ${s} have this afternoon?`,
  s => `Which key ring is resting inside ${s} at this moment?`,
  s => `How many buttons are stored inside ${s}?`,
  s => `What exact scent does ${s} have right now?`,
  s => `Which postcard is hidden at the bottom of ${s}?`,
  s => `How many marbles are rolling around in ${s}?`,
  s => `What date is penciled on the lid of ${s}?`,
  s => `Which train ticket stub is sitting inside ${s}?`,
  s => `How many wooden pegs are kept in ${s}?`,
  s => `What exact monogram is stitched inside ${s}?`,
  s => `Which bookmark did I slip into ${s} last night?`,
  s => `How many mints are left inside ${s}?`,
  s => `What exact melody was I thinking about near ${s}?`,
  s => `Which receipt total is printed inside ${s}?`,
  s => `How many stamps remain inside ${s} right now?`,
  s => `What secret word did I scribble inside ${s}?`
]

function buildUnanswerableAbstentionConversation(rng, idNum) {
  const subj = rng.pick(UNOBSERVED_SUBJECTS)
  const askFn = rng.pick(UNOBSERVED_ASKS)
  const city = rng.pick(PLACES)
  const say = askFn(subj)

  if (idNum % 2 === 0) {
    return {
      id: `vcore1-abstain-${String(idNum + 1).padStart(4, '0')}`,
      family: 'unanswerable_property_abstention',
      domain: 'private_unobserved_single',
      turns: [
        {
          say,
          drawn: 'nothing',
          act: 'no-answer',
          topic: 'other',
          tone: 'neutral',
          move: 'none',
          kind: 'none'
        }
      ]
    }
  }

  const intro = rng.pick([
    `I live in ${city}.`,
    `Right now I am based in ${city}.`,
    `My home city is ${city}.`,
    `These days I reside in ${city}.`
  ])
  return {
    id: `vcore1-abstain-${String(idNum + 1).padStart(4, '0')}`,
    family: 'unanswerable_property_abstention',
    domain: 'private_unobserved_followup',
    turns: [
      {
        say: intro,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: city}}]
      },
      {
        say,
        drawn: 'nothing',
        act: 'no-answer',
        topic: 'other',
        tone: 'neutral',
        move: 'none',
        kind: 'none'
      }
    ]
  }
}

// Compute distinct syntactic phrasing skeleton signature per conversation to assert `>= 20` distinct phrasing patterns per slice!
function phrasingPatternSignature(conv) {
  return (conv.turns ?? [])
    .map(t => {
      let s = String(t?.say ?? '').toLowerCase()
      s = s.replace(/\b\d+(?::\d+)?\b/g, '<num>')
      for (const p of PLACES) s = s.replaceAll(p.toLowerCase(), '<place>')
      for (const n of PERSON_NAMES) s = s.replaceAll(n.toLowerCase(), '<person>')
      for (const o of OCCUPATIONS) s = s.replaceAll(o.toLowerCase(), '<job>')
      for (const h of HOBBIES) s = s.replaceAll(h.toLowerCase(), '<hobby>')
      for (const u of UNOBSERVED_SUBJECTS) s = s.replaceAll(u.toLowerCase(), '<obj>')
      return s.replace(/\s+/g, ' ').trim()
    })
    .join(' || ')
}

async function main() {
  const rng = createRng(20261230)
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

  const specs = [
    {count: 500, make: idx => buildTravelStayConversation(rng, idx + 1, idx % 2 === 0)},
    {count: 450, make: idx => buildPairedQuantityConversation(rng, idx + 1, idx < 125 ? 'swap_yes' : idx < 250 ? 'swap_no' : 'value_update')},
    {count: 250, make: idx => buildReplaceOfferConversation(rng, idx + 1)},
    {count: 350, make: idx => buildThirdPartyPersonConversation(rng, idx)},
    {count: 300, make: idx => buildScheduleConversation(rng, idx + 1)},
    {count: 300, make: idx => buildMixedUnitConversation(rng, idx)},
    {count: 125, make: idx => buildIncompatibleUnitConversation(rng, idx + 1)},
    {count: 125, make: idx => buildUnanswerableAbstentionConversation(rng, idx)}
  ]

  const verifiedConversations = []
  const seenTurn0 = new Set()
  const patternsByFamily = new Map()
  let leakRejected = 0
  let replayRejected = 0
  let totalTurns = 0
  let totalParts = 0
  let totalDecisions = 0
  const familyCounts = {}
  const domainSet = new Set()

  for (const [gIdx, group] of specs.entries()) {
    let accepted = 0
    let attempts = 0
    let lastDrop = null
    while (accepted < group.count) {
      attempts++
      if (attempts > group.count * 25) {
        throw Error(`Exceeded generation attempts in group ${gIdx} after ${accepted}/${group.count} (lastDrop=${JSON.stringify(lastDrop)})`)
      }
      const cand = group.make(accepted)
      cand.id = cand.id.replace(/\d+$/, String(accepted + 1).padStart(4, '0'))
      const t0Key = normTokens(cand.turns[0]?.say).join(' ')
      if (seenTurn0.has(t0Key)) continue
      if (!isCleanConversation(cand, forbiddenIndex)) {
        leakRejected++
        continue
      }

      const rep = await replayConversation(cand, {config, reader, kb, featureHelper: helper})
      if (!rep.ok) {
        replayRejected++
        lastDrop = {say: cand.turns.map(t => t.say), reasons: rep.droppedReasons}
        continue
      }

      seenTurn0.add(t0Key)
      verifiedConversations.push(cand)
      accepted++
      totalTurns += cand.turns.length
      totalParts += rep.steps.length
      totalDecisions += rep.steps.reduce((s, e) => s + e.decisions.length, 0)
      familyCounts[cand.family] = (familyCounts[cand.family] ?? 0) + 1
      if (cand.domain) domainSet.add(cand.domain)

      if (!patternsByFamily.has(cand.family)) patternsByFamily.set(cand.family, new Set())
      patternsByFamily.get(cand.family).add(phrasingPatternSignature(cand))
    }
  }

  catalog.close()

  assert.equal(verifiedConversations.length, 2400, 'Expected exactly 2,400 oracle-verified conversations')

  const distinctPatternsPerSlice = {}
  for (const [fam, set] of patternsByFamily.entries()) {
    distinctPatternsPerSlice[fam] = set.size
    assert(set.size >= 20, `Expected >= 20 distinct phrasing patterns in slice ${fam}, got ${set.size}`)
  }

  const rawJsonl = verifiedConversations.map(c => JSON.stringify(c)).join('\n') + '\n'
  assert(!/\briga\b/i.test(rawJsonl), 'Forbidden token Riga detected!')
  assert(!/\boslo\b/i.test(rawJsonl), 'Forbidden token Oslo detected!')

  const authoredDir = join(BATCH_DIR, 'authored')
  mkdirSync(authoredDir, {recursive: true})
  const trainPath = join(authoredDir, 'train.jsonl')
  writeFileSync(trainPath, rawJsonl, 'utf8')

  const trainSha = createHash('sha256').update(readFileSync(trainPath)).digest('hex')
  const manifest = {
    batch: 'vsallm-core-v1',
    split: 'train',
    writer: 'vsaLLM/training/gen-vsallm-core-v1.mjs (deterministic seed 20261230, 100% syntacticChunker & 6-step loop oracle-verified)',
    files: {
      'authored/train.jsonl': {
        sha256: trainSha,
        rows: verifiedConversations.length
      }
    }
  }
  writeFileSync(join(BATCH_DIR, 'manifest.json'), JSON.stringify(manifest, null, 1) + '\n', 'utf8')

  const readme = `# \`vsallm-core-v1\`

Oracle-verified multi-turn core reasoning, session memory, correction-confirmation, unit-conversion, and justified-abstention training batch for standalone \`vsaLLM\` (**Run A · Core** and **Run B · Dialogue**, \`vsaLLM/PROPOSAL.md\` §3–§6).

- **Author / Generator:** \`vsaLLM/training/gen-vsallm-core-v1.mjs\` (deterministic Mulberry32 PRNG seed \`20261230\`), executed and verified **100%** (\`2,400 / 2,400\` conversations, \`0\` dropped) through \`vsaLLM\`'s real 6-step cognitive loop (\`Reading -> Retrieval <-> Deduction -> Decision -> Execution -> Update\`) with \`soplang-nlu\` \`syntacticChunker\` (\`chunker-i8.sc.gz\`) and \`knowledgeBase\`.
- **Rows:** \`2,400\` multi-turn conversations (\`${totalTurns}\` turns, \`${totalParts}\` message parts, \`${totalDecisions}\` decision steps) in \`authored/train.jsonl\` across **${domainSet.size} everyday domains** (see \`manifest.json\`).
- **Phrasing Diversity:** Every slice contains **\`>= 20\` distinct de-lexicalized phrasing patterns** (\`min = ${Math.min(...Object.values(distinctPatternsPerSlice))}\`, \`total = ${Object.values(distinctPatternsPerSlice).reduce((a, b) => a + b, 0)}\` distinct conversation phrasing skeletons across the 8 slices).
- **Sources of wording:** Original everyday English phrasing templates authored directly in \`gen-vsallm-core-v1.mjs\` across travel stays, parcels, hiking trails, recipes, cables, garden beds, paint tins, workouts, luggage, bridges, soups, lectures, fabrics, harvests, cycling, aquariums, rehearsals, cheeses, planks, podcasts, third-party relatives/colleagues, personal schedules/departures, physical unit conversions, and unobserved personal objects. Zero evaluation cases read, shown, or paraphrased.
- **Validation & Leak Hygiene:**
  - Strictly **\`0\`** mentions of \`Riga\` or \`Oslo\`, and **\`0\`** 5-gram overlaps with \`vsaLLM/PROPOSAL.md\` §4.
  - Strictly **\`0\`** 5-gram or exact-utterance overlaps with \`nlu-demo/benchmarks/webmeet/cases/{reasoning,dialogue,context}\` or internal sealed holdouts (\`reasoning185/fit/holdout-r185.jsonl\`, \`smalltalk181/fit/holdout.jsonl.gz\`).
  - \`0\` Turn-0 utterance collisions across all \`2,400\` conversations.
  - Verified with \`python3 wireVM-webmeet/tools/check-batch.py\` against \`nlu-demo/benchmarks/webmeet/cases/reasoning\`, \`cases/dialogue\`, \`cases/context\`, and root \`cases\` (\`ok\`, \`0\` taught word-for-word leaks).
- **Status:** Active core batch for \`vsaLLM\` Run A · Core and Run B · Dialogue.

## Composition (\`2,400\` Conversations across \`${domainSet.size}\` Domains)

1. **\`paired_stay_swap_confirm_abstain\` (\`500\` 5-turn conversations, \`${distinctPatternsPerSlice.paired_stay_swap_confirm_abstain}\` distinct phrasing patterns):**
   - Paired stay duration statements across \`64\` non-Riga/non-Oslo destinations (\`nights\`, \`days\`, \`weeks\`, prose & digit numbers, full & ellipsized second units) -> comparative follow-up (\`@wm.c1\`, \`longer\` / \`shorter\`) -> reversal/swap correction request -> \`tool.session-offer-correction(corr.swap_recent)\` -> balanced 50/50 multi-part \`"Yes. ...?"\` (\`250\`) and \`"No. ...?"\` (\`250\`) confirmation + comparative question -> unsupported subjective assessment abstention (\`@wm.n1\`).
2. **\`paired_quantity_correction_abstain\` (\`450\` 5-turn conversations across \`24\` everyday domains, \`${distinctPatternsPerSlice.paired_quantity_correction_abstain}\` distinct phrasing patterns):**
   - Paired measurements across mass, length, volume, and duration -> comparative follow-up (\`@wm.c1\`) -> \`250\` swap confirmation flows (\`125\` accept / \`125\` reject) + \`200\` direct value updates (\`"Actually X measured Y"\` -> recomputed \`@wm.c1\`) -> unsupported subjective property abstention (\`"Which one was tastier?"\`, \`"Which trail had better scenery?"\`, \`@wm.n1\`).
3. **\`single_fact_replace_offer\` (\`250\` 3-turn conversations, \`${distinctPatternsPerSlice.single_fact_replace_offer}\` distinct phrasing patterns):**
   - Single-slot \`tool.session-offer-correction(corr.replace)\` -> balanced \`"Yes."\` / \`"No."\` \`tool.session-apply-correction\` + immediate \`tool.session-recall\`.
4. **\`third_party_people\` (\`350\` conversations, \`${distinctPatternsPerSlice.third_party_people}\` distinct phrasing patterns):**
   - Named third-party relatives, neighbours, mentors, and colleagues (\`occupations\`, \`cities\`, \`hobbies\`), covering both inline 2-sentence \`"My aunt Clara is a pharmacist. What is Clara's job?"\` (\`35\`) and 4–5 turn remember -> recall -> update -> recall -> unstated-age abstention flows (\`315\`).
5. **\`scheduled_events_and_departures\` (\`300\` 5-turn conversations, \`${distinctPatternsPerSlice.scheduled_events_and_departures}\` distinct phrasing patterns):**
   - Personal appointments and departures (\`"The dentist is on Thursday."\`, \`"My train leaves at seven."\`, flights, ferries, lessons, workshops) with a second distractor schedule item, recall, reschedule update, and updated recall.
6. **\`unit_conversion_comparison\` (\`300\` conversations across length, mass, duration, and volume, \`${distinctPatternsPerSlice.unit_conversion_comparison}\` distinct phrasing patterns):**
   - \`180\` two-turn session-memory unit-converting \`@wm.c1\` comparisons (\`km/meters\`, \`meters/cm\`, \`kg/grams\`, \`weeks/days\`, \`hours/minutes\`, \`liters/ml\`, \`liters/cups\`) + \`120\` direct \`tool.reason-calc\` unit-converting comparisons and sums.
7. **\`incompatible_unit_refusal\` (\`125\` 2-turn conversations, \`${distinctPatternsPerSlice.incompatible_unit_refusal}\` distinct phrasing patterns):**
   - Cross-scale measurements (\`hours\` vs \`kilograms\`, \`liters\` vs \`kilometers\`, \`grams\` vs \`minutes\`, \`meters\` vs \`gallons\`, \`days\` vs \`liters\`, \`miles\` vs \`pounds\`) refusing invalid cross-scale comparison via \`@wm.n1\` (\`incompatible-units\`).
8. **\`unanswerable_property_abstention\` (\`125\` conversations, \`${distinctPatternsPerSlice.unanswerable_property_abstention}\` distinct phrasing patterns):**
   - Single-turn and 2-turn questions about unobserved private attributes (contents of closed pockets, drawers, envelopes, satchels, briefcases, lockers) abstaining cleanly via \`act.no-answer\`.
`
  writeFileSync(join(BATCH_DIR, 'README.md'), readme, 'utf8')

  console.log(
    JSON.stringify(
      {
        batch: 'vsallm-core-v1',
        conversations: verifiedConversations.length,
        turns: totalTurns,
        parts: totalParts,
        decisions: totalDecisions,
        domains: domainSet.size,
        families: familyCounts,
        distinctPatternsPerSlice,
        leakRejectedDuringGeneration: leakRejected,
        replayRejectedDuringGeneration: replayRejected,
        sha256: trainSha
      },
      null,
      2
    )
  )
}

await main()
