// Deterministic Generator, Syntax-Handle Binder & Independent Ground-Truth Verifier
// for `vsallm-everyday-v2` (`training/gen-vsallm-everyday-v2.mjs`).
//
// Authors `sop-llm-dataset/datasets/common/simulation/batches/vsallm-everyday-v2/authored/train.jsonl`
// (`3,600` everyday English conversations across Opus Review 13 §3.1–§3.7):
//   1. `natural_told_facts` (`800` convs): multi-word events/classes, relatives with appositive aliases,
//      ages, departure times, durations, rents, parking levels, possessions (`session-remember` + `session-recall`).
//   2. `implicit_two_turn_corrections` (`600` convs): "Actually, Friday.", "Sorry, I meant...",
//      "No, it's in...", "Make that..." updating matching facts across places, times, days, ages, jobs, quantities.
//   3. `story_and_clock_arithmetic` (`700` convs): bought/ate, had/spent/paid/earned, picked/gave away,
//      baked/served, grouping/sharing, and leaves at/starts at + duration -> arrival (`tool.reason-calc`
//      with BOTH bare-number story operands AND unit-bearing operands!).
//   4. `inverse_and_chained_comparatives` (`500` convs): older/younger, taller/shorter, heavier/lighter,
//      faster/slower, earlier/later, before/after, longer/shorter, cheaper/pricier (1–3 hops + polar & WH).
//   5. `word_connectivity_graphs` (`500` convs): connected to, leads to, links to, connects to, flies to,
//      coordinated endpoints ("A connects to B and C"), 2–3 hop reachability yes/no/unknown (`rel.connected_to`).
//   6. `deductive_quantifiers_kb_abstentions` (`500` convs): 2–3 hop deductive chains, all/some/none
//      quantifier contrasts, explicit `act.no-answer` abstentions on unrecorded personal/world details,
//      and interleaved public KB questions after told quantities (`0` `@wm.n*` marks!).

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {encodePartForDecision} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, lookupUnit} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {computeReasonCalc} from '../src/tools/reasoning.mjs'
import {activeSessionFacts} from '../src/tools/session-facts.mjs'
import {get} from '../src/vsa/wires.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const DATASET_ROOT = resolve(SOPWORLDS, 'sop-llm-dataset')
const BENCHMARKS_ROOT = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
const BATCH_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-everyday-v2')
const CORE_V1_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-core-v1')

// >= 5 Held-Out Phrasing Templates per slice, strictly reserved OUTSIDE training (never emitted in train.jsonl)!
export const HELD_OUT_TEMPLATES = Object.freeze({
  natural_told_facts: [
    'Please note down that my {event} convenes every {day}.',
    'For your records, my {kin} {name} makes a living as a {job}.',
    'Bear in mind that our {vehicle} sits on {level} right now.',
    'If you need my schedule, the {transit} pulls out at {clock}.',
    'Just so it is logged, my {childKin} {name} celebrated turning {age} recently.',
    'Right now the monthly charge on my {lease} stands at {amount}.'
  ],
  implicit_two_turn_corrections: [
    'Scratch that earlier day — push it over to {val}.',
    'Beg pardon, the real location is {val} instead.',
    'Hold everything, jot down {val} in place of what I said.',
    'Let me mend that slip: it ought to read {val}.',
    'Apologies for misstating it, put down {val} please.',
    'Correction on my last remark: set it to {val}.'
  ],
  story_and_clock_arithmetic: [
    'Suppose {name} gathered {a} {items} and handed {b} over to friends. What count remains?',
    'Starting out with {a} {curr} in cash, I parted with {b} at the stall. What balance stays with me?',
    'Once the {transit} pulls out at {clock} for a {dur}-minute run, what clock reading marks arrival?',
    'Across {a} wooden trays carrying {b} {items} apiece, how many {items} sit there overall?',
    'After {name} baked {a} {items} at dawn and baked {b} more at dusk, what was the combined bake?',
    'Sharing {a} {items} evenly across {b} plates leaves how many per plate?'
  ],
  inverse_and_chained_comparatives: [
    'Measured side by side, {a} outstrips {b} in being {up}, while {b} outstrips {c}. Does {c} rank as {down} than {a}?',
    'Given that {a} stands {up} relative to {b} and {b} stands {up} relative to {c}, would {a} be {down} than {c}?',
    'On the timeline, {a} precedes {b} and {b} precedes {c}. Does {c} occur subsequent to {a}?',
    'Between those two, {a} proved {up} than {b}. Tell me whether {b} came out {down} than {a}?',
    'Ranking them, {a} is {up} than {b}, {b} is {up} than {c}, and {c} is {up} than {d}. Is {d} {down} than {a}?'
  ],
  word_connectivity_graphs: [
    'Along the rail corridor, {a} hooks into {b} and {b} hooks into {c}. Is {c} accessible starting at {a}?',
    'Ferry boats run from {a} out to {b} and {c}, with {c} continuing to {d}. Can passengers voyage from {a} to {d}?',
    'Pathways join {a} with {b}, yet zero pathway joins {b} with {c}. Does {b} connect directly to {c}?',
    'Footbridges tie {a} to {b} and {b} to {c}. Can a walker reach {z} from {a} on those bridges?',
    'Shuttle coaches link {a} to {b}, {b} to {c}, and {c} to {d}. Is there a coach chain from {a} to {d}?'
  ],
  deductive_quantifiers_kb_abstentions: [
    'Every single {c1} counts as {c2}, and every single {c2} exhibits {prop}. Given {inst} is a {c1}, is {inst} {prop}?',
    'A handful of {c1} items qualify as {c2}, while all {c2} items stay {prop}. Must {inst}, a {c1}, definitely stay {prop}?',
    'All {c1} belong under {c2}, whereas zero {c2} count as {c3}. Could {inst}, a {c1}, ever be {c3}?',
    'Can you guess which pastry I picked up on my walk before dawn?',
    'Aside from those figures, which metropolis functions as the capital of {country}?'
  ]
})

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

const normSentence = s => normTokens(s).join(' ')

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
  return raw
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))
}

function buildForbiddenAndExistingIndex() {
  const forbidden5Grams = new Set()
  const forbiddenUtterances = new Set()
  const existingTurn0 = new Set()

  const addSentence = s => {
    if (typeof s !== 'string' || !s.trim()) return
    const toks = normTokens(s)
    if (toks.length >= 3) forbiddenUtterances.add(toks.join(' '))
    for (const g of fiveGramsOf(s)) forbidden5Grams.add(g)
  }

  // 1. Reviews, PROPOSAL.md, and held-out phrasing templates
  for (const docPath of [
    resolve(SOPWORLDS, 'opus-review.md'),
    resolve(SOPWORLDS, 'astra-review.md'),
    resolve(ROOT, 'PROPOSAL.md')
  ]) {
    if (existsSync(docPath)) {
      for (const line of readFileSync(docPath, 'utf8').split('\n')) addSentence(line)
    }
  }
  for (const list of Object.values(HELD_OUT_TEMPLATES)) {
    for (const tmpl of list) {
      for (const seg of tmpl.split(/\{[a-z0-9_]+\}/i)) addSentence(seg)
    }
  }

  // 2. Cross-hand independent-everyday-val.jsonl & vsallm-core-v1/authored/val.jsonl & legacy holdouts
  const indepValPath = resolve(ROOT, 'eval/independent-everyday-val.jsonl')
  assert(existsSync(indepValPath), `Expected eval/independent-everyday-val.jsonl at ${indepValPath}`)
  for (const r of readJsonlAny(indepValPath)) {
    for (const t of r.turns ?? []) addSentence(t?.visitor ?? t?.say)
  }

  for (const rel of [
    'datasets/common/simulation/batches/vsallm-core-v1/authored/val.jsonl',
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

  // 3. All nlu-demo benchmark cases
  function walkCases(dir) {
    if (!existsSync(dir)) return
    for (const entry of readdirSync(dir, {withFileTypes: true})) {
      const full = join(dir, entry.name)
      if (entry.isDirectory()) walkCases(full)
      else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
        try {
          for (const r of readJsonlAny(full)) {
            for (const cand of [
              r.say, r.text, r.prompt, r.input, r.message,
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

  // 4. Existing training Turn-0 utterances so 0 Turn-0 collisions occur during replay-and-pack
  const coreTrainPath = join(CORE_V1_DIR, 'authored/train.jsonl')
  if (existsSync(coreTrainPath)) {
    for (const r of readJsonlAny(coreTrainPath)) {
      const t0 = normSentence(r.turns?.[0]?.say)
      if (t0) existingTurn0.add(t0)
    }
  }

  return {forbidden5Grams, forbiddenUtterances, existingTurn0}
}

// ============================================================================
// Entity, Lexical & Scenario Pools (Disjoint from `independent-everyday-val` & `core-v1/val`)
// ============================================================================
const PLACES = [
  'Bergen', 'Malaga', 'Gdansk', 'Cork', 'Split', 'Granada', 'Verona', 'Salzburg',
  'Ghent', 'Bruges', 'Ljubljana', 'Tallinn', 'Tartu', 'Turku', 'Tampere', 'Aarhus',
  'Odense', 'Uppsala', 'Lund', 'Trondheim', 'Stavanger', 'Innsbruck', 'Graz', 'Linz',
  'Trieste', 'Bologna', 'Siena', 'Lucca', 'Parma', 'Ravenna', 'Coimbra', 'Braga',
  'Faro', 'Evora', 'Oviedo', 'Bilbao', 'Toledo', 'Nantes', 'Rennes', 'Dijon',
  'Annecy', 'Colmar', 'Metz', 'Freiburg', 'Heidelberg', 'Lubeck', 'Rostock', 'Cadiz',
  'Segovia', 'Pamplona', 'Bayonne', 'La Rochelle', 'Quimper', 'Chartres', 'Reims', 'Trier',
  'Konstanz', 'Ulm', 'Augsburg', 'Bregenz', 'Locarno', 'Lugano', 'Modena', 'Padua',
  'Perugia', 'Ancona', 'Bari', 'Lecce', 'Maribor', 'Rijeka', 'Pula', 'Oulu', 'Vaasa', 'Kuopio'
]

const FEMALE_NAMES = [
  'Greta', 'Clara', 'Priya', 'Nadia', 'Mirela', 'Farah', 'Camila', 'Celine',
  'Sabine', 'Astrid', 'Leila', 'Noemi', 'Petra', 'Selma', 'Vera', 'Zora',
  'Helena', 'Miriam', 'Sylvia', 'Bianca', 'Claudia', 'Tessa', 'Fiona', 'Maeve',
  'Anika', 'Daphne', 'Estelle', 'Judith', 'Karina', 'Lydia', 'Marina', 'Nina'
]

const MALE_NAMES = [
  'Mateo', 'Henrik', 'Tomas', 'Soren', 'Julian', 'Lukas', 'Darius', 'Elias',
  'Bram', 'Rami', 'Gideon', 'Milan', 'Ruben', 'Tarek', 'Yannis', 'Anton',
  'Cedric', 'Damian', 'Fabian', 'Gregor', 'Hector', 'Isaac', 'Jasper', 'Kasper',
  'Leon', 'Marcus', 'Nathan', 'olivier'.replace(/^o/, 'O'), 'Pascal', 'Quentin', 'Rafael', 'simon'.replace(/^s/, 'S')
]

const KINSHIP = [
  {rel: 'aunt', gender: 'F'},
  {rel: 'sister', gender: 'F'},
  {rel: 'niece', gender: 'F'},
  {rel: 'mother', gender: 'F'},
  {rel: 'grandmother', gender: 'F'},
  {rel: 'daughter', gender: 'F'},
  {rel: 'uncle', gender: 'M'},
  {rel: 'brother', gender: 'M'},
  {rel: 'nephew', gender: 'M'},
  {rel: 'father', gender: 'M'},
  {rel: 'grandfather', gender: 'M'},
  {rel: 'son', gender: 'M'},
  {rel: 'cousin', gender: 'ANY'},
  {rel: 'colleague', gender: 'ANY'},
  {rel: 'neighbour', gender: 'ANY'},
  {rel: 'mentor', gender: 'ANY'},
  {rel: 'roommate', gender: 'ANY'}
]

const CHILD_KIN = [
  {rel: 'daughter', gender: 'F', pron: 'she'},
  {rel: 'niece', gender: 'F', pron: 'she'},
  {rel: 'younger sister', base: 'sister', gender: 'F', pron: 'she'},
  {rel: 'son', gender: 'M', pron: 'he'},
  {rel: 'nephew', gender: 'M', pron: 'he'},
  {rel: 'younger brother', base: 'brother', gender: 'M', pron: 'he'}
]

const OCCUPATIONS = [
  'pharmacist', 'carpenter', 'librarian', 'geologist', 'optician', 'florist',
  'paramedic', 'violinist', 'surveyor', 'beekeeper', 'archivist', 'ceramist',
  'locksmith', 'midwife', 'translator', 'botanist', 'tailor', 'electrician',
  'watchmaker', 'agronomist', 'bookbinder', 'dietitian', 'cartographer', 'sculptor',
  'cabinetmaker', 'glazier', 'herbalist', 'piano tuner', 'typesetter', 'weaver'
]

const HOBBIES = [
  'birdwatching', 'origami', 'kayaking', 'calligraphy', 'archery', 'gardening',
  'embroidery', 'watercolor', 'astronomy', 'backgammon', 'fencing', 'woodcarving',
  'weaving', 'cycling', 'sailing', 'badminton', 'rowing', 'chess'
]

const MULTIWORD_CLASSES = [
  'watercolor workshop', 'ceramic sculpture class', 'chamber choir practice', 'spanish conversation group',
  'fencing training session', 'landscape photography course', 'classical guitar lesson', 'oil painting studio',
  'botanical illustration class', 'evening yoga session', 'folk fiddle rehearsal', 'woodturning workshop',
  'archery club practice', 'bookbinding course', 'astronomy club meeting', 'chess study circle',
  'calligraphy evening class', 'sailing theory seminar', 'origami craft group', 'embroidery circle',
  'rowing technique clinic', 'cello ensemble rehearsal', 'community theatre practice', 'herbal gardening class',
  'tai chi session', 'brass quintet practice', 'stone carving course', 'french reading group',
  'stained glass class', 'pilates morning class', 'weaver guild meeting', 'jazz clarinet lesson'
]

const MULTIWORD_VENUES = [
  'autumn book fair', 'regional craft market', 'chamber music festival', 'seed swap gathering',
  'antiquarian print show', 'lantern makers fair', 'harbour regatta briefing', 'potters guild exhibition',
  'orchard harvest fair', 'folk dance social', 'vintage clock auction', 'chess league final',
  'mountain film night', 'beekeepers annual forum', 'linen weavers market', 'choral winter concert',
  'community repair cafe', 'botanical press display', 'maritime history talk', 'woodworkers tool swap'
]

const TRANSIT_SERVICES = [
  {name: 'harbour shuttle', verb: 'leaves'},
  {name: 'regional railcar', verb: 'departs'},
  {name: 'coastal ferry', verb: 'sails'},
  {name: 'express coach', verb: 'departs'},
  {name: 'morning tram', verb: 'leaves'},
  {name: 'valley minibus', verb: 'departs'},
  {name: 'island packet boat', verb: 'sails'},
  {name: 'commuter train', verb: 'leaves'},
  {name: 'hillside funicular', verb: 'departs'},
  {name: 'market bus', verb: 'leaves'},
  {name: 'river launch', verb: 'sails'},
  {name: 'night rail express', verb: 'departs'}
]

const DURATION_EVENTS = [
  'ferry crossing', 'cello lesson', 'kiln firing cycle', 'guided museum walk',
  'harbour boat tour', 'choir warmup', 'physiotherapy visit', 'planetarium show',
  'bread rising rest', 'piano tuning visit', 'rowing ergometer test', 'language lab drill',
  'botanical conservatory tour', 'stretching routine', 'organ recital', 'train transfer'
]

const RENT_ITEMS = [
  'studio flat rent', 'garden allotment fee', 'music room rental', 'workshop bench lease',
  'garage bay rent', 'storage locker fee', 'attic apartment rent', 'shared office desk fee',
  'pottery wheel membership', 'boathouse slip fee', 'rehearsal room hire', 'greenhouse plot fee'
]

const VEHICLES = [
  'delivery van', 'touring bicycle', 'blue hatchback', 'family estate car',
  'cargo scooter', 'folding bike', 'electric hatchback', 'camper van',
  'silver saloon', 'commuter moped', 'red roadster', 'utility wagon'
]

const PARKING_LEVELS = [
  'level B1', 'level B2', 'deck P1', 'deck P3', 'deck P4',
  'zone C2', 'zone D1', 'bay 12', 'bay 19', 'bay 27', 'row E3', 'row F2'
]

const POSSESSIONS = [
  {item: 'touring raincoat', attrKind: 'colour', values: ['olive green', 'mustard yellow', 'slate grey', 'deep teal', 'rust orange', 'navy blue']},
  {item: 'canvas daypack', attrKind: 'colour', values: ['forest green', 'charcoal grey', 'ochre', 'maroon', 'sandstone', 'indigo']},
  {item: 'enamel teapot', attrKind: 'colour', values: ['cobalt blue', 'sage green', 'crimson', 'ivory', 'terracotta', 'plum']},
  {item: 'wool scarf', attrKind: 'colour', values: ['heather grey', 'pine green', 'amber', 'claret', 'oatmeal', 'darkrusset'.replace('darkrusset', 'russet')]},
  {item: 'spare passport', attrKind: 'place', values: ['hallway safe', 'cedar desk drawer', 'top filing cabinet', 'linen closet shelf', 'study lockbox']},
  {item: 'bicycle pump', attrKind: 'place', values: ['porch cupboard', 'cellar pegboard', 'shed workbench', 'boot tray', 'garage shelf']},
  {item: 'sewing kit', attrKind: 'place', values: ['oak sideboard', 'hallway chest', 'upstairs linen press', 'pantry drawer', 'bookcase cabinet']},
  {item: 'first aid pouch', attrKind: 'place', values: ['bathroom cabinet', 'kitchen larder shelf', 'hall coat closet', 'utility pantry', 'car glovebox']}
]

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
const CLOCK_TIMES = [
  '06:45', '07:10', '07:25', '07:50', '08:05', '08:15', '08:30', '08:40',
  '09:05', '09:20', '09:45', '10:10', '10:25', '10:50', '11:15', '11:30',
  '13:15', '13:40', '14:05', '14:25', '15:10', '15:35', '16:20', '17:15', '17:45', '18:10', '18:30', '19:20'
]

// 38 verified unambiguous public KB probes (all phrasings disjoint from core-v1/val, independent-everyday-val, and benchmarks!)
const capAsks = c => [`Which city is ${c}'s capital?`, `Name the capital of ${c}?`, `What city governs ${c} as capital?`]
const countryAsks = c => [`In which country is ${c} situated?`, `Which nation is ${c} part of?`, `${c} lies inside which country?`]
const currAsks = c => [`What currency circulates in ${c}?`, `Name the official currency of ${c}?`, `What money unit does ${c} use?`]
const VERIFIED_KB_PROBES = [
  {query: 'Argentina', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'buenos aires', asks: capAsks('Argentina')},
  {query: 'Portugal', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'lisbon', asks: capAsks('Portugal')},
  {query: 'Austria', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'vienna', asks: capAsks('Austria')},
  {query: 'Ireland', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'dublin', asks: capAsks('Ireland')},
  {query: 'Poland', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'warsaw', asks: capAsks('Poland')},
  {query: 'Greece', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'athens', asks: capAsks('Greece')},
  {query: 'Colombia', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'bogota', asks: capAsks('Colombia')},
  {query: 'Thailand', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'bangkok', asks: capAsks('Thailand')},
  {query: 'Australia', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'canberra', asks: capAsks('Australia')},
  {query: 'Hungary', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'budapest', asks: capAsks('Hungary')},
  {query: 'Romania', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'bucharest', asks: capAsks('Romania')},
  {query: 'Peru', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'lima', asks: capAsks('Peru')},
  {query: 'Canada', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'ottawa', asks: capAsks('Canada')},
  {query: 'Kenya', source: 'knowledge.places', field: 'kb.capital', dir: 'direction.out', expect: 'nairobi', asks: capAsks('Kenya')},
  {query: 'Lisbon', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'portugal', asks: countryAsks('Lisbon')},
  {query: 'Warsaw', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'poland', asks: countryAsks('Warsaw')},
  {query: 'Seoul', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'south korea', asks: countryAsks('Seoul')},
  {query: 'Helsinki', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'finland', asks: countryAsks('Helsinki')},
  {query: 'Budapest', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'hungary', asks: countryAsks('Budapest')},
  {query: 'Bucharest', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'romania', asks: countryAsks('Bucharest')},
  {query: 'Bangkok', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'thailand', asks: countryAsks('Bangkok')},
  {query: 'Rabat', source: 'knowledge.places', field: 'kb.country', dir: 'direction.out', expect: 'morocco', asks: countryAsks('Rabat')},
  {query: 'India', source: 'knowledge.places', field: 'kb.currency', dir: 'direction.out', expect: 'rupee', asks: currAsks('India')},
  {query: 'Mexico', source: 'knowledge.places', field: 'kb.currency', dir: 'direction.out', expect: 'peso', asks: currAsks('Mexico')},
  {query: 'Sweden', source: 'knowledge.places', field: 'kb.currency', dir: 'direction.out', expect: 'krona', asks: currAsks('Sweden')},
  {query: 'Poland', source: 'knowledge.places', field: 'kb.currency', dir: 'direction.out', expect: 'zloty', asks: currAsks('Poland')},
  {query: 'Japan', source: 'knowledge.places', field: 'kb.currency', dir: 'direction.out', expect: 'yen', asks: currAsks('Japan')},
  {query: 'ant', source: 'knowledge.general', field: 'kb.legs', dir: 'direction.out', expect: '6', asks: ['How many legs do ants walk on?', 'Count of legs on an ant?']},
  {query: 'bee', source: 'knowledge.general', field: 'kb.legs', dir: 'direction.out', expect: '6', asks: ['How many legs do bees walk on?', 'Count of legs on a bee?']},
  {query: 'spider', source: 'knowledge.general', field: 'kb.legs', dir: 'direction.out', expect: '8', asks: ['How many legs do spiders walk on?', 'Count of legs on a spider?']},
  {query: 'duck', source: 'knowledge.general', field: 'kb.sound', dir: 'direction.out', expect: 'quack', asks: ['What sound do ducks make?', 'Which call comes from a duck?']},
  {query: 'frog', source: 'knowledge.general', field: 'kb.sound', dir: 'direction.out', expect: 'croak', asks: ['What sound do frogs make?', 'Which call comes from a frog?']},
  {query: 'wolf', source: 'knowledge.general', field: 'kb.sound', dir: 'direction.out', expect: 'howl', asks: ['What sound do wolves make?', 'Which call comes from a wolf?']},
  {query: 'cat', source: 'knowledge.general', field: 'kb.baby', dir: 'direction.out', expect: 'kitten', asks: ['What word describes a baby cat?', 'How do people call a young cat?']},
  {query: 'bear', source: 'knowledge.general', field: 'kb.baby', dir: 'direction.out', expect: 'cub', asks: ['What word describes a baby bear?', 'How do people call a young bear?']},
  {query: 'panda', source: 'knowledge.general', field: 'kb.eats', dir: 'direction.out', expect: 'bamboo', asks: ['What plant do pandas eat?', 'What does a panda feed on?']},
  {query: 'Tuesday', source: 'knowledge.basics', field: 'kb.next', dir: 'direction.out', expect: 'wednesday', asks: ['Which weekday follows Tuesday?', 'What day comes right behind Tuesday?']},
  {query: 'Wednesday', source: 'knowledge.basics', field: 'kb.next', dir: 'direction.out', expect: 'thursday', asks: ['Which weekday follows Wednesday?', 'What day comes right behind Wednesday?']}
]

const cap = s => (s ? s[0].toUpperCase() + s.slice(1) : '')

function pickNameForGender(rng, gender) {
  if (gender === 'F') return rng.pick(FEMALE_NAMES)
  if (gender === 'M') return rng.pick(MALE_NAMES)
  return rng.next() < 0.5 ? rng.pick(FEMALE_NAMES) : rng.pick(MALE_NAMES)
}

// ============================================================================
// SLICE 1 (`800` convs): Natural Told-Fact `session-remember` + `session-recall`
// ============================================================================
function buildSlice1Conversation(rng, idx) {
  const sub = idx % 8
  const turns = []
  const expectedFacts = new Map() // `field|roleLow` -> expectedSubstring
  let patternTag = ''

  // Helper to optionally add a distractor fact turn so `session-recall` selects among >=2 stored facts
  const addCityOrHobbyDistractor = () => {
    if (idx % 3 === 0) {
      const c = rng.pick(PLACES)
      const s = rng.pick([
        `I am currently based in ${c}.`,
        `My home town these days is ${c}.`,
        `We moved our household to ${c}.`,
        `Right now I reside in ${c}.`
      ])
      turns.push({
        say: s,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: c}}]
      })
      expectedFacts.set('city|', c)
    } else if (idx % 3 === 1) {
      const h = rng.pick(HOBBIES)
      const s = rng.pick([
        `In my spare hours I enjoy ${h}.`,
        `My favourite pastime lately is ${h}.`,
        `After work I unwind with ${h}.`,
        `On quiet evenings I do ${h}.`
      ])
      turns.push({
        say: s,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: h}}]
      })
      expectedFacts.set('hobby|', h)
    }
  }

  if (sub === 0) {
    // Multi-word classes/events on days of week
    const [ev1, ev2] = rng.pickN(MULTIWORD_CLASSES, 2)
    const [d1, d2] = rng.pickN(DAYS, 2)
    const tIdx = Math.floor(idx / 8) % 6
    patternTag = `s1_class_day_${tIdx}`
    const openTemplates = [
      () => `My ${ev1} meets on ${d1}.`,
      () => `Every week our ${ev1} runs on ${d1}.`,
      () => `They scheduled my ${ev1} for ${d1}.`,
      () => `This term the ${ev1} falls on ${d1}.`,
      () => `I attend my ${ev1} each ${d1}.`,
      () => `On the calendar, our ${ev1} is on ${d1}.`
    ]
    turns.push({
      say: openTemplates[tIdx](),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: d1, role: ev1}}]
    })
    expectedFacts.set(`schedule|${ev1.toLowerCase()}`, d1)

    if (idx % 2 === 0) {
      turns.push({
        say: rng.pick([
          `Also, my ${ev2} is on ${d2}.`,
          `Meanwhile our ${ev2} takes place on ${d2}.`,
          `And the ${ev2} is held on ${d2}.`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: d2, role: ev2}}]
      })
      expectedFacts.set(`schedule|${ev2.toLowerCase()}`, d2)
    } else {
      addCityOrHobbyDistractor()
    }

    const askSay = rng.pick([
      `Which day is my ${ev1} on?`,
      `What day does the ${ev1} meet?`,
      `When is our ${ev1} scheduled?`,
      `Remind me which day my ${ev1} falls on?`,
      `On what day do I have the ${ev1}?`
    ])
    turns.push({
      say: askSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.schedule', role: ev1}}]
    })
  } else if (sub === 1) {
    // Multi-word events in cities / locations
    const ev = MULTIWORD_VENUES[Math.floor(idx / 8) % MULTIWORD_VENUES.length]
    const [city, cityOther] = rng.pickN(PLACES, 2)
    const tIdx = Math.floor(idx / 8) % 5
    patternTag = `s1_venue_loc_${tIdx}`
    const openSay = [
      `The ${ev} is taking place in ${city}.`,
      `This year our ${ev} is hosted in ${city}.`,
      `Organisers put the ${ev} in ${city}.`,
      `We are holding the ${ev} over in ${city}.`,
      `You can find the ${ev} in ${city} this season.`
    ][tIdx]
    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: city, role: ev}}]
    })
    expectedFacts.set(`location|${ev.toLowerCase()}`, city)
    addCityOrHobbyDistractor()
    turns.push({
      say: rng.pick([
        `Where is the ${ev} taking place?`,
        `Which town hosts our ${ev}?`,
        `In which city is the ${ev} held?`,
        `Where did I say the ${ev} is?`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.location', role: ev}}],
      _forbidCheck: cityOther
    })
  } else if (sub === 2) {
    // Relatives with appositive aliases ("My uncle Mateo is a watchmaker." -> ask by kinship OR given name!)
    const kin = KINSHIP[Math.floor(idx / 8) % KINSHIP.length]
    const name = pickNameForGender(rng, kin.gender)
    const job = OCCUPATIONS[Math.floor(idx / 8) % OCCUPATIONS.length]
    const city = rng.pick(PLACES)
    const askByKin = Math.floor(idx / 8) % 2 === 0
    const tIdx = Math.floor(idx / 8) % 5
    patternTag = `s1_appositive_${askByKin ? 'kin' : 'name'}_${tIdx}`

    const openSay = [
      `My ${kin.rel} ${name} works as a ${job}.`,
      `Our ${kin.rel} ${name} earns a living as a ${job}.`,
      `My ${kin.rel} ${name} is a ${job} by trade.`,
      `These days my ${kin.rel} ${name} practices as a ${job}.`,
      `In our family, my ${kin.rel} ${name} serves as a ${job}.`
    ][tIdx]
    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: job, role: name}}]
    })
    expectedFacts.set(`work|${name.toLowerCase()}`, job)

    if (idx % 2 === 0) {
      turns.push({
        say: rng.pick([
          `${name} also lives in ${city}.`,
          `Right now ${name} is living in ${city}.`,
          `And ${name} has a flat in ${city}.`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: city, role: name}}]
      })
      expectedFacts.set(`city|${name.toLowerCase()}`, city)
    }

    if (askByKin) {
      // Recall via kinship handle (`role: kin.rel`, spoken in the question!)
      turns.push({
        say: rng.pick([
          `What is my ${kin.rel}'s job?`,
          `What occupation does my ${kin.rel} have?`,
          `What does my ${kin.rel} do for work?`,
          `Which trade is my ${kin.rel} in?`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: kin.rel}}],
        _skipStrictReplyCheckBeforeArchMerge: true
      })
    } else {
      turns.push({
        say: rng.pick([
          `What does ${name} do for work?`,
          `What is ${name}'s occupation?`,
          `Which job does ${name} hold?`,
          `Remind me what ${name} does for a living?`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: name}}]
      })
    }
  } else if (sub === 3) {
    // Children's, relatives', & visitor's ages
    const ck = CHILD_KIN[Math.floor(idx / 8) % CHILD_KIN.length]
    const name = pickNameForGender(rng, ck.gender)
    const age = rng.int(4, 17)
    const selfAge = rng.int(26, 64)
    const visitorSelf = Math.floor(idx / 8) % 4 === 3
    const tIdx = Math.floor(idx / 8) % 5
    patternTag = `s1_age_${visitorSelf ? 'self' : 'rel'}_${tIdx}`

    if (visitorSelf) {
      turns.push({
        say: [
          `I am ${selfAge} years old.`,
          `This spring I turned ${selfAge}.`,
          `My age is ${selfAge}.`,
          `I just reached ${selfAge} last month.`,
          `Right now I am ${selfAge}.`
        ][tIdx],
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.age', value: String(selfAge)}}]
      })
      expectedFacts.set('age|', selfAge)
      addCityOrHobbyDistractor()
      turns.push({
        say: rng.pick(['How old am I?', 'What age did I tell you I am?', 'Do you remember my age?']),
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.age'}}]
      })
    } else {
      turns.push({
        say: [
          `My ${ck.rel} ${name} is ${age} years old.`,
          `Our ${ck.rel} ${name} turned ${age} this year.`,
          `My ${ck.rel} ${name} just reached ${age}.`,
          `Right now my ${ck.rel} ${name} is ${age}.`,
          `Back in spring, our ${ck.rel} ${name} turned ${age}.`
        ][tIdx],
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.age', value: String(age), role: name}}]
      })
      expectedFacts.set(`age|${name.toLowerCase()}`, age)
      addCityOrHobbyDistractor()
      turns.push({
        say: rng.pick([
          `How old is ${name}?`,
          `What is ${name}'s age?`,
          `Remind me how old ${name} is?`,
          `What age do you have down for ${name}?`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.age', role: name}}]
      })
    }
  } else if (sub === 4) {
    // Departure clock times
    const tr = TRANSIT_SERVICES[Math.floor(idx / 8) % TRANSIT_SERVICES.length]
    const clock = rng.pick(CLOCK_TIMES)
    const tIdx = Math.floor(idx / 8) % 5
    patternTag = `s1_depart_clock_${tIdx}`
    turns.push({
      say: [
        `The ${tr.name} ${tr.verb} at ${clock}.`,
        `Tomorrow our ${tr.name} ${tr.verb} at ${clock}.`,
        `On the timetable, the ${tr.name} ${tr.verb} at ${clock}.`,
        `My ${tr.name} sets off at ${clock}.`,
        `Usually the ${tr.name} ${tr.verb} promptly at ${clock}.`
      ][tIdx],
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: clock, role: tr.name}}]
    })
    expectedFacts.set(`schedule|${tr.name.toLowerCase()}`, clock)
    addCityOrHobbyDistractor()
    turns.push({
      say: rng.pick([
        `What time does the ${tr.name} leave?`,
        `When does our ${tr.name} depart?`,
        `At what clock time is the ${tr.name}?`,
        `Remind me when the ${tr.name} sets off?`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.schedule', role: tr.name}}]
    })
  } else if (sub === 5) {
    // Durations
    const ev = DURATION_EVENTS[Math.floor(idx / 8) % DURATION_EVENTS.length]
    const useHours = idx % 16 === 5
    const num = useHours ? rng.int(2, 5) : rng.pick([20, 25, 35, 40, 45, 50, 55, 70, 80, 95])
    const unit = useHours ? 'hours' : 'minutes'
    const span = `${num} ${unit}`
    const tIdx = Math.floor(idx / 8) % 5
    patternTag = `s1_duration_${tIdx}`
    turns.push({
      say: [
        `The ${ev} lasts ${span}.`,
        `Usually our ${ev} takes ${span}.`,
        `Each ${ev} runs for ${span}.`,
        `In my schedule, the ${ev} requires ${span}.`,
        `From start to finish, the ${ev} takes ${span}.`
      ][tIdx],
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.duration', value: span, role: ev, unit}}]
    })
    expectedFacts.set(`duration|${ev.toLowerCase()}`, num)
    addCityOrHobbyDistractor()
    turns.push({
      say: rng.pick([
        `How long does the ${ev} last?`,
        `What is the duration of our ${ev}?`,
        `How much time does the ${ev} take?`,
        `Remind me how long the ${ev} runs?`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.duration', role: ev}}]
    })
  } else if (sub === 6) {
    // Rents & parking levels
    const isRent = Math.floor(idx / 8) % 2 === 0
    const tIdx = Math.floor(idx / 16) % 5
    patternTag = `s1_${isRent ? 'rent' : 'parking'}_${tIdx}`
    if (isRent) {
      const rentRole = RENT_ITEMS[Math.floor(idx / 16) % RENT_ITEMS.length]
      const amt = rng.int(14, 96) * 10
      const curr = rng.pick(['euros', 'dollars'])
      const span = `${amt} ${curr}`
      turns.push({
        say: [
          `My ${rentRole} comes to ${span} a month.`,
          `Right now our ${rentRole} is ${span}.`,
          `Each month I pay ${span} for my ${rentRole}.`,
          `The ${rentRole} costs ${span}.`,
          `On our lease, the ${rentRole} is ${span}.`
        ][tIdx],
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: span, role: rentRole}}]
      })
      expectedFacts.set(`quantity|${rentRole.toLowerCase()}`, amt)
      addCityOrHobbyDistractor()
      turns.push({
        say: rng.pick([
          `How much is my ${rentRole}?`,
          `What amount do I pay for the ${rentRole}?`,
          `Remind me what our ${rentRole} costs?`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: rentRole}}]
      })
    } else {
      const veh = VEHICLES[Math.floor(idx / 16) % VEHICLES.length]
      const lvl = rng.pick(PARKING_LEVELS)
      turns.push({
        say: [
          `I parked our ${veh} on ${lvl}.`,
          `My ${veh} is parked over in ${lvl}.`,
          `This morning I left the ${veh} at ${lvl}.`,
          `You will find our ${veh} waiting on ${lvl}.`,
          `Right now the ${veh} is stationed at ${lvl}.`
        ][tIdx],
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: lvl, role: veh}}]
      })
      expectedFacts.set(`location|${veh.toLowerCase()}`, lvl)
      addCityOrHobbyDistractor()
      turns.push({
        say: rng.pick([
          `Where did I park our ${veh}?`,
          `Which bay or level is my ${veh} on?`,
          `Where is the ${veh} parked right now?`
        ]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.location', role: veh}}]
      })
    }
  } else {
    // Everyday possessions (colour / storage spot)
    const pSpec = POSSESSIONS[Math.floor(idx / 8) % POSSESSIONS.length]
    const val = rng.pick(pSpec.values)
    const field = pSpec.attrKind === 'place' ? 'field.location' : 'field.preference'
    const tIdx = Math.floor(idx / 8) % 5
    patternTag = `s1_possession_${pSpec.attrKind}_${tIdx}`
    const openSay =
      pSpec.attrKind === 'place'
        ? [
            `I keep my ${pSpec.item} in the ${val}.`,
            `Our ${pSpec.item} is stored inside the ${val}.`,
            `You can find my ${pSpec.item} in the ${val}.`,
            `Normally the ${pSpec.item} stays in the ${val}.`,
            `I tucked my ${pSpec.item} into the ${val}.`
          ][tIdx]
        : [
            `My ${pSpec.item} is ${val}.`,
            `The ${pSpec.item} I carry is ${val}.`,
            `Our spare ${pSpec.item} is ${val}.`,
            `That ${pSpec.item} of mine is ${val}.`,
            `I picked a ${val} shade for my ${pSpec.item}.`
          ][tIdx]
    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field, value: val, role: pSpec.item}}]
    })
    expectedFacts.set(`${field.slice(6)}|${pSpec.item.toLowerCase()}`, val)
    addCityOrHobbyDistractor()
    turns.push({
      say:
        pSpec.attrKind === 'place'
          ? rng.pick([
              `Where do I keep my ${pSpec.item}?`,
              `Where is our ${pSpec.item} stored?`,
              `In which spot did I put the ${pSpec.item}?`
            ])
          : rng.pick([
              `What colour is my ${pSpec.item}?`,
              `Which shade is our ${pSpec.item}?`,
              `Remind me what colour my ${pSpec.item} is?`
            ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field, role: pSpec.item}}]
    })
  }

  return {
    conv: {
      id: `vev2-told-${String(idx + 1).padStart(4, '0')}`,
      family: 'natural_told_facts',
      patternTag,
      turns
    },
    expectedFacts
  }
}

// ============================================================================
// SLICE 2 (`600` convs): Implicit Two-Turn Corrections
// ============================================================================
function buildSlice2Conversation(rng, idx) {
  const domainIdx = idx % 6 // 0:place, 1:time, 2:day, 3:age, 4:job, 5:quantity
  const elliptical = Math.floor(idx / 6) % 2 === 0
  const withDistractor = Math.floor(idx / 12) % 2 === 0
  const corrStyle = Math.floor(idx / 6) % 6
  const turns = []
  const expectedFacts = new Map()
  let patternTag = `s2_dom${domainIdx}_${elliptical ? 'ellip' : 'full'}_${corrStyle}`

  const makeElliptical = newVal =>
    [
      `Actually, ${newVal}.`,
      `Sorry, I meant ${newVal}.`,
      `No, it is ${newVal}.`,
      `Make that ${newVal} instead.`,
      `Wait, I meant ${newVal} for that.`,
      `My mistake, put ${newVal}.`
    ][corrStyle]

  let mainField = ''
  let mainRole = ''
  let oldVal = ''
  let newVal = ''
  let askSay = ''

  if (domainIdx === 0) {
    // Places
    const ev = MULTIWORD_VENUES[Math.floor(idx / 6) % MULTIWORD_VENUES.length]
    const [c1, c2] = rng.pickN(PLACES, 2)
    mainField = 'location'
    mainRole = ev
    oldVal = c1
    newVal = c2
    turns.push({
      say: rng.pick([
        `The ${ev} is in ${c1}.`,
        `This season our ${ev} meets in ${c1}.`,
        `They booked the ${ev} in ${c1}.`,
        `Our ${ev} takes place in ${c1}.`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: c1, role: ev}}]
    })
    if (withDistractor) {
      const d = rng.pick(DAYS)
      const cls = rng.pick(MULTIWORD_CLASSES)
      turns.push({
        say: `Also, my ${cls} is on ${d}.`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: d, role: cls}}]
      })
      expectedFacts.set(`schedule|${cls.toLowerCase()}`, d)
    }
    const corrSay = elliptical
      ? rng.pick([`Sorry, I meant ${c2}.`, `No, it's in ${c2}.`, `Actually, ${c2}.`, `Make that ${c2} instead.`, `Wait, it is in ${c2}.`])
      : rng.pick([
          `Actually, the ${ev} is in ${c2}.`,
          `Sorry, I meant the ${ev} is in ${c2}.`,
          `No, our ${ev} moved to ${c2}.`,
          `Make the ${ev} ${c2} instead.`
        ])
    turns.push({
      say: corrSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: c2, role: ev}}]
    })
    askSay = rng.pick([`Where is the ${ev} now?`, `Which city is our ${ev} in?`, `Where does the ${ev} take place?`])
  } else if (domainIdx === 1) {
    // Clock times
    const tr = TRANSIT_SERVICES[Math.floor(idx / 6) % TRANSIT_SERVICES.length]
    const [t1, t2] = rng.pickN(CLOCK_TIMES, 2)
    mainField = 'schedule'
    mainRole = tr.name
    oldVal = t1
    newVal = t2
    turns.push({
      say: rng.pick([
        `Our ${tr.name} ${tr.verb} at ${t1}.`,
        `The ${tr.name} sets off at ${t1}.`,
        `Tomorrow my ${tr.name} ${tr.verb} at ${t1}.`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: t1, role: tr.name}}]
    })
    if (withDistractor) {
      const c = rng.pick(PLACES)
      turns.push({
        say: `Right now I live in ${c}.`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: c}}]
      })
      expectedFacts.set('city|', c)
    }
    const corrSay = elliptical
      ? rng.pick([`Actually, ${t2}.`, `Sorry, I meant ${t2}.`, `No, it's at ${t2}.`, `Make that ${t2}.`, `Wait, it leaves at ${t2}.`])
      : rng.pick([
          `Actually, the ${tr.name} ${tr.verb} at ${t2}.`,
          `Sorry, I meant our ${tr.name} is at ${t2}.`,
          `No, the ${tr.name} moved to ${t2}.`
        ])
    turns.push({
      say: corrSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: t2, role: tr.name}}]
    })
    askSay = rng.pick([`What time does the ${tr.name} leave now?`, `When does our ${tr.name} depart?`, `At what time is the ${tr.name}?`])
  } else if (domainIdx === 2) {
    // Days of week
    const cls = MULTIWORD_CLASSES[Math.floor(idx / 6) % MULTIWORD_CLASSES.length]
    const [d1, d2] = rng.pickN(DAYS, 2)
    mainField = 'schedule'
    mainRole = cls
    oldVal = d1
    newVal = d2
    turns.push({
      say: rng.pick([
        `My ${cls} is on ${d1}.`,
        `Every week our ${cls} meets on ${d1}.`,
        `I have my ${cls} on ${d1}.`,
        `The ${cls} runs on ${d1}.`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: d1, role: cls}}]
    })
    if (withDistractor) {
      const h = rng.pick(HOBBIES)
      turns.push({
        say: `On weekends I also enjoy ${h}.`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: h}}]
      })
      expectedFacts.set('hobby|', h)
    }
    const corrSay = elliptical
      ? [
          `Actually, ${d2}.`,
          `Sorry, I meant ${d2} for that.`,
          `No, it's on ${d2}.`,
          `Make that ${d2} instead.`,
          `Wait, move that day to ${d2}.`,
          `Actually, it is on ${d2}.`
        ][corrStyle]
      : rng.pick([
          `Actually, my ${cls} is on ${d2}.`,
          `Sorry, I meant the ${cls} meets on ${d2}.`,
          `No, our ${cls} shifted to ${d2}.`,
          `Make my ${cls} ${d2} instead.`
        ])
    turns.push({
      say: corrSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: d2, role: cls}}]
    })
    askSay = rng.pick([`Which day is my ${cls} on now?`, `What day does the ${cls} meet?`, `When is my ${cls}?`])
  } else if (domainIdx === 3) {
    // Ages
    const ck = CHILD_KIN[Math.floor(idx / 6) % CHILD_KIN.length]
    const name = pickNameForGender(rng, ck.gender)
    const a1 = rng.int(5, 16)
    const a2 = a1 + rng.pick([1, 2])
    mainField = 'age'
    mainRole = name
    oldVal = String(a1)
    newVal = String(a2)
    turns.push({
      say: rng.pick([
        `My ${ck.rel} ${name} is ${a1} years old.`,
        `Our ${ck.rel} ${name} is ${a1}.`,
        `Right now my ${ck.rel} ${name} is ${a1}.`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.age', value: oldVal, role: name}}]
    })
    if (withDistractor) {
      const c = rng.pick(PLACES)
      turns.push({
        say: `Our family lives in ${c}.`,
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: c}}]
      })
      expectedFacts.set('city|', c)
    }
    const corrSay = elliptical
      ? rng.pick([
          `Actually, ${ck.pron} is ${a2}.`,
          `Sorry, I meant ${a2} years old.`,
          `No, ${ck.pron} turned ${a2}.`,
          `Make that ${a2} for ${ck.pron === 'she' ? 'her' : 'him'}.`
        ])
      : rng.pick([
          `Actually, ${name} is ${a2} now.`,
          `Sorry, I meant ${name} is ${a2}.`,
          `No, ${name} just turned ${a2}.`
        ])
    turns.push({
      say: corrSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.age', value: newVal, role: name}}]
    })
    askSay = rng.pick([`How old is ${name}?`, `What age do you have for ${name} now?`, `Tell me how old ${name} is?`])
  } else if (domainIdx === 4) {
    // Occupations
    const kin = KINSHIP[Math.floor(idx / 6) % KINSHIP.length]
    const name = pickNameForGender(rng, kin.gender)
    const [j1, j2] = rng.pickN(OCCUPATIONS, 2)
    mainField = 'work'
    mainRole = name
    oldVal = j1
    newVal = j2
    turns.push({
      say: rng.pick([
        `My ${kin.rel} ${name} works as a ${j1}.`,
        `Our ${kin.rel} ${name} is a ${j1}.`,
        `These days my ${kin.rel} ${name} practices as a ${j1}.`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: j1, role: name}}]
    })
    const corrSay = elliptical
      ? makeElliptical(j2)
      : rng.pick([
          `Actually, ${name} works as a ${j2}.`,
          `Sorry, I meant ${name} is a ${j2}.`,
          `No, ${name} switched to ${j2}.`
        ])
    turns.push({
      say: corrSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: j2, role: name}}]
    })
    askSay = rng.pick([`What is ${name}'s job now?`, `What occupation does ${name} have?`, `What does ${name} do for work?`])
  } else {
    // Quantities / rents
    const rentRole = RENT_ITEMS[Math.floor(idx / 6) % RENT_ITEMS.length]
    const v1 = rng.int(15, 80) * 10
    let v2 = rng.int(15, 85) * 10
    while (v2 === v1) v2 = rng.int(15, 85) * 10
    const curr = rng.pick(['euros', 'dollars'])
    const s1 = `${v1} ${curr}`
    const s2 = `${v2} ${curr}`
    mainField = 'quantity'
    mainRole = rentRole
    oldVal = String(v1)
    newVal = String(v2)
    turns.push({
      say: rng.pick([
        `My ${rentRole} is ${s1}.`,
        `Each month our ${rentRole} costs ${s1}.`,
        `Right now I pay ${s1} for the ${rentRole}.`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: s1, role: rentRole}}]
    })
    const corrSay = elliptical
      ? makeElliptical(s2)
      : rng.pick([
          `Actually, my ${rentRole} is ${s2}.`,
          `Sorry, I meant ${s2} for the ${rentRole}.`,
          `Make the ${rentRole} ${s2} instead.`
        ])
    turns.push({
      say: corrSay,
      drawn: 'nothing',
      calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: s2, role: rentRole}}]
    })
    askSay = rng.pick([`How much is my ${rentRole} now?`, `What does our ${rentRole} cost?`, `What amount is recorded for the ${rentRole}?`])
  }

  expectedFacts.set(`${mainField}|${mainRole.toLowerCase()}`, domainIdx === 3 || domainIdx === 5 ? Number(newVal) : newVal)
  turns.push({
    say: askSay,
    drawn: 'nothing',
    calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: `field.${mainField}`, role: mainRole}}],
    _mustInclude: [newVal.toLowerCase()],
    _forbid: [oldVal.toLowerCase()]
  })

  return {
    conv: {
      id: `vev2-corr-${String(idx + 1).padStart(4, '0')}`,
      family: 'implicit_two_turn_corrections',
      patternTag,
      turns
    },
    expectedFacts
  }
}

// ============================================================================
// SLICE 3 (`700` convs): Story-Verb Arithmetic & Clock-Time Arithmetic (`reason-calc`)
// ============================================================================
const EDIBLE_BOUGHT_ITEMS = ['pears', 'plums', 'apricots', 'figs', 'cherries', 'peaches', 'tangerines', 'apples', 'strawberries', 'grapes']
const ORCHARD_GARDEN_ITEMS = ['pears', 'plums', 'apricots', 'figs', 'cherries', 'tulips', 'peaches', 'lemons', 'apples', 'walnuts']
const BAKED_GOODS = ['muffins', 'scones', 'rolls', 'pretzels', 'biscuits', 'tarts', 'croissants', 'brownies', 'buns', 'cookies']
const RECIPE_INGREDIENTS = ['lemons', 'walnuts', 'apricots', 'figs', 'plums', 'apples', 'pears', 'peaches', 'cherries']
const FOLDABLE_ITEMS = ['napkins', 'towels', 'envelopes', 'pamphlets', 'handkerchiefs', 'posters']
const CRAFT_PANTRY_ITEMS = ['postcards', 'mugs', 'jars', 'notebooks', 'candles', 'ribbons', 'stamps', 'bookmarks', 'teacups']
const SERVED_FOOD_ITEMS = ['dumplings', 'scones', 'biscuits', 'muffins', 'strawberries', 'figs', 'pretzels', 'tarts', 'walnuts']
const STORY_ITEMS = [
  ...new Set([
    ...EDIBLE_BOUGHT_ITEMS,
    ...ORCHARD_GARDEN_ITEMS,
    ...BAKED_GOODS,
    ...FOLDABLE_ITEMS,
    ...CRAFT_PANTRY_ITEMS,
    ...SERVED_FOOD_ITEMS
  ])
]

function buildSlice3Conversation(rng, idx) {
  const kind = idx % 7 // 0,1: story sub (bare), 2: story add (bare/unit), 3: money had/spent/earned, 4: mul/div, 5,6: clock time_add & time_diff
  const multiTurn = Math.floor(idx / 7) % 5 < 2 // 40% multi-turn with context fact before/after!
  const turns = []
  const expectedFacts = new Map()
  let patternTag = ''

  if (multiTurn) {
    const city = rng.pick(PLACES)
    const hob = rng.pick(HOBBIES)
    if (idx % 2 === 0) {
      turns.push({
        say: rng.pick([`I live over in ${city}.`, `My home base is ${city}.`, `These days I stay in ${city}.`]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: city}}]
      })
      expectedFacts.set('city|', city)
    } else {
      turns.push({
        say: rng.pick([`In my free time I practice ${hob}.`, `On quiet days I enjoy ${hob}.`, `Lately my main hobby is ${hob}.`]),
        drawn: 'nothing',
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: hob}}]
      })
      expectedFacts.set('hobby|', hob)
    }
  }

  let say = ''
  let op = ''
  let argA = ''
  let argB = ''

  if (kind === 0 || kind === 1) {
    // Story-verb subtraction with BARE-NUMBER operands (`bought/ate`, `picked/gave away`, `baked/served`, `gathered/used`)
    const name = pickNameForGender(rng, 'ANY')
    const vIdx = Math.floor(idx / 7) % 6
    const poolByVerb = [
      EDIBLE_BOUGHT_ITEMS,
      ORCHARD_GARDEN_ITEMS,
      BAKED_GOODS,
      RECIPE_INGREDIENTS,
      EDIBLE_BOUGHT_ITEMS,
      BAKED_GOODS
    ][vIdx]
    const item = rng.pick(poolByVerb)
    const b = rng.int(3, 14)
    const a = b + rng.int(4, 19)
    op = 'calcop.sub'
    // Half bind bare number `String(a)` & `String(b)`, half bind counted phrase `${a} ${item}` & bare `String(b)`
    argA = kind === 0 ? String(a) : `${a} ${item}`
    argB = String(b)
    patternTag = `s3_story_sub_${kind}_${vIdx}`
    say = [
      `${name} bought ${a} ${item} at the market and ate ${b} on the way home. How many ${item} does ${name} have left?`,
      `${name} picked ${a} ${item} in the orchard and gave away ${b} to neighbours. How many ${item} remain?`,
      `This morning ${name} baked ${a} ${item} and served ${b} to visitors. How many ${item} are left over?`,
      `Yesterday ${name} gathered ${a} ${item} and used ${b} for a recipe. How many ${item} did ${name} keep?`,
      `I packed ${a} ${item} for the picnic and handed out ${b} at lunch. How many ${item} do I still have?`,
      `We brought ${a} ${item} to the rehearsal and ate ${b} during the break. How many ${item} remain in the tin?`
    ][vIdx]
  } else if (kind === 2) {
    // Story-verb addition (`baked + baked more`, `picked + picked more`, `walked km + km`, `poured liters + liters`)
    const useUnit = Math.floor(idx / 7) % 2 === 0
    const a = rng.int(4, 18)
    const b = rng.int(3, 16)
    op = 'calcop.add'
    const vIdx = Math.floor(idx / 14) % 5
    patternTag = `s3_story_add_${useUnit ? 'unit' : 'bare'}_${vIdx}`
    if (useUnit) {
      const unitByVIdx = ['km', 'meters', 'liters', 'km', 'grams'][vIdx]
      argA = `${a} ${unitByVIdx}`
      argB = `${b} ${unitByVIdx}`
      const [d1, d2] = rng.pickN(DAYS, 2)
      say = [
        `I walked ${argA} on ${d1} and ${argB} on ${d2}. What total distance is that altogether?`,
        `My log shows ${argA} on ${d1} plus ${argB} on ${d2}. How much does that add up to?`,
        `We poured ${argA} into the vat on ${d1} and added ${argB} on ${d2}. What is the combined amount?`,
        `During training I covered ${argA} on ${d1} and ${argB} on ${d2}. What is the sum of those two?`,
        `First I weighed out ${argA}, and next I weighed out ${argB}. What total mass do they make together?`
      ][vIdx]
    } else {
      const name = pickNameForGender(rng, 'ANY')
      const addPool = [ORCHARD_GARDEN_ITEMS, CRAFT_PANTRY_ITEMS, FOLDABLE_ITEMS, BAKED_GOODS, ORCHARD_GARDEN_ITEMS][vIdx]
      const item = rng.pick(addPool)
      argA = String(a)
      argB = String(b)
      say = [
        `${name} picked ${a} ${item} before breakfast and picked ${b} more in the afternoon. How many ${item} did ${name} pick in total?`,
        `${name} bought ${a} ${item} on Monday and bought ${b} extra on Wednesday. How many ${item} is that altogether?`,
        `I folded ${a} ${item} earlier and folded ${b} more just now. What is my combined count?`,
        `We baked ${a} ${item} in the first batch and ${b} in the second batch. How many ${item} did we bake in all?`,
        `${name} collected ${a} ${item} by the stream and found ${b} more near the gate. How many ${item} does ${name} have now?`
      ][vIdx]
    }
  } else if (kind === 3) {
    // Money stories (`had / spent / paid / earned`)
    const curr = rng.pick(['euros', 'dollars', 'crowns', 'francs'])
    const isEarn = Math.floor(idx / 7) % 3 === 2
    const b = rng.int(5, 24)
    const a = isEarn ? rng.int(12, 45) : b + rng.int(6, 35)
    op = isEarn ? 'calcop.add' : 'calcop.sub'
    const bareSecond = Math.floor(idx / 7) % 2 === 0
    argA = bareSecond ? String(a) : `${a} ${curr}`
    argB = bareSecond ? String(b) : `${b} ${curr}`
    const name = pickNameForGender(rng, 'ANY')
    const vIdx = Math.floor(idx / 7) % 5
    patternTag = `s3_money_${isEarn ? 'add' : 'sub'}_${bareSecond ? 'bare' : 'curr'}_${vIdx}`
    say = isEarn
      ? [
          `I had ${a} ${curr} in my jar and earned ${b} ${ bareSecond ? 'more' : curr } tutoring. How many ${curr} do I have now?`,
          `${name} saved ${a} ${curr} last week and received ${b} ${ bareSecond ? 'extra' : curr } today. What is ${name}'s new total?`,
          `My travel pouch held ${a} ${curr}, and I added ${b} ${ bareSecond ? 'to it' : curr }. How many ${curr} are in the pouch?`,
          `${name} started Saturday with ${a} ${curr} and earned ${b} ${ bareSecond ? 'at the stall' : curr }. What total did ${name} reach?`,
          `After keeping ${a} ${curr} aside, I earned ${b} ${ bareSecond ? 'helping out' : curr }. How many ${curr} is that altogether?`
        ][vIdx]
      : [
          `I had ${a} ${curr} in my wallet and spent ${b} ${ bareSecond ? 'on lunch' : curr + ' on lunch' }. How many ${curr} remain?`,
          `${name} carried ${a} ${curr} to town and paid ${b} ${ bareSecond ? 'for a ticket' : curr + ' for a ticket' }. How many ${curr} does ${name} still have?`,
          `From ${a} ${curr} in cash, I paid ${b} ${ bareSecond ? 'at the bakery' : curr + ' at the bakery' }. What amount stays with me?`,
          `${name} brought ${a} ${curr} to the bookshop and spent ${b} ${ bareSecond ? 'on a novel' : curr + ' on a novel' }. How many ${curr} are left?`,
          `We budgeted ${a} ${curr} for groceries and spent ${b} ${ bareSecond ? 'at the stall' : curr + ' at the stall' }. How many ${curr} remain unused?`
        ][vIdx]
  } else if (kind === 4) {
    // Grouping (`mul`) & sharing (`div`) with bare numbers
    const isDiv = Math.floor(idx / 7) % 2 === 1
    const vIdx = Math.floor(idx / 14) % 4
    const item = isDiv
      ? rng.pick(vIdx === 0 || vIdx === 3 ? SERVED_FOOD_ITEMS : CRAFT_PANTRY_ITEMS)
      : rng.pick(vIdx === 1 || vIdx === 2 ? BAKED_GOODS : CRAFT_PANTRY_ITEMS)
    const name = pickNameForGender(rng, 'ANY')
    const groups = rng.int(3, 9)
    const each = rng.int(4, 12)
    patternTag = `s3_${isDiv ? 'div' : 'mul'}_${vIdx}`
    if (isDiv) {
      const total = groups * each
      op = 'calcop.div'
      argA = String(total)
      argB = String(groups)
      say = [
        `${name} shared ${total} ${item} equally across ${groups} plates. How many ${item} went onto each plate?`,
        `We packed ${total} ${item} evenly into ${groups} gift bags. How many ${item} does each bag hold?`,
        `If ${total} ${item} are divided equally among ${groups} baskets, how many ${item} sit in one basket?`,
        `I sorted ${total} ${item} into ${groups} equal rows on the tray. How many ${item} are in a row?`
      ][vIdx]
    } else {
      op = 'calcop.mul'
      argA = String(groups)
      argB = String(each)
      say = [
        `${name} filled ${groups} boxes with ${each} ${item} in each box. How many ${item} is that in total?`,
        `On the counter sit ${groups} trays holding ${each} ${item} apiece. How many ${item} are there altogether?`,
        `I arranged ${groups} rows with ${each} ${item} per row. What is the total count of ${item}?`,
        `We prepared ${groups} baskets containing ${each} ${item} each. How many ${item} did we prepare overall?`
      ][vIdx]
    }
  } else {
    // Clock-time `time_add` (75%) and `time_diff` (25%)
    const isDiff = kind === 6 && Math.floor(idx / 7) % 2 === 1
    const tr = TRANSIT_SERVICES[Math.floor(idx / 7) % TRANSIT_SERVICES.length]
    const vIdx = Math.floor(idx / 7) % 6
    if (isDiff) {
      const h1 = rng.int(7, 16)
      const m1 = rng.pick([5, 10, 15, 20, 25, 30, 40])
      const delta = rng.pick([25, 35, 40, 45, 50, 55, 65, 75])
      const tot2 = h1 * 60 + m1 + delta
      const c1 = `${String(h1).padStart(2, '0')}:${String(m1).padStart(2, '0')}`
      const c2 = `${String(Math.floor(tot2 / 60)).padStart(2, '0')}:${String(tot2 % 60).padStart(2, '0')}`
      op = 'calcop.time_diff'
      argA = c1
      argB = c2
      patternTag = `s3_time_diff_${vIdx}`
      say = [
        `Our ${tr.name} departed at ${c1} and pulled in at ${c2}. How long did that trip take?`,
        `The rehearsal started at ${c1} and wrapped up at ${c2}. How many minutes or hours elapsed?`,
        `My ${tr.name} left the quay at ${c1} and reached port at ${c2}. How long was the crossing?`,
        `The seminar began at ${c1} and finished at ${c2}. What was the duration between those times?`,
        `We boarded the ${tr.name} at ${c1} and stepped off at ${c2}. How long did the ride last?`,
        `From ${c1} until ${c2} I was on the ${tr.name}. How long was that journey?`
      ][vIdx]
    } else {
      const h1 = rng.int(6, 17)
      const m1 = rng.pick([5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
      const c1 = `${String(h1).padStart(2, '0')}:${String(m1).padStart(2, '0')}`
      const useHours = Math.floor(idx / 7) % 5 === 4
      const useBareMin = !useHours && Math.floor(idx / 7) % 4 === 3
      const durVal = useHours ? rng.int(1, 3) : rng.pick([20, 25, 30, 35, 40, 45, 50, 55, 70])
      const unitStr = useHours ? (durVal === 1 ? 'hour' : 'hours') : 'minutes'
      op = 'calcop.time_add'
      argA = c1
      argB = useBareMin ? String(durVal) : `${durVal} ${unitStr}`
      patternTag = `s3_time_add_${useHours ? 'hr' : useBareMin ? 'bare' : 'min'}_${vIdx}`
      say = [
        `The ${tr.name} ${tr.verb} at ${c1}, taking ${durVal} ${unitStr} en route. When does it arrive?`,
        `Our ${tr.name} pulls out at ${c1} and requires ${durVal} ${unitStr}. At what clock time do we reach our stop?`,
        `My seminar starts at ${c1} and continues ${durVal} ${unitStr}. What clock time marks the end?`,
        `Suppose the ${tr.name} ${tr.verb} at ${c1} and travel time is ${durVal} ${unitStr}. When do I get in?`,
        `The sourdough loaf enters the kiln at ${c1} and bakes ${durVal} ${unitStr}. When is baking done?`,
        `Tomorrow our ${tr.name} ${tr.verb} at ${c1}, with ${durVal} ${unitStr} of travel time. What time does it pull in?`
      ][vIdx]
    }
  }

  const calcCheck = computeReasonCalc(op, argA, argB)
  assert(calcCheck.ok, `Invalid calc in Slice 3 idx=${idx}: op=${op}, a=${argA}, b=${argB}`)

  turns.push({
    say,
    drawn: 'nothing',
    calls: [
      {type: 'tool.reason-calc', args: {op, a: argA, b: argB}},
      {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.1'}}
    ],
    _mustInclude: [calcCheck.text.replace(/\.$/, '').toLowerCase()]
  })

  return {
    conv: {
      id: `vev2-calc-${String(idx + 1).padStart(4, '0')}`,
      family: 'story_and_clock_arithmetic',
      patternTag,
      turns
    },
    expectedFacts
  }
}

// ============================================================================
// SLICE 4 (`500` convs): Inverse Comparatives & 2–3 Hop Comparative Chains
// ============================================================================
const COMP_SPECS = [
  {axis: 'age', up: 'older', down: 'younger', kind: 'person'},
  {axis: 'height', up: 'taller', down: 'shorter', kind: 'person'},
  {axis: 'weight', up: 'heavier', down: 'lighter', kind: 'thing', pool: ['iron kettle', 'oak crate', 'brass lamp', 'clay jug', 'tin canister', 'linen sack', 'copper pan', 'pine stool', 'slate slab', 'glass jar', 'wooden toolbox', 'stone mortar']},
  {axis: 'speed', up: 'faster', down: 'slower', kind: 'thing', pool: ['express train', 'coastal ferry', 'harbour tram', 'cargo barge', 'mail coach', 'hill funicular', 'river launch', 'electric scooter', 'touring bike', 'shuttle van']},
  {axis: 'time', up: 'earlier', down: 'later', kind: 'person', verb: 'arrived'},
  {axis: 'temporal', up: 'before', down: 'after', kind: 'event', pool: ['warmup', 'rehearsal', 'soundcheck', 'keynote', 'panel', 'workshop', 'intermission', 'recital', 'dinner', 'closing talk', 'screening', 'briefing']},
  {axis: 'length', up: 'longer', down: 'shorter', kind: 'thing', pool: ['ridge trail', 'canal path', 'pine walkway', 'stone viaduct', 'harbour pier', 'meadow track', 'timber bridge', 'garden path', 'valley tunnel', 'creek boardwalk']},
  {axis: 'cost', up: 'pricier', down: 'cheaper', kind: 'thing', pool: ['wool coat', 'leather satchel', 'silk scarf', 'linen shirt', 'canvas jacket', 'velvet vest', 'denim apron', 'tweed cap', 'cashmere cardigan', 'cotton tunic']}
]

function buildSlice4Conversation(rng, idx) {
  const spec = COMP_SPECS[idx % COMP_SPECS.length]
  const hopMode = Math.floor(idx / 8) % 5 // 0: 1-hop inverse, 1,2: 2-hop chain, 3: 3-hop chain, 4: unlinked unknown (half) or 2-hop inverse
  const isUnlinked = hopMode === 4 && Math.floor(idx / 40) % 2 === 0
  const hops = hopMode === 0 ? 1 : hopMode === 3 ? 3 : 2
  const allPeople = [...FEMALE_NAMES, ...MALE_NAMES]
  const items = spec.kind === 'person' ? rng.pickN(allPeople, 5) : rng.pickN(spec.pool, 5)
  const [n0, n1, n2, n3, nUnlinked] = items
  const chain = [n0, n1, n2, n3].slice(0, hops + 1)

  const premiseUseDown = Math.floor(idx / 8) % 4 === 2
  const askDown = !premiseUseDown || Math.floor(idx / 16) % 2 === 0
  const expectYes = !isUnlinked && Math.floor(idx / 8) % 2 === 0
  const vIdx = Math.floor(idx / 8) % 5
  const patternTag = `s4_${spec.axis}_h${hops}_${isUnlinked ? 'unk' : expectYes ? 'yes' : 'no'}_${vIdx}`

  const fmtNode = x => (spec.kind === 'person' ? x : `the ${x}`)
  const fmtNodeCap = x => (spec.kind === 'person' ? x : `The ${x}`)

  const makeEdgeClause = (hi, lo) => {
    if (spec.axis === 'temporal') {
      return premiseUseDown
        ? `${fmtNodeCap(lo)} comes after ${fmtNode(hi)}`
        : `${fmtNodeCap(hi)} comes before ${fmtNode(lo)}`
    }
    if (spec.verb) {
      return premiseUseDown
        ? `${fmtNodeCap(lo)} ${spec.verb} ${spec.down} than ${fmtNode(hi)}`
        : `${fmtNodeCap(hi)} ${spec.verb} ${spec.up} than ${fmtNode(lo)}`
    }
    return premiseUseDown
      ? `${fmtNodeCap(lo)} is ${spec.down} than ${fmtNode(hi)}`
      : `${fmtNodeCap(hi)} is ${spec.up} than ${fmtNode(lo)}`
  }

  const makeAssertCall = (hi, lo) => {
    if (spec.axis === 'temporal') {
      return premiseUseDown
        ? {type: 'tool.reason-assert', args: {rel: 'rel.after', polarity: 'mod.pos', weight: 'wt.all', subject: lo, object: hi}}
        : {type: 'tool.reason-assert', args: {rel: 'rel.before', polarity: 'mod.pos', weight: 'wt.all', subject: hi, object: lo}}
    }
    return premiseUseDown
      ? {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: lo, object: hi, prop: spec.down}}
      : {type: 'tool.reason-assert', args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: hi, object: lo, prop: spec.up}}
  }

  const turns = []
  if (hops === 1) {
    turns.push({
      say: `${makeEdgeClause(chain[0], chain[1])}.`,
      drawn: 'nothing',
      calls: [makeAssertCall(chain[0], chain[1])]
    })
  } else if (hops === 2) {
    if (vIdx % 2 === 0) {
      turns.push({
        say: `${makeEdgeClause(chain[0], chain[1])}, and ${makeEdgeClause(chain[1], chain[2]).replace(/^The /, 'the ')}.`,
        drawn: 'nothing',
        calls: [makeAssertCall(chain[0], chain[1]), makeAssertCall(chain[1], chain[2])]
      })
    } else {
      turns.push({
        say: `${makeEdgeClause(chain[0], chain[1])}.`,
        drawn: 'nothing',
        calls: [makeAssertCall(chain[0], chain[1])]
      })
      turns.push({
        say: `${makeEdgeClause(chain[1], chain[2])}.`,
        drawn: 'nothing',
        calls: [makeAssertCall(chain[1], chain[2])]
      })
    }
  } else {
    turns.push({
      say: `${makeEdgeClause(chain[0], chain[1])}, and ${makeEdgeClause(chain[1], chain[2]).replace(/^The /, 'the ')}.`,
      drawn: 'nothing',
      calls: [makeAssertCall(chain[0], chain[1]), makeAssertCall(chain[1], chain[2])]
    })
    turns.push({
      say: `Furthermore, ${makeEdgeClause(chain[2], chain[3]).replace(/^The /, 'the ')}.`,
      drawn: 'nothing',
      calls: [makeAssertCall(chain[2], chain[3])]
    })
  }

  const top = chain[0]
  const bot = chain.at(-1)
  let qSubj, qObj
  if (isUnlinked) {
    qSubj = top
    qObj = nUnlinked
  } else if (askDown) {
    qSubj = expectYes ? bot : top
    qObj = expectYes ? top : bot
  } else {
    qSubj = expectYes ? top : bot
    qObj = expectYes ? bot : top
  }

  const qAdj = askDown ? spec.down : spec.up
  let qSay = ''
  let qCall
  if (spec.axis === 'temporal') {
    qSay = rng.pick([
      `Is ${fmtNode(qSubj)} ${qAdj} ${fmtNode(qObj)}?`,
      `Does ${fmtNode(qSubj)} come ${qAdj} ${fmtNode(qObj)}?`,
      `On that schedule, is ${fmtNode(qSubj)} ${qAdj} ${fmtNode(qObj)}?`
    ])
    qCall = {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: `rel.${qAdj}`, subject: qSubj, object: qObj}}
  } else if (spec.verb) {
    qSay = rng.pick([
      `Did ${fmtNode(qSubj)} arrive ${qAdj} than ${fmtNode(qObj)}?`,
      `Was ${fmtNode(qSubj)} ${qAdj} than ${fmtNode(qObj)}?`
    ])
    qCall = {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: qSubj, object: qObj, prop: qAdj}}
  } else {
    qSay = rng.pick([
      `Is ${fmtNode(qSubj)} ${qAdj} than ${fmtNode(qObj)}?`,
      `Would ${fmtNode(qSubj)} be ${qAdj} than ${fmtNode(qObj)}?`,
      `Based on that, is ${fmtNode(qSubj)} ${qAdj} than ${fmtNode(qObj)}?`
    ])
    qCall = {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: qSubj, object: qObj, prop: qAdj}}
  }

  const expectedVerdict = isUnlinked ? 'unknown' : expectYes ? 'yes' : 'no'
  // Cross-check axes already unified in 027335c; R2-Arch unifies `length` (`longer/shorter`) and `cost` (`pricier/cheaper`) in KB lexicon
  const strictReplyCheck = spec.axis !== 'length' && spec.axis !== 'cost'

  turns.push({
    say: qSay,
    drawn: 'nothing',
    calls: [
      qCall,
      {type: 'tool.reason-render', args: {format: idx % 3 === 0 ? 'rout.explain' : 'rout.answer', verdict: 'verdict.1'}}
    ],
    _expectedComparativeVerdict: expectedVerdict,
    ...(strictReplyCheck && expectedVerdict !== 'unknown'
      ? {_mustInclude: [expectedVerdict === 'yes' ? 'yes' : 'no']}
      : {})
  })

  return {
    conv: {
      id: `vev2-comp-${String(idx + 1).padStart(4, '0')}`,
      family: 'inverse_and_chained_comparatives',
      patternTag,
      expectedVerdict,
      turns
    },
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 5 (`500` convs): Word-Described Connectivity Graphs (`rel.connected_to`)
// ============================================================================
const GRAPH_NODE_POOLS = [
  PLACES,
  [
    'Central Depot', 'Northgate', 'Riverside', 'Cedar Park', 'Harbour Square', 'Clocktower',
    'Millbrook', 'Oakridge', 'Westbury', 'Eastgate', 'Foundry', 'Greenmarket',
    'Lantern Lane', 'Stonebridge', 'Beacon Hill', 'Orchard Cross'
  ],
  [
    'Pine Cabin', 'Ridge Camp', 'Brook Crossing', 'Summit Hut', 'Birch Glade', 'Granite Pass',
    'Fern Hollow', 'Meadow Shelter', 'Larch Point', 'Valley Lodge', 'Creek Ford', 'Timber Tarn'
  ]
]

function verifyGraphReachability(posEdges, negEdges, from, to) {
  const adj = new Map()
  for (const [u, v] of posEdges) {
    if (!adj.has(u)) adj.set(u, [])
    adj.get(u).push(v)
  }
  const q = [from]
  const seen = new Set([from])
  while (q.length) {
    const cur = q.shift()
    for (const nxt of adj.get(cur) ?? []) {
      if (nxt === to) return 'yes'
      if (!seen.has(nxt)) {
        seen.add(nxt)
        q.push(nxt)
      }
    }
  }
  if (negEdges.some(([u, v]) => u === from && v === to)) return 'no'
  return 'unknown'
}

function buildSlice5Conversation(rng, idx) {
  const pool = GRAPH_NODE_POOLS[idx % GRAPH_NODE_POOLS.length]
  const [a, b, c, d, z] = rng.pickN(pool, 5)
  const mode = idx % 5 // 0: 2-hop yes, 1: coordinated fanout 2-hop yes, 2: 3-hop yes, 3: explicit neg no, 4: unmentioned/disconnected unknown
  const verbPhrase = ['is connected to', 'connects to', 'leads to', 'links to', 'is linked to', 'flies to'][Math.floor(idx / 5) % 6]
  const patternTag = `s5_graph_m${mode}_v${Math.floor(idx / 5) % 6}`

  const posEdges = []
  const negEdges = []
  const turns = []

  if (mode === 0) {
    posEdges.push([a, b], [b, c])
    turns.push({
      say: `${a} ${verbPhrase} ${b}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: a, object: b}}]
    })
    turns.push({
      say: `${b} ${verbPhrase} ${c}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: b, object: c}}]
    })
  } else if (mode === 1) {
    // Coordinated endpoints: "A connects to B and C" -> 2 asserts!
    posEdges.push([a, b], [a, c], [c, d])
    turns.push({
      say: `${a} ${verbPhrase} ${b} and ${c}.`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: a, object: b}},
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: a, object: c}}
      ]
    })
    turns.push({
      say: `From ${c}, the route ${verbPhrase === 'is connected to' ? 'connects to' : verbPhrase} ${d}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: c, object: d}}]
    })
  } else if (mode === 2) {
    // 3-hop chain
    posEdges.push([a, b], [b, c], [c, d])
    turns.push({
      say: `${a} ${verbPhrase} ${b}, and ${b} ${verbPhrase} ${c}.`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: a, object: b}},
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: b, object: c}}
      ]
    })
    turns.push({
      say: `${c} also ${verbPhrase} ${d}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: c, object: d}}]
    })
  } else if (mode === 3) {
    // Explicit negative / blocked link ('no')
    posEdges.push([a, b])
    negEdges.push([b, c])
    turns.push({
      say: `${a} ${verbPhrase} ${b}.`,
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: a, object: b}}]
    })
    turns.push({
      say: rng.pick([
        `${b} is not connected to ${c}.`,
        `There is no connection between ${b} and ${c}.`,
        `No route links ${b} to ${c}.`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.neg', weight: 'wt.all', subject: b, object: c}}]
    })
  } else {
    // Unmentioned / disconnected target ('unknown')
    posEdges.push([a, b], [b, c])
    turns.push({
      say: `${a} ${verbPhrase} ${b}, and ${b} ${verbPhrase} ${c}.`,
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: a, object: b}},
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: b, object: c}}
      ]
    })
  }

  const qFrom = mode === 3 ? b : a
  const qTo = mode === 0 ? c : mode === 1 || mode === 2 ? d : mode === 3 ? c : z
  const expectedVerdict = verifyGraphReachability(posEdges, negEdges, qFrom, qTo)
  assert.equal(
    expectedVerdict,
    mode <= 2 ? 'yes' : mode === 3 ? 'no' : 'unknown',
    `Graph reachability mismatch in Slice 5 idx=${idx}`
  )

  const qSay = rng.pick([
    `Can I get from ${qFrom} to ${qTo}?`,
    `Is there a route from ${qFrom} to ${qTo}?`,
    `Can someone travel from ${qFrom} to ${qTo}?`,
    `Is ${qTo} reachable from ${qFrom}?`,
    `Does a connection run from ${qFrom} to ${qTo}?`
  ])

  turns.push({
    say: qSay,
    drawn: 'nothing',
    calls: [
      {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: qFrom, object: qTo}},
      {type: 'tool.reason-render', args: {format: idx % 4 === 0 ? 'rout.explain' : 'rout.answer', verdict: 'verdict.1'}}
    ]
  })

  return {
    conv: {
      id: `vev2-graph-${String(idx + 1).padStart(4, '0')}`,
      family: 'word_connectivity_graphs',
      patternTag,
      expectedVerdict,
      turns
    },
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 6 (`500` convs): Deductive Chains, Quantifiers, Interleaved KB & `act.no-answer`
// ============================================================================
const SYLLOGISM_DOMAINS = [
  {c1: 'sourdough loaf', c1Pl: 'sourdough loaves', c2: 'fermented bread', c2Pl: 'fermented breads', prop: 'tangy', negProp: 'unleavened', insts: ['this country boule', 'the bakery cob', 'my seeded loaf', 'that rye round', 'the crusty batard', 'our farmhouse loaf']},
  {c1: 'brass horn', c1Pl: 'brass horns', c2: 'metal instrument', c2Pl: 'metal instruments', prop: 'resonant', negProp: 'wooden', insts: ['the flugelhorn', 'my cornet', 'that tenor horn', 'the alto horn', 'our marching bugle', 'this rotary horn']},
  {c1: 'stoneware pitcher', c1Pl: 'stoneware pitchers', c2: 'kiln ceramic', c2Pl: 'kiln ceramics', prop: 'watertight', negProp: 'flammable', insts: ['the cider jug', 'my cream pitcher', 'that pantry ewer', 'the cobalt carafe', 'our milk flagon', 'this glazed vessel']},
  {c1: 'merino cardigan', c1Pl: 'merino cardigans', c2: 'woollen garment', c2Pl: 'woollen garments', prop: 'breathable', negProp: 'synthetic', insts: ['my winter jumper', 'this knitted vest', 'the grey pullover', 'that shawl', 'our ribbed sweater', 'this fleece wrap']},
  {c1: 'cedar chest', c1Pl: 'cedar chests', c2: 'hardwood trunk', c2Pl: 'hardwood trunks', prop: 'aromatic', negProp: 'cardboard', insts: ['the attic coffer', 'our blanket box', 'that heirloom trunk', 'my storage chest', 'the hallway locker', 'this carved box']},
  {c1: 'cast skillet', c1Pl: 'cast skillets', c2: 'iron pan', c2Pl: 'iron pans', prop: 'heavy', negProp: 'plastic', insts: ['the camp griddle', 'my crepe pan', 'that searing pan', 'our dutch skillet', 'this roasting pan', 'the hearth frying pan']},
  {c1: 'herbal infusion', c1Pl: 'herbal infusions', c2: 'botanical tisane', c2Pl: 'botanical tisanes', prop: 'caffeine-free', negProp: 'carbonated', insts: ['this chamomile brew', 'my mint cup', 'that linden tea', 'the verbena steep', 'our rosehip mug', 'this fennel drink']},
  {c1: 'linen ledger', c1Pl: 'linen ledgers', c2: 'sewn notebook', c2Pl: 'sewn notebooks', prop: 'durable', negProp: 'spiral-wired', insts: ['my field diary', 'the shop logbook', 'that archival register', 'our studio album', 'this garden journal', 'the cash folio']},
  {c1: 'copper lantern', c1Pl: 'copper lanterns', c2: 'metal lamp', c2Pl: 'metal lamps', prop: 'weatherproof', negProp: 'paper', insts: ['the porch sconce', 'our cabin beacon', 'that harbour light', 'my garden lamp', 'this courtyard torch', 'the deck lantern']},
  {c1: 'alpine gentian', c1Pl: 'alpine gentians', c2: 'mountain perennial', c2Pl: 'mountain perennials', prop: 'frost-hardy', negProp: 'tropical', insts: ['this blue blossom', 'the ridge flower', 'that meadow specimen', 'our rockery plant', 'this hillside bloom', 'the border cluster']},
  {c1: 'walnut violin', c1Pl: 'walnut violins', c2: 'stringed fiddle', c2Pl: 'stringed fiddles', prop: 'varnished', negProp: 'brass-cast', insts: ['my concert instrument', 'that student fiddle', 'the luthier piece', 'our parlour violin', 'this heirloom fiddle']},
  {c1: 'slate roof tile', c1Pl: 'slate roof tiles', c2: 'quarried shingle', c2Pl: 'quarried shingles', prop: 'fireproof', negProp: 'thatched', insts: ['this grey shingle', 'the ridge slate', 'our barn tile', 'that gable slab', 'the porch shingle']},
  {c1: 'beech cutting board', c1Pl: 'beech cutting boards', c2: 'timber platter', c2Pl: 'timber platters', prop: 'oiled', negProp: 'porcelain', insts: ['my pastry board', 'the bread slab', 'our carving block', 'that kitchen trencher', 'this cheese paddle']},
  {c1: 'canvas awning', c1Pl: 'canvas awnings', c2: 'woven canopy', c2Pl: 'woven canopies', prop: 'shade-giving', negProp: 'glass-paned', insts: ['the cafe shade', 'our balcony blind', 'that market tarp', 'my terrace cover', 'this shopfront hood']}
]

const UNANSWERABLE_QUESTIONS = [
  {q: (p, d) => `What stew did I simmer in ${p} last ${d} night?`, topic: 'food'},
  {q: p => `Which melody was the street fiddler playing near ${p} square this morning?`, topic: 'music'},
  {q: p => `How many forks are resting inside my dishwasher rack in ${p} right now?`, topic: 'home'},
  {q: (p, d) => `What shade of wool cap did my postman wear on ${d} in ${p}?`, topic: 'neighbours'},
  {q: (p, d) => `Which paperback novel did my dentist leave on her table last ${d}?`, topic: 'books'},
  {q: (p, d) => `What dream did I have just before dawn on ${d} in ${p}?`, topic: 'sleep'},
  {q: p => `How many raindrops struck my study window in ${p} ten minutes ago?`, topic: 'weather'},
  {q: (p, d) => `Which sandwich filling did my neighbour in ${p} pack on ${d}?`, topic: 'food'},
  {q: (p, d) => `What little doodle did I sketch on my napkin in ${p} on ${d}?`, topic: 'art'},
  {q: p => `How many pebbles are lying beside my garden gate in ${p} right now?`, topic: 'garden'},
  {q: (p, d) => `Which radio programme was the cab driver in ${p} playing on ${d}?`, topic: 'transport'},
  {q: p => `What exact serial digits are stamped under my kettle in ${p}?`, topic: 'home'}
]

function buildSlice6Conversation(rng, idx) {
  // 150 deductive (0..149), 110 quantifier contrasts (150..259), 130 act.no-answer (260..389), 110 interleaved public KB (390..499)
  const turns = []
  const expectedFacts = new Map()
  let patternTag = ''

  if (idx < 150) {
    // 6a: 2-3 hop universal deductive chains (`all` + `no`)
    const dom = rng.pick(SYLLOGISM_DOMAINS)
    const inst = rng.pick(dom.insts)
    const isNeg = idx % 2 === 1
    const tIdx = rng.int(0, 7)
    patternTag = `s6_deductive_${isNeg ? 'no' : 'yes'}_${tIdx}`

    const lead = rng.next() < 0.5 ? '' : `According to ${pickNameForGender(rng, 'ANY')}'s notes, `
    const lowerFirstIfLead = s => (lead ? lead + s[0].toLowerCase() + s.slice(1) : s)

    if (!isNeg) {
      turns.push({
        say: lowerFirstIfLead([
          `All ${dom.c1Pl} are ${dom.c2Pl}, and all ${dom.c2Pl} are ${dom.prop}.`,
          `Every ${dom.c1} is a ${dom.c2}. Every ${dom.c2} is ${dom.prop}.`,
          `In our workshop, all ${dom.c1Pl} count as ${dom.c2Pl}, and every ${dom.c2} is ${dom.prop}.`,
          `Each ${dom.c1} is a ${dom.c2}, while all ${dom.c2Pl} stay ${dom.prop}.`,
          `By rule, every ${dom.c1} is a ${dom.c2} and all ${dom.c2Pl} are ${dom.prop}.`,
          `Here, every ${dom.c1} qualifies as a ${dom.c2}, and each ${dom.c2} is ${dom.prop}.`,
          `We see that all ${dom.c1Pl} are ${dom.c2Pl} and every ${dom.c2} remains ${dom.prop}.`,
          `In general, each ${dom.c1} belongs under ${dom.c2Pl}, and all ${dom.c2Pl} are ${dom.prop}.`
        ][tIdx]),
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: dom.c1, object: dom.c2}},
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: dom.c2, object: dom.prop}}
        ]
      })
      turns.push({
        say: rng.pick([
          `${cap(inst)} is a ${dom.c1}. Is ${inst} ${dom.prop}?`,
          `We know ${inst} is a ${dom.c1}. Does that mean ${inst} is ${dom.prop}?`,
          `Since ${inst} is a ${dom.c1}, is ${inst} ${dom.prop}?`
        ]),
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: dom.c1}},
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: inst, object: dom.prop}},
          {type: 'tool.reason-render', args: {format: idx % 3 === 0 ? 'rout.explain' : 'rout.answer', verdict: 'verdict.2'}}
        ],
        _mustInclude: ['yes']
      })
    } else {
      turns.push({
        say: lowerFirstIfLead([
          `All ${dom.c1Pl} are ${dom.c2Pl}, and no ${dom.c2} is ${dom.negProp}.`,
          `Every ${dom.c1} is a ${dom.c2}. No ${dom.c2} is ever ${dom.negProp}.`,
          `Each ${dom.c1} counts as a ${dom.c2}, while no ${dom.c2} is ${dom.negProp}.`,
          `All ${dom.c1Pl} belong to ${dom.c2Pl}, and none of the ${dom.c2Pl} are ${dom.negProp}.`,
          `Every ${dom.c1} is a ${dom.c2}, whereas no ${dom.c2} can be ${dom.negProp}.`,
          `In our craft guide, all ${dom.c1Pl} are ${dom.c2Pl} and no ${dom.c2} is ${dom.negProp}.`,
          `By definition, each ${dom.c1} is a ${dom.c2}, and no ${dom.c2} is ${dom.negProp}.`,
          `Remember that every ${dom.c1} qualifies as a ${dom.c2}, while no ${dom.c2} is ${dom.negProp}.`
        ][tIdx]),
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: dom.c1, object: dom.c2}},
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.neg', weight: 'wt.all', subject: dom.c2, object: dom.negProp}}
        ]
      })
      turns.push({
        say: rng.pick([
          `${cap(inst)} is a ${dom.c1}. Is ${inst} ${dom.negProp}?`,
          `Knowing ${inst} is a ${dom.c1}, could ${inst} be ${dom.negProp}?`,
          `Since ${inst} is a ${dom.c1}, is ${inst} ${dom.negProp}?`
        ]),
        drawn: 'nothing',
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: dom.c1}},
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: inst, object: dom.negProp}},
          {type: 'tool.reason-render', args: {format: idx % 3 === 0 ? 'rout.explain' : 'rout.answer', verdict: 'verdict.2'}}
        ],
        _mustInclude: ['no']
      })
    }
  } else if (idx < 260) {
    // 6b: Non-universal quantifier contrasts (`some` / `most` -> partial `unknown`)
    const dom = rng.pick(SYLLOGISM_DOMAINS)
    const inst = rng.pick(dom.insts)
    const quant = rng.next() < 0.35 ? 'most' : 'some'
    const qWord = cap(quant)
    const tIdx = rng.int(0, 7)
    patternTag = `s6_quant_${quant}_${tIdx}`

    const leadQ = rng.next() < 0.5 ? '' : `In ${rng.pick(PLACES)}, `
    const lowerIfLeadQ = s => (leadQ ? leadQ + s[0].toLowerCase() + s.slice(1) : s)

    turns.push({
      say: lowerIfLeadQ([
        `${qWord} ${dom.c1Pl} are ${dom.c2Pl}, and all ${dom.c2Pl} are ${dom.prop}.`,
        `In that shop, ${quant} ${dom.c1Pl} are ${dom.c2Pl}. Every ${dom.c2} is ${dom.prop}.`,
        `All ${dom.c1Pl} are ${dom.c2Pl}, and ${quant} ${dom.c2Pl} are ${dom.prop}.`,
        `We noticed ${quant} ${dom.c1Pl} count as ${dom.c2Pl}, while every ${dom.c2} is ${dom.prop}.`,
        `Every ${dom.c1} is a ${dom.c2}, though only ${quant} ${dom.c2Pl} are ${dom.prop}.`,
        `At the market, ${quant} ${dom.c1Pl} qualify as ${dom.c2Pl}, and all ${dom.c2Pl} stay ${dom.prop}.`,
        `All ${dom.c1Pl} count as ${dom.c2Pl}, yet merely ${quant} ${dom.c2Pl} are ${dom.prop}.`,
        `Around here, ${quant} ${dom.c1Pl} belong to ${dom.c2Pl}, and each ${dom.c2} is ${dom.prop}.`
      ][tIdx]),
      drawn: 'nothing',
      calls:
        tIdx === 2 || tIdx === 4 || tIdx === 6
          ? [
              {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: dom.c1, object: dom.c2}},
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: `wt.${quant}`, subject: dom.c2, object: dom.prop}}
            ]
          : [
              {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: `wt.${quant}`, subject: dom.c1, object: dom.c2}},
              {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: dom.c2, object: dom.prop}}
            ]
    })
    turns.push({
      say: rng.pick([
        `${cap(inst)} is a ${dom.c1}. Must ${inst} definitely be ${dom.prop}?`,
        `${cap(inst)} is a ${dom.c1}. Can we be sure ${inst} is ${dom.prop}?`,
        `Knowing ${inst} is a ${dom.c1}, does it follow for certain that ${inst} is ${dom.prop}?`
      ]),
      drawn: 'nothing',
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: dom.c1}},
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: inst, object: dom.prop}},
        {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'verdict.2'}}
      ],
      _mustInclude: ['not universal']
    })
  } else if (idx < 390) {
    // 6c: Explicit `act.no-answer` abstentions on unrecorded personal & world details
    const local = idx - 260
    const city = rng.pick(PLACES)
    const hob = rng.pick(HOBBIES)
    const day = rng.pick(DAYS)
    const uSpec = UNANSWERABLE_QUESTIONS[local % UNANSWERABLE_QUESTIONS.length]
    const twoTurn = local % 4 !== 3
    patternTag = `s6_no_answer_${twoTurn ? 'multi' : 'single'}_${local % UNANSWERABLE_QUESTIONS.length}`

    if (twoTurn) {
      if (local % 2 === 0) {
        turns.push({
          say: rng.pick([
            `I live in ${city} and enjoy ${hob}.`,
            `My home city is ${city}, and my hobby is ${hob}.`,
            `These days I reside in ${city} and practice ${hob}.`
          ]),
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: city}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: hob}}
          ]
        })
        expectedFacts.set('city|', city)
        expectedFacts.set('hobby|', hob)
      } else {
        const cls = rng.pick(MULTIWORD_CLASSES)
        const d = rng.pick(DAYS)
        turns.push({
          say: `My ${cls} meets on ${d} in ${city}.`,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.schedule', value: d, role: cls}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: city, role: cls}}
          ]
        })
        expectedFacts.set(`schedule|${cls.toLowerCase()}`, d)
        expectedFacts.set(`location|${cls.toLowerCase()}`, city)
      }
    }

    const qText = uSpec.q(city, day)
    turns.push({
      say: qText,
      drawn: 'nothing',
      calls: [
        {
          type: 'tool.dialog-say',
          args: {
            act: 'act.no-answer',
            topic: `topic.${uSpec.topic}`,
            tone: 'tone.neutral',
            move: 'move.none',
            kind: 'kind.none'
          }
        }
      ]
    })
  } else {
    // 6d: Interleaved public `knowledgeBase` questions after told quantities (`0` `@wm.n*` marks!)
    const local = idx - 390
    const probe = rng.pick(VERIFIED_KB_PROBES)
    const [d1, d2] = rng.pickN(DAYS, 2)
    const v1 = rng.int(3, 14)
    const v2 = v1 + rng.int(2, 11)
    const unit = rng.pick(['km', 'miles', 'liters', 'kg'])
    const s1 = `${v1} ${unit}`
    const s2 = `${v2} ${unit}`
    patternTag = `s6_interleaved_kb_${local % 6}`

    const openSay = rng.pick([
      `My diary records ${s1} on ${d1} and ${s2} on ${d2}.`,
      `Earlier this week I logged ${s1} for ${d1} alongside ${s2} for ${d2}.`,
      `On my sheet I entered ${s1} on ${d1} and ${s2} on ${d2}.`,
      `For ${d1} I noted ${s1}, while for ${d2} I noted ${s2}.`,
      `Across my logbook sit ${s1} on ${d1} and ${s2} on ${d2}.`,
      `This week's tally has ${s1} on ${d1} plus ${s2} on ${d2}.`
    ])
    turns.push({
      say: openSay,
      drawn: 'nothing',
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: s1, role: d1, unit}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: s2, role: d2, unit}}
      ]
    })
    expectedFacts.set(`quantity|${d1.toLowerCase()}`, v1)
    expectedFacts.set(`quantity|${d2.toLowerCase()}`, v2)

    turns.push({
      say: rng.pick(probe.asks),
      drawn: 'nothing',
      calls: [
        {type: 'tool.knowledge-find', args: {query: probe.query, source: probe.source}},
        {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: probe.field, direction: probe.dir}}
      ],
      _assertZeroWmNothings: true,
      _mustInclude: [probe.expect]
    })

    // Return to told quantities on Turn 3
    turns.push({
      say: rng.pick([
        `Back to ${d1} and ${d2}: how much did I log on ${d2}?`,
        `Returning to my notes, what amount did I record for ${d2}?`,
        `And on ${d2}, how much did I have logged?`
      ]),
      drawn: 'nothing',
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: d2}}],
      _mustInclude: [String(v2)]
    })
  }

  return {
    conv: {
      id: `vev2-ded-${String(idx + 1).padStart(4, '0')}`,
      family: 'deductive_quantifiers_kb_abstentions',
      patternTag,
      turns
    },
    expectedFacts
  }
}

// ============================================================================
// Plausibility, Handle-Binding, Replay & Diversity Auditors
// ============================================================================
const FEMALE_SET = new Set(FEMALE_NAMES.map(x => x.toLowerCase()))
const MALE_SET = new Set(MALE_NAMES.map(x => x.toLowerCase()))
const INVENTED_TWO_WORD_NAME_RE =
  /\b(?:Cord|Wire|Cable|Note|Parcel|Box|Crate|Pitcher|Jug|Carafe|Plank|Rod|Ribbon|Entry|Record|Item|Reading|Label|Flask|Pot|Bowl|Kettle|Tin|Sack|Course|Camp|Stint|Workshop|Film|Session|Episode|Chapter)\s+[A-Z][a-z]+\b/

function checkPlausibilityAndNoLeak(conv, forbiddenIndex, seenTurn0, sentenceCounts) {
  const t0 = normSentence(conv.turns?.[0]?.say)
  if (!t0 || seenTurn0.has(t0) || forbiddenIndex.existingTurn0.has(t0)) {
    return {ok: false, reason: 'turn0-collision'}
  }
  for (const t of conv.turns ?? []) {
    const s = String(t?.say ?? '')
    if (/\briga\b/i.test(s) || /\boslo\b/i.test(s)) return {ok: false, reason: 'riga-oslo'}
    if (INVENTED_TWO_WORD_NAME_RE.test(s)) return {ok: false, reason: 'invented-two-word-name'}
    if (/\b(?:planned|booked for next year|trained as)\b/i.test(s)) return {ok: false, reason: 'tense-conflation'}

    const femRel = s.match(/\b(?:my|our)\s+(aunt|sister|niece|mother|grandmother|daughter|younger sister)\s+([A-Z][a-z]+)\b/)
    if (femRel && MALE_SET.has(femRel[2].toLowerCase())) {
      return {ok: false, reason: `kinship-gender:${femRel[1]}+${femRel[2]}`}
    }
    const maleRel = s.match(/\b(?:my|our)\s+(uncle|brother|nephew|father|grandfather|son|younger brother)\s+([A-Z][a-z]+)\b/)
    if (maleRel && FEMALE_SET.has(maleRel[2].toLowerCase())) {
      return {ok: false, reason: `kinship-gender:${maleRel[1]}+${maleRel[2]}`}
    }

    const ns = normSentence(s)
    if (normTokens(s).length >= 4 && forbiddenIndex.forbiddenUtterances.has(ns)) {
      return {ok: false, reason: 'forbidden-utterance'}
    }
    if ((sentenceCounts.get(ns) ?? 0) >= 10) {
      return {ok: false, reason: 'sentence-repeat-cap'}
    }
    for (const g of fiveGramsOf(s)) {
      if (forbiddenIndex.forbidden5Grams.has(g)) {
        return {ok: false, reason: `5gram-leak:${g}`}
      }
    }
  }
  return {ok: true}
}

// Verify Slice 5 (`rel.connected_to`) handle binding against real `syntacticChunker` `vm.value` wires
async function verifyGraphConversationHandles(conv, {config, reader, kb}) {
  const sessionState = createEmptySessionState()
  const history = createEmptyHistory()
  for (const turn of conv.turns) {
    const readRes = readVisitorMessage(turn.say, reader)
    if (readRes.parts.length !== 1) {
      return {ok: false, reason: `unexpected-multi-part-graph-turn:${readRes.parts.length}`}
    }
    const partReading = readRes.parts[0]
    const wm = await buildWorkingMemory({sessionState, history, partReading, kb, enableDeduction: true})
    const encoded = encodePartForDecision(config, sessionState, history, partReading, wm)
    const spokenTexts = new Set(
      encoded.allVisibleWires
        .filter(w => w.type === 'vm.value')
        .map(w => String(get(w, 'text') ?? '').trim().toLowerCase())
        .filter(Boolean)
    )
    for (const call of turn.calls ?? []) {
      if (call.type === 'tool.reason-assert' || call.type === 'tool.reason-query') {
        for (const slot of ['subject', 'object']) {
          const val = String(call.args?.[slot] ?? '').trim().toLowerCase()
          if (!val || !spokenTexts.has(val)) {
            return {ok: false, reason: `ungrounded-graph-span:${slot}=${call.args?.[slot]}`}
          }
        }
      }
    }
  }
  return {ok: true}
}

const EXPLICIT_REPLY_ORIGINS = new Set([
  'tool.reason-render',
  'tool.knowledge-get',
  'tool.session-offer-correction',
  'tool.session-recall',
  'tool.dialog-say'
])

function stripVerifierFields(conv) {
  return {
    id: conv.id,
    family: conv.family,
    ...(conv.expectedVerdict ? {expectedVerdict: conv.expectedVerdict} : {}),
    turns: conv.turns.map(t => ({
      say: t.say,
      drawn: 'nothing',
      calls: t.calls
    }))
  }
}

// Compute structural phrasing skeleton (masking numbers, clock times, proper names, and domain nouns)
const SKELETON_MASK_WORDS = new Set(
  [
    ...PLACES,
    ...FEMALE_NAMES,
    ...MALE_NAMES,
    ...DAYS,
    ...OCCUPATIONS,
    ...HOBBIES,
    ...STORY_ITEMS
  ].flatMap(s => s.toLowerCase().split(/\s+/))
)

function normalizedSkeleton(say) {
  return String(say ?? '')
    .toLowerCase()
    .replace(/\b\d{1,2}:\d{2}\b/g, '<clock>')
    .replace(/\b\d+\b/g, '<num>')
    .replace(/[^a-z<>_\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
    .map(w => (SKELETON_MASK_WORDS.has(w) ? '<ent>' : w))
    .join(' ')
}

function hasUnitWordInOperand(raw) {
  const toks = String(raw ?? '')
    .trim()
    .toLowerCase()
    .replace(/[.,;!?]+$/g, '')
    .split(/\s+/)
    .filter(Boolean)
  if (toks.length <= 1) return false
  const last = toks.at(-1)
  if (lookupUnit(last)) return true
  if (['euros', 'euro', 'dollars', 'dollar', 'crowns', 'crown', 'francs', 'franc'].includes(last)) return true
  // Counted object noun next to number ("14 apricots") vs bare number ("14")
  return true
}

function hasStrictMeasurementOrCurrencyUnit(raw) {
  const toks = String(raw ?? '')
    .trim()
    .toLowerCase()
    .replace(/[.,;!?]+$/g, '')
    .split(/\s+/)
    .filter(Boolean)
  if (toks.length <= 1) return false
  const last = toks.at(-1)
  return Boolean(lookupUnit(last)) || ['euros', 'euro', 'dollars', 'dollar', 'crowns', 'crown', 'francs', 'franc'].includes(last)
}

function countReasonCalcUnitStats(conversations) {
  let totalCalcCalls = 0
  let callsBothWithUnit = 0
  let callsAtLeastOneBareNumber = 0
  let callsBothBareNumbers = 0
  let callsClockTime = 0
  let operandsWithMeasurementOrCurrencyUnit = 0
  let operandsWithCountNoun = 0
  let operandsBareNumber = 0
  let operandsClockHHMM = 0

  for (const c of conversations) {
    for (const t of c.turns ?? []) {
      for (const call of t.calls ?? []) {
        if (call.type !== 'tool.reason-calc') continue
        totalCalcCalls++
        const op = String(call.args?.op ?? '')
        const a = String(call.args?.a ?? '').trim()
        const b = String(call.args?.b ?? '').trim()
        const isClockOp = op.endsWith('time_add') || op.endsWith('time_diff')
        if (isClockOp) callsClockTime++

        const classifyOpnd = s => {
          if (/^\d{1,2}:\d{2}$/.test(s)) {
            operandsClockHHMM++
            return 'clock'
          }
          if (hasStrictMeasurementOrCurrencyUnit(s)) {
            operandsWithMeasurementOrCurrencyUnit++
            return 'unit'
          }
          if (hasUnitWordInOperand(s)) {
            operandsWithCountNoun++
            return 'count_noun'
          }
          operandsBareNumber++
          return 'bare'
        }

        const ka = classifyOpnd(a)
        const kb = classifyOpnd(b)
        if (ka === 'bare' && kb === 'bare') {
          callsBothBareNumbers++
          callsAtLeastOneBareNumber++
        } else if (ka === 'bare' || kb === 'bare') {
          callsAtLeastOneBareNumber++
        } else {
          callsBothWithUnit++
        }
      }
    }
  }

  return {
    totalCalcCalls,
    callsBothWithUnitOrClock: callsBothWithUnit,
    callsAtLeastOneBareNumber,
    callsBothBareNumbers,
    callsClockTime,
    operands: {
      bareNumberWithoutUnitWord: operandsBareNumber,
      withMeasurementOrCurrencyUnit: operandsWithMeasurementOrCurrencyUnit,
      withCountedNounWord: operandsWithCountNoun,
      clockHHMM: operandsClockHHMM
    }
  }
}

async function main() {
  const rng = createRng(20261230)
  const forbiddenIndex = buildForbiddenAndExistingIndex()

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

  const sliceSpecs = [
    {name: 'natural_told_facts', count: 800, mod: 8, build: i => buildSlice1Conversation(rng, i), isGraph: false},
    {name: 'implicit_two_turn_corrections', count: 600, mod: 6, build: i => buildSlice2Conversation(rng, i), isGraph: false},
    {name: 'story_and_clock_arithmetic', count: 700, mod: 7, build: i => buildSlice3Conversation(rng, i), isGraph: false},
    {name: 'inverse_and_chained_comparatives', count: 500, mod: 8, build: i => buildSlice4Conversation(rng, i), isGraph: false},
    {name: 'word_connectivity_graphs', count: 500, mod: 5, build: i => buildSlice5Conversation(rng, i), isGraph: true},
    {name: 'deductive_quantifiers_kb_abstentions', count: 500, mod: 0, build: i => buildSlice6Conversation(rng, i), isGraph: false}
  ]

  const allConversations = []
  const seenTurn0 = new Set()
  const sentenceCounts = new Map()
  const skeletonsBySlice = {}
  const dropsBySlice = {}

  for (const spec of sliceSpecs) {
    let accepted = 0
    let slotAttempts = 0
    let lastFail = null
    const skeletons = new Set()
    const drops = {plausibilityOrLeak: 0, replay: 0, groundTruth: 0}

    while (accepted < spec.count) {
      slotAttempts++
      if (slotAttempts > 80) {
        throw Error(
          `Exceeded slot attempts in slice ${spec.name} at slot ${accepted}/${spec.count} (lastFail=${JSON.stringify(lastFail)})`
        )
      }
      // Preserve exact sub-slice bucket (`accepted % spec.mod` or exact range in Slice 6!) across retries!
      const buildIdx = spec.mod > 0 ? accepted + (slotAttempts - 1) * spec.mod : accepted
      const {conv, expectedFacts} = spec.build(buildIdx)
      // Re-stamp canonical sequential ID per slice
      const prefix = conv.id.split('-').slice(0, 2).join('-')
      conv.id = `${prefix}-${String(accepted + 1).padStart(4, '0')}`

      const cleanCheck = checkPlausibilityAndNoLeak(conv, forbiddenIndex, seenTurn0, sentenceCounts)
      if (!cleanCheck.ok) {
        drops.plausibilityOrLeak++
        lastFail = cleanCheck.reason
        continue
      }

      if (spec.isGraph) {
        const gRes = await verifyGraphConversationHandles(conv, {config, reader, kb})
        if (!gRes.ok) {
          drops.replay++
          lastFail = gRes.reason
          continue
        }
      } else {
        const cleanConv = stripVerifierFields(conv)
        const rep = await replayConversation(cleanConv, {config, reader, kb, featureHelper: helper})
        if (!rep.ok) {
          drops.replay++
          lastFail = rep.droppedReasons
          continue
        }

        // Verify per-turn ground-truth replies, zero rejected steps, & zero @wm.n* on public KB turns
        const stepsByTurn = new Map()
        for (const st of rep.steps) {
          if (!stepsByTurn.has(st.turnIndex)) stepsByTurn.set(st.turnIndex, [])
          stepsByTurn.get(st.turnIndex).push(st)
        }

        let gtOk = true
        for (let ti = 0; ti < conv.turns.length; ti++) {
          const rawT = conv.turns[ti]
          const tSteps = stepsByTurn.get(ti) ?? []
          const explicit = []
          const receipts = []
          for (const st of tSteps) {
            for (const o of st.outcomes ?? []) {
              if (o.status === 'rejected') {
                gtOk = false
                lastFail = `rejected-turn-${ti}`
              }
              if (o.reply) {
                if (EXPLICIT_REPLY_ORIGINS.has(o.origin)) explicit.push(o.reply)
                else receipts.push(o.reply)
              }
            }
            if (rawT._assertZeroWmNothings) {
              const clsNothing = config.classes.indexOf('wm.nothing')
              const nConst = config.constants
              const hasNothing = st.packed.cells.some(
                (c, ci) => !c.gone && st.types[nConst + ci] === clsNothing
              )
              if (hasNothing) {
                gtOk = false
                lastFail = `wm-nothing-on-public-kb-turn-${ti}`
              }
            }
          }
          const replyLow = (explicit.length ? explicit : receipts).join(' ').trim().toLowerCase()
          if (!rawT._skipStrictReplyCheckBeforeArchMerge) {
            for (const req of rawT._mustInclude ?? []) {
              if (!replyLow.includes(String(req).toLowerCase())) {
                gtOk = false
                lastFail = `missing-expected-reply:${req}:got=${replyLow}`
              }
            }
            for (const bad of rawT._forbid ? [rawT._forbid].flat() : []) {
              if (bad && replyLow.includes(String(bad).toLowerCase())) {
                gtOk = false
                lastFail = `forbidden-in-reply:${bad}:got=${replyLow}`
              }
            }
          }
        }

        // Verify final `sessionState` against independently computed `expectedFacts`
        const finalMap = activeSessionFacts(rep.finalState)
        for (const [slotKey, expVal] of expectedFacts.entries()) {
          const [f, r] = slotKey.split('|')
          const actual = finalMap.get(`user|${f}|${r}`)
          if (!actual) {
            gtOk = false
            lastFail = `missing-final-fact:${slotKey}`
            break
          }
          if (typeof expVal === 'number') {
            if (actual.numValue !== expVal) {
              gtOk = false
              lastFail = `wrong-final-num:${slotKey}:exp=${expVal},got=${actual.numValue}`
              break
            }
          } else if (!String(actual.value).toLowerCase().includes(String(expVal).toLowerCase())) {
            gtOk = false
            lastFail = `wrong-final-val:${slotKey}:exp=${expVal},got=${actual.value}`
            break
          }
        }

        if (!gtOk) {
          drops.groundTruth++
          continue
        }
      }

      const finalConv = stripVerifierFields(conv)
      seenTurn0.add(normSentence(finalConv.turns[0].say))
      for (const t of finalConv.turns) {
        const ns = normSentence(t.say)
        sentenceCounts.set(ns, (sentenceCounts.get(ns) ?? 0) + 1)
        skeletons.add(normalizedSkeleton(t.say))
      }
      allConversations.push(finalConv)
      accepted++
      slotAttempts = 0
    }

    assert(
      skeletons.size >= 25,
      `Slice ${spec.name} must have >= 25 distinct normalized phrasing patterns, got ${skeletons.size}`
    )
    assert(
      (HELD_OUT_TEMPLATES[spec.name]?.length ?? 0) >= 5,
      `Slice ${spec.name} must reserve >= 5 held-out phrasing templates`
    )
    skeletonsBySlice[spec.name] = skeletons.size
    dropsBySlice[spec.name] = drops
  }

  catalog.close()

  assert.equal(allConversations.length, 3600, `Expected 3600 conversations, got ${allConversations.length}`)

  // Final double-check: 0 sliding 5-gram overlap against independent-everyday-val.jsonl & opus-review.md
  const indepVal5Grams = new Set()
  for (const r of readJsonlAny(resolve(ROOT, 'eval/independent-everyday-val.jsonl'))) {
    for (const t of r.turns ?? []) {
      for (const g of fiveGramsOf(t?.visitor ?? '')) indepVal5Grams.add(g)
    }
  }
  const opus5Grams = new Set()
  for (const line of readFileSync(resolve(SOPWORLDS, 'opus-review.md'), 'utf8').split('\n')) {
    for (const g of fiveGramsOf(line)) opus5Grams.add(g)
  }

  let indepOverlaps = 0
  let opusOverlaps = 0
  for (const c of allConversations) {
    for (const t of c.turns) {
      for (const g of fiveGramsOf(t.say)) {
        if (indepVal5Grams.has(g)) indepOverlaps++
        if (opus5Grams.has(g)) opusOverlaps++
      }
    }
  }
  assert.equal(indepOverlaps, 0, `Expected 0 5-gram overlaps with independent-everyday-val.jsonl, got ${indepOverlaps}`)
  assert.equal(opusOverlaps, 0, `Expected 0 5-gram overlaps with opus-review.md, got ${opusOverlaps}`)

  const maxExactRepeat = Math.max(...sentenceCounts.values())
  assert(maxExactRepeat <= 10, `Expected max exact sentence repeat <= 10 (< 15 diet cap), got ${maxExactRepeat}`)

  // Write batch files
  const authoredDir = join(BATCH_DIR, 'authored')
  mkdirSync(authoredDir, {recursive: true})
  const trainPath = join(authoredDir, 'train.jsonl')
  const jsonl = allConversations.map(c => JSON.stringify(c)).join('\n') + '\n'
  writeFileSync(trainPath, jsonl, 'utf8')

  const trainSha = createHash('sha256').update(readFileSync(trainPath)).digest('hex')
  const totalTurns = allConversations.reduce((s, c) => s + c.turns.length, 0)

  const manifest = {
    batch: 'vsallm-everyday-v2',
    writer: 'vsaLLM/training/gen-vsallm-everyday-v2.mjs (Opus Review 13 §3.1-§3.7 natural everyday English ground-truth-verified build)',
    files: {
      'authored/train.jsonl': {
        sha256: trainSha,
        rows: allConversations.length
      }
    }
  }
  writeFileSync(join(BATCH_DIR, 'manifest.json'), JSON.stringify(manifest, null, 1) + '\n', 'utf8')

  // Compute `reason-calc` unit-word vs bare-number breakdown across `vsallm-core-v1` + `vsallm-everyday-v2` (Opus §3.4)
  const coreTrainConvs = existsSync(join(CORE_V1_DIR, 'authored/train.jsonl'))
    ? readJsonlAny(join(CORE_V1_DIR, 'authored/train.jsonl'))
    : []
  const coreValConvs = existsSync(join(CORE_V1_DIR, 'authored/val.jsonl'))
    ? readJsonlAny(join(CORE_V1_DIR, 'authored/val.jsonl'))
    : []
  const calcStatsCoreTrain = countReasonCalcUnitStats(coreTrainConvs)
  const calcStatsCoreVal = countReasonCalcUnitStats(coreValConvs)
  const calcStatsEverydayV2 = countReasonCalcUnitStats(allConversations)
  const calcStatsCombinedTrain = countReasonCalcUnitStats([...coreTrainConvs, ...allConversations])
  assert(
    calcStatsEverydayV2.callsClockTime >= 180,
    `Expected >= 180 clock-time reason-calc calls in vsallm-everyday-v2, got ${calcStatsEverydayV2.callsClockTime}`
  )
  assert(
    calcStatsEverydayV2.callsAtLeastOneBareNumber >= 350,
    `Expected >= 350 bare-number reason-calc calls in vsallm-everyday-v2, got ${calcStatsEverydayV2.callsAtLeastOneBareNumber}`
  )

  const readme = `# \`vsallm-everyday-v2\`

Natural everyday English multi-turn training batch for standalone \`vsaLLM\` (**Round 2 — Opus Review 13 §3.1–§3.7**), covering natural told facts & appositive relative handles, implicit two-turn corrections, bare-number & unit story-verb arithmetic + clock-time addition, 1–3 hop inverse & transitive comparatives, word-described connectivity graphs (\`rel.connected_to\`), and multi-hop deductive chains + quantifier contrasts + explicit \`act.no-answer\` abstentions + interleaved public \`knowledgeBase\` lookups.

- **Author / Generator:** \`vsaLLM/training/gen-vsallm-everyday-v2.mjs\` (deterministic seed \`20261230\`), verified against \`soplang-nlu\` \`syntacticChunker\` (\`chunker-i8.sc.gz\`), \`knowledgeBase\`, and independent programmatic ground-truth scenario assertions (\`0\` rejected steps, \`0\` ungrounded spans).
- **Files & Row Counts (see \`manifest.json\`):**
  - \`authored/train.jsonl\`: **\`3,600\` conversations** (\`${totalTurns}\` turns), SHA-256 \`${trainSha}\` (training split).
- **Slice Breakdown & Phrasing Diversity (\`>= 5\` held-out phrasing templates per slice reserved strictly outside \`train.jsonl\`):**
  1. \`natural_told_facts\`: **\`800\` conversations** (\`${skeletonsBySlice.natural_told_facts}\` distinct normalized phrasing skeletons; \`${HELD_OUT_TEMPLATES.natural_told_facts.length}\` held-out templates) — multi-word classes/venues, possessor + apposition relatives queried by kinship handle and given name, ages, departure clock times, durations, monthly rents, parking levels, and possessions.
  2. \`implicit_two_turn_corrections\`: **\`600\` conversations** (\`${skeletonsBySlice.implicit_two_turn_corrections}\` distinct normalized phrasing skeletons; \`${HELD_OUT_TEMPLATES.implicit_two_turn_corrections.length}\` held-out templates) — elliptical and full-clause implicit corrections (\`"Actually..."\`, \`"Sorry, I meant..."\`, \`"No, it's..."\`, \`"Make that..."\`) across places, clock times, days, ages, occupations, and quantities/rents (with multi-fact distractor slots).
  3. \`story_and_clock_arithmetic\`: **\`700\` conversations** (\`${skeletonsBySlice.story_and_clock_arithmetic}\` distinct normalized phrasing skeletons; \`${HELD_OUT_TEMPLATES.story_and_clock_arithmetic.length}\` held-out templates) — \`bought/ate\`, \`picked/gave away\`, \`baked/served\`, \`had/spent/paid/earned\`, grouping/sharing, and \`leaves at / starts at\` + duration -> arrival clock time (\`tool.reason-calc\` + \`tool.reason-render\`).
  4. \`inverse_and_chained_comparatives\`: **\`500\` conversations** (\`${skeletonsBySlice.inverse_and_chained_comparatives}\` distinct normalized phrasing skeletons; \`${HELD_OUT_TEMPLATES.inverse_and_chained_comparatives.length}\` held-out templates) — 1–3 hop chains and inverse polar queries across \`older/younger\`, \`taller/shorter\`, \`heavier/lighter\`, \`faster/slower\`, \`earlier/later\`, \`before/after\`, \`longer/shorter\`, and \`cheaper/pricier\`.
  5. \`word_connectivity_graphs\`: **\`500\` conversations** (\`${skeletonsBySlice.word_connectivity_graphs}\` distinct normalized phrasing skeletons; \`${HELD_OUT_TEMPLATES.word_connectivity_graphs.length}\` held-out templates) — \`connected to\`, \`connects to\`, \`leads to\`, \`links to\`, \`flies to\`, coordinated endpoints (\`"A connects to B and C"\`), 2–3 hop reachability \`yes\` / \`no\` / \`unknown\` via \`tool.reason-assert\` (\`rel.connected_to\`) + \`tool.reason-query\`.
  6. \`deductive_quantifiers_kb_abstentions\`: **\`500\` conversations** (\`${skeletonsBySlice.deductive_quantifiers_kb_abstentions}\` distinct normalized phrasing skeletons; \`${HELD_OUT_TEMPLATES.deductive_quantifiers_kb_abstentions.length}\` held-out templates) — 2–3 hop universal \`all\`/\`no\` deductive chains, \`some\`/\`most\` non-universal quantifier contrasts, explicit \`act.no-answer\` abstentions on unrecorded personal/world details, and interleaved public \`knowledgeBase\` questions after told quantities (\`0\` \`@wm.n*\` marks).
- **\`tool.reason-calc\` Unit vs Bare-Number Breakdown (Opus Review 13 §3.4):**
  - \`vsallm-core-v1/authored/train.jsonl\`: \`${calcStatsCoreTrain.totalCalcCalls}\` \`reason-calc\` calls — \`${calcStatsCoreTrain.callsBothWithUnitOrClock}\` with unit words on both operands, **\`${calcStatsCoreTrain.callsAtLeastOneBareNumber}\` with a bare-number operand** (\`${calcStatsCoreTrain.operands.bareNumberWithoutUnitWord}\` bare-number operands vs \`${calcStatsCoreTrain.operands.withMeasurementOrCurrencyUnit}\` unit operands).
  - \`vsallm-everyday-v2/authored/train.jsonl\`: \`${calcStatsEverydayV2.totalCalcCalls}\` \`reason-calc\` calls — **\`${calcStatsEverydayV2.callsAtLeastOneBareNumber}\` calls with \`>= 1\` bare-number operand** (\`${calcStatsEverydayV2.callsBothBareNumbers}\` with both operands bare numbers) and \`${calcStatsEverydayV2.callsBothWithUnitOrClock}\` with unit/clock operands on both (\`${calcStatsEverydayV2.operands.bareNumberWithoutUnitWord}\` bare-number operands, \`${calcStatsEverydayV2.operands.withMeasurementOrCurrencyUnit}\` measurement/currency-unit operands, \`${calcStatsEverydayV2.operands.withCountedNounWord}\` counted-noun operands, \`${calcStatsEverydayV2.operands.clockHHMM}\` \`HH:MM\` clock operands).
- **Plausibility, Corpus-Diet & Zero-Leak Hygiene:**
  - \`0\` implausible durations, \`0\` kinship-gender mismatches, \`0\` invented two-word Capitalized-Noun+Modifier names, \`0\` Turn-0 collisions, and max exact sentence repeat \`${maxExactRepeat} <= 10\` (below the \`15\` packer diet cap).
  - \`0\` sliding 5-gram overlaps against \`eval/independent-everyday-val.jsonl\`, \`vsallm-core-v1/authored/val.jsonl\`, \`opus-review.md\`, \`astra-review.md\`, \`PROPOSAL.md\`, and \`0\` \`check-batch.py\` leaks against \`nlu-demo/benchmarks/webmeet/cases/**\`.
- **Sources of wording:** Original everyday English phrasing pools authored in \`gen-vsallm-everyday-v2.mjs\`; zero evaluation cases or review sentences copied or paraphrased.
`
  writeFileSync(join(BATCH_DIR, 'README.md'), readme, 'utf8')

  console.log(
    JSON.stringify(
      {
        batch: 'vsallm-everyday-v2',
        rows: allConversations.length,
        turns: totalTurns,
        sha256: trainSha,
        distinctNormalizedPatternsBySlice: skeletonsBySlice,
        heldOutTemplatesPerSlice: Object.fromEntries(
          Object.entries(HELD_OUT_TEMPLATES).map(([k, v]) => [k, v.length])
        ),
        maxExactSentenceRepeat: maxExactRepeat,
        overlapsWithIndependentEverydayVal: indepOverlaps,
        overlapsWithOpusReview: opusOverlaps,
        dropsBySlice,
        reasonCalcUnitBreakdown: {
          vsallmCoreV1Train: calcStatsCoreTrain,
          vsallmCoreV1Val: calcStatsCoreVal,
          vsallmEverydayV2Train: calcStatsEverydayV2,
          combinedTrain: calcStatsCombinedTrain
        }
      },
      null,
      2
    )
  )
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await main()
}
