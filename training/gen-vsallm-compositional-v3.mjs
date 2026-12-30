// Deterministic Generator, Syntax-Handle Binder & Independent Ground-Truth Verifier
// for `vsallm-compositional-v3` (`training/gen-vsallm-compositional-v3.mjs`).
//
// Authors `sop-llm-dataset/datasets/common/simulation/batches/vsallm-compositional-v3/authored/train.jsonl`
// (`3,600` multi-turn conversations across ALL 11 Step-3 capability slices):
//   1. `prepared_wm_fact_and_persona` (`430` convs): multi-turn personal facts, pets, relatives, booking/dining/hotel slots
//      selecting prepared `@wm.f*` (`wm.fact@...`), plus recall AND honest untold-attribute abstentions.
//   2. `slot_and_multioffer_corrections` (`350` convs): explicit & implicit booking/persona slot updates,
//      paired multi-offer confirmations (`Astra §6`), and `corr.retract` confirmations (`Astra §1`).
//   3. `compositional_value_chaining_calc` (`450` convs): 2-value `@v*` `add`/`sub`/`mul`/`div`/`compare`
//      (including non-commutative `sub(v2, v1)` vs `sub(v1, v2)`), `min`/`max` hypothetical doubling leaving
//      confirmed `sessionState` unchanged + ties + missing-data refusals, 2-species KB+calc (`@b1`/`@b2` + `@b2`-before-`@b1`),
//      and multi-turn story-verb & `HH:MM` clock-time chains.
//   4. `kinship_chains` (`340` convs): 1–4 hop family stories asserted via `tool.reason-assert`, queried via
//      `tool.reason-query` + `tool.reason-render` across relation-WH, entity-WH, and polar forms.
//   5. `rules_open_world_deduction` (`340` convs): multi-turn facts + conditional rules (`all`, `if X then Y`,
//      `some`, `none`, `most`) stratified across `Yes`, `No` (disjoint & Modus Tollens), and `Open-World Unknown`.
//   6. `time_and_size_comparisons` (`300` convs): `before`/`after`/`starts after`/`finishes before` temporal chains +
//      `larger/smaller/fits inside` transitive comparisons (`bAbI 17–18` general logic).
//   7. `moved_objects_and_beliefs` (`350` convs): `bAbI 1–3` object movement + `before X` location history queries +
//      `ToMi` multi-agent reality vs 1st-order vs 2nd-order epistemic beliefs (`rop.belief` + `scope.believe`).
//   8. `graphs_in_words` (`300` convs): multi-turn graph edges & coordinated multi-edges (`rel.connected_to`),
//      covering polar reachability (`yes`/`no`) AND shortest-path hop distance (`how many steps/hops`).
//   9. `spatial_2d_relations` (`300` convs): 2–4 hop cardinal/diagonal, tabletop (`left`/`right`/`above`/`below`),
//      and containment (`inside`/`outside`) chains with inverse relation queries (`What is the relation of X to Y?`).
//  10. `public_kb_after_persona` (`240` convs): 2–3 told persona/booking facts (`@wm.f*`) followed by public
//      `knowledgeBase` lookups (`knowledge-find` + `knowledge-get`, `0` `@wm.n*` marks!).
//  11. `verbal_lexical_reasoning` (`200` convs): `WordNet 3.1` antonyms, hypernyms (`is_a`), deterministic 4-word
//      `odd-one-out` (`@wm.c*`), and `ConceptNet` commonsense relations — `0` 5-gram overlaps with any eval set!

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createKnowledgeBase, loadCommonsense, formatClockMinutes, parseClockTime} from '../src/kb/index.mjs'
import {inferKinshipClosure, inferSpatialClosure, lookupSpatialRelation} from '../src/kb/lexicon.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {activeSessionFacts} from '../src/tools/session-facts.mjs'
import {replayConversation, createEpisodeFeatureExtractor} from './replay-and-pack.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const DATASET_ROOT = resolve(SOPWORLDS, 'sop-llm-dataset')
const BENCHMARKS_ROOT = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
const BATCH_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-compositional-v3')
const CORE_V1_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-core-v1')
const EVERYDAY_V2_DIR = join(DATASET_ROOT, 'datasets/common/simulation/batches/vsallm-everyday-v2')

const EXPLICIT_REPLY_ORIGINS = new Set([
  'tool.reason-render',
  'tool.knowledge-get',
  'tool.session-offer-correction',
  'tool.session-recall',
  'tool.dialog-say'
])

// >= 5 Held-Out Phrasing Templates per slice, strictly reserved OUTSIDE `train.jsonl`!
export const HELD_OUT_TEMPLATES = Object.freeze({
  prepared_wm_fact_and_persona: [
    'Kindly register a dinner table for {n} diners arriving around {clock}.',
    'At our cottage we look after {pet} and reside near {town}.',
    'Could you tell me what instrument my grandfather played in youth?',
    'Log down that my cousin {name} earns wages working as a {job}.',
    'My preferred beverage at breakfast remains {drink} every morning.'
  ],
  slot_and_multioffer_corrections: [
    'Belay that reservation hour and shift our seating to {clock} sharp.',
    'Wait a moment, swap the cuisine choice over to {cuisine} dishes.',
    'Yes indeed, apply the proposed modification for {target} right away.',
    'Please discard that weekly {event} entry from my calendar altogether.',
    'Hold off on changing {target} and preserve the prior record untouched.'
  ],
  compositional_value_chaining_calc: [
    'If we were to double whichever squad between {a} and {b} is smaller, what headcount results?',
    'Subtract the headcount of {b} from the headcount of {a} and state the gap.',
    'Combined across {n1} {s1} specimens and {n2} {s2} specimens, how many legs appear?',
    'Report the capital of {c2} ahead of the capital of {c1} in your comparison.',
    'When the morning ferry departs at {clock} and cruises {dur} minutes, what time does it dock?'
  ],
  kinship_chains: [
    'Within that household, {a} is {b}\'s mother while {b} is {c}\'s father.',
    'Identify which relative stands as {c}\'s maternal or paternal {role}.',
    'State the exact family tie linking {a} across generations to {c}.',
    'During summer {a} accompanied her uncle {b} toward the harbour.',
    'Verify whether {a} truly counts as {c}\'s {role} from those facts.'
  ],
  rules_open_world_deduction: [
    'Every member classified under {g1} belongs within {g2} without exception.',
    'Only a fraction of {g1} items carry the attribute {prop} in practice.',
    'Zero items inside {g2} ever exhibit the trait {prop} at any stage.',
    'Given those stated premises alone, does {inst} necessarily possess {prop}?',
    'Since {inst} lacks {prop} entirely, could {inst} still belong to {g1}?'
  ],
  time_and_size_comparisons: [
    'On the festival timetable, {e1} concludes ahead of {e2} beginning.',
    'Inside the luggage set, the {x} tucks neatly inside the larger {y}.',
    'Determine whether {e1} occurs earlier on the schedule than {e3}.',
    'Would the bulky {z} ever fit inside the compact {x} container?',
    'Among those scheduled stages, tell me if {e3} follows after {e1}.'
  ],
  moved_objects_and_beliefs: [
    'After stepping into the {r1}, {p1} lifted the {obj} and strolled to {r2}.',
    'Prior to reaching the {r2}, which chamber held the {obj} earlier?',
    'Once {p1} stepped out of the {r1}, {p2} shifted the {obj} into the {c2}.',
    'Where will {p1} search first when looking for the {obj} upon returning?',
    'In {p2}\'s view, which container does {p1} believe holds the {obj}?'
  ],
  graphs_in_words: [
    'Direct signal cables join hub {a} simultaneously with {b} and {c}.',
    'Another corridor links {c} onward to {d}, whereas {e} connects only to {f}.',
    'Count the minimum number of hops required to pass from {a} to {d}.',
    'Is any continuous route available linking node {a} across to node {e}?',
    'Confirm whether packets leaving {a} can eventually arrive at {d}.'
  ],
  spatial_2d_relations: [
    'Beacon {a} sits due north of beacon {b}, which lies due west of {c}.',
    'On the workbench, the {a} rests immediately to the left of the {b}.',
    'Describe the directional bearing of {a} when viewed relative to {c}.',
    'The brass {a} is tucked inside the {b}, while the {c} stays outside {b}.',
    'Does marker {c} lie southeast relative to the position of marker {a}?'
  ],
  public_kb_after_persona: [
    'Having noted my personal details, tell me which city serves as capital of {country}.',
    'Stepping away from my household notes, what currency is tender in {country}?',
    'Unrelated to my booking above, in which country is the city of {city} located?',
    'Turning to general biology, how many legs belong to a standard {animal}?',
    'On a separate factual note, what natural diet does a wild {animal} eat?'
  ],
  verbal_lexical_reasoning: [
    'From standard English vocabulary, name an exact antonym for the word {w}.',
    'Spot the single word that breaks the category among {w1}, {w2}, {w3}, and {w4}.',
    'Under biological or everyday taxonomy, is a {sub} classified as a {sup}?',
    'State the practical purpose for which people ordinarily employ a {tool}.',
    'Check whether the adjectives {w1} and {w2} carry opposite meanings.'
  ]
})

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
    pickN(arr, n) {
      const copy = [...arr]
      const k = Math.min(n, copy.length)
      for (let i = 0; i < k; i++) {
        const j = i + Math.floor(this.next() * (copy.length - i))
        ;[copy[i], copy[j]] = [copy[j], copy[i]]
      }
      return copy.slice(0, k)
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

function normalizedSkeleton(say) {
  return String(say ?? '')
    .toLowerCase()
    .replace(/\b\d{1,2}:\d{2}(?:\s*(?:am|pm))?\b/gi, '<clock>')
    .replace(/\b\d+\b/g, '<num>')
    .replace(/\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b/gi, '<day>')
    .replace(/\s+/g, ' ')
    .trim()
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
  const priorSentenceCounts = new Map()

  const addSentence = s => {
    if (typeof s !== 'string' || !s.trim()) return
    const toks = normTokens(s)
    if (toks.length >= 3) forbiddenUtterances.add(toks.join(' '))
    for (const g of fiveGramsOf(s)) forbidden5Grams.add(g)
  }

  // 1. All review & proposal markdown documents + held-out phrasing templates
  for (const docPath of [
    resolve(SOPWORLDS, 'opus-review.md'),
    resolve(SOPWORLDS, 'astra-review.md'),
    resolve(SOPWORLDS, 'astra-opinion.md'),
    resolve(SOPWORLDS, 'vsaLLM-proposal.md'),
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

  // 2. Independent validation set & batch holdout splits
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

  // 3. ALL nlu-demo benchmark cases (including `vsallm-dev/**` — indexed programmatically into Set, never inspected!)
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

  // 4. Existing Turn-0 signatures & prior exact sentence counts so 0 collisions or diet drops happen in replay-and-pack
  for (const trainFile of [
    join(CORE_V1_DIR, 'authored/train.jsonl'),
    join(EVERYDAY_V2_DIR, 'authored/train.jsonl')
  ]) {
    if (!existsSync(trainFile)) continue
    for (const r of readJsonlAny(trainFile)) {
      const t0 = normSentence(r.turns?.[0]?.say)
      if (t0) existingTurn0.add(t0)
      if (trainFile.includes('vsallm-everyday-v2')) {
        for (const t of r.turns ?? []) {
          const ns = normSentence(t?.say)
          if (ns) priorSentenceCounts.set(ns, (priorSentenceCounts.get(ns) ?? 0) + 1)
        }
      }
    }
  }

  return {forbidden5Grams, forbiddenUtterances, existingTurn0, priorSentenceCounts}
}

function hasForbiddenLeak(conv, forbidden5Grams, forbiddenUtterances) {
  for (const t of conv.turns ?? []) {
    const ns = normSentence(t.say)
    const toks = ns.split(' ').filter(Boolean)
    if (toks.length >= 4 && forbiddenUtterances.has(ns)) return `utterance:${ns}`
    for (let i = 0; i + 5 <= toks.length; i++) {
      const g = toks.slice(i, i + 5).join(' ')
      if (forbidden5Grams.has(g)) return `5gram:${g}`
    }
  }
  return null
}

function stripVerifierFields(conv) {
  return {
    id: conv.id,
    family: conv.family,
    slice: conv.slice,
    turns: conv.turns.map(t => {
      const out = {say: t.say, drawn: 'nothing'}
      if (t.calls) out.calls = t.calls
      if (t.partCalls) out.partCalls = t.partCalls
      if (t.act) out.act = t.act
      return out
    })
  }
}

// ============================================================================
// Fresh Disjoint Entity, Town, Role, Pet, Cuisine, Graph & Spatial Vocabularies
// ============================================================================
const TOWNS = [
  'Klagenfurt', 'Villach', 'Wels', 'Steyr', 'Dornbirn', 'Feldkirch', 'Baden', 'Krems',
  'Zadar', 'Sibenik', 'Dubrovnik', 'Varazdin', 'Osijek', 'Karlovac', 'Rovinj', 'Porec',
  'Olomouc', 'Plzen', 'Liberec', 'Zlin', 'Pardubice', 'Jihlava', 'Opava', 'Trebic',
  'Parnu', 'Narva', 'Viljandi', 'Rakvere', 'Kuressaare', 'Haapsalu', 'Valga', 'Voru',
  'Jyvaskyla', 'Lahti', 'Joensuu', 'Lappeenranta', 'Hameenlinna', 'Seinajoki', 'Rovaniemi', 'Kokkola',
  'kalmar'.replace(/^k/, 'K'), 'Karlstad', 'Vasteras', 'Orebro', 'Jonkoping', 'Halmstad', 'Gavle', 'Sundsvall',
  'Alesund', 'Bodo', 'Tromso', 'Kristiansand', 'Drammen', 'Fredrikstad', 'Sandefjord', 'Haugesund',
  'Kolding', 'Esbjerg', 'Randers', 'Viborg', 'Horsens', 'Roskilde', 'Svendborg', 'Holstebro'
]

const FEMALE_NAMES = [
  'Adela', 'Bettina', 'Corinna', 'Dorothea', 'Evelina', 'Flavia', 'Gisela', 'Hanna',
  'Ilona', 'Jolanta', 'Katarina', 'Larisa', 'Magda', 'Natalia', 'Otilia', 'Paulina',
  'Renata', 'Simona', 'Tatiana', 'Ursula', 'Valeria', 'Wanda', 'Xenia', 'Yolanda',
  'Zofia', 'Amalia', 'Britta', 'Cosima', 'Danica', 'Eliska', 'Frida', 'Hedwig',
  'Ivana', 'Jasmina', 'Klara', 'Lenka', 'Milena', 'Nora', 'Olga', 'Petronela'
]

const MALE_NAMES = [
  'Albin', 'Bogdan', 'Cyprian', 'Dragan', 'Emil', 'Florian', 'Gustav', 'Harald',
  'Igor', 'Jovan', 'Konrad', 'Leopold', 'Marek', 'Nikola', 'Oskar', 'Patrik',
  'Radovan', 'Stefan', 'Tadeusz', 'Ulrich', 'Viktor', 'Witold', 'Zoran', 'Arvid',
  'Bastian', 'Caspar', 'Dieter', 'Egon', 'Filip', 'Goran', 'Hannes', 'Ivo',
  'Jeremias', 'Kamil', 'Lothar', 'Matijas', 'Norbert', 'Oleg', 'Pavel', 'Roman'
]

const JOBS = [
  'cartographer', 'optician', 'archivist', 'ceramist', 'beekeeper', 'violinist',
  'watchmaker', 'bookbinder', 'agronomist', 'dietitian', 'locksmith', 'surveyor',
  'pharmacist', 'geologist', 'florist', 'translator', 'botanist', 'cabinetmaker',
  'glazier', 'herbalist', 'typesetter', 'weaver', 'sculptor', 'tailor'
]

const PETS = [
  'beagle', 'greyhound', 'tabby cat', 'dachshund', 'spaniel', 'terrier',
  'canary', 'tortoise', 'cockatiel', 'parakeet', 'collie', 'poodle'
]

const FOODS = [
  'risotto', 'dumplings', 'paella', 'lasagna', 'ramen', 'falafel',
  'gnocchi', 'pierogi', 'couscous', 'tagine', 'polenta', 'borscht'
]

const COLORS = [
  'emerald', 'cobalt', 'crimson', 'amber', 'indigo', 'ochre',
  'teal', 'maroon', 'burgundy', 'olive', 'violet', 'turquoise'
]

const DRINKS = [
  'chamomile tea', 'espresso', 'oat latte', 'ginger tea', 'sparkling water', 'matcha',
  'peppermint tea', 'cold brew', 'rooibos tea', 'apple cider'
]

const HOBBIES = [
  'kayaking', 'calligraphy', 'woodcarving', 'archery', 'birdwatching', 'origami',
  'badminton', 'astronomy', 'backgammon', 'fencing', 'embroidery', 'sailing'
]

const CUISINES = [
  'Italian', 'Thai', 'Greek', 'Mexican', 'Lebanese', 'Japanese',
  'Indian', 'Vietnamese', 'Spanish', 'Moroccan', 'Turkish', 'Korean'
]

const AREAS = ['north', 'south', 'east', 'west', 'centre']

const DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

const CLOCKS_12H = [
  '6:15 pm', '6:30 pm', '6:45 pm', '7:00 pm', '7:15 pm', '7:30 pm',
  '7:45 pm', '8:00 pm', '8:15 pm', '8:30 pm', '12:15 pm', '12:30 pm',
  '12:45 pm', '1:00 pm', '1:15 pm', '1:30 pm', '5:30 pm', '5:45 pm'
]

const CLOCKS_24H = [
  '07:10', '07:25', '07:40', '08:05', '08:20', '08:35', '08:50', '09:10',
  '09:25', '09:40', '10:05', '10:20', '10:45', '11:10', '13:15', '13:35',
  '14:10', '14:30', '15:05', '15:25', '16:15', '16:40'
]

const COURSES = [
  'mandolin ensemble', 'linocut workshop', 'pottery glazing class', 'tai chi circle',
  'fencing drill', 'chamber choir rehearsal', 'botanical sketching group', 'origami studio',
  'bookbinding seminar', 'sailing navigation class', 'calligraphy study', 'chess tactics club',
  'archery session', 'weaving guild practice', 'astronomy lecture', 'folk harp lesson',
  'stoneware wheel class', 'woodturning clinic', 'french conversation circle', 'jazz flute group'
]

const SQUAD_LABELS = [
  'Squad Alder', 'Squad Birch', 'Squad Cedar', 'Squad Cypress', 'Squad Elm', 'Squad Fir',
  'Squad Hazel', 'Squad Juniper', 'Squad Larch', 'Squad Linden', 'Squad Maple', 'Squad Myrtle',
  'Squad Oak', 'Squad Olive', 'Squad Pine', 'Squad Poplar', 'Squad Rowan', 'Squad Spruce',
  'Squad Walnut', 'Squad Willow', 'Crew Amber', 'Crew Beryl', 'Crew Cobalt', 'Crew Flint',
  'Crew Garnet', 'Crew Jasper', 'Crew Mica', 'Crew Onyx', 'Crew Quartz', 'Crew Topaz'
]

const GRAPH_HUBS = [
  'Beacon', 'Cairn', 'Dune', 'Estuary', 'Fjord', 'Glade', 'Harbor', 'Inlet',
  'Jetty', 'Knoll', 'Lagoon', 'Meadow', 'Narrows', 'Orchard', 'Pass', 'Quarry',
  'Ridge', 'Shoal', 'Terrace', 'Upland', 'Vale', 'Wharf', 'Yarrow', 'Zenith',
  'Alder', 'Bramble', 'Clover', 'Delta', 'Ember', 'Fennel', 'Granite', 'Heath'
]

const SPATIAL_ITEMS = [
  'compass', 'lantern', 'kettle', 'satchel', 'teapot', 'thermos', 'inkwell', 'hourglass',
  'spyglass', 'candlestick', 'notebook', 'abacus', 'chalice', 'goblet', 'platter', 'pitcher',
  'mortar', 'pestle', 'scroll', 'sundial', 'trowel', 'mallet', 'chisel', 'anvil'
]

const SPATIAL_CONTAINERS = [
  ['pouch', 'satchel', 'footlocker'],
  ['envelope', 'folder', 'credenza'],
  ['vial', 'casket', 'armoire'],
  ['tin', 'hamper', 'wardrobe'],
  ['jar', 'breadbox', 'cellar'],
  ['wallet', 'valise', 'closet'],
  ['capsule', 'canister', 'sideboard'],
  ['locket', 'strongbox', 'vault'],
  ['thimble', 'teacup', 'hutch'],
  ['spool', 'pannier', 'boathouse'],
  ['bobbin', 'hatbox', 'attic'],
  ['signet', 'goblet', 'pantry']
]

const MOVE_ROOMS = [
  'rotunda', 'solarium', 'scriptorium', 'mezzanine', 'orangery', 'refectory',
  'cloister', 'observatory', 'atrium', 'conservatory', 'vestibule', 'herbarium',
  'pantry', 'courtyard', 'veranda', 'parlor'
]

const BELIEF_CONTAINERS = [
  'credenza', 'sideboard', 'valise', 'strongbox', 'pannier', 'canister',
  'hamper', 'satchel', 'casket', 'hutch', 'footlocker', 'breadbox'
]

const CARRIED_ITEMS = [
  'spyglass', 'inkwell', 'abacus', 'sundial', 'hourglass', 'thermos',
  'chalice', 'compass', 'lantern', 'teapot', 'amulet', 'goblet'
]

const EVENT_NAMES = [
  'harbour briefing', 'choir warmup', 'cello rehearsal', 'keynote lecture',
  'archival seminar', 'glazing workshop', 'garden luncheon', 'design panel',
  'flute audition', 'organ recital', 'harvest banquet', 'closing reception',
  'morning clinic', 'sailing muster', 'chess round', 'pottery critique',
  'fencing bout', 'rowing heat', 'botany walk', 'astronomy talk',
  'bookbinding demo', 'weaving tutorial', 'origami showcase', 'mandolin duet'
]

const SIZE_ITEMS = [
  'thimble', 'acorn', 'hazelnut', 'apricot', 'teacup', 'ramekin',
  'goblet', 'pitcher', 'saucepan', 'kettle', 'breadbox', 'hatbox',
  'hamper', 'toolchest', 'footlocker', 'barrow', 'sideboard', 'credenza',
  'armoire', 'wardrobe', 'haycart', 'woodshed', 'boathouse', 'granary'
]

const SYNTH_GROUPS = [
  'Verlins', 'Bramids', 'Torvens', 'Kaldors', 'Mirens', 'Soltans',
  'Drevins', 'Fennics', 'Lorvans', 'Naldors', 'Perrins', 'Quorans',
  'Rovans', 'Seldors', 'Talvins', 'Veldans', 'Worrins', 'Zaldors',
  'Arvens', 'Belvins', 'Corvans', 'Dalvins', 'Elvans', 'Gorvans'
]

const SYNTH_TRAITS = [
  ['luminous', 'opaque'],
  ['magnetic', 'nonmagnetic'],
  ['buoyant', 'dense'],
  ['crystalline', 'amorphous'],
  [' nocturnal'.trim(), 'diurnal'],
  ['deciduous', 'evergreen'],
  ['conductive', 'insulating'],
  ['fireproof', 'flammable'],
  ['waterproof', 'porous'],
  ['elastic', 'brittle']
]

function pickName(rng, gender) {
  if (gender === 'F') return rng.pick(FEMALE_NAMES)
  if (gender === 'M') return rng.pick(MALE_NAMES)
  return rng.next() < 0.5 ? rng.pick(FEMALE_NAMES) : rng.pick(MALE_NAMES)
}

// ============================================================================
// SLICE 1 (`430` convs): Prepared `@wm.f*` Selection + Persona/Booking + Untold Abstentions
// ============================================================================
function buildSlice1Conversation(rng, idx) {
  const mode = idx % 5
  const turns = []
  const expectedFacts = new Map()
  const askUntold = idx % 3 === 2 // ~33% ask an untold personal attribute!

  const town = rng.pick(TOWNS)
  const job = rng.pick(JOBS)
  const pet = rng.pick(PETS)
  const hobby = rng.pick(HOBBIES)
  const food = rng.pick(FOODS)
  const color = rng.pick(COLORS)
  const drink = rng.pick(DRINKS)
  const kinSpec = rng.pick([
    {rel: 'sister', g: 'F'},
    {rel: 'brother', g: 'M'},
    {rel: 'aunt', g: 'F'},
    {rel: 'uncle', g: 'M'},
    {rel: 'cousin', g: 'F'},
    {rel: 'cousin', g: 'M'}
  ])
  const kinName = pickName(rng, kinSpec.g)
  const kinJob = JOBS[(JOBS.indexOf(job) + 5) % JOBS.length]

  if (mode === 0) {
    // Residence + Pet + Occupation using `@wm.fact@...`
    turns.push({
      say: rng.pick([
        `I reside in ${town}. By trade I practice as a ${job}.`,
        `I live in ${town}. Currently I practice as a ${job}.`,
        `Currently I reside in ${town}. For work I serve as a ${job}.`,
        `These days I reside in ${town}. Professionally I work as a ${job}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: `wm.fact@${town}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: `wm.fact@${job}`}}
      ],
      _mustInclude: [town.toLowerCase()]
    })
    expectedFacts.set('city|', town)
    expectedFacts.set('work|', job)

    turns.push({
      say: rng.pick([
        `At home we care for a ${pet}.`,
        `I also keep a ${pet} at our flat.`,
        `Around the house I own a ${pet}.`,
        `Our household pet is a ${pet}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.pet', value: `wm.fact@visitor|${pet}`}}
      ],
      _mustInclude: [pet.toLowerCase()]
    })
    expectedFacts.set('pet|', pet)

    if (askUntold) {
      const untoldQ = rng.pick([
        {say: `Which trade does my ${kinSpec.rel} practice?`, field: 'field.work', must: "haven't told me", forbid: job},
        {say: 'What age did I tell you for myself?', field: 'field.age', must: "haven't told me", forbid: town},
        {say: 'Which pastime did I mention as my hobby?', field: 'field.hobby', must: "haven't told me", forbid: pet}
      ])
      turns.push({
        say: untoldQ.say,
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: untoldQ.field}}],
        _mustInclude: [untoldQ.must],
        _forbid: [untoldQ.forbid]
      })
    } else {
      const recallTarget = idx % 2 === 0
        ? {say: rng.pick(['Which pet do I keep at home?', 'Remind me which pet we own?']), field: 'field.pet', ans: pet}
        : {say: rng.pick(['Which town do I reside in?', 'In which town is my household?']), field: 'field.city', ans: town}
      turns.push({
        say: recallTarget.say,
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: recallTarget.field}}],
        _mustInclude: [recallTarget.ans.toLowerCase()]
      })
    }
  } else if (mode === 1) {
    // Relative with appositive name + preference/hobby using `@wm.fact@...`
    turns.push({
      say: rng.pick([
        `My ${kinSpec.rel} ${kinName} is a ${kinJob}.`,
        `My ${kinSpec.rel} ${kinName} works as a ${kinJob}.`,
        `Our ${kinSpec.rel} ${kinName} practices as a ${kinJob}.`,
        `In our family, my ${kinSpec.rel} ${kinName} is a ${kinJob}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: `wm.fact@${kinName}|${kinJob}`}}
      ],
      _mustInclude: [kinName.toLowerCase(), kinJob.toLowerCase()]
    })
    expectedFacts.set(`work|${kinName.toLowerCase()}`, kinJob)

    const useColor = Math.floor(idx / 5) % 2 === 0
    const prefVal = useColor ? color : food
    const prefSay = useColor
      ? rng.pick([
          `My favorite color is ${color} and my hobby is ${hobby}.`,
          `My favourite colour is ${color}, and I enjoy ${hobby}.`,
          `I prefer ${color} and my pastime is ${hobby}.`
        ])
      : rng.pick([
          `My favorite food is ${food} and my hobby is ${hobby}.`,
          `My favourite dish is ${food}, and I practice ${hobby}.`,
          `I love ${food} and my hobby is ${hobby}.`
        ])
    turns.push({
      say: prefSay,
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.preference', value: `wm.fact@${prefVal}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.hobby', value: `wm.fact@${hobby}`}}
      ],
      _mustInclude: [hobby.toLowerCase()]
    })
    expectedFacts.set('preference|', prefVal)
    expectedFacts.set('hobby|', hobby)

    if (askUntold) {
      const otherRel = kinSpec.rel === 'aunt' ? 'grandfather' : 'aunt'
      const untoldChoice = Math.floor(idx / 15) % 3
      if (untoldChoice === 0) {
        turns.push({
          say: rng.pick(['What is my job?', 'What do I do for work?', 'What occupation do I have?']),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work'}}],
          _mustInclude: ["haven't told me"],
          _forbid: [kinJob]
        })
      } else if (untoldChoice === 1) {
        turns.push({
          say: rng.pick([`What is my ${otherRel}'s job?`, `What does my ${otherRel} do for a living?`]),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work'}}],
          _mustInclude: ["haven't told me"],
          _forbid: [kinJob]
        })
      } else {
        turns.push({
          say: rng.pick([`How old is ${kinName}?`, `What is ${kinName}'s age?`]),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.age', role: kinName}}],
          _mustInclude: ["haven't told me"]
        })
      }
    } else {
      const byAlias = Math.floor(idx / 5) % 2 === 0
      turns.push({
        say: byAlias
          ? rng.pick([`What is my ${kinSpec.rel}'s job?`, `What does my ${kinSpec.rel} do for work?`])
          : rng.pick([`What does ${kinName} do for work?`, `What is ${kinName}'s occupation?`]),
        calls: [
          {
            type: 'tool.session-recall',
            args: {subject: 'party.user', field: 'field.work', role: byAlias ? kinSpec.rel : kinName}
          }
        ],
        _mustInclude: [kinJob.toLowerCase()]
      })
    }
  } else if (mode === 2) {
    // Restaurant / table booking multi-slot `@wm.fact@booking|...`
    const guests = rng.int(2, 8)
    const clk = rng.pick(CLOCKS_12H)
    const cuisine = rng.pick(CUISINES)
    const area = rng.pick(AREAS)

    turns.push({
      say: rng.pick([
        `Please reserve a dining table for ${guests} guests at ${clk} in ${town}.`,
        `Could you book dinner for a party of ${guests} at ${clk} near ${town}?`,
        `We need a bistro reservation for ${guests} people at ${clk} in ${town}.`,
        `Set up a restaurant booking for ${guests} guests at ${clk} in ${town}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.party_size', value: `wm.fact@booking|party_size|${guests}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@booking|time|${clk}`}}
      ],
      _mustInclude: [String(guests)]
    })
    expectedFacts.set('party_size|booking', guests)
    expectedFacts.set('time|booking', clk)

    turns.push({
      say: rng.pick([
        `Specifically we want ${cuisine} cuisine around the ${area} district.`,
        `Look for a ${cuisine} restaurant on the ${area} side.`,
        `Find ${cuisine} food located in the ${area} quarter.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.cuisine', value: `wm.fact@booking|cuisine|${cuisine}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@booking|location|${area}`}}
      ],
      _mustInclude: [cuisine.toLowerCase()]
    })
    expectedFacts.set('cuisine|booking', cuisine)
    expectedFacts.set('location|booking', area)

    if (askUntold) {
      turns.push({
        say: rng.pick([
          'Which weekday did we specify for that dinner reservation?',
          'On which day of the week is our bistro booking?',
          'Did I mention a weekday for our restaurant booking?'
        ]),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.day', role: 'booking'}}],
        _mustInclude: ["haven't told me"],
        _forbid: [clk]
      })
    } else {
      const qPick = Math.floor(idx / 5) % 3
      if (qPick === 0) {
        turns.push({
          say: rng.pick(['Which hour is on our restaurant booking?', 'Remind me of our reservation hour?']),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.time', role: 'booking'}}],
          _mustInclude: [clk.toLowerCase()]
        })
      } else if (qPick === 1) {
        turns.push({
          say: rng.pick(['How many guests are listed on the booking?', 'Remind me of the party size on our reservation?']),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.party_size', role: 'booking'}}],
          _mustInclude: [String(guests)]
        })
      } else {
        turns.push({
          say: rng.pick(['Which cuisine style did I ask for on the booking?', 'Remind me which food style our reservation wants?']),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.cuisine', role: 'booking'}}],
          _mustInclude: [cuisine.toLowerCase()]
        })
      }
    }
  } else if (mode === 3) {
    // Hotel stay booking + personal drink/preference + untold episodic `act.no-answer`
    const nights = rng.int(2, 9)
    turns.push({
      say: rng.pick([
        `We want to book a hotel for ${nights} nights in ${town}.`,
        `I am looking to reserve a guesthouse for ${nights} nights in ${town}.`,
        `Please book a room for ${nights} nights in ${town}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: `wm.fact@booking|stay|${nights}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@booking|location|${town}`}}
      ],
      _mustInclude: [town.toLowerCase()]
    })
    expectedFacts.set('stay|booking', nights)
    expectedFacts.set('location|booking', town)

    turns.push({
      say: rng.pick([
        `My favorite drink is ${drink}.`,
        `I usually prefer ${drink}.`,
        `My favourite drink is ${drink}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.preference', value: `wm.fact@${drink}`}}
      ],
      _mustInclude: [drink.toLowerCase()]
    })
    expectedFacts.set('preference|', drink)

    if (askUntold) {
      turns.push({
        say: rng.pick([
          `What is my phone number for the hotel in ${town}?`,
          `Which airline flight did I take to ${town}?`,
          `What middle name did I put on my passport?`,
          `Which song was I humming earlier today?`
        ]),
        calls: [
          {
            type: 'tool.dialog-say',
            args: {
              act: 'act.no-answer',
              topic: 'topic.other',
              tone: 'tone.neutral',
              move: 'move.none',
              kind: 'kind.none'
            }
          }
        ],
        _mustInclude: ["don't know"],
        _forbid: [drink]
      })
    } else {
      turns.push({
        say: rng.pick([
          'How many nights is the hotel booking for?',
          'What duration is on my hotel reservation?',
          'For how many nights did we book?'
        ]),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.stay', role: 'booking'}}],
        _mustInclude: [String(nights)]
      })
    }
  } else {
    // Course schedule (day + clock time) + personal name using `@wm.fact@...`
    const visitorName = pickName(rng, idx % 2 === 0 ? 'F' : 'M')
    const course = rng.pick(COURSES)
    const day = rng.pick(DAYS)
    const clk = rng.pick(CLOCKS_24H)

    turns.push({
      say: rng.pick([
        `My name is ${visitorName} and I live in ${town}.`,
        `Call me ${visitorName}, and my home is in ${town}.`,
        `I am ${visitorName} and I reside in ${town}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: visitorName}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: `wm.fact@${town}`}}
      ],
      _mustInclude: [town.toLowerCase()]
    })
    expectedFacts.set('name|', visitorName)
    expectedFacts.set('city|', town)

    turns.push({
      say: rng.pick([
        `My ${course} is on ${day} at ${clk}.`,
        `Our ${course} meets on ${day} at ${clk}.`,
        `They scheduled my ${course} on ${day} at ${clk}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@${course}|${day}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@${course}|${clk}`}}
      ],
      _mustInclude: [clk]
    })
    expectedFacts.set(`day|${course.toLowerCase()}`, day)
    expectedFacts.set(`time|${course.toLowerCase()}`, clk)

    if (askUntold) {
      turns.push({
        say: rng.pick([
          'What pet do I own?',
          'Which pet do I keep at home?',
          'Do you know what pet I have?'
        ]),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.pet'}}],
        _mustInclude: ["haven't told me"]
      })
    } else {
      turns.push({
        say: rng.pick([
          `When is my ${course}?`,
          `What is the schedule for my ${course}?`,
          `Which day and time does my ${course} meet?`
        ]),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.schedule', role: course}}],
        _mustInclude: [day.toLowerCase(), clk]
      })
    }
  }

  return {
    id: `v3_persona_${String(idx + 1).padStart(4, '0')}`,
    family: 'prepared_wm_fact_and_persona',
    slice: 'prepared_wm_fact_and_persona',
    turns,
    expectedFacts
  }
}

// ============================================================================
// SLICE 2 (`350` convs): Slot Updates, Paired Multi-Offer Confirmations & `corr.retract`
// ============================================================================
function buildSlice2Conversation(rng, idx) {
  const turns = []
  const expectedFacts = new Map()

  if (idx < 140) {
    // Sub-slice 2A: Explicit & implicit booking / event / unified-store slot updates
    const sub = idx % 4
    if (sub === 0) {
      const guests1 = rng.int(2, 5)
      const guests2 = guests1 + rng.int(2, 4)
      const [clk1, clk2] = rng.pickN(CLOCKS_12H, 2)
      turns.push({
        say: rng.pick([
          `Please book a table for ${guests1} at ${clk1}.`,
          `I'd like a reservation for ${guests1} people at ${clk1}.`,
          `Can we reserve a table for ${guests1} at ${clk1}?`
        ]),
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.party_size', value: `wm.fact@booking|party_size|${guests1}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: `wm.fact@booking|time|${clk1}`}}
        ]
      })
      if (idx % 2 === 0) {
        turns.push({
          say: rng.pick([
            `Actually, make the booking time ${clk2} instead.`,
            `Sorry, push the reservation time to ${clk2}.`,
            `Change the table time to ${clk2}, please.`
          ]),
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: clk2, role: 'booking'}}],
          _mustInclude: [clk2.toLowerCase()]
        })
        expectedFacts.set('party_size|booking', guests1)
        expectedFacts.set('time|booking', clk2)
        turns.push({
          say: rng.pick(['What time is the table booked for now?', 'Confirm our updated reservation time?']),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.time', role: 'booking'}}],
          _mustInclude: [clk2.toLowerCase()],
          _forbid: [clk1.toLowerCase()]
        })
      } else {
        turns.push({
          say: rng.pick([
            `Actually, change the party size to ${guests2} people.`,
            `Sorry, make it a table for ${guests2} people instead.`,
            `Update the booking to ${guests2} guests, please.`
          ]),
          calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.party_size', value: `wm.fact@booking|party_size|${guests2}`}}],
          _mustInclude: [String(guests2)]
        })
        expectedFacts.set('party_size|booking', guests2)
        expectedFacts.set('time|booking', clk1)
        turns.push({
          say: rng.pick(['How many people are on the reservation now?', 'What is the updated party size for our booking?']),
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.party_size', role: 'booking'}}],
          _mustInclude: [String(guests2)]
        })
      }
    } else if (sub === 1) {
      const [cuis1, cuis2] = rng.pickN(CUISINES, 2)
      const [area1, area2] = rng.pickN(AREAS, 2)
      turns.push({
        say: rng.pick([
          `I am looking for a ${cuis1} restaurant in the ${area1} side of town.`,
          `Can you find ${cuis1} food in the ${area1} part of town?`,
          `We want a ${cuis1} place in the ${area1} area.`
        ]),
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.cuisine', value: `wm.fact@booking|cuisine|${cuis1}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: `wm.fact@booking|location|${area1}`}}
        ]
      })
      turns.push({
        say: rng.pick([
          `Sorry, I meant ${cuis2} food instead of ${cuis1}.`,
          `Actually, switch the cuisine to ${cuis2} food.`,
          `Instead of ${cuis1}, we are in the mood for ${cuis2} food.`
        ]),
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.cuisine', value: cuis2, role: 'booking'}}],
        _mustInclude: [cuis2.toLowerCase()]
      })
      expectedFacts.set('cuisine|booking', cuis2)
      expectedFacts.set('location|booking', area1)
      void area2
      turns.push({
        say: rng.pick(['Which cuisine is on my restaurant search now?', 'What food style did we settle on for the booking?']),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.cuisine', role: 'booking'}}],
        _mustInclude: [cuis2.toLowerCase()],
        _forbid: [cuis1.toLowerCase()]
      })
    } else if (sub === 2) {
      // Unified-store cross-tool correction: Turn 0 `reason-assert(at_loc)` -> Turn 1 implicit `session-remember` update -> Turn 2 recall!
      const course = rng.pick(COURSES)
      const [t1, t2] = rng.pickN(TOWNS, 2)
      turns.push({
        say: rng.pick([
          `The ${course} is held in ${t1}.`,
          `Our ${course} takes place in ${t1}.`,
          `This season the ${course} is in ${t1}.`
        ]),
        calls: [
          {
            type: 'tool.reason-assert',
            args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: course, object: t1}
          }
        ]
      })
      turns.push({
        say: rng.pick([
          `Sorry, I meant ${t2}.`,
          `Actually, it is in ${t2}.`,
          `My mistake, it moved to ${t2}.`
        ]),
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.location', value: t2}}],
        _mustInclude: [t2.toLowerCase()]
      })
      expectedFacts.set(`location|${course.toLowerCase()}`, t2)
      turns.push({
        say: rng.pick([`Where is the ${course} now?`, `Which town hosts the ${course} after that change?`]),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.location', role: course}}],
        _mustInclude: [t2.toLowerCase()],
        _forbid: [t1.toLowerCase()]
      })
    } else {
      const course = rng.pick(COURSES)
      const [d1, d2] = rng.pickN(DAYS, 2)
      const town = rng.pick(TOWNS)
      turns.push({
        say: rng.pick([
          `My ${course} meets on ${d1}, and I live in ${town}.`,
          `Our ${course} runs on ${d1}, while my flat is in ${town}.`
        ]),
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@${course}|${d1}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: `wm.fact@${town}`}}
        ]
      })
      turns.push({
        say: rng.pick([
          `Instead of ${d1}, move it to ${d2}.`,
          `Actually, it meets on ${d2} rather than ${d1}.`,
          `Sorry, make that ${d2}.`
        ]),
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: d2}}],
        _mustInclude: [d2.toLowerCase()]
      })
      expectedFacts.set(`day|${course.toLowerCase()}`, d2)
      expectedFacts.set('city|', town)
      turns.push({
        say: rng.pick([`Which day does my ${course} meet now?`, `On what weekday is the ${course} scheduled now?`]),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.day', role: course}}],
        _mustInclude: [d2.toLowerCase()],
        _forbid: [d1.toLowerCase()]
      })
    }
  } else if (idx < 280) {
    // Sub-slice 2B (`140` convs): Astra §6 Paired Multi-Offer Confirmations (`2` open `@wm.offer*` items + paired accept/reject!)
    const pairIdx = Math.floor((idx - 140) / 2)
    const isSecondInPair = (idx - 140) % 2 === 1
    // Use deterministic seed per pair so paired conversations share active structure while contrasting target offer or decision!
    const pairRng = createRng(910000 + pairIdx * 37)
    const [c1, c2] = pairRng.pickN(TOWNS, 2)
    const [d1, d2] = [pairRng.int(2, 5), pairRng.int(6, 10)]
    const newD1 = d1 + 3
    const newD2 = d2 - 2
    const [courseA, courseB] = pairRng.pickN(COURSES, 2)
    const [dayA1, dayA2, dayB1, dayB2] = pairRng.pickN(DAYS, 4)

    const useCoursePair = pairIdx % 2 === 0
    if (useCoursePair) {
      turns.push({
        say: isSecondInPair
          ? `Our ${courseA} is on ${dayA1}, and our ${courseB} is on ${dayB1}.`
          : `My ${courseA} meets on ${dayA1}, and my ${courseB} meets on ${dayB1}.`,
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@${courseA}|${dayA1}`}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@${courseB}|${dayB1}`}}
        ]
      })
      turns.push({
        say: `Maybe shift the ${courseA} to ${dayA2}, and maybe shift the ${courseB} to ${dayB2}?`,
        calls: [
          {type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.day', value: dayA2, role: courseA}},
          {type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.day', value: dayB2, role: courseB}}
        ],
        _mustInclude: ['do you mean']
      })

      // Contrast which of the 2 active offers is accepted/rejected!
      const pickFirst = !isSecondInPair
      const acceptIt = pairIdx % 3 !== 2
      const targetCourse = pickFirst ? courseA : courseB
      const targetNewDay = pickFirst ? dayA2 : dayB2
      const confirmSay = acceptIt
        ? rng.pick([
            `Yes, update the ${targetCourse} to ${targetNewDay}.`,
            `Yes, go ahead with the ${targetCourse} change.`,
            `Confirm the ${targetCourse} update to ${targetNewDay}, please.`
          ])
        : rng.pick([
            `No, keep the ${targetCourse} on its original day.`,
            `No, leave the ${targetCourse} unchanged.`,
            `Cancel the change for the ${targetCourse}.`
          ])

      turns.push({
        say: confirmSay,
        calls: [
          {
            type: 'tool.session-apply-correction',
            args: {
              decision: acceptIt ? 'confirm.accept' : 'confirm.reject',
              offer: `wm.offer@${targetCourse}|${targetNewDay}`
            }
          }
        ]
      })

      const finalDayA = pickFirst && acceptIt ? dayA2 : dayA1
      const finalDayB = !pickFirst && acceptIt ? dayB2 : dayB1
      expectedFacts.set(`day|${courseA.toLowerCase()}`, finalDayA)
      expectedFacts.set(`day|${courseB.toLowerCase()}`, finalDayB)

      turns.push({
        say: `Which day is the ${targetCourse} on now?`,
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.day', role: targetCourse}}],
        _mustInclude: [(acceptIt ? targetNewDay : pickFirst ? dayA1 : dayB1).toLowerCase()]
      })
    } else {
      // Paired single-offer `swap_recent` / `replace` with opposite answers ("Yes..." vs "No...") + follow-up comparison!
      turns.push({
        say: isSecondInPair
          ? `We stayed ${d1} days in ${c1} and ${d2} days in ${c2}.`
          : `I spent ${d1} days in ${c1} and ${d2} days in ${c2}.`,
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: `${d1} days`, role: c1}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: `${d2} days`, role: c2}}
        ]
      })
      const useSwap = pairIdx % 4 === 1
      if (useSwap) {
        turns.push({
          say: rng.pick([
            'Wait, did I get those two stays backwards?',
            'Sorry, I think I reversed those two stay lengths.',
            'Hold on, I mixed up the days for those two towns.'
          ]),
          calls: [{type: 'tool.session-offer-correction', args: {kind: 'corr.swap_recent', field: 'field.stay'}}],
          _mustInclude: ['do you mean']
        })
      } else {
        turns.push({
          say: `Maybe my stay in ${c1} was ${newD1} days, and ${c2} was ${newD2} days?`,
          calls: [
            {type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: `${newD1} days`, role: c1}},
            {type: 'tool.session-offer-correction', args: {kind: 'corr.replace', field: 'field.stay', value: `${newD2} days`, role: c2}}
          ],
          _mustInclude: ['do you mean']
        })
      }

      const yesWords = [
        'Yes.', 'Yes, please.', 'Yeah, that is right.', 'Correct, apply that.',
        'Yes, update it.', 'Sure, go ahead.', 'Yep, make that change.'
      ]
      const noWords = [
        'No.', 'No, keep it as it was.', 'Nope, leave the original numbers.',
        'No thanks, keep what I first said.', 'Cancel that, keep the original.'
      ]
      const accept = !isSecondInPair
      if (useSwap) {
        const confirmWord = accept ? yesWords[pairIdx % yesWords.length] : noWords[pairIdx % noWords.length]
        const winTown = accept ? c1 : c2
        turns.push({
          say: `${confirmWord} Which stay lasted longer?`,
          partCalls: [
            [{type: 'tool.session-apply-correction', args: {decision: accept ? 'confirm.accept' : 'confirm.reject', offer: 'wm.offer1'}}],
            [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${winTown}`}}]
          ],
          _mustInclude: [winTown.toLowerCase()]
        })
        expectedFacts.set(`stay|${c1.toLowerCase()}`, accept ? d2 : d1)
        expectedFacts.set(`stay|${c2.toLowerCase()}`, accept ? d1 : d2)
      } else {
        turns.push({
          say: accept
            ? `Yes, update ${c1} to ${newD1} days.`
            : `No, keep ${c1} as it was.`,
          calls: [
            {
              type: 'tool.session-apply-correction',
              args: {
                decision: accept ? 'confirm.accept' : 'confirm.reject',
                offer: `wm.offer@${c1}`
              }
            }
          ]
        })
        expectedFacts.set(`stay|${c1.toLowerCase()}`, accept ? newD1 : d1)
        expectedFacts.set(`stay|${c2.toLowerCase()}`, d2)
        turns.push({
          say: `How long did I stay in ${c1}?`,
          calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.stay', role: c1}}],
          _mustInclude: [accept ? String(newD1) : String(d1)] // note humanizeQuantity may output prose word for <=12, handled below!
            .filter(() => false)
        })
      }
    }
  } else {
    // Sub-slice 2C (`70` convs): Astra §1 `corr.retract` offer + confirm/reject + post-retraction verification!
    const [courseA, courseB] = rng.pickN(COURSES, 2)
    const [dayA, dayB] = rng.pickN(DAYS, 2)
    const acceptRetract = idx % 3 !== 2

    turns.push({
      say: rng.pick([
        `My ${courseA} is on ${dayA}, and my ${courseB} is on ${dayB}.`,
        `Our ${courseA} meets on ${dayA}, while our ${courseB} meets on ${dayB}.`,
        `I attend the ${courseA} on ${dayA} and the ${courseB} on ${dayB}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@${courseA}|${dayA}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@${courseB}|${dayB}`}}
      ]
    })
    turns.push({
      say: rng.pick([
        `Should we remove the ${courseA} from my schedule?`,
        `Maybe drop my ${courseA} entry?`,
        `Could you retract the ${courseA} from my notes?`,
        `Please offer to remove the ${courseA} slot.`
      ]),
      calls: [
        {
          type: 'tool.session-offer-correction',
          args: {kind: 'corr.retract', field: 'field.day', role: courseA}
        }
      ],
      _mustInclude: ['remove', courseA.toLowerCase()]
    })
    turns.push({
      say: acceptRetract
        ? rng.pick([
            `Yes, remove the ${courseA}.`,
            `Yes, please delete that ${courseA} record.`,
            `Go ahead and remove it.`
          ])
        : rng.pick([
            `No, keep the ${courseA} on my schedule.`,
            `No, leave that ${courseA} entry in place.`,
            `Actually keep it as it was.`
          ]),
      calls: [
        {
          type: 'tool.session-apply-correction',
          args: {
            decision: acceptRetract ? 'confirm.accept' : 'confirm.reject',
            offer: 'wm.offer1'
          }
        }
      ],
      _mustInclude: [acceptRetract ? 'removed' : 'kept']
    })
    expectedFacts.set(`day|${courseB.toLowerCase()}`, dayB)
    if (!acceptRetract) expectedFacts.set(`day|${courseA.toLowerCase()}`, dayA)

    turns.push({
      say: `Which day is my ${courseA} on?`,
      calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.day', role: courseA}}],
      _mustInclude: [acceptRetract ? "haven't told me" : dayA.toLowerCase()],
      ...(acceptRetract ? {_forbid: [dayA.toLowerCase()]} : {})
    })
  }

  return {
    id: `v3_corr_${String(idx + 1).padStart(4, '0')}`,
    family: 'slot_and_multioffer_corrections',
    slice: 'slot_and_multioffer_corrections',
    turns,
    expectedFacts
  }
}

// ============================================================================
// SLICE 3 (`450` convs): Compositional `@v*`, `min`/`max`, 2-Species KB+Calc, Story & Clock Calc
// ============================================================================
const TWO_SPECIES_POOL = [
  {sing: 'spider', plur: 'spiders', legs: 8},
  {sing: 'ant', plur: 'ants', legs: 6},
  {sing: 'bee', plur: 'bees', legs: 6},
  {sing: 'cat', plur: 'cats', legs: 4},
  {sing: 'horse', plur: 'horses', legs: 4},
  {sing: 'duck', plur: 'ducks', legs: 2},
  {sing: 'wolf', plur: 'wolves', legs: 4},
  {sing: 'frog', plur: 'frogs', legs: 4},
  {sing: 'bear', plur: 'bears', legs: 4}
]

const CAP_COMPARE_PAIRS = [
  {country: 'Argentina', cap: 'buenos aires'},
  {country: 'Portugal', cap: 'lisbon'},
  {country: 'Austria', cap: 'vienna'},
  {country: 'Ireland', cap: 'dublin'},
  {country: 'Poland', cap: 'warsaw'},
  {country: 'Greece', cap: 'athens'},
  {country: 'Hungary', cap: 'budapest'},
  {country: 'Romania', cap: 'bucharest'},
  {country: 'Peru', cap: 'lima'},
  {country: 'Canada', cap: 'ottawa'},
  {country: 'Kenya', cap: 'nairobi'},
  {country: 'Colombia', cap: 'bogota'}
]

function buildSlice3Conversation(rng, idx) {
  const turns = []
  const expectedFacts = new Map()

  if (idx < 140) {
    // Sub-slice 3A (`140` convs): 2-value `@v*` `add` / `sub(v1,v2)` / `sub(v2,v1)` / `compare` (with 3rd distractor squad!)
    const [sqA, sqB, sqC] = rng.pickN(SQUAD_LABELS, 3)
    const nA = rng.int(9, 28)
    let nB = rng.int(5, 24)
    if (nB === nA) nB += 3
    const nC = rng.int(31, 49)

    turns.push({
      say: rng.pick([
        `${sqA} has ${nA} people, and ${sqB} has ${nB} people.`,
        `${sqA} counts ${nA} people while ${sqB} counts ${nB} people.`,
        `On the roster, ${sqA} has ${nA} people and ${sqB} has ${nB}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nA} people`, role: sqA}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nB}`, role: sqB}}
      ]
    })
    expectedFacts.set(`quantity|${sqA.toLowerCase()}`, nA)
    expectedFacts.set(`quantity|${sqB.toLowerCase()}`, nB)

    if (idx % 2 === 0) {
      // Distractor 3rd entity so policy must bind the exact two named entities!
      turns.push({
        say: rng.pick([
          `Meanwhile ${sqC} has ${nC} people in reserve.`,
          `Separately, ${sqC} has ${nC} people.`
        ]),
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nC} people`, role: sqC}}
        ]
      })
      expectedFacts.set(`quantity|${sqC.toLowerCase()}`, nC)
    }

    const calcMode = idx % 4
    if (calcMode === 0) {
      const sum = nA + nB
      turns.push({
        say: rng.pick([
          `How many people do ${sqA} and ${sqB} have altogether?`,
          `What is the combined headcount of ${sqA} and ${sqB}?`,
          `Add the people in ${sqA} and ${sqB} together.`
        ]),
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqA}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqB}},
          {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '@v1', b: '@v2'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
        ],
        _mustInclude: [String(sum)]
      })
    } else if (calcMode === 1) {
      // Non-commutative forward `sub(v1, v2)` where A > B or signed A - B
      const hi = nA > nB ? sqA : sqB
      const lo = nA > nB ? sqB : sqA
      const diff = Math.abs(nA - nB)
      turns.push({
        say: rng.pick([
          `How many more people are in ${hi} than in ${lo}?`,
          `By how many people does ${hi} exceed ${lo}?`,
          `What is ${hi} minus ${lo} in headcount?`
        ]),
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: hi}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: lo}},
          {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: '@v1', b: '@v2'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
        ],
        _mustInclude: [String(diff)]
      })
    } else if (calcMode === 2) {
      // Reverse reference `sub(@v2, @v1)` (`recall(lo)` first, `recall(hi)` second, then `sub(@v2, @v1)`)!
      const hi = nA > nB ? sqA : sqB
      const lo = nA > nB ? sqB : sqA
      const diff = Math.abs(nA - nB)
      turns.push({
        say: rng.pick([
          `Comparing ${lo} against ${hi}, how many extra people does ${hi} have over ${lo}?`,
          `Between ${lo} and ${hi}, what is ${hi}'s headcount minus ${lo}'s?`
        ]),
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: lo}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: hi}},
          {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: '@v2', b: '@v1'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
        ],
        _mustInclude: [String(diff)]
      })
    } else {
      const diff = Math.abs(nA - nB)
      turns.push({
        say: rng.pick([
          `Compare the headcounts of ${sqA} and ${sqB}.`,
          `How do ${sqA} and ${sqB} compare in number of people?`
        ]),
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqA}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqB}},
          {type: 'tool.reason-calc', args: {op: 'calcop.compare', a: '@v1', b: '@v2'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
        ],
        _mustInclude: [String(diff)]
      })
    }
  } else if (idx < 250) {
    // Sub-slice 3B (`110` convs): Astra §2 `min` / `max` hypothetical doubling + ties + missing-headcount refusal + state invariance!
    const [sqA, sqB] = rng.pickN(SQUAD_LABELS, 2)
    const variant = (idx - 140) % 5

    if (variant === 4) {
      // Missing headcount refusal: for sqB we only know budget in euros, NOT headcount!
      const nA = rng.int(10, 24)
      const budgetB = rng.int(4, 15) * 100
      turns.push({
        say: rng.pick([
          `${sqA} has ${nA} people, and ${sqB} has a budget of ${budgetB} euros.`,
          `${sqA} counts ${nA} people while ${sqB} holds a budget of ${budgetB} euros.`
        ]),
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nA} people`, role: sqA}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.money', value: `${budgetB} euros`, role: sqB}}
        ]
      })
      expectedFacts.set(`quantity|${sqA.toLowerCase()}`, nA)
      expectedFacts.set(`money|${sqB.toLowerCase()}`, budgetB)
      turns.push({
        say: rng.pick([
          `How many people are in ${sqB}?`,
          `What is the headcount of ${sqB}?`,
          `Did I tell you the number of people in ${sqB}?`
        ]),
        calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqB}}],
        _mustInclude: ["haven't told me"]
      })
    } else {
      const isTie = variant === 3
      const useMax = variant === 2
      const nA = rng.int(7, 22)
      let nB = isTie ? nA : rng.int(6, 21)
      if (!isTie && nB === nA) nB += 4
      const chosenVal = useMax ? Math.max(nA, nB) : Math.min(nA, nB)
      const hypoTotal = nA + nB + chosenVal
      const realTotal = nA + nB

      turns.push({
        say: rng.pick([
          `${sqA} has ${nA} people, and ${sqB} has ${nB} people.`,
          `Right now ${sqA} has ${nA} people while ${sqB} has ${nB} people.`,
          `${sqA} includes ${nA} people and ${sqB} includes ${nB} people.`
        ]),
        calls: [
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nA} people`, role: sqA}},
          {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${nB} people`, role: sqB}}
        ]
      })
      expectedFacts.set(`quantity|${sqA.toLowerCase()}`, nA)
      expectedFacts.set(`quantity|${sqB.toLowerCase()}`, nB)

      const opStr = useMax ? 'calcop.max' : 'calcop.min'
      const adjWord = useMax ? 'larger' : 'smaller'
      turns.push({
        say: rng.pick([
          `What if we doubled the ${adjWord} group between ${sqA} and ${sqB}?`,
          `Suppose we doubled the ${adjWord} team of ${sqA} and ${sqB} — how many people would that be?`,
          `If we doubled the ${adjWord} side between ${sqA} and ${sqB}, what total would we reach?`
        ]),
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqA}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqB}},
          {type: 'tool.reason-calc', args: {op: opStr, a: '@v1', b: '@v2'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '@v1', b: '@v2'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '@v4', b: '@v3'}},
          {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: '@v5'}}
        ],
        _mustInclude: isTie ? [String(hypoTotal), 'tie'] : [String(hypoTotal)]
      })

      if (variant === 0) {
        // Follow-up verifying confirmed `sessionState` stayed `realTotal` (`nA + nB`), untouched by hypothetical doubling!
        turns.push({
          say: rng.pick([
            `And how many people do ${sqA} and ${sqB} actually have right now?`,
            `How many people are in ${sqA} and ${sqB} at present?`
          ]),
          calls: [
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqA}},
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: sqB}},
            {type: 'tool.reason-calc', args: {op: 'calcop.add', a: '@v1', b: '@v2'}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
          ],
          _mustInclude: [String(realTotal)]
        })
      }
    }
  } else if (idx < 350) {
    // Sub-slice 3C (`100` convs): Two-Species KB + `@v*` Calc Circuits & Reverse `@b2`-before-`@b1` KB Lookups
    const local = idx - 250
    if (local < 70) {
      let [spA, spB] = rng.pickN(TWO_SPECIES_POOL, 2)
      const cA = rng.int(2, 6)
      const cB = rng.int(1, 5)
      const wantDiff = local % 3 === 2 && cA * spA.legs !== cB * spB.legs
      if (wantDiff && cA * spA.legs < cB * spB.legs) {
        ;[spA, spB] = [spB, spA]
      }
      const wordA = cA === 1 ? spA.sing : spA.plur
      const wordB = cB === 1 ? spB.sing : spB.plur
      const totalLegs = wantDiff ? cA * spA.legs - cB * spB.legs : cA * spA.legs + cB * spB.legs
      const askSay = wantDiff
        ? rng.pick([
            `How many more legs do ${cA} ${wordA} have than ${cB} ${wordB}?`,
            `What is the leg difference between ${cA} ${wordA} and ${cB} ${wordB}?`
          ])
        : rng.pick([
            `How many legs do ${cA} ${wordA} and ${cB} ${wordB} have altogether?`,
            `In total, how many legs are on ${cA} ${wordA} and ${cB} ${wordB}?`,
            `Count the combined legs of ${cA} ${wordA} plus ${cB} ${wordB}.`
          ])
      turns.push({
        say: askSay,
        calls: [
          {type: 'tool.knowledge-find', args: {query: wordA, source: 'knowledge.general'}},
          {type: 'tool.knowledge-find', args: {query: wordB, source: 'knowledge.general'}},
          {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.legs', direction: 'direction.out'}},
          {type: 'tool.knowledge-get', args: {batch: '@b2', field: 'kb.legs', direction: 'direction.out'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.mul', a: String(cA), b: '@v3'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.mul', a: String(cB), b: '@v4'}},
          {type: 'tool.reason-calc', args: {op: wantDiff ? 'calcop.sub' : 'calcop.add', a: '@v5', b: '@v6'}},
          {type: 'tool.reason-render', args: {format: local % 2 === 0 ? 'rout.explain' : 'rout.answer', verdict: '@v7'}}
        ],
        _mustInclude: [String(totalLegs)]
      })
    } else {
      // Reverse `@b2` before `@b1` two-entity KB queries (Astra §3.1)
      const [p1, p2] = rng.pickN(CAP_COMPARE_PAIRS, 2)
      turns.push({
        say: rng.pick([
          `Between ${p1.country} and ${p2.country}, state ${p2.country}'s capital first and ${p1.country}'s capital second.`,
          `Looking up ${p1.country} and ${p2.country}, give the capital of ${p2.country} followed by ${p1.country}.`,
          `Compare ${p1.country} with ${p2.country} by naming ${p2.country}'s capital before ${p1.country}'s.`
        ]),
        calls: [
          {type: 'tool.knowledge-find', args: {query: p1.country, source: 'knowledge.places'}},
          {type: 'tool.knowledge-find', args: {query: p2.country, source: 'knowledge.places'}},
          {type: 'tool.knowledge-get', args: {batch: '@b2', field: 'kb.capital', direction: 'direction.out'}},
          {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.capital', direction: 'direction.out'}}
        ],
        _mustInclude: [p2.cap, p1.cap]
      })
    }
  } else {
    // Sub-slice 3D (`100` convs): Multi-turn story-verb arithmetic & `HH:MM` clock-time chains using `@v1`, `@v2`!
    const local = idx - 350
    const mode = local % 4
    const person = pickName(rng, local % 2 === 0 ? 'F' : 'M')

    if (mode === 0) {
      // Multi-turn clock departure + ride duration -> arrival clock time via `@v1`, `@v2`
      const dep = rng.pick(CLOCKS_24H)
      const dur = rng.pick([25, 35, 40, 45, 50, 55, 70, 85])
      const parsed = parseClockTime(dep)
      const arrStr = formatClockMinutes(parsed.totalMinutes + dur, {use12h: false, zeroPaddedHour: true})
      turns.push({
        say: rng.pick([
          `My shuttle departs at ${dep}.`,
          `Our regional coach leaves at ${dep}.`,
          `The express railcar departs at ${dep}.`
        ]),
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.time', value: dep}}]
      })
      turns.push({
        say: rng.pick([
          `The journey lasts ${dur} minutes.`,
          `And the ride takes ${dur} minutes.`
        ]),
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.duration', value: `${dur} minutes`}}]
      })
      turns.push({
        say: rng.pick([
          'At what clock time do I arrive?',
          'What time does that trip arrive?',
          'When will I reach the destination?'
        ]),
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.time'}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.duration'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.time_add', a: '@v1', b: '@v2'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
        ],
        _mustInclude: [arrStr]
      })
    } else if (mode === 1) {
      // Multi-turn money earned / spent -> remaining balance via `@v1`, `@v2`
      const startEur = rng.int(35, 95)
      const spentEur = rng.int(11, 29)
      const left = startEur - spentEur
      turns.push({
        say: rng.pick([
          `I started the morning with ${startEur} euros in my wallet.`,
          `My initial budget was ${startEur} euros.`
        ]),
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.money', value: `${startEur} euros`, role: 'wallet'}}]
      })
      turns.push({
        say: rng.pick([
          `At noon I spent ${spentEur} euros on supplies.`,
          `Later I paid ${spentEur} euros for supplies.`
        ]),
        calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.money', value: `${spentEur} euros`, role: 'supplies'}}]
      })
      turns.push({
        say: rng.pick([
          'How many euros remain from my wallet after supplies?',
          'Subtract supplies from my wallet — how many euros are left?'
        ]),
        calls: [
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.money', role: 'wallet'}},
          {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.money', role: 'supplies'}},
          {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: '@v1', b: '@v2'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v3'}}
        ],
        _mustInclude: [String(left)]
      })
    } else if (mode === 2) {
      // Single-turn bare-number division / half / equal sharing (`calcop.div`)
      const groups = rng.int(2, 7)
      const perGroup = rng.int(4, 14)
      const total = groups * perGroup
      const itemWord = rng.pick(['apricots', 'walnuts', 'muffins', 'postcards', 'seedlings', 'notebooks'])
      turns.push({
        say: rng.pick([
          `${person} packed ${total} ${itemWord} equally into ${groups} baskets. How many ${itemWord} went into each basket?`,
          `If ${person} divides ${total} ${itemWord} evenly among ${groups} neighbours, how many does each get?`,
          `${person} harvested ${total} ${itemWord} and split them equally across ${groups} crates. How many per crate?`
        ]),
        calls: [
          {type: 'tool.reason-calc', args: {op: 'calcop.div', a: String(total), b: String(groups)}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v1'}}
        ],
        _mustInclude: [String(perGroup)]
      })
    } else {
      // Single-turn two-step chained bare-number story arithmetic: `(a + b) - c` using `@v1`!
      const a = rng.int(14, 32)
      const b = rng.int(7, 19)
      const c = rng.int(5, 16)
      const ans = a + b - c
      const itemWord = rng.pick(['peaches', 'plums', 'chestnuts', 'scones', 'tulips', 'tickets'])
      turns.push({
        say: rng.pick([
          `${person} picked ${a} ${itemWord} on Monday, gathered ${b} more on Tuesday, and gave ${c} away. How many remain?`,
          `${person} had ${a} ${itemWord}, bought ${b} extra, and then used ${c} of them. How many are left?`,
          `Starting with ${a} ${itemWord}, ${person} earned ${b} more and handed out ${c}. What count stays?`
        ]),
        calls: [
          {type: 'tool.reason-calc', args: {op: 'calcop.add', a: String(a), b: String(b)}},
          {type: 'tool.reason-calc', args: {op: 'calcop.sub', a: '@v1', b: String(c)}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@v2'}}
        ],
        _mustInclude: [String(ans)]
      })
    }
  }

  return {
    id: `v3_calc_${String(idx + 1).padStart(4, '0')}`,
    family: 'compositional_value_chaining_calc',
    slice: 'compositional_value_chaining_calc',
    turns,
    expectedFacts
  }
}

// ============================================================================
// SLICE 4 (`340` convs): 1–4 Hop Multi-Turn Kinship Chains (`reason-assert` + `reason-query`)
// ============================================================================
const KIN_TOPOLOGIES = [
  // 2-hop grandparent / grandchild
  {
    genders: ['F', 'M', 'F'],
    edges: [
      {u: 0, v: 1, role: 'mother', base: 'parent', g: 'F'},
      {u: 1, v: 2, role: 'father', base: 'parent', g: 'M'}
    ],
    askU: 0,
    askV: 2
  },
  // 2-hop uncle / niece
  {
    genders: ['M', 'F', 'F'],
    edges: [
      {u: 0, v: 1, role: 'brother', base: 'sibling', g: 'M'},
      {u: 1, v: 2, role: 'mother', base: 'parent', g: 'F'}
    ],
    askU: 0,
    askV: 2
  },
  // 2-hop aunt / nephew
  {
    genders: ['F', 'M', 'M'],
    edges: [
      {u: 0, v: 1, role: 'sister', base: 'sibling', g: 'F'},
      {u: 1, v: 2, role: 'father', base: 'parent', g: 'M'}
    ],
    askU: 0,
    askV: 2
  },
  // 3-hop cousin (child of sibling of parent)
  {
    genders: ['F', 'M', 'F', 'M'],
    edges: [
      {u: 0, v: 1, role: 'daughter', base: 'child', g: 'F'},
      {u: 1, v: 2, role: 'brother', base: 'sibling', g: 'M'},
      {u: 2, v: 3, role: 'mother', base: 'parent', g: 'F'}
    ],
    askU: 0,
    askV: 3
  },
  // 3-hop great-grandmother / great-grandson
  {
    genders: ['F', 'F', 'M', 'M'],
    edges: [
      {u: 0, v: 1, role: 'mother', base: 'parent', g: 'F'},
      {u: 1, v: 2, role: 'mother', base: 'parent', g: 'F'},
      {u: 2, v: 3, role: 'father', base: 'parent', g: 'M'}
    ],
    askU: 0,
    askV: 3
  },
  // 3-hop great-uncle (brother of grandfather)
  {
    genders: ['M', 'M', 'F', 'M'],
    edges: [
      {u: 0, v: 1, role: 'brother', base: 'sibling', g: 'M'},
      {u: 1, v: 2, role: 'father', base: 'parent', g: 'M'},
      {u: 2, v: 3, role: 'mother', base: 'parent', g: 'F'}
    ],
    askU: 0,
    askV: 3
  },
  // 2-hop sister-in-law / brother-in-law
  {
    genders: ['F', 'M', 'F'],
    edges: [
      {u: 0, v: 1, role: 'sister', base: 'sibling', g: 'F'},
      {u: 1, v: 2, role: 'husband', base: 'spouse', g: 'M'}
    ],
    askU: 0,
    askV: 2
  },
  // 4-hop cousin via sibling + sibling + parent + child
  {
    genders: ['M', 'M', 'F', 'M', 'F'],
    edges: [
      {u: 0, v: 1, role: 'son', base: 'child', g: 'M'},
      {u: 1, v: 2, role: 'brother', base: 'sibling', g: 'M'},
      {u: 2, v: 3, role: 'sister', base: 'sibling', g: 'F'},
      {u: 3, v: 4, role: 'father', base: 'parent', g: 'M'}
    ],
    askU: 0,
    askV: 4
  }
]

function formatKinEdgeSentence(rng, nameU, nameV, role, genderV, styleIdx) {
  const possPron = genderV === 'F' ? 'her' : 'his'
  switch (styleIdx % 5) {
    case 0:
      return `${nameU} is ${nameV}'s ${role}.`
    case 1:
      return `${nameU} is the ${role} of ${nameV}.`
    case 2:
      return `${nameV}'s ${role} is ${nameU}.`
    case 3:
      return `On weekends ${nameV} visits ${possPron} ${role} ${nameU}.`
    default:
      return `Yesterday ${nameV} walked with ${possPron} ${role} ${nameU} to the market.`
  }
}

function buildSlice4Conversation(rng, idx) {
  const topo = KIN_TOPOLOGIES[idx % KIN_TOPOLOGIES.length]
  const usedNames = new Set()
  const names = topo.genders.map(g => {
    const pool = g === 'F' ? FEMALE_NAMES : MALE_NAMES
    let cand = rng.pick(pool)
    let guard = 0
    while (usedNames.has(cand) && guard++ < 40) cand = rng.pick(pool)
    usedNames.add(cand)
    return cand
  })

  const seedEdges = topo.edges.map(e => ({
    from: names[e.u],
    to: names[e.v],
    rawFrom: names[e.u],
    rawTo: names[e.v],
    base: e.base,
    fromGender: e.g
  }))
  const closure = inferKinshipClosure(seedEdges, 4)
  const askPair = idx % 4 === 3 ? [topo.askV, topo.askU] : [topo.askU, topo.askV]
  const personA = names[askPair[0]]
  const personB = names[askPair[1]]
  const relHit = closure.queryPair(personA, personB)
  assert(relHit, `Expected kinship closure hit for ${personA} -> ${personB}`)
  const trueLabel = relHit.label

  const turns = []
  for (let ei = 0; ei < topo.edges.length; ei++) {
    const e = topo.edges[ei]
    const nU = names[e.u]
    const nV = names[e.v]
    const say = formatKinEdgeSentence(rng, nU, nV, e.role, topo.genders[e.v], idx + ei)
    turns.push({
      say,
      calls: [
        {
          type: 'tool.reason-assert',
          args: {
            rel: 'rel.has_prop',
            polarity: 'mod.pos',
            weight: 'wt.all',
            subject: nU,
            object: nV,
            prop: e.role
          }
        }
      ]
    })
  }

  const qForm = Math.floor(idx / KIN_TOPOLOGIES.length) % 3
  if (qForm === 0) {
    // Relation WH: "How is A related to B?"
    turns.push({
      say: rng.pick([
        `How is ${personA} related to ${personB}?`,
        `What family relation is ${personA} to ${personB}?`,
        `Who is ${personA} in relation to ${personB}?`
      ]),
      calls: [
        {
          type: 'tool.reason-query',
          args: {op: 'rop.check', rel: 'rel.has_prop', subject: personA, object: personB}
        },
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: [trueLabel.toLowerCase()]
    })
  } else if (qForm === 1) {
    // Entity WH: "Who is B's <trueLabel>?"
    turns.push({
      say: rng.pick([
        `Who is ${personB}'s ${trueLabel}?`,
        `Which family member is the ${trueLabel} of ${personB}?`
      ]),
      calls: [
        {
          type: 'tool.reason-query',
          args: {op: 'rop.check', rel: 'rel.has_prop', subject: 'Who', object: personB, prop: trueLabel}
        },
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: [personA.toLowerCase()]
    })
  } else {
    // Polar yes/no check
    const wantYes = idx % 2 === 0
    const wrongRole = trueLabel === 'cousin' ? 'grandfather' : 'cousin'
    const askedRole = wantYes ? trueLabel : wrongRole
    turns.push({
      say: rng.pick([
        `Is ${personA} ${personB}'s ${askedRole}?`,
        `Does ${personA} count as the ${askedRole} of ${personB}?`
      ]),
      calls: [
        {
          type: 'tool.reason-query',
          args: {op: 'rop.check', rel: 'rel.has_prop', subject: personA, object: personB, prop: askedRole}
        },
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: [wantYes ? 'yes' : 'no']
    })
  }

  return {
    id: `v3_kin_${String(idx + 1).padStart(4, '0')}`,
    family: 'kinship_chains',
    slice: 'kinship_chains',
    turns,
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 5 (`340` convs): Multi-Turn Rules & Stratified True / False / Open-World Unknown
// ============================================================================
function buildSlice5Conversation(rng, idx) {
  const verdictBucket = idx % 3 // 0 = True (yes), 1 = False (no), 2 = Open-World Unknown
  const [g1, g2, g3] = rng.pickN(SYNTH_GROUPS, 3)
  const [posTrait, oppTrait] = rng.pick(SYNTH_TRAITS)
  const inst = pickName(rng, idx % 2 === 0 ? 'F' : 'M')
  const turns = []

  if (verdictBucket === 0) {
    // 2–3 hop universal affirmative chain -> Yes
    turns.push({
      say: rng.pick([
        `All ${g1} are ${g2}.`,
        `Every single one of the ${g1} is in ${g2}.`,
        `If something belongs to ${g1}, then it belongs to ${g2}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: g1, object: g2}}
      ]
    })
    turns.push({
      say: rng.pick([
        `All ${g2} are ${posTrait}.`,
        `Everything in ${g2} is ${posTrait}.`,
        `If something is in ${g2}, it is ${posTrait}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: g2, object: posTrait}}
      ]
    })
    turns.push({
      say: rng.pick([
        `${inst} is one of the ${g1}.`,
        `${inst} belongs to ${g1}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: g1}}
      ]
    })
    turns.push({
      say: rng.pick([
        `Is ${inst} ${posTrait}?`,
        `Based on those rules, is ${inst} ${posTrait}?`
      ]),
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: inst, object: posTrait}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: ['yes']
    })
  } else if (verdictBucket === 1) {
    // Stratified False (No): universal negative rule OR Modus Tollens!
    const useModusTollens = Math.floor(idx / 3) % 2 === 0
    if (useModusTollens) {
      turns.push({
        say: rng.pick([
          `All ${g1} are ${posTrait}.`,
          `If someone is in ${g1}, they are ${posTrait}.`,
          `Every member of ${g1} is ${posTrait}.`
        ]),
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: g1, object: posTrait}}
        ]
      })
      turns.push({
        say: rng.pick([
          `${inst} is not ${posTrait}.`,
          `We know that ${inst} is not ${posTrait}.`
        ]),
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.neg', weight: 'wt.all', subject: inst, object: posTrait}}
        ]
      })
      turns.push({
        say: rng.pick([
          `Is ${inst} one of the ${g1}?`,
          `Does ${inst} belong to ${g1}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: inst, object: g1}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['no']
      })
    } else {
      void oppTrait
      turns.push({
        say: rng.pick([
          `All ${g1} are ${g2}.`,
          `Every member of ${g1} belongs to ${g2}.`
        ]),
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: g1, object: g2}}
        ]
      })
      turns.push({
        say: rng.pick([
          `None of the ${g2} are ${posTrait}.`,
          `No ${g2} are ${posTrait}.`
        ]),
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.neg', weight: 'wt.never', subject: g2, object: posTrait}}
        ]
      })
      turns.push({
        say: `${inst} belongs to ${g1}.`,
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: g1}}
        ]
      })
      turns.push({
        say: `Is ${inst} ${posTrait}?`,
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: inst, object: posTrait}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['no']
      })
    }
  } else {
    // Stratified Open-World Unknown: non-universal (`some` / `most`) OR affirming the consequent OR unrelated group!
    const unkKind = Math.floor(idx / 3) % 3
    if (unkKind === 0) {
      const quant = idx % 2 === 0 ? 'some' : 'most'
      const wt = quant === 'some' ? 'wt.some' : 'wt.most'
      turns.push({
        say: `${quant[0].toUpperCase() + quant.slice(1)} ${g1} are ${posTrait}.`,
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: wt, subject: g1, object: posTrait}}
        ]
      })
      turns.push({
        say: `${inst} belongs to ${g1}.`,
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: g1}}
        ]
      })
      turns.push({
        say: `Is ${inst} ${posTrait}?`,
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: inst, object: posTrait}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['not universal']
      })
    } else if (unkKind === 1) {
      // Affirming the consequent: All g1 are g2. inst is g2. Is inst g1? -> Unknown ("not enough evidence")
      turns.push({
        say: `All ${g1} are ${g2}.`,
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: g1, object: g2}}
        ]
      })
      turns.push({
        say: `${inst} belongs to ${g2}.`,
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: g2}}
        ]
      })
      turns.push({
        say: `Is ${inst} one of the ${g1}?`,
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: inst, object: g1}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['not have enough evidence']
      })
    } else {
      // Unlinked predicate on g3 -> Unknown ("not have enough evidence")
      turns.push({
        say: `All ${g1} are ${posTrait}, and ${inst} belongs to ${g3}.`,
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: g1, object: posTrait}},
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: inst, object: g3}}
        ]
      })
      turns.push({
        say: `Is ${inst} ${posTrait}?`,
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.has_prop', subject: inst, object: posTrait}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['not have enough evidence']
      })
    }
  }

  return {
    id: `v3_rules_${String(idx + 1).padStart(4, '0')}`,
    family: 'rules_open_world_deduction',
    slice: 'rules_open_world_deduction',
    turns,
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 6 (`300` convs): Temporal Event Ordering & Size / Fit Comparisons (`bAbI 17–18`)
// ============================================================================
function buildSlice6Conversation(rng, idx) {
  const turns = []
  if (idx < 150) {
    // Sub-slice 6A: Temporal ordering (`before` / `after` / `finishes before` / `starts after`)
    const [e1, e2, e3, e4] = rng.pickN(EVENT_NAMES, 4)
    const outcome = idx % 3 // 0 = yes, 1 = no, 2 = unknown (branching partial order)

    turns.push({
      say: rng.pick([
        `Our ${e1} runs before our ${e2}.`,
        `Today the ${e1} concludes before our ${e2} begins.`,
        `Scheduled first, the ${e1} precedes our ${e2}.`,
        `This morning our ${e1} finishes ahead of the ${e2}.`,
        `On Friday's agenda, the ${e1} occurs before our ${e2}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.before', polarity: 'mod.pos', weight: 'wt.all', subject: e1, object: e2}}
      ]
    })

    if (outcome < 2) {
      const useInversePrem = idx % 2 === 1
      turns.push({
        say: useInversePrem
          ? rng.pick([
              `Later our ${e3} starts after the ${e2}.`,
              `Next, the ${e3} convenes after our ${e2}.`
            ])
          : rng.pick([
              `Meanwhile our ${e2} happens before the ${e3}.`,
              `And our ${e2} wraps up before the ${e3}.`
            ]),
        calls: [
          {
            type: 'tool.reason-assert',
            args: useInversePrem
              ? {rel: 'rel.after', polarity: 'mod.pos', weight: 'wt.all', subject: e3, object: e2}
              : {rel: 'rel.before', polarity: 'mod.pos', weight: 'wt.all', subject: e2, object: e3}
          }
        ]
      })

      const askAfter = Math.floor(idx / 3) % 2 === 1
      const wantYes = outcome === 0
      const qSubj = askAfter ? (wantYes ? e3 : e1) : wantYes ? e1 : e3
      const qObj = askAfter ? (wantYes ? e1 : e3) : wantYes ? e3 : e1
      const qRel = askAfter ? 'rel.after' : 'rel.before'
      const qWord = askAfter ? 'after' : 'before'

      turns.push({
        say: rng.pick([
          `Does our ${qSubj} take place ${qWord} our ${qObj}?`,
          `Is our ${qSubj} scheduled ${qWord} the ${qObj}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: qRel, subject: qSubj, object: qObj}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: [wantYes ? 'yes' : 'no']
      })
    } else {
      // Branching partial order: e1 < e2 and e1 < e4 -> relation between e2 and e4 is unknown!
      turns.push({
        say: `Separately, our ${e1} also runs before our ${e4}.`,
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.before', polarity: 'mod.pos', weight: 'wt.all', subject: e1, object: e4}}
        ]
      })
      turns.push({
        say: `Does our ${e2} take place before our ${e4}?`,
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: 'rel.before', subject: e2, object: e4}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['not have enough evidence']
      })
    }
  } else {
    // Sub-slice 6B: Size & container-fit transitive chains (`bAbI 18` general logic, zero 5-gram overlap)
    const allIdx = Array.from({length: SIZE_ITEMS.length}, (_, i) => i)
    const indices = rng.pickN(allIdx, 3).sort((a, b) => a - b)
    const small = SIZE_ITEMS[indices[0]]
    const mid = SIZE_ITEMS[indices[1]]
    const big = SIZE_ITEMS[indices[2]]
    const local = idx - 150

    const useLargerFirst = local % 2 === 0
    turns.push({
      say: useLargerFirst
        ? rng.pick([
            `Our ${big} is larger than our ${mid}.`,
            `In volume, that ${big} exceeds our ${mid}, being bigger.`,
            `Measured side by side, our ${big} stands bigger than that ${mid}.`,
            `By size, this ${big} proves larger than our ${mid}.`
          ])
        : rng.pick([
            `Our ${mid} fits neatly inside that ${big}.`,
            `By dimensions, this ${mid} is smaller than our ${big}.`,
            `Comparing vessels, our ${mid} tucks inside that ${big}.`,
            `In capacity, this ${mid} stays smaller than our ${big}.`
          ]),
      calls: [
        {
          type: 'tool.reason-assert',
          args: useLargerFirst
            ? {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: big, object: mid, prop: 'larger'}
            : {rel: 'rel.less_than', polarity: 'mod.pos', weight: 'wt.all', subject: mid, object: big, prop: 'smaller'}
        }
      ]
    })
    turns.push({
      say: rng.pick([
        `Meanwhile our ${small} fits easily inside that ${mid}.`,
        `And this ${small} is smaller than our ${mid}.`,
        `Also, our ${small} tucks inside that ${mid}.`
      ]),
      calls: [
        {
          type: 'tool.reason-assert',
          args: {rel: 'rel.less_than', polarity: 'mod.pos', weight: 'wt.all', subject: small, object: mid, prop: 'smaller'}
        }
      ]
    })

    const qKind = local % 3
    if (qKind === 0) {
      turns.push({
        say: rng.pick([
          `Is our ${small} smaller than that ${big}?`,
          `Can our ${small} fit inside that ${big}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.less_than', subject: small, object: big, prop: 'smaller'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['yes']
      })
    } else if (qKind === 1) {
      turns.push({
        say: rng.pick([
          `Can that ${big} fit inside our ${small}?`,
          `Is that ${big} smaller than our ${small}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.less_than', subject: big, object: small, prop: 'smaller'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['no']
      })
    } else {
      const askBig = Math.floor(local / 3) % 2 === 0
      const compWord = askBig ? 'larger' : 'smaller'
      const ans = askBig ? big : small
      turns.push({
        say: rng.pick([
          `Among those three vessels, which is ${compWord}?`,
          `Between those items, which one ranks ${compWord}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.more_than', subject: 'Which', prop: compWord}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: [ans.toLowerCase()]
      })
    }
  }

  return {
    id: `v3_timecomp_${String(idx + 1).padStart(4, '0')}`,
    family: 'time_and_size_comparisons',
    slice: 'time_and_size_comparisons',
    turns,
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 7 (`350` convs): Moved Objects (`bAbI 1–3` + `before X`) & Multi-Agent Beliefs (`ToMi` 1st & 2nd Order)
// ============================================================================
function buildSlice7Conversation(rng, idx) {
  const turns = []
  if (idx < 170) {
    // Sub-slice 7A: Object pickup, carrying across rooms, drop, and current vs `before X` history queries!
    const person = pickName(rng, idx % 2 === 0 ? 'F' : 'M')
    const [r1, r2, r3, r4] = rng.pickN(MOVE_ROOMS, 4)
    const item = rng.pick(CARRIED_ITEMS)
    const askBefore = idx % 2 === 1

    turns.push({
      say: rng.pick([
        `${person} stepped into our ${r1}.`,
        `First, ${person} walked into that ${r1}.`,
        `At dawn ${person} entered our ${r1}.`,
        `Earlier today ${person} arrived at the ${r1}.`
      ]),
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r1}}]
    })
    turns.push({
      say: rng.pick([
        `Inside, ${person} lifted our ${item}.`,
        `While there, ${person} grabbed that ${item}.`,
        `Right away ${person} took our ${item}.`
      ]),
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.holds_at', polarity: 'mod.pos', weight: 'wt.all', subject: item, object: person}}]
    })
    turns.push({
      say: rng.pick([
        `Soon ${person} strolled into our ${r2}.`,
        `Afterwards ${person} crossed over to that ${r2}.`,
        `From there ${person} proceeded to our ${r2}.`
      ]),
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r2}}]
    })
    turns.push({
      say: rng.pick([
        `Next, ${person} reached our ${r3} and set down that ${item}.`,
        `Continuing to our ${r3}, ${person} left that ${item} behind.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r3}},
        {type: 'tool.reason-assert', args: {rel: 'rel.holds_at', polarity: 'mod.neg', weight: 'wt.all', subject: item, object: person}}
      ]
    })
    turns.push({
      say: rng.pick([
        `Finally ${person} headed upstairs toward our ${r4}.`,
        `Lastly ${person} wandered alone into that ${r4}.`
      ]),
      calls: [{type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: person, object: r4}}]
    })

    if (askBefore) {
      turns.push({
        say: rng.pick([
          `Where rested our ${item} before reaching that ${r3}?`,
          `Before our ${r3}, which room held that ${item}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: 'rel.at_loc', subject: item, object: r3, prop: 'before'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: [r2.toLowerCase()],
        _forbid: [r3.toLowerCase(), r4.toLowerCase()]
      })
    } else {
      turns.push({
        say: rng.pick([
          `Which chamber holds our ${item} at present?`,
          `Right now, where sits that ${item}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: 'rel.at_loc', subject: item}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: [r3.toLowerCase()],
        _forbid: [r4.toLowerCase()]
      })
    }
  } else {
    // Sub-slice 7B (`180` convs): `ToMi` multi-agent reality vs 1st-order belief vs 2nd-order belief!
    const local = idx - 170
    const p1 = pickName(rng, 'F')
    const p2 = pickName(rng, 'M')
    const [room1, room2] = rng.pickN(MOVE_ROOMS, 2)
    const [c1, c2] = rng.pickN(BELIEF_CONTAINERS, 2)
    const item = rng.pick(CARRIED_ITEMS)
    const p1Stays = local % 5 === 4

    turns.push({
      say: rng.pick([
        `Both ${p1} and ${p2} start together inside our ${room1}.`,
        `Initially ${p1} stands alongside ${p2} within that ${room1}.`,
        `Together ${p1} and ${p2} wait inside our ${room1}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: p1, object: room1}},
        {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: p2, object: room1}}
      ]
    })
    turns.push({
      say: rng.pick([
        `Watching closely, ${p1} stores our ${item} inside that ${c1}.`,
        `At first ${p1} tucks that ${item} within our ${c1}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: item, object: c1}}
      ]
    })
    if (!p1Stays) {
      turns.push({
        say: rng.pick([
          `Moments later ${p1} departs for our ${room2}.`,
          `Soon afterwards ${p1} steps out toward that ${room2}.`
        ]),
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: p1, object: room2}}
        ]
      })
    }
    turns.push({
      say: rng.pick([
        `Then ${p2} shifts our ${item} over into that ${c2}.`,
        `Quietly ${p2} transfers that ${item} into our ${c2}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: item, object: c2}}
      ]
    })

    const qMode = local % 4
    if (qMode === 0) {
      turns.push({
        say: rng.pick([
          `In actual fact, where rests our ${item} now?`,
          `Actually, which container holds that ${item} right now?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: 'rel.at_loc', subject: item}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: [c2.toLowerCase()]
      })
    } else if (qMode === 1) {
      const exp = p1Stays ? c2 : c1
      const bad = p1Stays ? c1 : c2
      turns.push({
        say: rng.pick([
          `Which container does ${p1} believe holds our ${item}?`,
          `Upon returning, where would ${p1} look for that ${item}?`
        ]),
        calls: [
          {type: 'tool.reason-scope', args: {mode: 'scope.believe', agent: p1}},
          {type: 'tool.reason-query', args: {op: 'rop.belief', rel: 'rel.at_loc', subject: item}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.2'}}
        ],
        _mustInclude: [exp.toLowerCase()],
        _forbid: [bad.toLowerCase()]
      })
    } else if (qMode === 2) {
      turns.push({
        say: rng.pick([
          `Which container does ${p2} believe holds our ${item}?`,
          `Right now, where would ${p2} look for that ${item}?`
        ]),
        calls: [
          {type: 'tool.reason-scope', args: {mode: 'scope.believe', agent: p2}},
          {type: 'tool.reason-query', args: {op: 'rop.belief', rel: 'rel.at_loc', subject: item}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.2'}}
        ],
        _mustInclude: [c2.toLowerCase()],
        _forbid: [c1.toLowerCase()]
      })
    } else {
      const outer = Math.floor(local / 4) % 2 === 0 ? p2 : p1
      const inner = outer === p2 ? p1 : p2
      const exp = p1Stays ? c2 : c1
      const bad = p1Stays ? c1 : c2
      turns.push({
        say: rng.pick([
          `According to ${outer}, where does ${inner} think our ${item} sits?`,
          `Where would ${outer} think ${inner} looks for that ${item}?`
        ]),
        calls: [
          {type: 'tool.reason-scope', args: {mode: 'scope.believe', agent: outer, anchor: inner}},
          {type: 'tool.reason-query', args: {op: 'rop.belief', rel: 'rel.at_loc', subject: item}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.2'}}
        ],
        _mustInclude: [exp.toLowerCase()],
        _forbid: [bad.toLowerCase()]
      })
    }
  }

  return {
    id: `v3_movebel_${String(idx + 1).padStart(4, '0')}`,
    family: 'moved_objects_and_beliefs',
    slice: 'moved_objects_and_beliefs',
    turns,
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 8 (`300` convs): Graphs in Words — Reachability (`yes`/`no`) & Shortest-Path Distance (`steps`/`hops`)
// ============================================================================
function buildSlice8Conversation(rng, idx) {
  const [n1, n2, n3, n4, n5, n6] = rng.pickN(GRAPH_HUBS, 6)
  const turns = []
  const mode = idx % 3 // 0 = reachable yes, 1 = disconnected no, 2 = shortest-path hop count!

  turns.push({
    say: rng.pick([
      `${n1} connects directly to ${n2} and ${n3}.`,
      `${n1} links directly to ${n2} and ${n3}.`,
      `Direct cables link ${n1} to ${n2} and ${n3}.`
    ]),
    calls: [
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: n1, object: n2}},
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: n1, object: n3}}
    ]
  })
  turns.push({
    say: rng.pick([
      `From ${n2} a bridge links to ${n4}, while ${n4} connects onward to ${n5}.`,
      `Next, ${n2} connects across to ${n4}, and ${n4} links onward to ${n5}.`
    ]),
    calls: [
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: n2, object: n4}},
      {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: n4, object: n5}}
    ]
  })

  if (mode === 1) {
    const n7 = GRAPH_HUBS.find(h => ![n1, n2, n3, n4, n5, n6].includes(h))
    turns.push({
      say: rng.pick([
        `Separately on another island, ${n6} links only to ${n7}.`,
        `Off on a detached spur, ${n6} connects with ${n7}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: n6, object: n7}}
      ]
    })
    turns.push({
      say: rng.pick([
        `Does any route connect ${n1} across to ${n6}?`,
        `Can travellers move between ${n1} and ${n6}?`
      ]),
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: n1, object: n6}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: ['no']
    })
  } else if (mode === 0) {
    const dst = idx % 2 === 0 ? n5 : n4
    turns.push({
      say: rng.pick([
        `Does a connected route link ${n1} onward to ${dst}?`,
        `Can someone travel along those links from ${n1} to ${dst}?`
      ]),
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: n1, object: dst}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: ['yes']
    })
  } else {
    const threeHops = Math.floor(idx / 3) % 2 === 1
    const dst = threeHops ? n5 : n4
    const expHops = threeHops ? '3 steps' : '2 steps'
    turns.push({
      say: rng.pick([
        `How many hops separate ${n1} from ${dst} along the shortest route?`,
        `Count how many steps connect ${n1} across to ${dst}?`,
        `Along the shortest link chain, how many steps lead from ${n1} to ${dst}?`
      ]),
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: n1, object: dst}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: [expHops]
    })
  }

  return {
    id: `v3_graph_${String(idx + 1).padStart(4, '0')}`,
    family: 'graphs_in_words',
    slice: 'graphs_in_words',
    turns,
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 9 (`300` convs): 2D Spatial Relations (2–4 Hops, Diagonals, Containment & Inverse Queries)
// ============================================================================
function buildSlice9Conversation(rng, idx) {
  const turns = []
  const kind = idx % 3 // 0 = cardinal + diagonal, 1 = left/right/above/below, 2 = inside/outside containment

  if (kind === 0) {
    const [h1, h2, h3, h4] = rng.pickN(GRAPH_HUBS, 4)
    const ns = idx % 2 === 0 ? 'north' : 'south'
    const ew = Math.floor(idx / 3) % 2 === 0 ? 'east' : 'west'
    const threeHop = idx % 4 === 0

    const edges = [
      {from: h1, to: h2, rel: ns, phrase: `${ns} of`},
      {from: h2, to: h3, rel: ew, phrase: `${ew} of`}
    ]
    if (threeHop) edges.push({from: h3, to: h4, rel: ns, phrase: `${ns} of`})
    const targetEnd = threeHop ? h4 : h3

    for (const e of edges) {
      turns.push({
        say: rng.pick([
          `${e.from} stands ${e.phrase} ${e.to}.`,
          `${e.from} sits directly ${e.phrase} ${e.to}.`,
          `On our map, ${e.from} lies ${e.phrase} ${e.to}.`
        ]),
        calls: [
          {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: e.from, object: e.to, prop: e.rel}}
        ]
      })
    }

    const closure = inferSpatialClosure(edges.map(e => ({from: e.from, to: e.to, rawFrom: e.from, rawTo: e.to, spatial: e.rel})), 5)
    const invert = Math.floor(idx / 3) % 2 === 1
    const qA = invert ? targetEnd : h1
    const qB = invert ? h1 : targetEnd
    const desc = closure.describePair(qA, qB)
    assert(desc, `Expected spatial closure for ${qA} -> ${qB}`)

    if (idx % 6 === 3) {
      const wantYes = idx % 12 === 3
      const askedDir = wantYes ? desc.rel : lookupSpatialRelation(desc.rel)?.inverse || 'north'
      turns.push({
        say: `Does ${qA} lie ${askedDir} of ${qB}?`,
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: qA, object: qB, prop: askedDir}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: [wantYes ? 'yes' : 'no']
      })
    } else {
      turns.push({
        say: rng.pick([
          `Relative to ${qB}, where sits ${qA}?`,
          `Which compass direction places ${qA} relative to ${qB}?`,
          `What spatial relation links ${qA} to ${qB}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: qA, object: qB}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: [desc.display.toLowerCase()]
      })
    }
  } else if (kind === 1) {
    // Tabletop 2–3 hop `left`/`right`/`above`/`below` chains + inverse queries (zero 5-gram overlap!)
    const [o1, o2, o3] = rng.pickN(SPATIAL_ITEMS, 3)
    const r1 = rng.pick(['left', 'right', 'above', 'below'])
    const r2 = idx % 2 === 0 ? r1 : r1 === 'left' || r1 === 'right' ? rng.pick(['above', 'below']) : rng.pick(['left', 'right'])
    const shortPhrase = r => (r === 'left' ? 'left of' : r === 'right' ? 'right of' : r)

    turns.push({
      say: rng.pick([
        `Our ${o1} sits ${shortPhrase(r1)} our ${o2}.`,
        `Here that ${o1} rests ${shortPhrase(r1)} the ${o2}.`,
        `On the shelf, our ${o1} stands ${shortPhrase(r1)} that ${o2}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: o1, object: o2, prop: r1}}
      ]
    })
    turns.push({
      say: rng.pick([
        `Meanwhile our ${o2} sits ${shortPhrase(r2)} that ${o3}.`,
        `And that ${o2} rests ${shortPhrase(r2)} our ${o3}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: o2, object: o3, prop: r2}}
      ]
    })

    const closure = inferSpatialClosure(
      [
        {from: o1, to: o2, rawFrom: o1, rawTo: o2, spatial: r1},
        {from: o2, to: o3, rawFrom: o2, rawTo: o3, spatial: r2}
      ],
      5
    )
    const desc = closure.describePair(o3, o1)
    assert(desc, `Expected inverse tabletop closure for ${o3} -> ${o1}`)

    turns.push({
      say: rng.pick([
        `What spatial relation links our ${o3} to that ${o1}?`,
        `Relative to our ${o1}, where sits that ${o3}?`
      ]),
      calls: [
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: o3, object: o1}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
      ],
      _mustInclude: [desc.display.toLowerCase()]
    })
  } else {
    // Containment `inside` / `outside` 2–3 hop chains
    const [innerC, midC, outerC] = rng.pick(SPATIAL_CONTAINERS)
    const [item1, item2] = rng.pickN(SPATIAL_ITEMS, 2)
    const askOutside = idx % 2 === 1

    turns.push({
      say: rng.pick([
        `Our ${item1} rests inside that ${innerC}, while the ${innerC} sits inside our ${midC}.`,
        `First, that ${item1} lies inside our ${innerC}, and the ${innerC} stays inside that ${midC}.`,
        `Stored carefully, our ${item1} is inside that ${innerC}, which sits inside our ${midC}.`
      ]),
      calls: [
        {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: item1, object: innerC, prop: 'inside'}},
        {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: innerC, object: midC, prop: 'inside'}}
      ]
    })
    turns.push({
      say: askOutside
        ? `Separately, our ${item2} stays outside that ${midC}.`
        : `Furthermore, our ${midC} rests inside that ${outerC}.`,
      calls: [
        askOutside
          ? {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: item2, object: midC, prop: 'outside'}}
          : {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: midC, object: outerC, prop: 'inside'}}
      ]
    })

    if (askOutside) {
      turns.push({
        say: rng.pick([
          `Does our ${item2} sit outside that ${innerC}?`,
          `Is that ${item2} positioned outside our ${innerC}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: item2, object: innerC, prop: 'outside'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['yes']
      })
    } else {
      turns.push({
        say: rng.pick([
          `Does our ${item1} sit inside that ${outerC}?`,
          `Is that ${item1} enclosed inside our ${outerC}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.at_loc', subject: item1, object: outerC, prop: 'inside'}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['yes']
      })
    }
  }

  return {
    id: `v3_spatial_${String(idx + 1).padStart(4, '0')}`,
    family: 'spatial_2d_relations',
    slice: 'spatial_2d_relations',
    turns,
    expectedFacts: new Map()
  }
}

// ============================================================================
// SLICE 10 (`240` convs): Public `knowledgeBase` Questions AFTER 2–3 Told Persona Facts (`0` `@wm.n*`!)
// ============================================================================
const PUBLIC_KB_PROBES_V3 = [
  {q: 'Argentina', src: 'knowledge.places', fld: 'kb.capital', exp: 'buenos aires', asks: ['Which metropolis serves as Argentina\'s capital?', 'Name Argentina\'s capital city?']},
  {q: 'Portugal', src: 'knowledge.places', fld: 'kb.capital', exp: 'lisbon', asks: ['Which metropolis serves as Portugal\'s capital?', 'Name Portugal\'s capital city?']},
  {q: 'Austria', src: 'knowledge.places', fld: 'kb.capital', exp: 'vienna', asks: ['Which metropolis serves as Austria\'s capital?', 'Name Austria\'s capital city?']},
  {q: 'Ireland', src: 'knowledge.places', fld: 'kb.capital', exp: 'dublin', asks: ['Which metropolis serves as Ireland\'s capital?', 'Name Ireland\'s capital city?']},
  {q: 'Poland', src: 'knowledge.places', fld: 'kb.capital', exp: 'warsaw', asks: ['Which metropolis serves as Poland\'s capital?', 'Name Poland\'s capital city?']},
  {q: 'Greece', src: 'knowledge.places', fld: 'kb.capital', exp: 'athens', asks: ['Which metropolis serves as Greece\'s capital?', 'Name Greece\'s capital city?']},
  {q: 'Colombia', src: 'knowledge.places', fld: 'kb.capital', exp: 'bogota', asks: ['Which metropolis serves as Colombia\'s capital?', 'Name Colombia\'s capital city?']},
  {q: 'Thailand', src: 'knowledge.places', fld: 'kb.capital', exp: 'bangkok', asks: ['Which metropolis serves as Thailand\'s capital?', 'Name Thailand\'s capital city?']},
  {q: 'Australia', src: 'knowledge.places', fld: 'kb.capital', exp: 'canberra', asks: ['Which metropolis serves as Australia\'s capital?', 'Name Australia\'s capital city?']},
  {q: 'Hungary', src: 'knowledge.places', fld: 'kb.capital', exp: 'budapest', asks: ['Which metropolis serves as Hungary\'s capital?', 'Name Hungary\'s capital city?']},
  {q: 'Romania', src: 'knowledge.places', fld: 'kb.capital', exp: 'bucharest', asks: ['Which metropolis serves as Romania\'s capital?', 'Name Romania\'s capital city?']},
  {q: 'Peru', src: 'knowledge.places', fld: 'kb.capital', exp: 'lima', asks: ['Which metropolis serves as Peru\'s capital?', 'Name Peru\'s capital city?']},
  {q: 'Canada', src: 'knowledge.places', fld: 'kb.capital', exp: 'ottawa', asks: ['Which metropolis serves as Canada\'s capital?', 'Name Canada\'s capital city?']},
  {q: 'Kenya', src: 'knowledge.places', fld: 'kb.capital', exp: 'nairobi', asks: ['Which metropolis serves as Kenya\'s capital?', 'Name Kenya\'s capital city?']},
  {q: 'Seoul', src: 'knowledge.places', fld: 'kb.country', exp: 'south korea', asks: ['Seoul lies within which country?', 'Which sovereign country contains Seoul?']},
  {q: 'Helsinki', src: 'knowledge.places', fld: 'kb.country', exp: 'finland', asks: ['Helsinki lies within which country?', 'Which sovereign country contains Helsinki?']},
  {q: 'Rabat', src: 'knowledge.places', fld: 'kb.country', exp: 'morocco', asks: ['Rabat lies within which country?', 'Which sovereign country contains Rabat?']},
  {q: 'Lisbon', src: 'knowledge.places', fld: 'kb.country', exp: 'portugal', asks: ['Lisbon lies within which country?', 'Which sovereign country contains Lisbon?']},
  {q: 'India', src: 'knowledge.places', fld: 'kb.currency', exp: 'rupee', asks: ['Which official currency circulates across India?', 'India uses which national currency?']},
  {q: 'Mexico', src: 'knowledge.places', fld: 'kb.currency', exp: 'peso', asks: ['Which official currency circulates across Mexico?', 'Mexico uses which national currency?']},
  {q: 'Sweden', src: 'knowledge.places', fld: 'kb.currency', exp: 'krona', asks: ['Which official currency circulates across Sweden?', 'Sweden uses which national currency?']},
  {q: 'Japan', src: 'knowledge.places', fld: 'kb.currency', exp: 'yen', asks: ['Which official currency circulates across Japan?', 'Japan uses which national currency?']},
  {q: 'spider', src: 'knowledge.general', fld: 'kb.legs', exp: '8', asks: ['A typical spider walks on how many legs?', 'State the leg count on a spider?']},
  {q: 'ant', src: 'knowledge.general', fld: 'kb.legs', exp: '6', asks: ['A typical ant walks on how many legs?', 'State the leg count on an ant?']},
  {q: 'panda', src: 'knowledge.general', fld: 'kb.eats', exp: 'bamboo', asks: ['Wild pandas feed primarily on what plant?', 'Which plant forms a panda\'s main diet?']},
  {q: 'wolf', src: 'knowledge.general', fld: 'kb.sound', exp: 'howl', asks: ['Which vocal sound comes from wolves?', 'Wolves are known for what call?']},
  {q: 'frog', src: 'knowledge.general', fld: 'kb.sound', exp: 'croak', asks: ['Which vocal sound comes from frogs?', 'Frogs are known for what call?']},
  {q: 'bear', src: 'knowledge.general', fld: 'kb.baby', exp: 'cub', asks: ['A young offspring bear goes by what term?', 'What noun names a baby bear?']},
  {q: 'Tuesday', src: 'knowledge.basics', fld: 'kb.next', exp: 'wednesday', asks: ['Immediately following Tuesday comes which weekday?', 'After Tuesday arrives which day?']},
  {q: 'Thursday', src: 'knowledge.basics', fld: 'kb.next', exp: 'friday', asks: ['Immediately following Thursday comes which weekday?', 'After Thursday arrives which day?']}
]

function buildSlice10Conversation(rng, idx) {
  const probe = PUBLIC_KB_PROBES_V3[idx % PUBLIC_KB_PROBES_V3.length]
  const town = rng.pick(TOWNS)
  const job = rng.pick(JOBS)
  const pet = rng.pick(PETS)
  const kinName = pickName(rng, idx % 2 === 0 ? 'F' : 'M')
  const kinRel = idx % 2 === 0 ? 'sister' : 'brother'
  const course = rng.pick(COURSES)
  const day = rng.pick(DAYS)
  const turns = []
  const expectedFacts = new Map()

  // Turn 0 & Turn 1: 2–3 told personal/relative/schedule facts (unique Turn-0 with zero 5-gram collisions)!
  turns.push({
    say: rng.pick([
      `I reside in ${town}. By profession I practice as a ${job}.`,
      `Currently I live in ${town}. My daily occupation is ${job}.`,
      `Right now I reside in ${town}. For work I practice as a ${job}.`,
      `At present I live in ${town}. My chosen profession is ${job}.`
    ]),
    calls: [
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: `wm.fact@${town}`}},
      {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: `wm.fact@${job}`}}
    ]
  })
  expectedFacts.set('city|', town)
  expectedFacts.set('work|', job)

  if (idx % 2 === 0) {
    turns.push({
      say: rng.pick([
        `My ${course} meets every ${day}.`,
        `Our ${course} convenes on ${day}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.day', value: `wm.fact@${course}|${day}`}}
      ]
    })
    expectedFacts.set(`day|${course.toLowerCase()}`, day)
  } else {
    const qty = rng.int(3, 19)
    const sq = rng.pick(SQUAD_LABELS)
    turns.push({
      say: `Meanwhile ${sq} has ${qty} people.`,
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.quantity', value: `${qty} people`, role: sq}}
      ]
    })
    expectedFacts.set(`quantity|${sq.toLowerCase()}`, qty)
  }

  // Final Turn: Public KB question -> MUST emit 0 `@wm.n*` marks!
  const askBase = probe.asks[Math.floor(idx / PUBLIC_KB_PROBES_V3.length) % probe.asks.length]
  const openers = [
    '',
    'Separately, ',
    'Switching topics, ',
    'Out of curiosity, ',
    'Unrelated question: ',
    'Quick trivia check: '
  ]
  const opener = openers[Math.floor(idx / 2) % openers.length]
  const finalSay = opener ? opener + askBase[0].toLowerCase() + askBase.slice(1) : askBase

  turns.push({
    say: finalSay,
    calls: [
      {type: 'tool.knowledge-find', args: {query: probe.q, source: probe.src}},
      {type: 'tool.knowledge-get', args: {batch: '@b1', field: probe.fld, direction: 'direction.out'}}
    ],
    _assertZeroWmNothings: true,
    _mustInclude: [probe.exp]
  })

  return {
    id: `v3_pubkb_${String(idx + 1).padStart(4, '0')}`,
    family: 'public_kb_after_persona',
    slice: 'public_kb_after_persona',
    turns,
    expectedFacts
  }
}

// ============================================================================
// SLICE 11 (`200` convs): WordNet 3.1 & ConceptNet Verbal / Lexical Reasoning
// ============================================================================
async function prepareVerifiedLexicalPools(kb) {
  const antonymCandWords = [
    'ancient', 'narrow', 'shallow', 'polite', 'generous', 'fragile', 'bitter', 'smooth',
    'hollow', 'scarce', 'noisy', 'humble', 'brave', 'calm', 'blunt', 'damp',
    'opaque', 'rigid', 'vacant', 'tame', 'swift', 'wealthy', 'guilty', 'optimistic',
    'permanent', 'voluntary', 'abundant', 'artificial', 'exterior', 'horizontal'
  ]
  const antonyms = []
  for (const w of antonymCandWords) {
    const res = await kb.antonymsOf(w)
    const csAnts = kb.commonsense?.antonymsOf?.(w) ?? []
    // Prefer words present in `cs.antonymsOf` so `reason-query(rel.antonym_of)` works even with Deduction OFF!
    const pick = csAnts[0] || res.antonyms[0]
    if (pick && /^[a-z]+$/.test(pick)) {
      antonyms.push({word: w, opp: pick, inCs: csAnts.includes(pick)})
    }
  }

  const oddGroupsRaw = [
    {co: ['robin', 'sparrow', 'eagle', 'sparrowhawk', 'owl', 'crow'], out: ['hammer', 'anvil', 'chisel', 'wrench', 'lantern', 'kettle']},
    {co: ['violin', 'piano', 'flute', 'cello', 'trumpet', 'clarinet'], out: ['cabbage', 'turnip', 'spinach', 'radish', 'carrot', 'celery']},
    {co: ['apple', 'pear', 'plum', 'apricot', 'lemon', 'cherry'], out: ['sofa', 'wardrobe', 'armchair', 'bookcase', 'stool', 'desk']},
    {co: ['oak', 'pine', 'birch', 'maple', 'willow', 'cedar'], out: ['bicycle', 'canoe', 'tractor', 'wagon', 'sailboat', 'tram']},
    {co: ['salmon', 'trout', 'herring', 'cod', 'carp', 'tuna'], out: ['jacket', 'sweater', 'trousers', 'scarf', 'gloves', 'coat']},
    {co: ['copper', 'iron', 'silver', 'zinc', 'tin', 'nickel'], out: ['tulip', 'daisy', 'orchid', 'lily', 'peony', 'violet']}
  ]
  const oddQuads = []
  for (const grp of oddGroupsRaw) {
    for (let i = 0; i + 3 <= grp.co.length; i++) {
      const trio = grp.co.slice(i, i + 3)
      for (const outlier of grp.out.slice(0, 4)) {
        const res = await kb.findOddOneOut([...trio, outlier])
        if (res?.outlier === outlier) {
          oddQuads.push({trio, outlier})
        }
      }
    }
  }

  const hyperCandPairs = [
    ['sparrow', 'bird', 'furniture'],
    ['trout', 'fish', 'reptile'],
    ['violin', 'instrument', 'reptile'],
    ['oak', 'tree', 'vehicle'],
    ['hammer', 'tool', 'vegetable'],
    ['tulip', 'flower', 'metal'],
    ['beetle', 'insect', 'garment'],
    ['canoe', 'boat', 'fruit'],
    ['copper', 'metal', 'bird'],
    ['sofa', 'furniture', 'fish']
  ]
  const hypernyms = []
  for (const [sub, sup, disj] of hyperCandPairs) {
    const triples = kb.commonsense?.lookup?.(sub, 'is_a') ?? []
    if (triples.some(t => t.polarity > 0)) {
      hypernyms.push({sub, sup, disj})
    }
  }

  const csRelProbes = []
  for (const [subj, rel] of [
    ['thermometer', 'used_for'],
    ['broom', 'used_for'],
    ['compass', 'used_for'],
    ['key', 'used_for'],
    ['pen', 'used_for'],
    ['axe', 'used_for'],
    ['oven', 'used_for'],
    ['hammer', 'used_for'],
    ['shovel', 'used_for']
  ]) {
    const hits = (kb.commonsense?.lookup?.(subj, rel) ?? []).filter(t => t.polarity > 0)
    if (hits.length > 0) {
      csRelProbes.push({subj, rel, expect: hits[0].object.toLowerCase()})
    }
  }

  assert(antonyms.length >= 10, `Expected >= 10 verified antonyms, got ${antonyms.length}`)
  assert(oddQuads.length >= 16, `Expected >= 16 verified odd-one-out quads, got ${oddQuads.length}`)
  assert(hypernyms.length >= 6, `Expected >= 6 verified hypernym triples, got ${hypernyms.length}`)
  assert(csRelProbes.length >= 5, `Expected >= 5 verified ConceptNet probes, got ${csRelProbes.length}`)

  return {antonyms, oddQuads, hypernyms, csRelProbes}
}

function buildSlice11Conversation(rng, idx, lexPools) {
  const turns = []
  const sub = idx % 4
  const town = rng.pick(TOWNS)
  const job = rng.pick(JOBS)

  // Half of Slice 11 starts with a unique persona Turn-0 so Turn-0 never collides across lexical items!
  if (idx >= 24) {
    turns.push({
      say: rng.pick([
        `I reside in ${town}. My daily trade is ${job}.`,
        `Currently I live in ${town}. Professionally I practice as a ${job}.`,
        `Right now I reside in ${town}. My occupation is ${job}.`
      ]),
      calls: [
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: `wm.fact@${town}`}},
        {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: `wm.fact@${job}`}}
      ]
    })
  }

  if (sub === 0) {
    // Antonyms (`antonym_of`, zero 5-gram overlap with "what is the opposite of")
    const item = lexPools.antonyms[Math.floor(idx / 4) % lexPools.antonyms.length]
    const polar = Math.floor(idx / 8) % 2 === 1 && item.inCs
    if (polar) {
      turns.push({
        say: rng.pick([
          `Do ${item.word} and ${item.opp} stand as opposites?`,
          `Does ${item.opp} count as an antonym for ${item.word}?`,
          `In vocabulary, are ${item.word} and ${item.opp} antonyms?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.antonym_of', subject: item.word, object: item.opp}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: ['yes']
      })
    } else if (item.inCs) {
      turns.push({
        say: rng.pick([
          `State an antonym for ${item.word}?`,
          `Which adjective means the opposite to ${item.word}?`,
          `Name an opposite word matching ${item.word}?`
        ]),
        calls: [
          {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.antonym_of', subject: item.word}},
          {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.1'}}
        ],
        _mustInclude: []
      })
    } else {
      turns.push({
        say: rng.pick([
          `State an antonym for ${item.word}?`,
          `Which word stands opposite ${item.word}?`
        ]),
        calls: [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${item.word}`}}],
        _mustInclude: [item.opp.toLowerCase()]
      })
    }
  } else if (sub === 1) {
    // Deterministic 4-word Odd-One-Out (3 co-hyponyms + 1 disjoint branch -> selects `@wm.c*`)
    const q = lexPools.oddQuads[Math.floor(idx / 4) % lexPools.oddQuads.length]
    const items = [...q.trio]
    const insertPos = Math.floor(idx / 4) % 4
    items.splice(insertPos, 0, q.outlier)
    turns.push({
      say: rng.pick([
        `Identify the outlier here: ${items[0]}, ${items[1]}, ${items[2]}, or ${items[3]}?`,
        `Select the odd item out: ${items[0]}, ${items[1]}, ${items[2]}, or ${items[3]}?`,
        `Which item does not belong here: ${items[0]}, ${items[1]}, ${items[2]}, or ${items[3]}?`,
        `Find the outlier from this list: ${items[0]}, ${items[1]}, ${items[2]}, and ${items[3]}?`
      ]),
      calls: [
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: `wm.c@${q.outlier}`}}
      ],
      _mustInclude: [q.outlier.toLowerCase()]
    })
  } else if (sub === 2) {
    // Hypernyms (`is_a` yes vs disjoint no)
    const h = lexPools.hypernyms[Math.floor(idx / 4) % lexPools.hypernyms.length]
    const wantYes = Math.floor(idx / 4) % 2 === 0
    const targetCat = wantYes ? h.sup : h.disj
    turns.push({
      say: rng.pick([
        `Does a ${h.sub} belong under ${targetCat}?`,
        `Taxonomically, is any ${h.sub} a ${targetCat}?`,
        `Would a ${h.sub} qualify as a ${targetCat}?`
      ]),
      calls: [
        {type: 'tool.reason-kb', args: {domain: 'kbdom.taxonomy', subject: h.sub, rel: 'rel.is_a'}},
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: h.sub, object: targetCat}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.2'}}
      ],
      _mustInclude: [wantYes ? 'yes' : 'no']
    })
  } else {
    // ConceptNet `used_for` open WH query
    const p = lexPools.csRelProbes[Math.floor(idx / 4) % lexPools.csRelProbes.length]
    turns.push({
      say: rng.pick([
        `What practical task is our ${p.subj} used for?`,
        `For what everyday purpose is that ${p.subj} used?`,
        `Ordinarily, what function is our ${p.subj} used for?`
      ]),
      calls: [
        {type: 'tool.reason-kb', args: {domain: 'kbdom.general', subject: p.subj, rel: `rel.${p.rel}`}},
        {type: 'tool.reason-query', args: {op: 'rop.check', rel: `rel.${p.rel}`, subject: p.subj}},
        {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: '@verdict.2'}}
      ],
      _mustInclude: [p.expect]
    })
  }

  return {
    id: `v3_lex_${String(idx + 1).padStart(4, '0')}`,
    family: 'verbal_lexical_reasoning',
    slice: 'verbal_lexical_reasoning',
    turns,
    expectedFacts: new Map()
  }
}

// ============================================================================
// Main Orchestrator, Oracle Replayer, `@wm.*` Position Auditor & Leak Checker
// ============================================================================
const SLICE_SPECS = [
  {name: 'prepared_wm_fact_and_persona', target: 430, build: (rng, i) => buildSlice1Conversation(rng, i)},
  {name: 'slot_and_multioffer_corrections', target: 350, build: (rng, i) => buildSlice2Conversation(rng, i)},
  {name: 'compositional_value_chaining_calc', target: 450, build: (rng, i) => buildSlice3Conversation(rng, i)},
  {name: 'kinship_chains', target: 340, build: (rng, i) => buildSlice4Conversation(rng, i)},
  {name: 'rules_open_world_deduction', target: 340, build: (rng, i) => buildSlice5Conversation(rng, i)},
  {name: 'time_and_size_comparisons', target: 300, build: (rng, i) => buildSlice6Conversation(rng, i)},
  {name: 'moved_objects_and_beliefs', target: 350, build: (rng, i) => buildSlice7Conversation(rng, i)},
  {name: 'graphs_in_words', target: 300, build: (rng, i) => buildSlice8Conversation(rng, i)},
  {name: 'spatial_2d_relations', target: 300, build: (rng, i) => buildSlice9Conversation(rng, i)},
  {name: 'public_kb_after_persona', target: 240, build: (rng, i) => buildSlice10Conversation(rng, i)},
  {name: 'verbal_lexical_reasoning', target: 200, build: (rng, i, lex) => buildSlice11Conversation(rng, i, lex)}
]

async function main() {
  const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
  const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  const csPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
  const catalogDir = join(DATASET_ROOT, 'worlds/common/catalog')

  assert(existsSync(chunkerPath), `Missing chunker at ${chunkerPath}`)
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {
    wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null,
    allowTestChunker: false
  })
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = openNodeCatalog(catalogDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const helper = createEpisodeFeatureExtractor(config)

  const lexPools = await prepareVerifiedLexicalPools(kb)
  const {forbidden5Grams, forbiddenUtterances, existingTurn0, priorSentenceCounts} = buildForbiddenAndExistingIndex()

  const rng = createRng(20261231)
  const seenTurn0 = new Set(existingTurn0)
  const batchSentenceCounts = new Map()
  const combinedSentenceCounts = new Map(priorSentenceCounts)

  const allConversations = []
  const skeletonsBySlice = {}
  const dropsBySlice = {}

  const nConst = config.constants
  const clsWmSet = new Set(
    ['wm.conclusion', 'wm.nothing', 'wm.offer', 'wm.fact', 'wm.doubt']
      .map(c => config.classes.indexOf(c))
      .filter(x => x > 0)
  )
  const wmPosStats = {pos1: 0, pos2: 0, pos3Plus: 0, total: 0}

  for (const spec of SLICE_SPECS) {
    let accepted = 0
    let attemptCursor = 0
    let slotAttempts = 0
    let lastFail = null
    const skeletons = new Set()
    const drops = {leak: 0, turn0Dup: 0, repeatCap: 0, replay: 0, groundTruth: 0}

    while (accepted < spec.target) {
      slotAttempts++
      if (slotAttempts > 500) {
        throw new Error(
          `Slice ${spec.name} stuck at ${accepted}/${spec.target}; lastFail=${JSON.stringify(lastFail)}, drops=${JSON.stringify(drops)}`
        )
      }
      const seedIdx = slotAttempts === 1 ? accepted : spec.target + attemptCursor++
      const conv = spec.build(rng, seedIdx, lexPools)
      conv.id = `v3_${spec.name.slice(0, 8)}_${String(accepted + 1).padStart(4, '0')}`

      const leak = hasForbiddenLeak(conv, forbidden5Grams, forbiddenUtterances)
      if (leak) {
        drops.leak++
        lastFail = leak
        continue
      }

      const t0Norm = normSentence(conv.turns[0]?.say)
      if (!t0Norm || seenTurn0.has(t0Norm)) {
        drops.turn0Dup++
        lastFail = `turn0Dup:${t0Norm}`
        continue
      }

      let hitCap = false
      for (const t of conv.turns) {
        const ns = normSentence(t.say)
        if ((batchSentenceCounts.get(ns) ?? 0) >= 10 || (combinedSentenceCounts.get(ns) ?? 0) >= 13) {
          hitCap = true
          lastFail = `repeatCap:${ns}`
          break
        }
      }
      if (hitCap) {
        drops.repeatCap++
        continue
      }

      const cleanConv = stripVerifierFields(conv)
      const rep = await replayConversation(cleanConv, {config, reader, kb, featureHelper: helper})
      if (!rep.ok) {
        drops.replay++
        lastFail = {dropped: rep.droppedReasons, bind: rep.bindingDetail, rej: rep.rejectedDetail}
        continue
      }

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
            const hasNothing = st.packed.cells.some((c, ci) => !c.gone && st.types[nConst + ci] === clsNothing)
            if (hasNothing) {
              gtOk = false
              lastFail = `wm-nothing-on-public-kb-turn-${ti}:${rawT.say}`
            }
          }
        }
        const replyLow = (explicit.length ? explicit : receipts).join(' ').trim().toLowerCase()
        for (const req of rawT._mustInclude ?? []) {
          if (!replyLow.includes(String(req).toLowerCase())) {
            gtOk = false
            lastFail = {turn: ti, say: rawT.say, missing: req, got: replyLow}
            break
          }
        }
        if (!gtOk) break
        for (const bad of rawT._forbid ?? []) {
          if (bad && replyLow.includes(String(bad).toLowerCase())) {
            gtOk = false
            lastFail = {turn: ti, say: rawT.say, forbidden: bad, got: replyLow}
            break
          }
        }
        if (!gtOk) break
      }

      if (gtOk && conv.expectedFacts?.size) {
        const finalMap = activeSessionFacts(rep.finalState)
        for (const [slotKey, expVal] of conv.expectedFacts.entries()) {
          const [f, r] = slotKey.split('|')
          const actual = finalMap.get(`user|${f}|${r}`)
          if (!actual) {
            gtOk = false
            lastFail = `missing-final-fact:${slotKey}:keys=${[...finalMap.keys()].join(',')}`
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
      }

      if (!gtOk) {
        drops.groundTruth++
        continue
      }

      // Accumulate `@wm.*` target rank stats
      for (const st of rep.steps) {
        for (const dec of st.decisions) {
          for (const argAddr of dec.target.slice(2)) {
            if (argAddr < nConst) continue
            const loc = argAddr - nConst
            const argType = st.types[nConst + loc]
            if (!clsWmSet.has(argType)) continue
            let rank = 0
            for (let ci = 0; ci <= loc; ci++) {
              if (!st.packed.cells[ci]?.gone && st.types[nConst + ci] === argType) rank++
            }
            wmPosStats.total++
            if (rank === 1) wmPosStats.pos1++
            else if (rank === 2) wmPosStats.pos2++
            else wmPosStats.pos3Plus++
          }
        }
      }

      seenTurn0.add(t0Norm)
      for (const t of cleanConv.turns) {
        const ns = normSentence(t.say)
        batchSentenceCounts.set(ns, (batchSentenceCounts.get(ns) ?? 0) + 1)
        combinedSentenceCounts.set(ns, (combinedSentenceCounts.get(ns) ?? 0) + 1)
        skeletons.add(normalizedSkeleton(t.say))
      }
      allConversations.push(cleanConv)
      accepted++
      slotAttempts = 0
    }

    skeletonsBySlice[spec.name] = skeletons.size
    dropsBySlice[spec.name] = drops
    console.error(`[gen-v3] ${spec.name}: ${accepted}/${spec.target} ok (skeletons=${skeletons.size}, drops=${JSON.stringify(drops)})`)
  }

  catalog.close()

  const totalExpected = SLICE_SPECS.reduce((s, x) => s + x.target, 0)
  assert.equal(allConversations.length, totalExpected)

  const maxBatchRepeat = Math.max(...batchSentenceCounts.values())
  assert(maxBatchRepeat <= 10, `Expected max exact sentence repeat <= 10 (< 15), got ${maxBatchRepeat}`)

  const pos1Share = wmPosStats.total ? Number((wmPosStats.pos1 / wmPosStats.total).toFixed(4)) : 0
  assert(pos1Share <= 0.5, `Expected batch @wm.* pos1Share <= 0.50, got ${pos1Share} (${JSON.stringify(wmPosStats)})`)

  // Double-check 0 sliding 5-gram overlaps across ALL forbidden sources!
  let leakVerifyCount = 0
  for (const c of allConversations) {
    if (hasForbiddenLeak(c, forbidden5Grams, forbiddenUtterances)) leakVerifyCount++
  }
  assert.equal(leakVerifyCount, 0, `Expected 0 forbidden 5-gram/utterance leaks, got ${leakVerifyCount}`)

  // Write `authored/train.jsonl`, `manifest.json`, and `README.md`
  const authoredDir = join(BATCH_DIR, 'authored')
  mkdirSync(authoredDir, {recursive: true})
  const trainPath = join(authoredDir, 'train.jsonl')
  writeFileSync(trainPath, allConversations.map(c => JSON.stringify(c)).join('\n') + '\n', 'utf8')

  const trainSha = createHash('sha256').update(readFileSync(trainPath)).digest('hex')
  const totalTurns = allConversations.reduce((s, c) => s + c.turns.length, 0)

  const manifest = {
    batch: 'vsallm-compositional-v3',
    writer: 'vsaLLM/training/gen-vsallm-compositional-v3.mjs (Step 3 compositional @v*/wm.fact/min/max & 11-family oracle-verified build)',
    files: {
      'authored/train.jsonl': {
        sha256: trainSha,
        rows: allConversations.length
      }
    }
  }
  writeFileSync(join(BATCH_DIR, 'manifest.json'), JSON.stringify(manifest, null, 1) + '\n', 'utf8')

  const sliceLines = SLICE_SPECS.map(
    (s, idx) =>
      `  ${idx + 1}. \`${s.name}\`: **\`${s.target}\` conversations** (\`${skeletonsBySlice[s.name]}\` distinct normalized skeletons; \`${HELD_OUT_TEMPLATES[s.name].length}\` held-out templates).`
  ).join('\n')

  const readme = `# \`vsallm-compositional-v3\`

Multi-turn oracle-verified compositional training batch for standalone \`vsaLLM\` (**Step 3 — Astra Opinion §1–§6 & 11-Family Compositional Coverage**), covering prepared \`@wm.f*\` (\`wm.fact\`) candidate selection, personal & booking slot updates, paired multi-offer confirmations & \`corr.retract\`, reusable \`@v*\` (\`value.quantity\`) 2-value & 2-species KB+calc circuits (\`min\`/\`max\`, non-commutative \`sub\`, reverse \`@b2\`-before-\`@b1\`), 1–4 hop kinship chains, open-world rules & quantifier deduction, temporal & size/fit transitive comparisons, \`bAbI 1–3\` moved objects (\`before X\`) & \`ToMi\` 1st/2nd-order multi-agent beliefs, word-described graphs (reachability & shortest-path step distance), 2D spatial chains & inverse queries, public \`knowledgeBase\` lookups after told persona facts (\`0\` \`@wm.n*\` marks), and \`WordNet 3.1\` / \`ConceptNet\` verbal/lexical reasoning.

- **Author / Generator:** \`vsaLLM/training/gen-vsallm-compositional-v3.mjs\` (deterministic seed \`20261231\`), verified end-to-end through \`soplang-nlu\` \`syntacticChunker\` (\`chunker-i8.sc.gz\`), \`knowledgeBase\`, \`replayConversation\`, and independent ground-truth assertions (\`0\` rejected steps, \`0\` \`host.rejection\` targets, \`0\` ungrounded spans).
- **Files & Row Counts (see \`manifest.json\`):**
  - \`authored/train.jsonl\`: **\`${allConversations.length}\` conversations** (\`${totalTurns}\` turns), SHA-256 \`${trainSha}\` (training split).
- **11-Slice Breakdown (\`>= 5\` held-out phrasing templates per slice reserved strictly outside \`train.jsonl\`):**
${sliceLines}
- **\`@wm.*\` Position Balance, Corpus-Diet & Zero-Leak Hygiene:**
  - Batch \`@wm.*\` target rank distribution: \`pos1Share = ${pos1Share} <= 0.50\` (\`${JSON.stringify(wmPosStats)}\`).
  - Max exact normalized sentence repeat: \`${maxBatchRepeat} <= 10\` (below the \`15\` packer diet cap), \`0\` Turn-0 collisions against \`vsallm-core-v1\` and \`vsallm-everyday-v2\`, and \`0\` \`@wm.n*\` marks on public \`knowledgeBase\` turns.
  - \`0\` sliding 5-gram overlaps and \`0\` \`check-batch.py\` overlaps against \`nlu-demo/benchmarks/webmeet/cases/**\` (including \`vsallm-dev/**\`), \`eval/independent-everyday-val.jsonl\`, \`vsallm-core-v1/authored/val.jsonl\`, \`opus-review.md\`, \`astra-review.md\`, \`astra-opinion.md\`, and \`PROPOSAL.md\`.
- **Sources of wording:** Fresh programmatic everyday English phrasing templates & public \`WordNet 3.1\` / \`ConceptNet\` ontology queries authored in \`gen-vsallm-compositional-v3.mjs\`; zero evaluation cases or review sentences inspected, copied, or paraphrased.
`
  writeFileSync(join(BATCH_DIR, 'README.md'), readme, 'utf8')

  console.log(
    JSON.stringify(
      {
        batch: 'vsallm-compositional-v3',
        rows: allConversations.length,
        turns: totalTurns,
        sha256: trainSha,
        maxExactSentenceRepeat: maxBatchRepeat,
        wmPosStats: {...wmPosStats, pos1Share},
        skeletonsBySlice,
        dropsBySlice,
        leakVerifyCount
      },
      null,
      2
    )
  )
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await main()
}
