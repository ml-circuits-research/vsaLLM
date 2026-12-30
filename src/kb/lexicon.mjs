// Sourced Lexical, Comparative, Temporal, Measure-Verb & Relation Metadata for `knowledgeBase` (`src/kb/lexicon.mjs`).
// Centralizes lexical semantic properties inside `knowledgeBase` (`AGENTS.md` §3):
//   1. Measure-taking and story-delta verb valency (`isQuantitativeVerb`, `storyDeltaOfVerb`)
//   2. Inverse comparative degree pairs & axes (`older/younger`, `taller/shorter`, `longer/shorter`,
//      `heavier/lighter`, `faster/slower`, `earlier/later`, `before/after`, `more/fewer/less`,
//      `larger/smaller`, `warmer/cooler`, `cheaper/pricier`)
//   3. Calendar & core occupation fallback descriptions when full `commonsense.json.gz` is unloaded
//   4. `knowledgeBase` field relation cues & English indefinite-article formatting (`"A spider has 8 legs."`)
// Browser-bundleable: zero node: imports.

import {baseForms} from '../vendor/nlu/words.mjs'

const freezeSet = list => Object.freeze(new Set(list))

// Verbs whose primary complement or extent modifier denotes a measurable quantity, duration, distance, mass, or cost.
export const MEASURE_CLAUSE_VERBS = freezeSet([
  'stay', 'spend', 'last', 'take', 'run', 'walk', 'drive', 'ride', 'swim', 'hike', 'cycle',
  'jog', 'row', 'paddle', 'fly', 'travel', 'sail', 'climb', 'measure', 'weigh', 'hold',
  'contain', 'span', 'cover', 'have', 'log', 'record', 'stand', 'come', 'cost', 'pay',
  'earn', 'save', 'buy', 'sell', 'eat', 'drink', 'give', 'lose', 'use', 'bake', 'pick',
  'collect', 'carry', 'stretch', 'reach', 'rise', 'drop', 'score', 'wait', 'sleep', 'work'
])

// Story arithmetic state-transfer verb polarity (+1 initial stock / acquisition, -1 consumption / expenditure / transfer out).
export const STORY_STOCK_VERBS = freezeSet([
  'have', 'own', 'hold', 'start', 'begin', 'keep', 'carry'
])

export const STORY_GAIN_VERBS = freezeSet([
  'buy', 'get', 'find', 'earn', 'receive', 'collect', 'bake', 'make', 'pick', 'gather',
  'bring', 'win', 'save', 'pack', 'harvest', 'add', 'catch', 'grow', 'adopt', 'order'
])

export const STORY_LOSS_VERBS = freezeSet([
  'spend', 'eat', 'give', 'lose', 'drop', 'sell', 'use', 'pay', 'drink', 'break',
  'consume', 'donate', 'share', 'spill', 'waste', 'hand', 'lend', 'return', 'remove', 'burn'
])

export const DEPARTURE_OR_SCHEDULE_VERBS = freezeSet([
  'leave', 'depart', 'start', 'begin', 'open', 'close', 'arrive', 'land', 'board',
  'end', 'finish', 'meet', 'happen', 'occur', 'run', 'air', 'sail', 'fly', 'gather', 'schedule'
])

export const DURATION_CLAUSE_VERBS = freezeSet(['take', 'last', 'run'])

export const RESIDENCE_OR_LOC_VERBS = freezeSet([
  'live', 'reside', 'park', 'meet', 'happen', 'sit', 'stand', 'locate', 'hold', 'host',
  'study', 'gather', 'base', 'take'
])

export const PREFERENCE_CLAUSE_VERBS = freezeSet([
  'prefer', 'like', 'love', 'adore', 'fancy', 'favor', 'favour'
])

export const HOBBY_CLAUSE_VERBS = freezeSet([
  'enjoy', 'play', 'practice', 'practise', 'collect', 'knit', 'paint', 'garden'
])

export const LIVELIHOOD_AS_VERBS = freezeSet([
  'work', 'earn', 'serve', 'train', 'practice', 'practise', 'act', 'teach'
])

export const PET_OWNERSHIP_VERBS = freezeSet([
  'have', 'own', 'keep', 'adopt', 'get', 'raise'
])

export const TIME_OF_DAY_TERMS = freezeSet([
  'morning', 'mornings', 'afternoon', 'afternoons', 'evening', 'evenings', 'night', 'nights'
])

// Discourse meta-framing & relational shell nouns (Review 79 parameter resolution in `Execution`, `AGENTS.md`).
export const FRAMING_AND_RELATIONAL_SHELL_NOUNS = freezeSet([
  'path', 'paths', 'route', 'routes', 'connection', 'connections', 'link', 'links',
  'relation', 'relations', 'relationship', 'relationships', 'fact', 'facts', 'rule', 'rules',
  'premise', 'premises', 'sequence', 'sequences', 'event', 'events', 'statement', 'statements',
  'claim', 'claims', 'above', 'following', 'preceding', 'story', 'context', 'node', 'nodes',
  'agent', 'agents', 'object', 'objects', 'entity', 'entities', 'verdict', 'conclusion',
  'true', 'false', 'unknown'
])

export const GENERIC_RULE_HEAD_NOUNS = freezeSet([
  'thing', 'things', 'person', 'people', 'someone', 'anyone', 'everybody', 'everyone',
  'something', 'anything', 'everything', 'one', 'ones', 'item', 'items', 'entity', 'entities', 'object', 'objects'
])

export const SELF_OP_ARITHMETIC_CUES = freezeSet([
  'double', 'doubled', 'doubling', 'twice', 'square', 'squared', 'squaring'
])

export function isFramingOrShellNoun(raw) {
  const clean = String(raw ?? '')
    .trim()
    .toLowerCase()
    .replace(/^(?:the|a|an|this|that|these|those|all|only)\s+/i, '')
    .replace(/[.,;:!?]+$/g, '')
    .trim()
  if (!clean) return false
  return FRAMING_AND_RELATIONAL_SHELL_NOUNS.has(clean)
}

// Closed-class personal attribute slot head nouns ("My hobby is cycling" -> field: 'hobby', owner: self;
// "My sister's job is nursing" -> field: 'work', owner: 'sister').
export const PERSONAL_ATTRIBUTE_NOUNS = Object.freeze({
  name: 'name',
  hobby: 'hobby',
  hobbies: 'hobby',
  pastime: 'hobby',
  job: 'work',
  work: 'work',
  occupation: 'work',
  profession: 'work',
  trade: 'work',
  career: 'work',
  age: 'age',
  pet: 'pet',
  goal: 'goal',
  aim: 'goal',
  ambition: 'goal',
  preference: 'preference',
  favorite: 'preference',
  favourite: 'preference',
  hometown: 'city',
  city: 'city',
  address: 'location',
  schedule: 'schedule',
  mood: 'feeling',
  feeling: 'feeling'
})

export const CORE_PET_TERMS = freezeSet([
  'beagle', 'poodle', 'terrier', 'retriever', 'golden retriever', 'labrador', 'bulldog',
  'collie', 'dachshund', 'spaniel', 'greyhound', 'husky', 'corgi', 'chihuahua', 'pug',
  'shepherd', 'german shepherd', 'border collie', 'puppy', 'dog', 'hound',
  'tabby', 'siamese', 'persian', 'maine coon', 'calico', 'tortoiseshell', 'kitten', 'cat',
  'parakeet', 'canary', 'cockatiel', 'parrot', 'budgie', 'macaw',
  'hamster', 'guinea pig', 'gerbil', 'ferret', 'rabbit', 'bunny', 'tortoise', 'turtle', 'goldfish'
])

export const VEHICLE_CLAUSE_VERBS = freezeSet(['drive'])

export const CORE_VEHICLE_TERMS = freezeSet([
  'car', 'truck', 'pickup', 'suv', 'sedan', 'hatchback', 'convertible', 'coupe', 'minivan', 'van',
  'jeep', 'motorcycle', 'motorbike', 'scooter', 'moped', 'bicycle', 'mercedes', 'toyota', 'honda',
  'ford', 'bmw', 'audi', 'volvo', 'subaru', 'tesla', 'chevy', 'chevrolet', 'nissan', 'mazda',
  'volkswagen', 'porsche', 'lexus', 'hyundai', 'kia', 'fiat', 'renault', 'peugeot', 'jaguar'
])

export const BOOKING_ACTION_VERBS = freezeSet(['book', 'reserve', 'dine'])

export const BOOKING_VENUE_TERMS = freezeSet([
  'reservation', 'booking', 'table', 'hotel', 'guesthouse', 'restaurant', 'restaurants',
  'bistro', 'brasserie', 'trattoria', 'pizzeria', 'steakhouse', 'diner', 'cafe', 'motel', 'inn'
])

export const TOWN_AREA_TERMS = freezeSet(['north', 'south', 'east', 'west', 'centre', 'center'])

export const CUISINE_STYLE_TERMS = freezeSet([
  'african', 'american', 'asian', 'australian', 'austrian', 'barbecue', 'basque', 'belgian',
  'bistro', 'brazilian', 'british', 'cambodian', 'cantonese', 'caribbean', 'catalan', 'chinese',
  'corsican', 'creole', 'crossover', 'cuban', 'danish', 'dutch', 'english', 'eritrean',
  'ethiopian', 'european', 'french', 'fusion', 'gastropub', 'german', 'greek', 'halal',
  'hungarian', 'indian', 'indonesian', 'international', 'irish', 'italian', 'jamaican',
  'japanese', 'korean', 'kosher', 'latin', 'lebanese', 'malaysian', 'mediterranean', 'mexican',
  'modern', 'moroccan', 'nepalese', 'oriental', 'pakistani', 'persian', 'peruvian', 'polish',
  'polynesian', 'portuguese', 'punjabi', 'romanian', 'russian', 'scandinavian', 'scottish',
  'seafood', 'singaporean', 'spanish', 'sri lankan', 'steakhouse', 'swedish', 'swiss', 'thai',
  'traditional', 'turkish', 'tuscan', 'vegan', 'vegetarian', 'venetian', 'vietnamese', 'welsh'
])

export const WEEKDAY_TERMS = freezeSet([
  'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
  'mondays', 'tuesdays', 'wednesdays', 'thursdays', 'fridays', 'saturdays', 'sundays',
  'weekday', 'weekdays', 'weekend', 'weekends'
])

export const MONTH_TERMS = freezeSet([
  'january', 'february', 'march', 'april', 'may', 'june',
  'july', 'august', 'september', 'october', 'november', 'december'
])

// Core occupation fallback terms so unit tests without `commonsense.json.gz` still classify common trades;
// with `commonsense.json.gz` loaded, `isSubkind(term, 'occupation' | 'worker' | 'professional', cs)` covers thousands.
export const CORE_OCCUPATION_TERMS = freezeSet([
  'architect', 'baker', 'barber', 'biologist', 'blacksmith', 'bookkeeper', 'botanist',
  'builder', 'butcher', 'carpenter', 'cashier', 'chef', 'chemist', 'clerk', 'coach',
  'composer', 'cook', 'counselor', 'curator', 'dancer', 'dentist', 'designer', 'detective',
  'doctor', 'driver', 'economist', 'editor', 'electrician', 'engineer', 'farmer',
  'firefighter', 'florist', 'gardener', 'geologist', 'goldsmith', 'grocer', 'historian',
  'illustrator', 'inspector', 'interpreter', 'jeweler', 'journalist', 'judge', 'lawyer',
  'lecturer', 'librarian', 'locksmith', 'machinist', 'mason', 'mathematician', 'mechanic',
  'midwife', 'miner', 'musician', 'navigator', 'notary', 'nurse', 'optician', 'painter',
  'paramedic', 'pharmacist', 'photographer', 'physician', 'physicist', 'pianist', 'pilot',
  'plumber', 'poet', 'potter', 'printer', 'professor', 'programmer', 'psychologist',
  'ranger', 'receptionist', 'reporter', 'researcher', 'roofer', 'sailor', 'scientist',
  'sculptor', 'seamstress', 'shoemaker', 'singer', 'smith', 'soldier', 'surgeon',
  'surveyor', 'tailor', 'teacher', 'technician', 'therapist', 'translator', 'tutor',
  'typesetter', 'veterinarian', 'violinist', 'waiter', 'waitress', 'watchmaker', 'weaver',
  'welder', 'writer'
])

export const CURRENCY_LEXICON = Object.freeze({
  euro: 'euro',
  euros: 'euro',
  eur: 'euro',
  '€': 'euro',
  dollar: 'dollar',
  dollars: 'dollar',
  usd: 'dollar',
  '$': 'dollar',
  cent: 'cent',
  cents: 'cent',
  gbp: 'pound',
  '£': 'pound',
  pence: 'penny',
  penny: 'penny',
  yen: 'yen',
  jpy: 'yen',
  franc: 'franc',
  francs: 'franc',
  chf: 'franc',
  krona: 'krona',
  kronor: 'krona',
  krone: 'krone',
  kroner: 'krone',
  zloty: 'zloty',
  zlote: 'zloty',
  pln: 'zloty',
  leu: 'leu',
  lei: 'leu',
  ron: 'leu',
  forint: 'forint',
  forints: 'forint',
  koruna: 'koruna',
  peso: 'peso',
  pesos: 'peso',
  rupee: 'rupee',
  rupees: 'rupee',
  lira: 'lira',
  dirham: 'dirham',
  dirhams: 'dirham',
  real: 'real',
  reais: 'real',
  won: 'won'
})

// Canonical inverse comparative degree pairs & axes in `knowledgeBase` (Opus §3.5).
// Note: polysemous comparatives such as `shorter` belong to BOTH `height` (inverse of `taller`)
// and `length` (inverse of `longer`), so qualitative comparative chains match either axis!
export const COMPARATIVE_AXIS_DEFS = Object.freeze([
  {
    axis: 'age',
    pos: ['old', 'older', 'oldest'],
    neg: ['young', 'younger', 'youngest'],
    canonicalInverse: {old: 'young', older: 'younger', oldest: 'youngest', young: 'old', younger: 'older', youngest: 'oldest'}
  },
  {
    axis: 'height',
    pos: ['tall', 'taller', 'tallest', 'high', 'higher', 'highest'],
    neg: ['short', 'shorter', 'shortest', 'low', 'lower', 'lowest'],
    canonicalInverse: {tall: 'short', taller: 'shorter', tallest: 'shortest', high: 'low', higher: 'lower', highest: 'lowest', short: 'tall', shorter: 'taller', shortest: 'tallest', low: 'high', lower: 'higher', lowest: 'highest'}
  },
  {
    axis: 'length',
    pos: ['long', 'longer', 'longest', 'far', 'farther', 'farthest', 'further', 'furthest', 'wide', 'wider', 'widest', 'deep', 'deeper', 'deepest'],
    neg: ['short', 'shorter', 'shortest', 'brief', 'briefer', 'briefest', 'close', 'closer', 'closest', 'near', 'nearer', 'nearest', 'narrow', 'narrower', 'narrowest', 'shallow', 'shallower', 'shallowest'],
    canonicalInverse: {long: 'short', longer: 'shorter', longest: 'shortest', far: 'close', farther: 'closer', further: 'closer', wide: 'narrow', wider: 'narrower', deep: 'shallow', deeper: 'shallower', brief: 'long', briefer: 'longer', close: 'far', closer: 'farther', narrow: 'wide', narrower: 'wider'}
  },
  {
    axis: 'weight',
    pos: ['heavy', 'heavier', 'heaviest'],
    neg: ['light', 'lighter', 'lightest'],
    canonicalInverse: {heavy: 'light', heavier: 'lighter', heaviest: 'lightest', light: 'heavy', lighter: 'heavier', lightest: 'heaviest'}
  },
  {
    axis: 'speed',
    pos: ['fast', 'faster', 'fastest', 'quick', 'quicker', 'quickest', 'rapid'],
    neg: ['slow', 'slower', 'slowest'],
    canonicalInverse: {fast: 'slow', faster: 'slower', fastest: 'slowest', quick: 'slow', quicker: 'slower', quickest: 'slowest', slow: 'fast', slower: 'faster', slowest: 'fastest'}
  },
  {
    axis: 'time',
    pos: ['early', 'earlier', 'earliest', 'before', 'sooner'],
    neg: ['late', 'later', 'latest', 'after'],
    canonicalInverse: {early: 'late', earlier: 'later', earliest: 'latest', before: 'after', sooner: 'later', late: 'early', later: 'earlier', latest: 'earliest', after: 'before'}
  },
  {
    axis: 'quantity',
    pos: ['more', 'most'],
    neg: ['less', 'fewer', 'least', 'fewest'],
    canonicalInverse: {more: 'less', most: 'least', less: 'more', fewer: 'more', least: 'most', fewest: 'most'}
  },
  {
    axis: 'size',
    pos: ['large', 'larger', 'largest', 'big', 'bigger', 'biggest'],
    neg: ['small', 'smaller', 'smallest', 'tiny', 'tinier', 'tiniest'],
    canonicalInverse: {large: 'small', larger: 'smaller', largest: 'smallest', big: 'small', bigger: 'smaller', biggest: 'smallest', small: 'large', smaller: 'larger', smallest: 'largest', tiny: 'large', tinier: 'larger'}
  },
  {
    axis: 'temperature',
    pos: ['warm', 'warmer', 'warmest', 'hot', 'hotter', 'hottest'],
    neg: ['cool', 'cooler', 'coolest', 'cold', 'colder', 'coldest'],
    canonicalInverse: {warm: 'cool', warmer: 'cooler', warmest: 'coolest', hot: 'cold', hotter: 'colder', hottest: 'coldest', cool: 'warm', cooler: 'warmer', coolest: 'warmest', cold: 'hot', colder: 'hotter', coldest: 'hottest'}
  },
  {
    axis: 'cost',
    pos: ['pricier', 'priciest', 'expensive', 'costly', 'costlier', 'costliest'],
    neg: ['cheap', 'cheaper', 'cheapest', 'inexpensive'],
    canonicalInverse: {pricier: 'cheaper', priciest: 'cheapest', expensive: 'cheap', costly: 'cheap', costlier: 'cheaper', costliest: 'cheapest', cheap: 'expensive', cheaper: 'pricier', cheapest: 'priciest', inexpensive: 'expensive'}
  },
  {
    axis: 'volume',
    pos: ['full', 'fuller', 'fullest'],
    neg: ['empty', 'emptier', 'emptiest'],
    canonicalInverse: {full: 'empty', fuller: 'emptier', fullest: 'emptiest', empty: 'full', emptier: 'fuller', emptiest: 'fullest'}
  }
])

const COMPARATIVE_BY_WORD = (() => {
  const map = new Map()
  for (const def of COMPARATIVE_AXIS_DEFS) {
    for (const [sign, words] of [[1, def.pos], [-1, def.neg]]) {
      for (const w of words) {
        const prev = map.get(w)
        if (!prev) {
          map.set(w, {
            word: w,
            primaryAxis: def.axis,
            axes: [def.axis],
            signByAxis: {[def.axis]: sign},
            sign,
            inverse: def.canonicalInverse[w] ?? null
          })
        } else {
          if (!prev.axes.includes(def.axis)) prev.axes.push(def.axis)
          prev.signByAxis[def.axis] = sign
        }
      }
    }
  }
  return map
})()

export function lookupComparativeAxis(rawWord, rel = 'more_than') {
  const clean = String(rawWord ?? '').trim().toLowerCase().replace(/^more\s+|^less\s+/, m => m)
  const isLessRel = String(rel ?? '').replace(/^rel\./, '') === 'less_than'
  const flip = isLessRel ? -1 : 1
  if (!clean) {
    return {primaryAxis: 'degree', axes: ['degree'], sign: flip, signByAxis: {degree: flip}, label: '', inverse: null}
  }
  if (clean.startsWith('more ')) {
    const adj = clean.slice(5).trim()
    const base = COMPARATIVE_BY_WORD.get(adj)
    if (base) {
      const signByAxis = Object.fromEntries(Object.entries(base.signByAxis).map(([a, s]) => [a, s * flip]))
      return {primaryAxis: base.primaryAxis, axes: [...base.axes], sign: base.sign * flip, signByAxis, label: clean, inverse: base.inverse}
    }
  }
  if (clean.startsWith('less ')) {
    const adj = clean.slice(5).trim()
    const base = COMPARATIVE_BY_WORD.get(adj)
    if (base) {
      const signByAxis = Object.fromEntries(Object.entries(base.signByAxis).map(([a, s]) => [a, -s * flip]))
      return {primaryAxis: base.primaryAxis, axes: [...base.axes], sign: -base.sign * flip, signByAxis, label: clean, inverse: adj}
    }
  }
  const hit = COMPARATIVE_BY_WORD.get(clean)
  if (hit) {
    const signByAxis = Object.fromEntries(Object.entries(hit.signByAxis).map(([a, s]) => [a, s * flip]))
    return {
      primaryAxis: hit.primaryAxis,
      axes: [...hit.axes],
      sign: hit.sign * flip,
      signByAxis,
      label: clean,
      inverse: hit.inverse
    }
  }
  const stem = clean.length > 3 && clean.endsWith('er') ? clean.slice(0, -2) : clean
  return {
    primaryAxis: stem,
    axes: [stem],
    sign: flip,
    signByAxis: {[stem]: flip},
    label: clean,
    inverse: null
  }
}

export function inverseComparativeOf(word) {
  return COMPARATIVE_BY_WORD.get(String(word ?? '').trim().toLowerCase())?.inverse ?? null
}

export function isQuantitativeVerb(lemma) {
  const raw = String(lemma ?? '').trim().toLowerCase()
  if (!raw) return false
  return baseForms(raw).some(f => MEASURE_CLAUSE_VERBS.has(f))
}

export function storyDeltaOfVerb(lemma) {
  const raw = String(lemma ?? '').trim().toLowerCase()
  if (!raw) return null
  const forms = baseForms(raw)
  if (forms.some(f => STORY_LOSS_VERBS.has(f))) return {role: 'loss', sign: -1}
  if (forms.some(f => STORY_GAIN_VERBS.has(f))) return {role: 'gain', sign: 1}
  if (forms.some(f => STORY_STOCK_VERBS.has(f))) return {role: 'stock', sign: 1}
  return null
}

// Sourced lexical relation cues for `knowledge-get` Relation Guard (Opus §3.7).
export const KB_FIELD_LEXICAL_CUES = Object.freeze({
  'kb.capital': freezeSet(['capital', 'capitals', 'seat']),
  'kb.country': freezeSet(['country', 'countries', 'nation', 'where', 'located', 'part', 'continent', 'state', 'in']),
  'kb.population': freezeSet(['population', 'people', 'inhabitants', 'residents', 'many', 'populous', 'live', 'size']),
  'kb.currency': freezeSet([
    'currency', 'currencies', 'money', 'coin', 'coins', 'pay', 'paid', 'tender', 'banknote', 'spend',
    ...Object.keys(CURRENCY_LEXICON)
  ]),
  'kb.legs': freezeSet(['leg', 'legs', 'foot', 'feet', 'limb', 'limbs', 'walk']),
  'kb.eats': freezeSet(['eat', 'eats', 'eating', 'diet', 'food', 'feed', 'feeds', 'prey', 'consume', 'herbivore', 'carnivore']),
  'kb.habitat': freezeSet(['habitat', 'habitats', 'live', 'lives', 'living', 'where', 'home', 'environment', 'found', 'dwell', 'native']),
  'kb.sound': freezeSet(['sound', 'sounds', 'noise', 'call', 'calls', 'say', 'says', 'voice', 'cry', 'bark', 'meow', 'roar', 'chirp', 'moo']),
  'kb.baby': freezeSet(['baby', 'babies', 'young', 'offspring', 'called', 'juvenile', 'infant', 'newborn', 'cub', 'calf', 'pup', 'kitten', 'chick']),
  'kb.next': freezeSet(['next', 'after', 'follow', 'follows', 'following', 'succeed', 'comes', 'come', 'before', 'day', 'month', 'number'])
})

const MASS_OR_SUBSTANCE_SUPERKINDS = freezeSet([
  'substance', 'liquid', 'fluid', 'metal', 'element', 'material', 'chemical', 'gas', 'wood', 'cloth', 'fabric'
])

const UNCOUNTABLE_HEAD_NOUNS = freezeSet([
  'furniture', 'equipment', 'information', 'advice', 'water', 'milk', 'wood', 'music',
  'luggage', 'baggage', 'traffic', 'weather', 'money', 'rice', 'bread', 'sand', 'air',
  'gold', 'silver', 'steel', 'iron', 'plastic', 'glass', 'cloth', 'wool', 'cotton', 'produce', 'matter'
])

export function indefiniteArticleFor(rawPhrase) {
  const first = String(rawPhrase ?? '')
    .trim()
    .toLowerCase()
    .replace(/^[^a-z0-9]+/, '')
    .split(/[\s-]+/)[0]
  if (!first) return 'a'
  if (/^(?:hour|hours|honest|honor|honour|heir)\b/.test(first)) return 'an'
  if (/^(?:one|once|uni(?:vers|form|on|que|t)|use|user|usu|euro|ewe)\b/.test(first)) return 'a'
  if (/^[aeiou]/.test(first)) return 'an'
  return 'a'
}

export function withIndefiniteArticle(rawPhrase) {
  const clean = String(rawPhrase ?? '').trim()
  if (!clean) return ''
  if (/^(?:a|an|the|some|any|my|your|his|her|our|their)\b/i.test(clean)) return clean
  const head = clean.toLowerCase().split(/\s+/).at(-1)
  if (UNCOUNTABLE_HEAD_NOUNS.has(head)) return clean
  return `${indefiniteArticleFor(clean)} ${clean}`
}

export function formatCategoryNounPhrase(rawPhrase, {cs = null, looksPluralFn = null} = {}) {
  const clean = String(rawPhrase ?? '').trim()
  if (!clean) return ''
  if (/^(?:a|an|the)\s+/i.test(clean)) return clean
  const low = clean.toLowerCase()
  const head = low.split(/\s+/).at(-1)
  const isPlural = looksPluralFn ? looksPluralFn(head) : /[^s]s$/u.test(head) && !/(?:us|is|ss)$/u.test(head)
  if (isPlural || UNCOUNTABLE_HEAD_NOUNS.has(head)) return clean
  if (cs) {
    const triples = cs.lookup?.(low, 'is_a') ?? []
    if (triples.some(t => t.polarity > 0 && MASS_OR_SUBSTANCE_SUPERKINDS.has(t.object))) return clean
  }
  return `${indefiniteArticleFor(clean)} ${clean}`
}

export function formatSubjectWithArticle(rawTerm, {cs = null, isProper = false, looksPluralFn = null} = {}) {
  const clean = String(rawTerm ?? '').trim()
  if (!clean) return 'It'
  if (/^(?:a|an|the)\s+/i.test(clean)) {
    return clean[0].toUpperCase() + clean.slice(1)
  }
  const low = clean.toLowerCase()
  const head = low.split(/\s+/).at(-1)
  const properByCase = isProper || (clean.length > 1 && /^[A-Z]/.test(clean) && Boolean(cs?.capitalCityOf?.(low) || cs?.capitalCountryOf?.(low)))
  if (properByCase || cs?.capitalCityOf?.(low) || cs?.capitalCountryOf?.(low)) {
    return clean[0].toUpperCase() + clean.slice(1)
  }
  const isPlural = looksPluralFn ? looksPluralFn(head) : /[^s]s$/u.test(head) && !/(?:us|is|ss)$/u.test(head)
  if (isPlural || UNCOUNTABLE_HEAD_NOUNS.has(head)) {
    return clean[0].toUpperCase() + clean.slice(1)
  }
  if (cs) {
    const triples = cs.lookup?.(low, 'is_a') ?? []
    if (triples.some(t => t.polarity > 0 && (MASS_OR_SUBSTANCE_SUPERKINDS.has(t.object) || t.object === 'city' || t.object === 'country'))) {
      return clean[0].toUpperCase() + clean.slice(1)
    }
  }
  const art = indefiniteArticleFor(low)
  return `${art[0].toUpperCase() + art.slice(1)} ${low}`
}

// ============================================================================
// Kinship Relational Schema & Multi-Hop Algebra (`knowledgeBase` Lexicon)
// Convention: edge `(A, baseRel, B)` means `A` is the `baseRel` of `B`
// (e.g. "Alice is Bob's mother" -> A="Alice", base="parent", B="Bob", gender(Alice)="F").
// ============================================================================

export const KINSHIP_ROLE_LABELS = Object.freeze({
  parent: {F: 'mother', M: 'father', neutral: 'parent', inverse: 'child'},
  child: {F: 'daughter', M: 'son', neutral: 'child', inverse: 'parent'},
  sibling: {F: 'sister', M: 'brother', neutral: 'sibling', inverse: 'sibling'},
  grandparent: {F: 'grandmother', M: 'grandfather', neutral: 'grandparent', inverse: 'grandchild'},
  grandchild: {F: 'granddaughter', M: 'grandson', neutral: 'grandchild', inverse: 'grandparent'},
  'great-grandparent': {F: 'great-grandmother', M: 'great-grandfather', neutral: 'great-grandparent', inverse: 'great-grandchild'},
  'great-grandchild': {F: 'great-granddaughter', M: 'great-grandson', neutral: 'great-grandchild', inverse: 'great-grandparent'},
  pibling: {F: 'aunt', M: 'uncle', neutral: 'aunt or uncle', inverse: 'nibling'},
  nibling: {F: 'niece', M: 'nephew', neutral: 'niece or nephew', inverse: 'pibling'},
  'great-pibling': {F: 'great-aunt', M: 'great-uncle', neutral: 'great-aunt or great-uncle', inverse: 'great-nibling'},
  'great-nibling': {F: 'great-niece', M: 'great-nephew', neutral: 'great-niece or great-nephew', inverse: 'great-pibling'},
  cousin: {F: 'cousin', M: 'cousin', neutral: 'cousin', inverse: 'cousin'},
  spouse: {F: 'wife', M: 'husband', neutral: 'spouse', inverse: 'spouse'},
  'parent-in-law': {F: 'mother-in-law', M: 'father-in-law', neutral: 'parent-in-law', inverse: 'child-in-law'},
  'child-in-law': {F: 'daughter-in-law', M: 'son-in-law', neutral: 'child-in-law', inverse: 'parent-in-law'},
  'sibling-in-law': {F: 'sister-in-law', M: 'brother-in-law', neutral: 'sibling-in-law', inverse: 'sibling-in-law'}
})

const KINSHIP_WORD_ENTRIES = [
  ['parent', 'parent', null],
  ['parents', 'parent', null],
  ['mother', 'parent', 'F'],
  ['mom', 'parent', 'F'],
  ['mum', 'parent', 'F'],
  ['father', 'parent', 'M'],
  ['dad', 'parent', 'M'],
  ['child', 'child', null],
  ['children', 'child', null],
  ['daughter', 'child', 'F'],
  ['son', 'child', 'M'],
  ['sibling', 'sibling', null],
  ['siblings', 'sibling', null],
  ['sister', 'sibling', 'F'],
  ['brother', 'sibling', 'M'],
  ['grandparent', 'grandparent', null],
  ['grandparents', 'grandparent', null],
  ['grandmother', 'grandparent', 'F'],
  ['grandma', 'grandparent', 'F'],
  ['grandfather', 'grandparent', 'M'],
  ['grandpa', 'grandparent', 'M'],
  ['grandchild', 'grandchild', null],
  ['grandchildren', 'grandchild', null],
  ['granddaughter', 'grandchild', 'F'],
  ['grandson', 'grandchild', 'M'],
  ['great-grandparent', 'great-grandparent', null],
  ['great grandparent', 'great-grandparent', null],
  ['great-grandmother', 'great-grandparent', 'F'],
  ['great grandmother', 'great-grandparent', 'F'],
  ['great-grandfather', 'great-grandparent', 'M'],
  ['great grandfather', 'great-grandparent', 'M'],
  ['great-grandchild', 'great-grandchild', null],
  ['great grandchild', 'great-grandchild', null],
  ['great-granddaughter', 'great-grandchild', 'F'],
  ['great granddaughter', 'great-grandchild', 'F'],
  ['great-grandson', 'great-grandchild', 'M'],
  ['great grandson', 'great-grandchild', 'M'],
  ['aunt', 'pibling', 'F'],
  ['uncle', 'pibling', 'M'],
  ['niece', 'nibling', 'F'],
  ['nephew', 'nibling', 'M'],
  ['great-aunt', 'great-pibling', 'F'],
  ['great aunt', 'great-pibling', 'F'],
  ['grandaunt', 'great-pibling', 'F'],
  ['great-uncle', 'great-pibling', 'M'],
  ['great uncle', 'great-pibling', 'M'],
  ['granduncle', 'great-pibling', 'M'],
  ['great-niece', 'great-nibling', 'F'],
  ['great niece', 'great-nibling', 'F'],
  ['grandniece', 'great-nibling', 'F'],
  ['great-nephew', 'great-nibling', 'M'],
  ['great nephew', 'great-nibling', 'M'],
  ['grandnephew', 'great-nibling', 'M'],
  ['cousin', 'cousin', null],
  ['cousins', 'cousin', null],
  ['spouse', 'spouse', null],
  ['partner', 'spouse', null],
  ['married', 'spouse', null],
  ['wife', 'spouse', 'F'],
  ['husband', 'spouse', 'M'],
  ['parent-in-law', 'parent-in-law', null],
  ['mother-in-law', 'parent-in-law', 'F'],
  ['mother in law', 'parent-in-law', 'F'],
  ['father-in-law', 'parent-in-law', 'M'],
  ['father in law', 'parent-in-law', 'M'],
  ['child-in-law', 'child-in-law', null],
  ['daughter-in-law', 'child-in-law', 'F'],
  ['daughter in law', 'child-in-law', 'F'],
  ['son-in-law', 'child-in-law', 'M'],
  ['son in law', 'child-in-law', 'M'],
  ['sibling-in-law', 'sibling-in-law', null],
  ['sister-in-law', 'sibling-in-law', 'F'],
  ['sister in law', 'sibling-in-law', 'F'],
  ['brother-in-law', 'sibling-in-law', 'M'],
  ['brother in law', 'sibling-in-law', 'M']
]

const KINSHIP_BY_TERM = new Map(
  KINSHIP_WORD_ENTRIES.map(([word, base, gender]) => [
    word,
    Object.freeze({
      word,
      base,
      gender,
      inverseBase: KINSHIP_ROLE_LABELS[base].inverse
    })
  ])
)

const KINSHIP_COMPOSITION_MAP = Object.freeze({
  'parent|parent': 'grandparent',
  'parent|grandparent': 'great-grandparent',
  'grandparent|parent': 'great-grandparent',
  'child|child': 'grandchild',
  'child|grandchild': 'great-grandchild',
  'grandchild|child': 'great-grandchild',
  'sibling|sibling': 'sibling',
  'child|parent': 'sibling',
  'parent|sibling': 'parent',
  'sibling|child': 'child',
  'sibling|parent': 'pibling',
  'sibling|grandparent': 'great-pibling',
  'pibling|parent': 'great-pibling',
  'child|sibling': 'nibling',
  'grandchild|sibling': 'great-nibling',
  'nibling|child': 'great-nibling',
  'child|pibling': 'cousin',
  'nibling|parent': 'cousin',
  'spouse|parent': 'parent',
  'spouse|pibling': 'pibling',
  'parent|spouse': 'parent-in-law',
  'spouse|child': 'child-in-law',
  'sibling|spouse': 'sibling-in-law',
  'spouse|sibling': 'sibling-in-law'
})

export function lookupKinshipTerm(raw) {
  let clean = String(raw ?? '')
    .trim()
    .toLowerCase()
    .replace(/^(?:the|a|an|my|your|his|her|our|their)\s+/i, '')
    .replace(/\s+(?:of|to)$/i, '')
    .replace(/\s+/g, ' ')
  clean = clean.replace(/^(?:older|elder|younger|little|big|twin|eldest|oldest|youngest)\s+/, '')
  return KINSHIP_BY_TERM.get(clean) ?? null
}

export function formatKinshipLabel(base, gender = null) {
  const spec = KINSHIP_ROLE_LABELS[base]
  if (!spec) return base
  if (gender === 'F') return spec.F
  if (gender === 'M') return spec.M
  return spec.neutral
}

export function composeKinshipPair(r1, r2) {
  return KINSHIP_COMPOSITION_MAP[`${r1}|${r2}`] ?? null
}

export function inferKinshipClosure(seedEdges, maxHops = 3) {
  const norm = s => String(s ?? '').trim().toLowerCase()
  const displayByKey = new Map()
  const genderByKey = new Map()
  const bestRel = new Map()

  const recordPerson = (key, raw, gender = null) => {
    if (raw && (!displayByKey.has(key) || /^[A-Z]/.test(raw))) displayByKey.set(key, raw)
    if (gender && !genderByKey.has(key)) genderByKey.set(key, gender)
  }

  const addRel = (a, b, base, hops, steps) => {
    if (!a || !b || a === b || !KINSHIP_ROLE_LABELS[base]) return false
    const k = `${a}|${b}`
    const prev = bestRel.get(k)
    if (prev && prev.hops <= hops) return false
    bestRel.set(k, {from: a, to: b, base, hops, steps})
    return true
  }

  for (const e of seedEdges ?? []) {
    const a = norm(e.from)
    const b = norm(e.to)
    if (!a || !b || a === b) continue
    recordPerson(a, e.rawFrom || e.from, e.fromGender || null)
    recordPerson(b, e.rawTo || e.to, e.toGender || null)
    const stepText = e.step || `${e.rawFrom || e.from} is ${formatKinshipLabel(e.base, e.fromGender)} of ${e.rawTo || e.to}`
    addRel(a, b, e.base, 1, [stepText])
    const inv = KINSHIP_ROLE_LABELS[e.base]?.inverse
    if (inv) addRel(b, a, inv, 1, [stepText])
  }

  for (let hop = 2; hop <= maxHops; hop++) {
    const snapshot = [...bestRel.values()]
    let changed = false
    for (const r1 of snapshot) {
      for (const r2 of snapshot) {
        if (r1.to !== r2.from || r1.from === r2.to) continue
        const totalHops = r1.hops + r2.hops
        if (totalHops > maxHops) continue
        const composed = composeKinshipPair(r1.base, r2.base)
        if (!composed) continue
        const mergedSteps = [...new Set([...r1.steps, ...r2.steps])]
        if (addRel(r1.from, r2.to, composed, totalHops, mergedSteps)) changed = true
        const inv = KINSHIP_ROLE_LABELS[composed]?.inverse
        if (inv && addRel(r2.to, r1.from, inv, totalHops, mergedSteps)) changed = true
      }
    }
    if (!changed) break
  }

  return {
    relations: bestRel,
    displayByKey,
    genderByKey,
    queryPair(aRaw, bRaw) {
      const a = norm(aRaw)
      const b = norm(bRaw)
      const hit = bestRel.get(`${a}|${b}`)
      if (!hit) return null
      const gender = genderByKey.get(a) ?? null
      return {
        ...hit,
        gender,
        label: formatKinshipLabel(hit.base, gender),
        displayFrom: displayByKey.get(a) || aRaw,
        displayTo: displayByKey.get(b) || bRaw
      }
    },
    matchesRole(aRaw, bRaw, askedKinWord) {
      const spec = lookupKinshipTerm(askedKinWord)
      if (!spec) return {matched: false, reason: 'not-kinship'}
      const rel = this.queryPair(aRaw, bRaw)
      if (!rel) return {matched: false, verdict: 'unknown'}
      if (rel.base !== spec.base) {
        return {matched: true, verdict: 'no', actual: rel}
      }
      if (spec.gender && rel.gender && spec.gender !== rel.gender) {
        return {matched: true, verdict: 'no', actual: rel}
      }
      return {matched: true, verdict: 'yes', actual: rel}
    },
    findRelativesOf(targetRaw, askedKinWord) {
      const spec = lookupKinshipTerm(askedKinWord)
      if (!spec) return []
      const b = norm(targetRaw)
      const out = []
      for (const rel of bestRel.values()) {
        if (rel.to !== b || rel.base !== spec.base) continue
        const g = genderByKey.get(rel.from) ?? null
        if (spec.gender && g && spec.gender !== g) continue
        out.push({
          ...rel,
          gender: g,
          label: formatKinshipLabel(rel.base, g),
          displayFrom: displayByKey.get(rel.from) || rel.from,
          displayTo: displayByKey.get(b) || targetRaw
        })
      }
      return out.sort((x, y) => x.hops - y.hops)
    }
  }
}

// ============================================================================
// 2D / 3D Spatial & Containment Relational Algebra (`knowledgeBase` Lexicon)
// ============================================================================

export const SPATIAL_RELATION_DEFS = Object.freeze([
  {canonical: 'left', phrases: ['to the left of', 'on the left of', 'left of', 'left'], kind: 'vector', vec: {dx: -1, dy: 0, dz: 0, dew: 0, dns: 0}, inverse: 'right', display: 'to the left of'},
  {canonical: 'right', phrases: ['to the right of', 'on the right of', 'right of', 'right'], kind: 'vector', vec: {dx: 1, dy: 0, dz: 0, dew: 0, dns: 0}, inverse: 'left', display: 'to the right of'},
  {canonical: 'above', phrases: ['directly above', 'above', 'over', 'on top of', 'higher than'], kind: 'vector', vec: {dx: 0, dy: 1, dz: 0, dew: 0, dns: 0}, inverse: 'below', display: 'above'},
  {canonical: 'below', phrases: ['directly below', 'below', 'under', 'beneath', 'underneath'], kind: 'vector', vec: {dx: 0, dy: -1, dz: 0, dew: 0, dns: 0}, inverse: 'above', display: 'below'},
  {canonical: 'front', phrases: ['in front of', 'ahead of', 'front of', 'front'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 1, dew: 0, dns: 0}, inverse: 'behind', display: 'in front of'},
  {canonical: 'behind', phrases: ['in back of', 'behind', 'back of'], kind: 'vector', vec: {dx: 0, dy: 0, dz: -1, dew: 0, dns: 0}, inverse: 'front', display: 'behind'},
  {canonical: 'north', phrases: ['to the north of', 'north of', 'north'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: 0, dns: 1}, inverse: 'south', display: 'north of'},
  {canonical: 'south', phrases: ['to the south of', 'south of', 'south'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: 0, dns: -1}, inverse: 'north', display: 'south of'},
  {canonical: 'east', phrases: ['to the east of', 'east of', 'east'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: 1, dns: 0}, inverse: 'west', display: 'east of'},
  {canonical: 'west', phrases: ['to the west of', 'west of', 'west'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: -1, dns: 0}, inverse: 'east', display: 'west of'},
  {canonical: 'northeast', phrases: ['to the northeast of', 'to the north-east of', 'northeast of', 'north-east of', 'northeast', 'north-east'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: 1, dns: 1}, inverse: 'southwest', display: 'northeast of'},
  {canonical: 'northwest', phrases: ['to the northwest of', 'to the north-west of', 'northwest of', 'north-west of', 'northwest', 'north-west'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: -1, dns: 1}, inverse: 'southeast', display: 'northwest of'},
  {canonical: 'southeast', phrases: ['to the southeast of', 'to the south-east of', 'southeast of', 'south-east of', 'southeast', 'south-east'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: 1, dns: -1}, inverse: 'northwest', display: 'southeast of'},
  {canonical: 'southwest', phrases: ['to the southwest of', 'to the south-west of', 'southwest of', 'south-west of', 'southwest', 'south-west'], kind: 'vector', vec: {dx: 0, dy: 0, dz: 0, dew: -1, dns: -1}, inverse: 'northeast', display: 'southwest of'},
  {canonical: 'inside', phrases: ['inside of', 'inside', 'within'], kind: 'containment', sign: 1, inverse: 'contains', display: 'inside'},
  {canonical: 'outside', phrases: ['outside of', 'outside'], kind: 'containment', sign: -1, inverse: 'outside', display: 'outside'}
])

const SPATIAL_BY_PHRASE = (() => {
  const map = new Map()
  for (const def of SPATIAL_RELATION_DEFS) {
    map.set(def.canonical, def)
    for (const p of def.phrases) map.set(p, def)
  }
  return map
})()

const SPATIAL_PREFIXES_SORTED = SPATIAL_RELATION_DEFS
  .flatMap(def => def.phrases.filter(p => p.includes(' ') || ['above', 'below', 'behind', 'inside', 'outside', 'under', 'over', 'beneath', 'underneath', 'within'].includes(p)).map(p => ({phrase: p, def})))
  .sort((a, b) => b.phrase.length - a.phrase.length)

export function lookupSpatialRelation(raw) {
  const clean = String(raw ?? '')
    .trim()
    .toLowerCase()
    .replace(/\s+/g, ' ')
  if (!clean) return null
  return SPATIAL_BY_PHRASE.get(clean) ?? null
}

export function parseSpatialComplement(rawText) {
  const clean = String(rawText ?? '').trim().replace(/[.,;!?]+$/g, '').trim()
  const low = clean.toLowerCase().replace(/\s+/g, ' ')
  for (const {phrase, def} of SPATIAL_PREFIXES_SORTED) {
    if (low.startsWith(phrase + ' ')) {
      const rest = clean.slice(phrase.length).trim().replace(/^(?:of\s+)/i, '').trim()
      if (rest) return {spatial: def, object: rest}
    }
  }
  return null
}

function combineMonotoneAxis(steps, key) {
  let sawPos = false
  let sawNeg = false
  for (const v of steps) {
    const d = v[key] ?? 0
    if (d > 0) sawPos = true
    if (d < 0) sawNeg = true
  }
  if (sawPos && sawNeg) return null
  if (sawPos) return 1
  if (sawNeg) return -1
  return 0
}

export function describeSpatialVector(vec) {
  const {dx = 0, dy = 0, dz = 0, dew = 0, dns = 0} = vec ?? {}
  if (dns !== 0 || dew !== 0) {
    if (dns > 0 && dew === 0) return lookupSpatialRelation('north')
    if (dns < 0 && dew === 0) return lookupSpatialRelation('south')
    if (dns === 0 && dew > 0) return lookupSpatialRelation('east')
    if (dns === 0 && dew < 0) return lookupSpatialRelation('west')
    if (dns > 0 && dew > 0) return lookupSpatialRelation('northeast')
    if (dns > 0 && dew < 0) return lookupSpatialRelation('northwest')
    if (dns < 0 && dew > 0) return lookupSpatialRelation('southeast')
    if (dns < 0 && dew < 0) return lookupSpatialRelation('southwest')
  }
  const parts = []
  if (dy > 0) parts.push('above')
  else if (dy < 0) parts.push('below')
  if (dx < 0) parts.push('to the left of')
  else if (dx > 0) parts.push('to the right of')
  if (dz > 0) parts.push('in front of')
  else if (dz < 0) parts.push('behind')
  if (!parts.length) return null
  if (parts.length === 1) return lookupSpatialRelation(parts[0])
  return {
    canonical: parts.join(' and '),
    kind: 'vector',
    vec: {dx, dy, dz, dew, dns},
    display: parts.join(' and ')
  }
}

export function inferSpatialClosure(seedEdges, maxHops = 5) {
  const norm = s =>
    String(s ?? '')
      .trim()
      .toLowerCase()
      .replace(/^(?:the|a|an)\s+/i, '')
      .replace(/\s+/g, ' ')
  const displayByKey = new Map()
  const vecAdj = new Map()
  const insideAdj = new Map()
  const outsidePairs = new Map()

  const recordNode = (k, raw) => {
    const clean = String(raw ?? '').trim().replace(/^(?:the|a|an)\s+/i, '').trim()
    if (clean && (!displayByKey.has(k) || /^[A-Z]/.test(clean))) displayByKey.set(k, clean)
  }
  const pushAdj = (map, u, entry) => {
    if (!map.has(u)) map.set(u, [])
    map.get(u).push(entry)
  }

  for (const e of seedEdges ?? []) {
    const def = typeof e.spatial === 'string' ? lookupSpatialRelation(e.spatial) : e.spatial
    if (!def) continue
    const a = norm(e.from)
    const b = norm(e.to)
    if (!a || !b || a === b) continue
    recordNode(a, e.rawFrom || e.from)
    recordNode(b, e.rawTo || e.to)
    const step = e.step || `${displayByKey.get(a)} is ${def.display} ${displayByKey.get(b)}`
    if (def.kind === 'vector') {
      pushAdj(vecAdj, a, {to: b, vec: def.vec, step})
      const invVec = {
        dx: -(def.vec.dx || 0),
        dy: -(def.vec.dy || 0),
        dz: -(def.vec.dz || 0),
        dew: -(def.vec.dew || 0),
        dns: -(def.vec.dns || 0)
      }
      pushAdj(vecAdj, b, {to: a, vec: invVec, step})
    } else if (def.canonical === 'inside') {
      pushAdj(insideAdj, a, {to: b, step})
    } else if (def.canonical === 'outside') {
      outsidePairs.set(`${a}|${b}`, step)
    }
  }

  const isInside = (a, b) => {
    const q = [{node: a, steps: []}]
    const seen = new Set([a])
    while (q.length) {
      const cur = q.shift()
      if (cur.node === b && cur.steps.length) return cur.steps
      if (cur.steps.length >= maxHops) continue
      for (const {to, step} of insideAdj.get(cur.node) ?? []) {
        if (!seen.has(to)) {
          seen.add(to)
          q.push({node: to, steps: [...cur.steps, step]})
        }
      }
    }
    return null
  }

  const isOutside = (a, b) => {
    if (outsidePairs.has(`${a}|${b}`)) return [outsidePairs.get(`${a}|${b}`)]
    for (const [pairKey, outStep] of outsidePairs.entries()) {
      const [u, v] = pairKey.split('|')
      if (v === b && u !== a) {
        const inSteps = isInside(a, u)
        if (inSteps && !isInside(b, u)) return [...inSteps, outStep]
      }
      if (u === a && v !== b) {
        const bInV = isInside(b, v)
        if (bInV) return [outStep, ...bInV]
      }
    }
    return null
  }

  const findVectorRelation = (a, b) => {
    const q = [{node: a, vecs: [], steps: []}]
    const seen = new Set([a])
    while (q.length) {
      const cur = q.shift()
      if (cur.node === b && cur.vecs.length) {
        const dx = combineMonotoneAxis(cur.vecs, 'dx')
        const dy = combineMonotoneAxis(cur.vecs, 'dy')
        const dz = combineMonotoneAxis(cur.vecs, 'dz')
        const dew = combineMonotoneAxis(cur.vecs, 'dew')
        const dns = combineMonotoneAxis(cur.vecs, 'dns')
        const vec = {
          dx: dx ?? 0,
          dy: dy ?? 0,
          dz: dz ?? 0,
          dew: dew ?? 0,
          dns: dns ?? 0,
          undeterminedAxes: {
            dx: dx === null,
            dy: dy === null,
            dz: dz === null,
            dew: dew === null,
            dns: dns === null
          }
        }
        return {vec, desc: describeSpatialVector(vec), steps: [...new Set(cur.steps)]}
      }
      if (cur.vecs.length >= maxHops) continue
      for (const {to, vec, step} of vecAdj.get(cur.node) ?? []) {
        if (!seen.has(to)) {
          seen.add(to)
          q.push({node: to, vecs: [...cur.vecs, vec], steps: [...cur.steps, step]})
        }
      }
    }
    return null
  }

  return {
    displayByKey,
    checkRelation(aRaw, bRaw, askedSpatialRaw) {
      const def = typeof askedSpatialRaw === 'string' ? lookupSpatialRelation(askedSpatialRaw) : askedSpatialRaw
      if (!def) return {verdict: 'unknown', steps: []}
      const a = norm(aRaw)
      const b = norm(bRaw)
      if (!a || !b) return {verdict: 'unknown', steps: []}

      if (def.canonical === 'inside') {
        const inSteps = isInside(a, b)
        if (inSteps) return {verdict: 'yes', rel: 'inside', display: 'inside', steps: inSteps}
        const outSteps = isOutside(a, b) || isInside(b, a)
        if (outSteps) return {verdict: 'no', rel: 'inside', display: 'inside', steps: outSteps}
        return {verdict: 'unknown', steps: []}
      }
      if (def.canonical === 'outside') {
        const outSteps = isOutside(a, b)
        if (outSteps) return {verdict: 'yes', rel: 'outside', display: 'outside', steps: outSteps}
        const inSteps = isInside(a, b)
        if (inSteps) return {verdict: 'no', rel: 'outside', display: 'outside', steps: inSteps}
        return {verdict: 'unknown', steps: []}
      }

      const found = findVectorRelation(a, b)
      if (!found) return {verdict: 'unknown', steps: []}
      const axes = ['dx', 'dy', 'dz', 'dew', 'dns'].filter(k => (def.vec[k] ?? 0) !== 0)
      if (!axes.length) return {verdict: 'unknown', steps: []}
      if (axes.some(k => found.vec.undeterminedAxes?.[k])) {
        return {verdict: 'unknown', steps: found.steps}
      }
      const allMatch = axes.every(k => found.vec[k] === def.vec[k])
      if (allMatch) {
        return {verdict: 'yes', rel: def.canonical, display: def.display, steps: found.steps}
      }
      const anyOpposite = axes.some(k => found.vec[k] === -def.vec[k] || (found.vec[k] === 0 && axes.length > 1))
      if (anyOpposite && axes.every(k => found.vec[k] !== 0 || axes.length > 1)) {
        return {verdict: 'no', rel: def.canonical, display: def.display, actual: found.desc?.display, steps: found.steps}
      }
      return {verdict: 'unknown', steps: found.steps}
    },
    describePair(aRaw, bRaw) {
      const a = norm(aRaw)
      const b = norm(bRaw)
      const inSteps = isInside(a, b)
      if (inSteps) return {rel: 'inside', display: 'inside', steps: inSteps, displayFrom: displayByKey.get(a) || aRaw, displayTo: displayByKey.get(b) || bRaw}
      const outSteps = isOutside(a, b)
      if (outSteps) return {rel: 'outside', display: 'outside', steps: outSteps, displayFrom: displayByKey.get(a) || aRaw, displayTo: displayByKey.get(b) || bRaw}
      const found = findVectorRelation(a, b)
      if (found?.desc) {
        return {
          rel: found.desc.canonical,
          display: found.desc.display,
          steps: found.steps,
          displayFrom: displayByKey.get(a) || aRaw,
          displayTo: displayByKey.get(b) || bRaw
        }
      }
      return null
    },
    findEntitiesAtRelationTo(anchorRaw, askedSpatialRaw) {
      const def = typeof askedSpatialRaw === 'string' ? lookupSpatialRelation(askedSpatialRaw) : askedSpatialRaw
      if (!def) return []
      const b = norm(anchorRaw)
      const hits = []
      for (const cand of displayByKey.keys()) {
        if (cand === b) continue
        const res = this.checkRelation(cand, b, def)
        if (res.verdict === 'yes') {
          hits.push({
            entity: displayByKey.get(cand) || cand,
            steps: res.steps
          })
        }
      }
      return hits.sort((x, y) => x.steps.length - y.steps.length)
    }
  }
}
