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
  'end', 'finish', 'meet', 'happen', 'occur', 'run', 'air', 'sail', 'fly'
])

export const DURATION_CLAUSE_VERBS = freezeSet(['take', 'last'])

export const RESIDENCE_OR_LOC_VERBS = freezeSet([
  'live', 'reside', 'park', 'meet', 'happen', 'sit', 'stand', 'locate', 'hold', 'host'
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
  return `${indefiniteArticleFor(clean)} ${clean}`
}

export function formatSubjectWithArticle(rawTerm, {cs = null, isProper = false, looksPluralFn = null} = {}) {
  const clean = String(rawTerm ?? '').trim()
  if (!clean) return 'It'
  if (/^(?:a|an|the)\s+/i.test(clean)) {
    return clean[0].toUpperCase() + clean.slice(1)
  }
  const low = clean.toLowerCase()
  const properByCase = isProper || (clean.length > 1 && /^[A-Z]/.test(clean) && Boolean(cs?.capitalCityOf?.(low) || cs?.capitalCountryOf?.(low)))
  if (properByCase || cs?.capitalCityOf?.(low) || cs?.capitalCountryOf?.(low)) {
    return clean[0].toUpperCase() + clean.slice(1)
  }
  const isPlural = looksPluralFn ? looksPluralFn(low) : /[^s]s$/u.test(low) && !/(?:us|is|ss)$/u.test(low)
  if (isPlural) {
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
