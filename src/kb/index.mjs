// Unified semantic KnowledgeBase (`knowledgeBase`) API for vsaLLM.
// Hides all storage, SQLite, and commonsense triple details behind clean business APIs.
// Browser-bundleable: zero node: imports.

import * as grammar from './grammar.mjs'
import * as lexicon from './lexicon.mjs'
import {
  UNIT_TABLE,
  COMPARATIVE_TABLE,
  lookupUnit,
  comparativeOf,
  parseNumberToken,
  parseClockTime,
  formatClockMinutes,
  parseQuantityPhrase,
  convertQuantity,
  humanizeNumber,
  humanizeQuantity
} from './units.mjs'
import {
  lookupComparativeAxis,
  inverseComparativeOf,
  isQuantitativeVerb,
  storyDeltaOfVerb,
  WEEKDAY_TERMS,
  MONTH_TERMS,
  CORE_OCCUPATION_TERMS,
  CURRENCY_LEXICON,
  DEPARTURE_OR_SCHEDULE_VERBS,
  DURATION_CLAUSE_VERBS,
  RESIDENCE_OR_LOC_VERBS,
  KB_FIELD_LEXICAL_CUES,
  indefiniteArticleFor,
  withIndefiniteArticle,
  formatSubjectWithArticle
} from './lexicon.mjs'
import {
  REASON_RELS,
  normalizeTerm,
  termForms,
  canonicalTerm,
  buildCommonsenseIndex,
  loadCommonsense,
  emptyCommonsense
} from './commonsense.mjs'
import {createBrowserCatalog} from './catalog-browser.mjs'
import {lemmatiseWord} from '../vendor/nlu/morph.mjs'
import {looksPlural, baseForms} from '../vendor/nlu/words.mjs'

export {
  grammar,
  lexicon,
  UNIT_TABLE,
  COMPARATIVE_TABLE,
  REASON_RELS,
  lookupUnit,
  comparativeOf,
  lookupComparativeAxis,
  inverseComparativeOf,
  isQuantitativeVerb,
  storyDeltaOfVerb,
  indefiniteArticleFor,
  withIndefiniteArticle,
  formatSubjectWithArticle,
  parseNumberToken,
  parseClockTime,
  formatClockMinutes,
  parseQuantityPhrase,
  convertQuantity,
  humanizeNumber,
  humanizeQuantity,
  normalizeTerm,
  termForms,
  canonicalTerm,
  buildCommonsenseIndex,
  loadCommonsense,
  emptyCommonsense,
  createBrowserCatalog
}

const KB_FIELD_MAP = Object.freeze({
  'kb.capital': ['capital', 'capital_city'],
  'kb.country': ['country', 'country_name', 'capital_of'],
  'kb.population': ['population', 'population_source'],
  'kb.currency': ['currency', 'currency_name', 'currency_code', 'currency_body'],
  'kb.legs': ['legs', 'leg_count', 'has_part'],
  'kb.eats': ['eats', 'diet', 'food'],
  'kb.habitat': ['habitat', 'at_loc', 'lives_in'],
  'kb.sound': ['sound', 'call', 'voice'],
  'kb.baby': ['baby', 'offspring', 'young'],
  'kb.next': ['next', 'after', 'follows'],
  'kb.other': [
    'used_for',
    'made_of',
    'capable_of',
    'has_prop',
    'is_a',
    'kind_of',
    'part_of',
    'gloss',
    'synonym',
    'about',
    'description',
    'role',
    'occupation',
    'industry',
    'birthplace',
    'birth_year',
    'class',
    'covering',
    'group'
  ]
})

export function createKnowledgeBase({commonsense = null, catalog = null} = {}) {
  const cs = commonsense ?? emptyCommonsense()
  const cat = catalog ?? createBrowserCatalog({commonsense: cs})

  async function find(query, source = 'knowledge.general') {
    const res = await cat.find(query, source)
    if (res.status === 'found' || res.status === 'pending') return res
    // Check commonsense fallback if primary SQLite catalog missed on capitals/currencies/triples
    const fallback = await createBrowserCatalog({commonsense: cs}).find(query, source)
    return fallback.status === 'found' ? fallback : res
  }

  function getFieldFromBatch(batchResult, fieldId, direction = 'direction.out') {
    if (!batchResult || batchResult.status === 'pending') {
      return {status: 'pending', field: fieldId, values: [], citations: [], body: ''}
    }
    if (batchResult.status !== 'found' || !batchResult.records?.length) {
      return {status: 'miss', field: fieldId, values: [], citations: [], body: ''}
    }

    const normField = fieldId.startsWith('kb.') ? fieldId : 'kb.' + fieldId
    const queryTerm = batchResult.query ?? batchResult.matched ?? ''

    // Specialized currency lookup via sourced CLDR index in commonsense
    if (normField === 'kb.currency') {
      const curHit = cs.lookupCurrency(queryTerm, direction)
      if (curHit) {
        if (curHit.ambiguous) {
          return {
            status: 'ambiguous',
            field: normField,
            values: curHit.options.map(o => `${o.name} (${o.code})`),
            options: curHit.options,
            citations: curHit.citations,
            body: curHit.body
          }
        }
        return {
          status: 'found',
          field: normField,
          values: [curHit.matched],
          citations: curHit.citations,
          body: curHit.body
        }
      }
    }

    // Specialized capital lookup via sourced capitals index
    if (normField === 'kb.capital') {
      if (direction === 'direction.in') {
        const country = cs.capitalCountryOf(queryTerm)
        if (country) {
          return {
            status: 'found',
            field: normField,
            values: [country],
            citations: ['commonsense-places'],
            body: `${queryTerm} is the capital of ${country}.`
          }
        }
      } else {
        const cap = cs.capitalCityOf(queryTerm)
        if (cap) {
          return {
            status: 'found',
            field: normField,
            values: [cap],
            citations: ['commonsense-places'],
            body: `The capital of ${queryTerm} is ${cap}.`
          }
        }
      }
    }

    const candidateKeys = KB_FIELD_MAP[normField] ?? [normField.slice(3)]
    const values = []
    const citations = new Set()

    for (const rec of batchResult.records) {
      const f = rec.fields ?? {}
      // Direct record attributes
      for (const k of candidateKeys) {
        if (f[k] !== undefined && f[k] !== '' && f[k] !== null) {
          const arr = Array.isArray(f[k]) ? f[k] : [f[k]]
          for (const v of arr) {
            const sv = String(v).trim()
            if (sv && !values.includes(sv)) values.push(sv)
          }
          if (rec.source) citations.add(rec.source)
        }
      }
      // Commonsense triple style records {rel, object, polarity}
      if (f.rel && f.object && (f.polarity === undefined || Number(f.polarity) > 0)) {
        if (candidateKeys.includes(f.rel) || (normField === 'kb.habitat' && f.rel === 'at_loc')) {
          const sv = String(f.object).trim()
          if (sv && !values.includes(sv)) {
            values.push(sv)
            if (rec.source) citations.add(rec.source)
          }
        }
      }
    }

    // Explanatory Coverage guard: NEVER substitute an unrelated property if the requested field missed!
    if (!values.length) {
      return {status: 'miss', field: normField, values: [], citations: [], body: ''}
    }

    const subj = queryTerm ? queryTerm[0].toUpperCase() + queryTerm.slice(1) : 'It'
    const articleSubj = formatSubjectWithArticle(queryTerm, {cs, looksPluralFn: looksPlural})
    const joined =
      values.length === 1
        ? values[0]
        : values.length === 2
          ? `${values[0]} and ${values[1]}`
          : `${values.slice(0, -1).join(', ')} and ${values.at(-1)}`
    let body = `${subj}: ${joined}.`
    if (normField === 'kb.capital') body = `The capital of ${subj} is ${joined}.`
    else if (normField === 'kb.country') body = `${subj} is in ${joined}.`
    else if (normField === 'kb.population') body = `The population of ${subj} is ${Number(values[0]).toLocaleString('en-US')}.`
    else if (normField === 'kb.habitat') body = `${articleSubj} ${looksPlural(queryTerm) ? 'live' : 'lives'} in ${joined}.`
    else if (normField === 'kb.eats') body = `${articleSubj} ${looksPlural(queryTerm) ? 'eat' : 'eats'} ${joined}.`
    else if (normField === 'kb.legs') {
      const legWord = String(joined).trim() === '1' ? 'leg' : 'legs'
      body = `${articleSubj} ${looksPlural(queryTerm) ? 'have' : 'has'} ${joined} ${legWord}.`
    } else if (normField === 'kb.sound') body = `${articleSubj} ${looksPlural(queryTerm) ? 'make' : 'makes'} a ${joined} sound.`
    else if (normField === 'kb.baby') body = `A young ${queryTerm.toLowerCase()} is called ${withIndefiniteArticle(joined)}.`

    return {
      status: 'found',
      field: normField,
      subject: queryTerm,
      values,
      citations: [...citations],
      body
    }
  }

  function isSubkindInCs(term, targets, maxHops = 3) {
    const start = canonicalTerm(term, cs.terms, lemmatiseWord)
    if (!start) return false
    if (targets.has(start)) return true
    const q = [{t: start, d: 0}]
    const seen = new Set([start])
    while (q.length) {
      const cur = q.shift()
      if (cur.d >= maxHops) continue
      for (const e of cs.bySubject?.get(cur.t) ?? []) {
        if (e.rel !== 'is_a' || e.polarity <= 0) continue
        const next = canonicalTerm(e.object, cs.terms, lemmatiseWord)
        if (!next || seen.has(next)) continue
        if (targets.has(next)) return true
        seen.add(next)
        q.push({t: next, d: cur.d + 1})
      }
    }
    return false
  }

  const OCCUPATION_SUPERKINDS = new Set([
    'occupation', 'profession', 'job', 'trade', 'skilled worker', 'health professional',
    'professional', 'craftsman', 'artisan', 'worker', 'specialist', 'scientist', 'artist', 'medical practitioner'
  ])
  const PLACE_SUPERKINDS = new Set([
    'city', 'town', 'village', 'country', 'nation', 'capital', 'state', 'province',
    'region', 'island', 'continent', 'room', 'building', 'place', 'location', 'municipality', 'port'
  ])

  // Classify a candidate told-fact value phrase into its semantic category & preferred session field
  // strictly via `knowledgeBase` (taxonomy, currencies, units, calendar, clock-time, and verb/marker context).
  function classifyValueSemantics(rawValue, {marker = '', verbLemma = '', trailingModifier = ''} = {}) {
    const raw = String(rawValue ?? '').trim()
    if (!raw) return {category: 'unknown', field: null}
    let stripped = raw
    while (/^(?:a|an|the|on|in|at|as|for|to|by|from)\s+/i.test(stripped)) {
      stripped = stripped.replace(/^(?:a|an|the|on|in|at|as|for|to|by|from)\s+/i, '').trim()
    }
    const low = normalizeTerm(stripped)
    const mLow = String(marker ?? '').trim().toLowerCase()
    const rawVLow = String(verbLemma ?? '').trim().toLowerCase()
    const vForms = rawVLow ? baseForms(rawVLow) : []
    const vLow = vForms.find(f => f !== rawVLow) || rawVLow
    const hasVerb = setOrArr =>
      Array.isArray(setOrArr)
        ? vForms.some(f => setOrArr.includes(f))
        : vForms.some(f => setOrArr.has(f))
    const modLow = String(trailingModifier ?? '').trim().toLowerCase()

    // 1. Clock time ("9:15", "14:20", "7:30 am", "noon", or bare hour after "at" + departure verb)
    const clock = parseClockTime(stripped)
    if (clock) {
      return {category: 'time', field: 'time', compatibleFields: ['time', 'schedule'], normalizedValue: clock.formatted, clock}
    }
    if (mLow === 'at' && hasVerb(DEPARTURE_OR_SCHEDULE_VERBS)) {
      const bareH = parseNumberToken(low)
      if (bareH !== null && Number.isInteger(bareH) && bareH >= 1 && bareH <= 24) {
        return {category: 'time', field: 'time', compatibleFields: ['time', 'schedule'], normalizedValue: stripped}
      }
    }

    // 2. Weekday / calendar date ("Thursday", "on Wednesday", "March 14", "every Tuesday")
    const dayTok = low.replace(/^every\s+/, '')
    const parts = dayTok.split(/\s+/)
    if (
      WEEKDAY_TERMS.has(dayTok) ||
      isSubkindInCs(dayTok, new Set(['weekday', 'day of the week'])) ||
      (MONTH_TERMS.has(parts[0]) && (parts.length === 1 || /^\d{1,2}(?:st|nd|rd|th)?$/.test(parts[1]))) ||
      (/^\d{1,2}(?:st|nd|rd|th)?$/.test(parts[0]) && parts[1] && MONTH_TERMS.has(parts[1].replace(/^of\s+/, '')))
    ) {
      return {category: 'day', field: 'schedule', compatibleFields: ['day', 'schedule'], normalizedValue: stripped}
    }

    // 3. Age ("7 years old", "<N> years" + trailing modifier "old", or "turned <N>")
    const combinedForAge = modLow === 'old' && !/\bold\b/i.test(stripped) ? `${stripped} old` : stripped
    const qty = parseQuantityPhrase(combinedForAge)
    if (qty?.isAge || qty?.scale === 'age') {
      return {category: 'age', field: 'age', compatibleFields: ['age'], normalizedValue: `${qty.value} ${Math.abs(qty.value) === 1 ? qty.unit : qty.plural} old`, quantity: qty}
    }
    if (hasVerb(['turn'])) {
      const bareAge = parseNumberToken(low)
      if (bareAge !== null && Number.isInteger(bareAge) && bareAge >= 1 && bareAge <= 125) {
        return {
          category: 'age',
          field: 'age',
          compatibleFields: ['age'],
          normalizedValue: String(bareAge),
          quantity: {value: bareAge, unit: 'year', plural: 'years', scale: 'age', canonicalValue: bareAge, baseUnit: 'year', isAge: true, raw: stripped}
        }
      }
    }

    // 4. Money / currency ("12 euros", "$20", "850 euros a month", or bare currency word)
    if (qty?.scale === 'money') {
      return {category: 'money', field: 'money', compatibleFields: ['money', 'quantity'], normalizedValue: stripped, quantity: qty}
    }
    const lastTok = parts.at(-1)
    if (
      qty &&
      (Object.hasOwn(CURRENCY_LEXICON, lastTok) || cs.lookupCurrency?.(lastTok, 'direction.in'))
    ) {
      const curUnit = CURRENCY_LEXICON[lastTok] || lastTok.replace(/s$/, '')
      const moneyQty = {...qty, unit: curUnit, plural: curUnit + 's', scale: 'money', baseUnit: curUnit}
      return {category: 'money', field: 'money', compatibleFields: ['money', 'quantity'], normalizedValue: stripped, quantity: moneyQty}
    }
    if (
      qty &&
      (lastTok === 'pound' || lastTok === 'pounds') &&
      hasVerb(['spend', 'cost', 'pay', 'earn', 'save', 'buy', 'sell', 'owe', 'borrow', 'charge'])
    ) {
      const moneyQty = {...qty, unit: 'pound', plural: 'pounds', scale: 'money', baseUnit: 'gbp'}
      return {category: 'money', field: 'money', compatibleFields: ['money', 'quantity'], normalizedValue: stripped, quantity: moneyQty}
    }

    // 5. Duration ("40 minutes", "1 hour 15 minutes", "two nights")
    if (qty?.scale === 'duration') {
      const field = hasVerb(['stay']) || qty.unit === 'night' ? 'stay' : 'duration'
      return {category: 'duration', field, compatibleFields: ['duration', 'stay'], normalizedValue: stripped, quantity: qty}
    }

    // 6. Other physical measure or discrete quantity ("14 km", "3.5 kg", "4 liters", "5 pears")
    if (qty && (qty.unit || qty.countNoun)) {
      return {category: 'quantity', field: 'quantity', compatibleFields: ['quantity'], normalizedValue: stripped, quantity: qty}
    }

    // 7. Occupation / work ("baker", "an architect", "civil engineer", or "works as a <NP>")
    const headWord = parts.at(-1) || low
    if (
      (hasVerb(['work']) && mLow === 'as') ||
      CORE_OCCUPATION_TERMS.has(low) ||
      CORE_OCCUPATION_TERMS.has(headWord) ||
      isSubkindInCs(low, OCCUPATION_SUPERKINDS) ||
      (parts.length <= 3 && isSubkindInCs(headWord, OCCUPATION_SUPERKINDS))
    ) {
      return {category: 'work', field: 'work', compatibleFields: ['work'], normalizedValue: stripped}
    }

    // 8. Place / location ("Ghent", "Turku", "level B2", "floor 3", "platform 4", "room 204")
    if (
      /^(?:level|floor|platform|gate|room|bay|deck|zone|terminal|aisle|hall|ward|track)\s+[a-z0-9-]+$/i.test(stripped) ||
      cs.capitalCityOf?.(low) ||
      cs.capitalCountryOf?.(low) ||
      isSubkindInCs(low, PLACE_SUPERKINDS) ||
      ((mLow === 'in' || mLow === 'at' || hasVerb(RESIDENCE_OR_LOC_VERBS)) && /^[A-Z][\p{L}'-]+(?:\s+[A-Z][\p{L}'-]+)*$/u.test(stripped) && !WEEKDAY_TERMS.has(low) && !MONTH_TERMS.has(low))
    ) {
      const field = hasVerb(['live', 'reside']) ? 'city' : 'location'
      return {category: 'place', field, compatibleFields: ['place', 'location', 'city'], normalizedValue: stripped}
    }

    return {category: 'other', field: null, compatibleFields: [], normalizedValue: stripped}
  }

  function questionMatchesKbField(fieldId, words = []) {
    const normField = fieldId.startsWith('kb.') ? fieldId : 'kb.' + fieldId
    if (normField === 'kb.other') return true
    const cues = KB_FIELD_LEXICAL_CUES[normField]
    if (!cues) return true
    for (const rawW of words) {
      const w = normalizeTerm(rawW)
      if (!w) continue
      if (cues.has(w)) return true
      for (const lem of lemmatiseWord(w)) {
        if (cues.has(normalizeTerm(lem))) return true
      }
      if (normField === 'kb.currency' && cs.lookupCurrency?.(w, 'direction.in')) return true
    }
    return false
  }

  return {
    commonsense: cs,
    catalog: cat,
    grammar,
    lexicon,
    find,
    get: getFieldFromBatch,
    lookupCommonsense: (subject, rel = null) => cs.lookup(subject, rel),
    hasTerm: term => cs.hasTerm(term),
    comparativeOf,
    lookupComparativeAxis,
    inverseComparativeOf,
    isQuantitativeVerb,
    storyDeltaOfVerb,
    classifyValueSemantics,
    questionMatchesKbField,
    indefiniteArticleFor,
    withIndefiniteArticle,
    formatSubjectWithArticle: (term, opts = {}) => formatSubjectWithArticle(term, {cs, looksPluralFn: looksPlural, ...opts}),
    lookupUnit,
    parseNumberToken,
    parseClockTime,
    formatClockMinutes,
    parseQuantityPhrase,
    convertQuantity,
    humanizeQuantity,
    lemmatise: word => lemmatiseWord(word),
    singularOf: word => canonicalTerm(word, cs.terms, lemmatiseWord),
    close: () => cat.close?.()
  }
}
