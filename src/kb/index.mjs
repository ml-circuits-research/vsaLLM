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
  parseEntityDesignator,
  isEntityDesignator,
  unitDimensionOf,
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
  TIME_OF_DAY_TERMS,
  CORE_OCCUPATION_TERMS,
  CORE_PET_TERMS,
  CURRENCY_LEXICON,
  DEPARTURE_OR_SCHEDULE_VERBS,
  DURATION_CLAUSE_VERBS,
  RESIDENCE_OR_LOC_VERBS,
  PREFERENCE_CLAUSE_VERBS,
  HOBBY_CLAUSE_VERBS,
  LIVELIHOOD_AS_VERBS,
  PET_OWNERSHIP_VERBS,
  VEHICLE_CLAUSE_VERBS,
  CORE_VEHICLE_TERMS,
  PERSONAL_ATTRIBUTE_NOUNS,
  FRAMING_AND_RELATIONAL_SHELL_NOUNS,
  GENERIC_RULE_HEAD_NOUNS,
  SELF_OP_ARITHMETIC_CUES,
  isFramingOrShellNoun,
  KB_FIELD_LEXICAL_CUES,
  indefiniteArticleFor,
  withIndefiniteArticle,
  formatCategoryNounPhrase,
  formatSubjectWithArticle,
  lookupKinshipTerm,
  formatKinshipLabel,
  composeKinshipPair,
  inferKinshipClosure,
  lookupSpatialRelation,
  parseSpatialComplement,
  describeSpatialVector,
  inferSpatialClosure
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
  formatCategoryNounPhrase,
  formatSubjectWithArticle,
  lookupKinshipTerm,
  formatKinshipLabel,
  composeKinshipPair,
  inferKinshipClosure,
  lookupSpatialRelation,
  parseSpatialComplement,
  describeSpatialVector,
  inferSpatialClosure,
  parseNumberToken,
  parseClockTime,
  formatClockMinutes,
  parseEntityDesignator,
  isEntityDesignator,
  unitDimensionOf,
  parseQuantityPhrase,
  convertQuantity,
  humanizeNumber,
  humanizeQuantity,
  FRAMING_AND_RELATIONAL_SHELL_NOUNS,
  GENERIC_RULE_HEAD_NOUNS,
  SELF_OP_ARITHMETIC_CUES,
  isFramingOrShellNoun,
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
    'opposite',
    'antonym',
    'antonym_of',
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

    // Structured scalar quantity metadata when a single numeric/measured value is retrieved (never prose-scraped!)
    let quantity = null
    if (values.length === 1) {
      const pq = parseQuantityPhrase(values[0])
      if (pq !== null && Number.isFinite(pq.value)) {
        const intrinsicUnit =
          pq.unit ||
          (pq.countNoun ? canonicalTerm(pq.countNoun, cs.terms, lemmatiseWord) || pq.countNoun : '') ||
          (normField === 'kb.legs' ? 'leg' : normField === 'kb.population' ? 'person' : '')
        const intrinsicScale =
          pq.unit ? pq.scale : intrinsicUnit ? `count:${intrinsicUnit}` : 'scalar'
        quantity = {
          subject: queryTerm,
          amount: pq.value,
          unit: intrinsicUnit,
          scale: intrinsicScale,
          source: [...citations][0] || normField,
          citations: [...citations]
        }
      }
    }

    return {
      status: 'found',
      field: normField,
      subject: queryTerm,
      values,
      ...(quantity ? {quantity} : {}),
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
  const PET_ANIMAL_SUPERKINDS = new Set([
    'pet', 'domestic animal', 'dog', 'canine', 'hunting dog', 'working dog', 'toy dog', 'terrier',
    'cat', 'feline', 'domestic cat', 'parrot', 'rodent', 'rabbit', 'turtle', 'tortoise', 'goldfish'
  ])
  const HOBBY_ACTIVITY_SUPERKINDS = new Set([
    'sport', 'game', 'board game', 'card game', 'hobby', 'pastime', 'craft', 'handicraft',
    'dance', 'dancing', 'musical instrument', 'art', 'outdoor sport', 'water sport'
  ])
  const VEHICLE_SUPERKINDS = new Set([
    'car', 'automobile', 'motor vehicle', 'automotive vehicle', 'wheeled vehicle', 'truck', 'motorcycle'
  ])

  function singularUnitOfCountNoun(countNoun) {
    const clean = normalizeTerm(countNoun)
    if (!clean) return ''
    if (clean === 'people' || clean === 'persons') return 'person'
    if (clean === 'children') return 'child'
    if (clean === 'feet') return 'foot'
    if (clean === 'teeth') return 'tooth'
    if (clean === 'mice') return 'mouse'
    if (clean === 'geese') return 'goose'
    return canonicalTerm(clean, cs.terms, lemmatiseWord) || clean
  }

  // Classify a candidate told-fact value phrase into its semantic category & preferred session field
  // strictly via `knowledgeBase` (taxonomy, currencies, units, calendar, clock-time, and verb/marker context).
  function classifyValueSemantics(
    rawValue,
    {marker = '', verbLemma = '', trailingModifier = '', subjectHead = ''} = {}
  ) {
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
    const hasVerb = setOrArr =>
      Array.isArray(setOrArr)
        ? vForms.some(f => setOrArr.includes(f))
        : vForms.some(f => setOrArr.has(f))
    const modLow = String(trailingModifier ?? '').trim().toLowerCase()
    const sHeadLow = normalizeTerm(subjectHead)
    const attrFieldFromSubj = sHeadLow && Object.hasOwn(PERSONAL_ATTRIBUTE_NOUNS, sHeadLow)
      ? PERSONAL_ATTRIBUTE_NOUNS[sHeadLow]
      : null

    // 1. Clock time ("9:15", "14:20", "7:30 am", "quarter past 5 in the evening", "noon", or bare hour after "at" + departure verb)
    const clock = parseClockTime(stripped)
    if (clock) {
      return {
        category: 'time',
        field: 'time',
        unit: 'clock',
        compatibleFields: ['time', 'schedule'],
        normalizedValue: clock.spoken ? clock.rawSpoken : clock.formatted,
        clock
      }
    }
    if (mLow === 'at' && hasVerb(DEPARTURE_OR_SCHEDULE_VERBS)) {
      const bareH = parseNumberToken(low)
      if (bareH !== null && Number.isInteger(bareH) && bareH >= 1 && bareH <= 24) {
        return {
          category: 'time',
          field: 'time',
          unit: 'clock',
          compatibleFields: ['time', 'schedule'],
          normalizedValue: stripped
        }
      }
    }

    // 2. Weekday / calendar date ("Thursday", "Tuesday evenings", "on Wednesday", "March 14", "every Tuesday")
    const dayTok = low.replace(/^every\s+/, '')
    const parts = dayTok.split(/\s+/)
    const isWeekdayPlusTimeOfDay =
      parts.length === 2 && WEEKDAY_TERMS.has(parts[0]) && TIME_OF_DAY_TERMS.has(parts[1])
    if (
      WEEKDAY_TERMS.has(dayTok) ||
      isWeekdayPlusTimeOfDay ||
      isSubkindInCs(dayTok, new Set(['weekday', 'day of the week'])) ||
      (MONTH_TERMS.has(parts[0]) && (parts.length === 1 || /^\d{1,2}(?:st|nd|rd|th)?$/.test(parts[1]))) ||
      (/^\d{1,2}(?:st|nd|rd|th)?$/.test(parts[0]) && parts[1] && MONTH_TERMS.has(parts[1].replace(/^of\s+/, '')))
    ) {
      const normDayVal = isWeekdayPlusTimeOfDay
        ? stripped.split(/\s+/)[0].replace(/s$/i, '')
        : stripped
      return {
        category: 'day',
        field: 'day',
        unit: '',
        compatibleFields: ['day', 'schedule'],
        normalizedValue: normDayVal
      }
    }

    // 3. Age ("7 years old", "<N> years" + trailing modifier "old", or "turned <N>", or "age is <N>")
    const combinedForAge = modLow === 'old' && !/\bold\b/i.test(stripped) ? `${stripped} old` : stripped
    const qty = parseQuantityPhrase(combinedForAge)
    if (qty?.isAge || qty?.scale === 'age') {
      return {
        category: 'age',
        field: 'age',
        unit: qty.unit || 'year',
        compatibleFields: ['age'],
        normalizedValue: `${qty.value} ${Math.abs(qty.value) === 1 ? qty.unit : qty.plural} old`,
        quantity: qty
      }
    }
    if (hasVerb(['turn']) || attrFieldFromSubj === 'age') {
      const bareAge = parseNumberToken(low)
      if (bareAge !== null && Number.isInteger(bareAge) && bareAge >= 1 && bareAge <= 125) {
        return {
          category: 'age',
          field: 'age',
          unit: 'year',
          compatibleFields: ['age'],
          normalizedValue: String(bareAge),
          quantity: {value: bareAge, unit: 'year', plural: 'years', scale: 'age', canonicalValue: bareAge, baseUnit: 'year', isAge: true, raw: stripped}
        }
      }
    }

    // 4. Money / currency ("12 euros", "$20", "850 euros a month", or bare currency word)
    if (qty?.scale === 'money') {
      return {
        category: 'money',
        field: 'money',
        unit: qty.unit || '',
        compatibleFields: ['money', 'quantity'],
        normalizedValue: stripped,
        quantity: qty
      }
    }
    const lastTok = parts.at(-1)
    const isAmbiguousPound = lastTok === 'pound' || lastTok === 'pounds'
    if (
      qty &&
      !isAmbiguousPound &&
      (Object.hasOwn(CURRENCY_LEXICON, lastTok) || cs.lookupCurrency?.(lastTok, 'direction.in'))
    ) {
      const curUnit = CURRENCY_LEXICON[lastTok] || lastTok.replace(/s$/, '')
      const moneyQty = {...qty, unit: curUnit, plural: curUnit + 's', scale: 'money', baseUnit: curUnit, canonicalValue: qty.value}
      return {
        category: 'money',
        field: 'money',
        unit: curUnit,
        compatibleFields: ['money', 'quantity'],
        normalizedValue: stripped,
        quantity: moneyQty
      }
    }
    if (
      qty &&
      isAmbiguousPound &&
      (hasVerb(['spend', 'cost', 'pay', 'earn', 'save', 'buy', 'sell', 'owe', 'borrow', 'charge']) ||
        ['money', 'price', 'cost', 'budget', 'rent', 'fee', 'salary'].includes(attrFieldFromSubj ?? ''))
    ) {
      const moneyQty = {...qty, unit: 'pound', plural: 'pounds', scale: 'money', baseUnit: 'gbp', canonicalValue: qty.value}
      return {
        category: 'money',
        field: 'money',
        unit: 'pound',
        compatibleFields: ['money', 'quantity'],
        normalizedValue: stripped,
        quantity: moneyQty
      }
    }

    // 5. Duration ("40 minutes", "1 hour 15 minutes", "two nights")
    if (qty?.scale === 'duration') {
      const field = hasVerb(['stay']) || qty.unit === 'night' ? 'stay' : 'duration'
      return {
        category: 'duration',
        field,
        unit: qty.unit || '',
        compatibleFields: ['duration', 'stay'],
        normalizedValue: stripped,
        quantity: qty
      }
    }

    // 6. Other physical measure or discrete quantity ("14 km", "3.5 kg", "4 liters", "5 pears", "12 people", "3 dog")
    if (qty && (qty.unit || qty.countNoun)) {
      const unitOut = qty.unit || singularUnitOfCountNoun(qty.countNoun)
      // Counted domestic/pet animals ("I have 3 dog", "two cats") denote the `pet` semantic slot with `unit: unitOut`!
      if (
        !qty.unit &&
        unitOut &&
        (CORE_PET_TERMS.has(unitOut) || isSubkindInCs(unitOut, PET_ANIMAL_SUPERKINDS))
      ) {
        return {
          category: 'pet',
          field: 'pet',
          unit: unitOut,
          compatibleFields: ['pet', 'quantity'],
          normalizedValue: stripped,
          quantity: qty
        }
      }
      return {
        category: 'quantity',
        field: 'quantity',
        unit: unitOut,
        compatibleFields: ['quantity'],
        normalizedValue: stripped,
        quantity: qty
      }
    }

    // 7. Occupation / work ("baker", "an architect", "civil engineer", "works as a <NP>", "earns his living as a <NP>")
    const headWord = parts.at(-1) || low
    if (
      attrFieldFromSubj === 'work' ||
      (mLow === 'as' && hasVerb(LIVELIHOOD_AS_VERBS)) ||
      CORE_OCCUPATION_TERMS.has(low) ||
      CORE_OCCUPATION_TERMS.has(headWord) ||
      isSubkindInCs(low, OCCUPATION_SUPERKINDS) ||
      (parts.length <= 3 && isSubkindInCs(headWord, OCCUPATION_SUPERKINDS))
    ) {
      return {category: 'work', field: 'work', unit: '', compatibleFields: ['work'], normalizedValue: stripped}
    }

    // 8. Pet ("beagle", "golden retriever", "We have a puppy", "My dog is a beagle")
    if (
      attrFieldFromSubj === 'pet' ||
      (!mLow &&
        (hasVerb(['be']) || !rawVLow) &&
        ['dog', 'cat', 'puppy', 'kitten', 'parrot', 'rabbit', 'hamster', 'turtle', 'tortoise'].includes(sHeadLow)) ||
      ((hasVerb(PET_OWNERSHIP_VERBS) || hasVerb(['be'])) &&
        !mLow &&
        (CORE_PET_TERMS.has(low) ||
          CORE_PET_TERMS.has(headWord) ||
          isSubkindInCs(low, PET_ANIMAL_SUPERKINDS) ||
          (parts.length <= 3 && isSubkindInCs(headWord, PET_ANIMAL_SUPERKINDS))))
    ) {
      return {category: 'pet', field: 'pet', unit: '', compatibleFields: ['pet'], normalizedValue: stripped}
    }

    // 8b. Vehicle ("I drive a mercedes", "My car is a Volvo")
    if (
      (!mLow && (hasVerb(['be']) || !rawVLow) && (sHeadLow === 'car' || sHeadLow === 'vehicle')) ||
      (!mLow &&
        (hasVerb(VEHICLE_CLAUSE_VERBS) ||
          ((hasVerb(['have', 'own', 'buy', 'be']) || !rawVLow) &&
            (CORE_VEHICLE_TERMS.has(low) ||
              CORE_VEHICLE_TERMS.has(headWord) ||
              isSubkindInCs(low, VEHICLE_SUPERKINDS)))))
    ) {
      return {category: 'vehicle', field: 'vehicle', unit: '', compatibleFields: ['vehicle'], normalizedValue: stripped}
    }

    // 9. Place / location ("Ghent", "Turku", "level B2", "floor 3", "platform 4", "room 204")
    if (
      attrFieldFromSubj === 'city' ||
      attrFieldFromSubj === 'location' ||
      /^(?:level|floor|platform|gate|room|bay|deck|zone|terminal|aisle|hall|ward|track)\s+[a-z0-9-]+$/i.test(stripped) ||
      cs.capitalCityOf?.(low) ||
      cs.capitalCountryOf?.(low) ||
      isSubkindInCs(low, PLACE_SUPERKINDS) ||
      ((mLow === 'in' || mLow === 'at' || mLow === 'from' || hasVerb(RESIDENCE_OR_LOC_VERBS)) &&
        /^[A-Z][\p{L}'-]+(?:\s+[A-Z][\p{L}'-]+)*$/u.test(stripped) &&
        !WEEKDAY_TERMS.has(low) &&
        !MONTH_TERMS.has(low))
    ) {
      const field = hasVerb(['live', 'reside', 'study', 'base']) || attrFieldFromSubj === 'city' ? 'city' : 'location'
      return {category: 'place', field, unit: '', compatibleFields: ['place', 'location', 'city'], normalizedValue: stripped}
    }

    // 10. Preference / likes ("I prefer green tea", "My favorite drink is espresso", "I love jazz")
    if (attrFieldFromSubj === 'preference' || (!mLow && hasVerb(PREFERENCE_CLAUSE_VERBS))) {
      return {
        category: 'preference',
        field: 'preference',
        unit: '',
        compatibleFields: ['preference', 'likes'],
        normalizedValue: stripped
      }
    }

    // 11. Hobby ("My hobby is cycling", "enjoys beekeeping", "plays water polo")
    if (
      attrFieldFromSubj === 'hobby' ||
      (!mLow &&
        (hasVerb(HOBBY_CLAUSE_VERBS) ||
          (isSubkindInCs(low, HOBBY_ACTIVITY_SUPERKINDS) && hasVerb(['do', 'keep', 'play', 'practice']))))
    ) {
      return {
        category: 'hobby',
        field: 'hobby',
        unit: '',
        compatibleFields: ['hobby', 'likes'],
        normalizedValue: stripped
      }
    }

    // 12. Personal name ("My name is Kofi", "Call me Nora")
    if (attrFieldFromSubj === 'name' || (hasVerb(['call', 'name']) && /^[A-Z][\p{L}'-]+(?:\s+[A-Z][\p{L}'-]+)?$/u.test(stripped))) {
      return {category: 'name', field: 'name', unit: '', compatibleFields: ['name'], normalizedValue: stripped}
    }

    // 13. Goal / feeling from explicit attribute head
    if (attrFieldFromSubj === 'goal') {
      return {category: 'goal', field: 'goal', unit: '', compatibleFields: ['goal'], normalizedValue: stripped}
    }
    if (attrFieldFromSubj === 'feeling') {
      return {category: 'feeling', field: 'feeling', unit: '', compatibleFields: ['feeling'], normalizedValue: stripped}
    }

    return {category: 'other', field: null, unit: '', compatibleFields: [], normalizedValue: stripped}
  }

  // Lexical Relation Helpers (`WordNet 3.1` in `knowledge.language` + `ConceptNet` in `commonsense` + `COMPARATIVE_AXIS_DEFS`)
  async function lookupWordNetSenses(rawTerm) {
    const clean = normalizeTerm(rawTerm)
    if (!clean) return []
    const forms = termForms(clean, lemmatiseWord)
    const res = await find(clean, 'knowledge.language')
    if (res?.status !== 'found' || !Array.isArray(res.records)) return []
    const formSet = new Set(forms)
    return res.records
      .filter(r => r.type === 'k.words.sense' && r.fields && formSet.has(normalizeTerm(r.fields.word)))
      .sort((a, b) => Number(a.fields.n ?? 99) - Number(b.fields.n ?? 99))
  }

  async function antonymsOf(rawTerm) {
    const clean = normalizeTerm(rawTerm)
    if (!clean) return {term: '', antonyms: [], sources: []}
    const out = []
    const sources = new Set()
    const add = (w, src) => {
      const nw = normalizeTerm(w)
      if (nw && nw !== clean && !out.includes(nw)) {
        out.push(nw)
        if (src) sources.add(src)
      }
    }
    const senses = await lookupWordNetSenses(clean)
    for (const s of senses) {
      const opp = s.fields?.opposite
      if (Array.isArray(opp)) for (const x of opp) add(x, s.source || 'wordnet 3.1')
      else if (opp) add(opp, s.source || 'wordnet 3.1')
    }
    for (const a of cs.antonymsOf(clean)) add(a, 'commonsense')
    const invComp = inverseComparativeOf(clean)
    if (invComp) add(invComp, 'lexicon.comparatives')
    return {term: clean, antonyms: out, sources: [...sources]}
  }

  async function hypernymPathsOf(rawTerm) {
    const clean = normalizeTerm(rawTerm)
    if (!clean) return []
    const paths = []
    const senses = await lookupWordNetSenses(clean)
    for (const s of senses) {
      if (s.fields?.pos && s.fields.pos !== 'noun') continue
      const direct = Array.isArray(s.fields?.is_a) ? s.fields.is_a : s.fields?.is_a ? [s.fields.is_a] : []
      const chain = Array.isArray(s.fields?.kind_of) ? s.fields.kind_of : s.fields?.kind_of ? [s.fields.kind_of] : []
      const merged = []
      for (const h of [...direct, ...chain]) {
        const nh = normalizeTerm(h)
        if (nh && !merged.includes(nh)) merged.push(nh)
      }
      if (merged.length) {
        paths.push({
          senseRank: Number(s.fields?.n ?? 1) || 1,
          supersense: s.fields?.supersense || '',
          hypernyms: merged, // leaf-nearest first, root ('entity') last
          source: s.source || 'wordnet 3.1'
        })
      }
    }
    // Fallback to ConceptNet `commonsense` single-branch `is_a` paths ONLY when WordNet 3.1 has no noun senses
    if (!paths.length) {
      const csStart = canonicalTerm(clean, cs.terms, lemmatiseWord)
      if (csStart && cs.bySubject?.has(csStart)) {
        for (const e1 of (cs.bySubject.get(csStart) ?? []).filter(e => e.rel === 'is_a' && e.polarity > 0).slice(0, 4)) {
          const branch = [normalizeTerm(e1.object)]
          let cur = branch[0]
          for (let d = 1; d < 4; d++) {
            const nextEdge = (cs.bySubject.get(cur) ?? []).find(
              e => e.rel === 'is_a' && e.polarity > 0 && !branch.includes(normalizeTerm(e.object))
            )
            if (!nextEdge) break
            cur = normalizeTerm(nextEdge.object)
            branch.push(cur)
          }
          paths.push({
            senseRank: paths.length + 1,
            supersense: '',
            hypernyms: [...branch, 'entity'],
            source: 'commonsense'
          })
        }
      }
    }
    return paths
  }

  // Specificity of hypernym `h` along a leaf->root path `hypernyms` (root `'entity'` has specificity 0; deeper nodes have larger specificity).
  function hypernymSpecificity(hypernyms, h) {
    const idx = hypernyms.indexOf(h)
    if (idx < 0) return -1
    return hypernyms.length - 1 - idx
  }

  const GENERIC_UPPER_HYPERNYMS = new Set([
    'entity', 'physical entity', 'abstraction', 'object', 'whole', 'thing', 'matter', 'unit', 'part'
  ])

  async function commonHypernymOf(terms) {
    const cleanTerms = (terms ?? []).map(normalizeTerm).filter(Boolean)
    if (cleanTerms.length < 2) return null
    const allPaths = await Promise.all(cleanTerms.map(hypernymPathsOf))
    if (allPaths.some(p => p.length === 0)) return null

    const candidateHypernyms = new Set(allPaths[0].flatMap(p => p.hypernyms))
    let best = null
    for (const h of candidateHypernyms) {
      let minSpec = Infinity
      let rankPenalty = 0
      let ok = true
      const sources = new Set()
      for (const pathsOfWord of allPaths) {
        let bestForWord = null
        for (const p of pathsOfWord) {
          const sp = hypernymSpecificity(p.hypernyms, h)
          if (sp >= 0) {
            const sc = sp - 0.2 * (p.senseRank - 1)
            if (!bestForWord || sc > bestForWord.sc) {
              bestForWord = {sp, sc, rank: p.senseRank, source: p.source}
            }
          }
        }
        if (!bestForWord) {
          ok = false
          break
        }
        minSpec = Math.min(minSpec, bestForWord.sp)
        rankPenalty += 0.15 * (bestForWord.rank - 1)
        sources.add(bestForWord.source)
      }
      if (!ok) continue
      const genericPenalty = GENERIC_UPPER_HYPERNYMS.has(h) ? 3.5 : 0
      const score = minSpec - rankPenalty - genericPenalty
      if (!best || score > best.score) {
        best = {hypernym: h, specificity: minSpec, score, sources: [...sources]}
      }
    }
    return best
  }

  // Odd-one-out across 3..6 words (especially 4 words: 3 sharing a closer hypernym vs 1 outlier!).
  async function findOddOneOut(rawTerms) {
    const displayTerms = (rawTerms ?? []).map(t => String(t ?? '').trim()).filter(Boolean)
    if (displayTerms.length < 3) return null
    const pathsPerWord = await Promise.all(displayTerms.map(hypernymPathsOf))
    if (pathsPerWord.filter(p => p.length > 0).length < displayTerms.length - 1) return null

    let bestChoice = null
    for (let outIdx = 0; outIdx < displayTerms.length; outIdx++) {
      const groupIndices = displayTerms.map((_, i) => i).filter(i => i !== outIdx)
      const groupTerms = groupIndices.map(i => displayTerms[i])
      const common = await commonHypernymOf(groupTerms)
      if (!common || GENERIC_UPPER_HYPERNYMS.has(common.hypernym)) continue

      // Check whether the candidate outlier's primary sense ALSO belongs to `common.hypernym`
      const outlierPaths = pathsPerWord[outIdx]
      const outlierPrimaryHasH = outlierPaths
        .filter(p => p.senseRank === 1)
        .some(p => p.hypernyms.includes(common.hypernym))
      if (outlierPrimaryHasH) continue
      const outlierAnySenseHasH = outlierPaths.some(p => p.hypernyms.includes(common.hypernym))
      const effectiveScore = common.score - (outlierAnySenseHasH ? 2.0 : 0)

      const outlierPrimaryCategory =
        outlierPaths[0]?.hypernyms.find(h => !GENERIC_UPPER_HYPERNYMS.has(h) && h !== common.hypernym) || ''

      if (!bestChoice || effectiveScore > bestChoice.score) {
        const outlier = displayTerms[outIdx]
        bestChoice = {
          outlier,
          outlierIndex: outIdx,
          group: groupTerms,
          sharedHypernym: common.hypernym,
          outlierHypernym: outlierPrimaryCategory,
          specificity: common.specificity,
          score: effectiveScore,
          sources: common.sources,
          explanation: outlierPrimaryCategory
            ? `${outlier} is the odd one out — ${groupTerms.join(', ')} are ${common.hypernym}s, whereas ${outlier} is ${formatCategoryNounPhrase(outlierPrimaryCategory, {cs, looksPluralFn: looksPlural})}.`
            : `${outlier} is the odd one out — ${groupTerms.join(', ')} share the category ${common.hypernym}.`
        }
      }
    }
    return bestChoice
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
    antonymsOf,
    hypernymPathsOf,
    commonHypernymOf,
    findOddOneOut,
    lookupKinshipTerm,
    formatKinshipLabel,
    inferKinshipClosure,
    lookupSpatialRelation,
    parseSpatialComplement,
    inferSpatialClosure,
    indefiniteArticleFor,
    withIndefiniteArticle,
    formatCategoryNounPhrase: (term, opts = {}) => formatCategoryNounPhrase(term, {cs, looksPluralFn: looksPlural, ...opts}),
    formatSubjectWithArticle: (term, opts = {}) => formatSubjectWithArticle(term, {cs, looksPluralFn: looksPlural, ...opts}),
    lookupUnit,
    parseNumberToken,
    parseClockTime,
    formatClockMinutes,
    parseEntityDesignator,
    isEntityDesignator,
    unitDimensionOf,
    isFramingOrShellNoun,
    parseQuantityPhrase,
    convertQuantity,
    humanizeQuantity,
    lemmatise: word => lemmatiseWord(word),
    singularOf: word => canonicalTerm(word, cs.terms, lemmatiseWord),
    close: () => cat.close?.()
  }
}
