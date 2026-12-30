// Tool Family 1: Unified Session Facts & Syntactic Clause Parameter Resolution (`src/tools/session-facts.mjs`).
// Remembers explicit conversation-local facts (visitor, assistant, third parties, events, quantities/stays),
// unifies `sessionState.facts` with world-scope `sessionState.reasonState` premises (Opus §3.2),
// resolves `(owner, aliases, field, value)` from `soplang-nlu` syntactic clauses & `knowledgeBase` (Opus §3.1),
// assigns stable unique `offerId`s to pending offers mapped to temporary `@wm.offer*` wires (Astra §2),
// and recalls facts by either canonical name or relational alias ("my cousin Ilario" <-> "cousin").
// ZERO personality trait estimation, ZERO profiling scores, ZERO public KB mutation!

import {
  parseQuantityPhrase,
  parseClockTime,
  humanizeQuantity,
  humanizeNumber,
  parseNumberToken,
  lookupUnit
} from '../kb/units.mjs'
import {storyDeltaOfVerb, withIndefiniteArticle} from '../kb/lexicon.mjs'
import {
  ALL_POSSESSIVES,
  ARTICLES,
  LEADING_ART,
  PREPOSITIONS,
  FIRST_PERSON,
  ANAPHOR_WORDS,
  CLOSED_CLASS_WORDS
} from '../kb/grammar.mjs'
import {extractReadingClauses, parseSubjectOwnerAndAliases} from '../cognitive/reading.mjs'

const strip = (v, prefix) => {
  const s = String(v ?? '')
  return s.startsWith(prefix) ? s.slice(prefix.length) : s
}
const lower = s => String(s ?? '').trim().toLowerCase()

export function cleanRoleKey(raw) {
  let s = String(raw ?? '')
    .normalize('NFKC')
    .trim()
    .replace(/(?:'s|’s)$/u, '')
    .replace(/^[.,;:!?()[\]{}"'“”‘’]+|[.,;:!?()[\]{}"'“”‘’]+$/g, '')
    .trim()
  if (!s) return ''
  const toks = s.split(/\s+/).filter(Boolean)
  while (
    toks.length > 1 &&
    (ALL_POSSESSIVES.has(toks[0].toLowerCase()) ||
      ARTICLES.has(toks[0].toLowerCase()) ||
      LEADING_ART.has(toks[0].toLowerCase()))
  ) {
    toks.shift()
  }
  return toks.join(' ').toLowerCase()
}

const FIELD_TO_CATEGORY = Object.freeze({
  day: 'day',
  time: 'time',
  schedule: 'schedule',
  place: 'place',
  location: 'place',
  city: 'place',
  duration: 'duration',
  stay: 'duration',
  work: 'work',
  age: 'age',
  money: 'money',
  quantity: 'quantity',
  name: 'name',
  hobby: 'hobby',
  likes: 'likes',
  feeling: 'feeling',
  goal: 'goal',
  happiness: 'happiness',
  preference: 'preference',
  event: 'event'
})

const COMPATIBLE_RECALL_FIELDS = Object.freeze({
  day: new Set(['day', 'schedule']),
  time: new Set(['time', 'schedule']),
  schedule: new Set(['schedule', 'day', 'time']),
  place: new Set(['place', 'location', 'city']),
  location: new Set(['location', 'place', 'city']),
  city: new Set(['city', 'place', 'location']),
  duration: new Set(['duration', 'stay']),
  stay: new Set(['stay', 'duration']),
  work: new Set(['work']),
  age: new Set(['age']),
  money: new Set(['money', 'quantity']),
  quantity: new Set(['quantity', 'money'])
})

export function areFieldsCompatibleForRecall(askedField, storedField, storedCategory = '') {
  const a = lower(askedField)
  const b = lower(storedField)
  if (!a || !b) return a === b
  if (a === b) return true
  if (a === 'day' && storedCategory === 'time') return false
  if (a === 'time' && storedCategory === 'day') return false
  const allowed = COMPATIBLE_RECALL_FIELDS[a]
  return Boolean(allowed?.has(b))
}

export function semanticSlotGroup(field, semanticCategory = '') {
  const cat = lower(semanticCategory)
  if (cat && cat !== 'other' && cat !== 'unknown') {
    if (cat === 'day') return 'day'
    if (cat === 'time') return 'time'
    if (cat === 'place') return 'place'
    if (cat === 'duration') return lower(field) === 'stay' ? 'stay' : 'duration'
    if (cat === 'work') return 'work'
    if (cat === 'age') return 'age'
    if (cat === 'money') return 'money'
    if (cat === 'quantity') return 'quantity'
  }
  const f = lower(field)
  if (f === 'place' || f === 'location' || f === 'city') return 'place'
  return f
}

function parsePlausibleAge(raw) {
  const clean = String(raw ?? '').trim()
  if (!clean) return null
  const n = parseNumberToken(clean)
  if (n !== null && Number.isInteger(n) && n >= 1 && n <= 130) return n
  const qty = parseQuantityPhrase(clean)
  if (qty && (qty.isAge || qty.unit === 'year' || qty.unit === 'month') && qty.value >= 1 && qty.value <= 130) {
    return qty.value
  }
  return null
}

function isPureNumber(raw) {
  return parseNumberToken(raw) !== null
}

// Detect leftover non-nominal role spans ("The bus leaves at", "km after", "12")
export function isInvalidRoleSpan(rawRole, clause = null) {
  const s = String(rawRole ?? '').trim()
  if (!s) return false
  if (isPureNumber(s)) return true
  if (parseClockTime(s)) return true
  const toks = s
    .toLowerCase()
    .replace(/[.,;:!?]+$/g, '')
    .split(/\s+/)
    .filter(Boolean)
  if (!toks.length) return true
  // Pure closed-class function-word span ("My", "Our", "The", "it", "this") can never be a named role handle
  if (toks.every(t => CLOSED_CLASS_WORDS.has(t))) return true
  // Ends or starts with a preposition ("leaves at", "km after", "on Thursday")
  if (PREPOSITIONS.has(toks.at(-1)) || PREPOSITIONS.has(toks[0])) return true
  // Single unit word or starts with a unit word ("km", "km after", "euros", "minutes")
  if (toks.length === 1 && lookupUnit(toks[0])) return true
  if (toks.length >= 2 && lookupUnit(toks[0]) && PREPOSITIONS.has(toks[1])) return true
  // Contains the clause's finite verb ("The bus leaves", "Marek works")
  if (clause?.verbText) {
    const vToks = clause.verbText.toLowerCase().split(/\s+/).filter(Boolean)
    if (vToks.some(vt => !['is', 'are', 'was', 'were'].includes(vt) && toks.includes(vt))) {
      return true
    }
  }
  return false
}

export function factSlotKey(subject, field, role = '', semanticCategory = '') {
  const rKey = cleanRoleKey(role)
  const fGroup = semanticCategory ? semanticSlotGroup(field, semanticCategory) : lower(field)
  // Keep story-loss sub-items ("spent 5 on lunch") distinct from initial stock ("had 12 euros") via role!
  return `${lower(subject)}|${fGroup}|${rKey}`
}

export function entityMatchesRole(entry, queryRole) {
  const q = cleanRoleKey(queryRole)
  if (!q) return !cleanRoleKey(entry?.role)
  const primary = cleanRoleKey(entry?.role)
  if (primary && primary === q) return true
  for (const al of entry?.aliases ?? []) {
    if (cleanRoleKey(al) === q) return true
  }
  return false
}

// Active confirmed facts in `sessionState.facts`, deduplicated across alias updates so one person/event
// ("my cousin Ilario") has ONE canonical active slot per semantic category!
export function activeSessionFacts(sessionState) {
  const list = []
  for (const entry of sessionState?.facts ?? []) {
    if (!entry || entry.retracted) continue
    const eGroup = semanticSlotGroup(entry.field, entry.semanticCategory)
    const existingIdx = list.findIndex(prev => {
      if (lower(prev.subject) !== lower(entry.subject)) return false
      const pGroup = semanticSlotGroup(prev.field, prev.semanticCategory)
      if (pGroup !== eGroup && lower(prev.field) !== lower(entry.field)) return false
      if (!entry.role && !prev.role) return true
      if (!entry.role || !prev.role) return false
      return (
        entityMatchesRole(prev, entry.role) ||
        entityMatchesRole(entry, prev.role) ||
        (entry.aliases ?? []).some(a => entityMatchesRole(prev, a))
      )
    })
    if (existingIdx >= 0) {
      const prev = list[existingIdx]
      const mergedRole =
        prev.role && /^[A-Z]/.test(prev.role) && entry.role && /^[a-z]/.test(entry.role)
          ? prev.role
          : entry.role || prev.role
      const mergedAliases = [
        ...new Set(
          [...(prev.aliases ?? []), ...(entry.aliases ?? []), prev.role, entry.role]
            .map(a => String(a ?? '').trim())
            .filter(a => a && cleanRoleKey(a) !== cleanRoleKey(mergedRole))
        )
      ]
      list[existingIdx] = {
        ...entry,
        role: mergedRole,
        ...(mergedAliases.length ? {aliases: mergedAliases} : {})
      }
    } else {
      list.push(entry)
    }
  }
  const map = new Map()
  for (const entry of list) {
    map.set(factSlotKey(entry.subject, entry.field, entry.role), entry)
  }
  return map
}

// Convert world-scope positive universal `reasonState.premises` into virtual told-fact records
// so `session-recall`, `retrieveFromSession`, and implicit/explicit corrections read ONE unified store!
export function unifiedActiveFacts(sessionState, kb = null) {
  const baseMap = activeSessionFacts(sessionState)
  const items = [...baseMap.values()]
  const premises = sessionState?.reasonState?.premises ?? []

  for (const p of premises) {
    if (!p || p.retracted) continue
    if ((p.scope?.mode ?? 'world') !== 'world') continue
    if (p.polarity <= 0) continue
    if ((p.weightLabel ?? 'all') !== 'all' || p.isDefault) continue

    const rawSubj = String(p.rawSubject || p.subject || '').trim()
    const rawObj = String(p.rawObject || p.object || '').trim()
    if (!rawSubj || !rawObj) continue
    // Skip generic universal taxonomic rules ("All terriers are dogs", plural bare class subjects)
    if (/^(?:all|every|each|any|no|some|most)\s+/i.test(rawSubj)) continue
    if (p.rel === 'is_a' && /^[a-z]+s$/i.test(rawSubj) && !/^(?:my|our|the|this|that)\b/i.test(rawSubj)) continue

    let field = null
    let semanticCategory = ''
    const sem = kb?.classifyValueSemantics ? kb.classifyValueSemantics(rawObj) : null

    if (p.rel === 'at_loc' || p.rel === 'moves_to' || p.rel === 'holds_at') {
      if (sem?.category === 'day') {
        field = 'day'
        semanticCategory = 'day'
      } else if (sem?.category === 'time') {
        field = 'time'
        semanticCategory = 'time'
      } else {
        field = 'location'
        semanticCategory = 'place'
      }
    } else if (p.rel === 'is_a') {
      if (sem?.category === 'work') {
        field = 'work'
        semanticCategory = 'work'
      }
    } else if (p.rel === 'has_prop') {
      if (sem?.category === 'age') {
        field = 'age'
        semanticCategory = 'age'
      }
    }
    if (!field) continue

    const cleanedOwner = rawSubj.replace(/^(?:my|our|the|a|an)\s+/i, '').trim()
    const isSelf = FIRST_PERSON.has(cleanedOwner.toLowerCase()) || cleanedOwner.toLowerCase() === 'visitor'
    const role = isSelf ? '' : cleanedOwner
    const alreadyCovered = items.some(
      ex =>
        entityMatchesRole(ex, role) &&
        areFieldsCompatibleForRecall(field, ex.field, ex.semanticCategory)
    )
    if (alreadyCovered) continue

    items.push({
      id: `uf.${p.id}`,
      fromPremiseId: p.id,
      subject: 'user',
      field,
      semanticCategory,
      role,
      aliases: [],
      value: sem?.normalizedValue || rawObj.replace(/^(?:a|an|the)\s+/i, '').trim(),
      turn: p.turn ?? 0,
      origin: 'told'
    })
  }
  return items
}

// Project active `sessionState.facts` into symbolic `reasonState`-compatible premises (including alias `same_as` links)
// so `reason-query` and `workingMemory` Deduction read ONE unified store!
export function projectFactsAsPremises(sessionState) {
  const facts = [...activeSessionFacts(sessionState).values()]
  const projected = []
  let seq = 1

  for (const f of facts) {
    const subjRaw = f.role || (f.subject === 'assistant' ? 'assistant' : 'visitor')
    const subjNorm = cleanRoleKey(subjRaw) || lower(subjRaw)
    const valRaw = String(f.value ?? '').trim()
    const valNorm = lower(valRaw.replace(/^(?:a|an|the)\s+/i, ''))
    if (!subjNorm || !valNorm) continue

    const fGroup = semanticSlotGroup(f.field, f.semanticCategory)
    let rel = null
    if (fGroup === 'place' || ['location', 'place', 'city'].includes(f.field)) rel = 'at_loc'
    else if (fGroup === 'work' || f.field === 'work') rel = 'is_a'
    else if (fGroup === 'day' || fGroup === 'time' || f.field === 'schedule') rel = 'holds_at'
    else if (fGroup === 'age' || f.field === 'feeling') rel = 'has_prop'

    if (rel) {
      projected.push({
        id: `pf.${seq++}`,
        fromFactId: f.id,
        rel,
        modality: 'pos',
        polarity: 1,
        weight: 1.0,
        weightLabel: 'all',
        subject: subjNorm,
        rawSubject: subjRaw,
        object: valNorm,
        rawObject: valRaw,
        scope: {mode: 'world', agent: null, anchor: null},
        isDefault: false,
        origin: 'session',
        source: 'session.facts',
        turn: f.turn ?? 0,
        order: (f.turn ?? 0) * 100 + seq
      })
      for (const al of f.aliases ?? []) {
        const alNorm = cleanRoleKey(al)
        if (!alNorm || alNorm === subjNorm) continue
        projected.push({
          id: `pf.${seq++}`,
          fromFactId: f.id,
          rel,
          modality: 'pos',
          polarity: 1,
          weight: 1.0,
          weightLabel: 'all',
          subject: alNorm,
          rawSubject: al,
          object: valNorm,
          rawObject: valRaw,
          scope: {mode: 'world', agent: null, anchor: null},
          isDefault: false,
          origin: 'session',
          source: 'session.facts',
          turn: f.turn ?? 0,
          order: (f.turn ?? 0) * 100 + seq
        })
      }
    }
  }
  return projected
}

// Find the clause in `reading` corresponding to the current `session-remember` step
function selectClauseForRememberStep(clauses, {rawValue, rawRole, sessionState, turnIndex}) {
  if (!clauses.length) return null
  if (clauses.length === 1) return clauses[0]

  const vLow = lower(rawValue)
  const rLow = lower(rawRole)
  const committedThisTurn = (sessionState?.facts ?? []).filter(f => f && !f.retracted && f.turn === turnIndex)

  const clauseAlreadyCommitted = cl => {
    const compTexts = cl.complements.map(c => lower(c.expandedText || c.text))
    return committedThisTurn.some(f => {
      const fv = lower(f.value)
      return compTexts.some(ct => ct === fv || ct.includes(fv) || fv.includes(ct))
    })
  }

  // 1. Prefer an uncommitted clause whose complement matches `rawValue`
  if (vLow) {
    const exactUncommitted = clauses.find(
      cl =>
        !clauseAlreadyCommitted(cl) &&
        cl.complements.some(c => lower(c.text) === vLow || lower(c.expandedText) === vLow || lower(c.text).includes(vLow))
    )
    if (exactUncommitted) return exactUncommitted
  }
  // 2. Match uncommitted clause by `rawRole`
  if (rLow) {
    const byRole = clauses.find(
      cl =>
        !clauseAlreadyCommitted(cl) &&
        (lower(cl.subjectNP?.rawText ?? '').includes(rLow) ||
          cl.complements.some(c => lower(c.text).includes(rLow)))
    )
    if (byRole) return byRole
  }
  // 3. First uncommitted clause in multi-clause coordination ("I had 12 euros and spent 5 on lunch")
  const firstUncommitted = clauses.find(cl => !clauseAlreadyCommitted(cl))
  if (firstUncommitted) return firstUncommitted

  // 4. Fallback to value overlap
  if (vLow) {
    const anyVal = clauses.find(cl =>
      cl.complements.some(c => lower(c.text).includes(vLow) || vLow.includes(lower(c.text)))
    )
    if (anyVal) return anyVal
  }
  return clauses[0]
}

// Extract inherited currency/unit from an earlier coordinated clause ("I had 12 euros and spent 5 on lunch" -> "euros")
function findInheritedUnitInClauses(clauses, targetClause, kb) {
  for (const cl of clauses) {
    if (cl === targetClause) break
    for (const comp of cl.complements) {
      const sem = kb?.classifyValueSemantics
        ? kb.classifyValueSemantics(comp.text, {marker: comp.marker, verbLemma: cl.verbLemma})
        : null
      if (sem?.quantity?.unit) {
        return {unit: sem.quantity.unit, plural: sem.quantity.plural || sem.quantity.unit + 's', scale: sem.quantity.scale}
      }
      const q = parseQuantityPhrase(comp.text)
      if (q?.unit) return {unit: q.unit, plural: q.plural || q.unit + 's', scale: q.scale}
      if (q?.countNoun) return {countNoun: q.countNoun, scale: 'amount'}
    }
  }
  return null
}

// Resolve `(subject, owner/role, aliases, field, semanticCategory, value, deltaInfo, targetMatch, resolutions)`
// using `soplang-nlu` syntactic clause + `knowledgeBase` + unified `sessionState` within Review 79 & 81 rules!
function resolveSyntacticToldFact({
  subjectHint,
  fieldHint,
  rawValue,
  rawRole,
  explicitUnit,
  reading,
  kb,
  sessionState,
  turnIndex
}) {
  const resolutions = []
  const clauses = extractReadingClauses(reading)
  const unifiedFacts = unifiedActiveFacts(sessionState, kb)

  if (!clauses.length) {
    const sem = kb?.classifyValueSemantics ? kb.classifyValueSemantics(rawValue) : null
    return {
      subject: subjectHint,
      field: fieldHint,
      semanticCategory: sem?.category && sem.category !== 'other' ? sem.category : FIELD_TO_CATEGORY[fieldHint] || '',
      role: rawRole,
      aliases: [],
      value: rawValue,
      explicitUnit,
      deltaInfo: null,
      matchedExisting: null,
      resolutions
    }
  }

  const clause = selectClauseForRememberStep(clauses, {rawValue, rawRole, sessionState, turnIndex})
  const subjInfo = parseSubjectOwnerAndAliases(clause.subjectNP)
  const deltaVerb = storyDeltaOfVerb(clause.verbLemma)

  // --- Step A: Resolve `value` from syntactic complement / PP when `rawValue` is truncated, a bare unit, or missing modifier ---
  let resolvedValue = String(rawValue ?? '').trim()
  let valueComp = null
  if (clause.complements.length) {
    const vLow = lower(resolvedValue)
    valueComp =
      clause.complements.find(c => lower(c.text) === vLow || lower(c.expandedText) === vLow) ||
      clause.complements.find(c => vLow && (lower(c.text).includes(vLow) || vLow.includes(lower(c.text)))) ||
      null

    // Check if `rawValue` was bound to a bare unit word ("euros", "minutes") while the clause has a numeric complement ("5")!
    const rawIsBareUnit =
      resolvedValue &&
      !(/\d/.test(resolvedValue) || parseNumberToken(resolvedValue.split(/\s+/)[0]) !== null) &&
      Boolean(lookupUnit(vLow))

    if (rawIsBareUnit || !valueComp) {
      // Pick the primary value-bearing complement (prefer non-target numeric/value complement; e.g. in "spent 5 on lunch", "5" is complement and "on lunch" is target PP)
      const bestComp =
        clause.complements.find(c => !c.marker && c.kind === 'nominal') ||
        clause.complements[0]
      if (bestComp) {
        valueComp = bestComp
        if (rawIsBareUnit) {
          const n = parseNumberToken(bestComp.text)
          if (n !== null) {
            const nextV = `${bestComp.text} ${resolvedValue}`
            resolutions.push({slot: 'value', from: resolvedValue, to: nextV, evidence: 'strong:numeric-complement+unit'})
            resolvedValue = nextV
          }
        }
      }
    }

    if (valueComp) {
      // Expand "<N> years" + trailing modifier "old" -> "<N> years old", or compound duration ("1 hour 15 minutes"),
      // or strip leading indefinite article on occupation ("a baker" -> "baker", "an architect" -> "architect")
      if (valueComp.trailingModifier === 'old' && !/\bold\b/i.test(resolvedValue)) {
        const nextV = `${valueComp.text} old`
        resolutions.push({slot: 'value', from: resolvedValue, to: nextV, evidence: 'strong:attached-age-modifier'})
        resolvedValue = nextV
      } else if (
        parseQuantityPhrase(valueComp.text)?.compound &&
        lower(resolvedValue) !== lower(valueComp.text) &&
        lower(valueComp.text).includes(lower(resolvedValue))
      ) {
        resolutions.push({slot: 'value', from: resolvedValue, to: valueComp.text, evidence: 'strong:compound-duration-complement'})
        resolvedValue = valueComp.text
      } else if (
        /^(?:level|floor|platform|gate|room|bay|deck|zone|terminal|aisle|track)\s+/i.test(valueComp.text) &&
        lower(resolvedValue) !== lower(valueComp.text) &&
        lower(valueComp.text).includes(lower(resolvedValue))
      ) {
        resolutions.push({slot: 'value', from: resolvedValue, to: valueComp.text, evidence: 'strong:locative-level-complement'})
        resolvedValue = valueComp.text
      }

      // Inherit elided unit across coordinated story-arithmetic clauses ("I had 12 euros and spent 5 on lunch" -> "5 euros")
      if (isPureNumber(resolvedValue) && !explicitUnit && clauses.length > 1) {
        const inherited = findInheritedUnitInClauses(clauses, clause, kb)
        if (inherited?.unit) {
          const n = parseNumberToken(resolvedValue)
          const uWord = Math.abs(n) === 1 ? inherited.unit : inherited.plural
          const nextV = `${resolvedValue} ${uWord}`
          resolutions.push({slot: 'value', from: resolvedValue, to: nextV, evidence: 'strong:coordinated-unit-inheritance'})
          resolvedValue = nextV
        }
      }
    }
  }

  // Strip leading "a "/"an " on occupation/role complements ("a baker" -> "baker") or leading preposition ("on Thursday" -> "Thursday")
  const sem = kb?.classifyValueSemantics
    ? kb.classifyValueSemantics(resolvedValue, {
        marker: valueComp?.marker ?? '',
        verbLemma: clause.verbLemma,
        trailingModifier: valueComp?.trailingModifier ?? ''
      })
    : {category: 'other', field: null, compatibleFields: []}

  if (
    ['work', 'day', 'time', 'place'].includes(sem.category) &&
    sem.normalizedValue &&
    sem.normalizedValue !== resolvedValue &&
    /^(?:a|an|the|on|in|at|as)\s+/i.test(resolvedValue)
  ) {
    resolutions.push({slot: 'value', from: resolvedValue, to: sem.normalizedValue, evidence: 'strong:strip-complement-marker-or-article'})
    resolvedValue = sem.normalizedValue
  }

  // --- Step B: Resolve `owner` (`role`) & `aliases` from syntactic subject NP or unified-store correction target ---
  let resolvedRole = String(rawRole ?? '').trim()
  let resolvedAliases = []
  let resolvedSubject = subjectHint
  let matchedExisting = null

  // 1. Discard invalid leftover verb/number/unit-preposition role spans ("The bus leaves at", "12", "km after")
  if (resolvedRole && isInvalidRoleSpan(resolvedRole, clause)) {
    resolutions.push({slot: 'role', from: resolvedRole, to: '', evidence: 'strong:invalid-non-nominal-role-span'})
    resolvedRole = ''
  }
  if (resolvedRole && cleanRoleKey(resolvedRole) === cleanRoleKey(resolvedValue)) {
    resolutions.push({slot: 'role', from: resolvedRole, to: '', evidence: 'strong:role-duplicated-value'})
    resolvedRole = ''
  }

  const isImplicitOrAnaphoricCorrection =
    clause.isFragment ||
    clause.isExplicitMeanCorrection ||
    subjInfo.isAnaphor ||
    (clause.hasCorrectionCue && (!subjInfo.owner || subjInfo.isUser))

  if (!subjInfo.isUser && !subjInfo.isAssistant && !subjInfo.isAnaphor && subjInfo.owner) {
    // 3rd-person syntactic subject NP exists ("My pottery class", "The bus", "My cousin Ilario", "My cousin")
    if (!resolvedRole) {
      resolvedRole = subjInfo.owner
      resolvedAliases = [...subjInfo.aliases]
      resolutions.push({slot: 'role', from: '', to: resolvedRole, evidence: 'strong:syntactic-subject-np'})
    } else {
      const rClean = cleanRoleKey(resolvedRole)
      const oClean = cleanRoleKey(subjInfo.owner)
      const matchesApposition =
        rClean === oClean ||
        subjInfo.aliases.some(a => cleanRoleKey(a) === rClean) ||
        lower(subjInfo.owner).split(/\s+/).includes(rClean)
      if (matchesApposition) {
        if (resolvedRole !== subjInfo.owner) {
          resolutions.push({slot: 'role', from: resolvedRole, to: subjInfo.owner, evidence: 'strong:full-subject-np-and-apposition'})
        }
        resolvedRole = subjInfo.owner
        resolvedAliases = [...subjInfo.aliases]
      }
    }

    // Check if this owner (or alias, e.g. "my cousin" matching existing "Ilario" + alias "cousin") already exists in unified store!
    const existingEntity = [...unifiedFacts].reverse().find(
      f =>
        f.role &&
        (entityMatchesRole(f, resolvedRole) ||
          resolvedAliases.some(a => entityMatchesRole(f, a)))
    )
    if (existingEntity) {
      const canonicalOwner =
        /^[A-Z]/.test(existingEntity.role) && /^[a-z]/.test(resolvedRole)
          ? existingEntity.role
          : resolvedRole
      resolvedAliases = [
        ...new Set(
          [...resolvedAliases, ...(existingEntity.aliases ?? []), existingEntity.role, resolvedRole]
            .filter(a => a && cleanRoleKey(a) !== cleanRoleKey(canonicalOwner))
        )
      ]
      resolvedRole = canonicalOwner
      // Check if an entry on this same entity ALSO matches the semantic category / field
      matchedExisting = [...unifiedFacts].reverse().find(
        f =>
          entityMatchesRole(f, canonicalOwner) &&
          (sem.category !== 'other'
            ? semanticSlotGroup(f.field, f.semanticCategory) === semanticSlotGroup(sem.field || fieldHint, sem.category)
            : lower(f.field) === lower(fieldHint))
      ) ?? null
    }
  } else if (isImplicitOrAnaphoricCorrection && !resolvedRole) {
    // Implicit / anaphoric / elliptical correction ("Actually, it is on Friday.", "Sorry, I meant Turku.", "No, 10:30.")
    // Find the latest fact/premise in the unified store whose semantic category fits `sem.category`!
    if (sem.category && sem.category !== 'other' && sem.category !== 'unknown') {
      const targetGroup = semanticSlotGroup(sem.field || fieldHint, sem.category)
      matchedExisting =
        [...unifiedFacts].reverse().find(
          f => semanticSlotGroup(f.field, f.semanticCategory) === targetGroup
        ) ?? null
    }
    if (!matchedExisting && subjInfo.isAnaphor && unifiedFacts.length) {
      // Fallback for pronoun "it"/"he"/"she": latest non-user entity in unified store
      const latestRoleFact = [...unifiedFacts].reverse().find(f => Boolean(f.role))
      if (latestRoleFact) {
        resolvedRole = latestRoleFact.role
        resolvedAliases = [...(latestRoleFact.aliases ?? [])]
      }
    }
    if (matchedExisting) {
      resolvedSubject = matchedExisting.subject || 'user'
      resolvedRole = matchedExisting.role || ''
      resolvedAliases = [...(matchedExisting.aliases ?? [])]
      resolutions.push({
        slot: 'target',
        from: `${fieldHint}:${rawRole}`,
        to: `${matchedExisting.field}:${resolvedRole}`,
        evidence: `strong:unified-store-${sem.category}-correction`
      })
    }
  } else if (subjInfo.isUser && !resolvedRole) {
    // 1st-person clause without explicit role (e.g. "I spent 5 on lunch", "I swam 900 metres before work")
    const targetPP = clause.complements.find(
      c =>
        c !== valueComp &&
        c.marker &&
        ['on', 'for', 'in', 'at', 'before', 'after', 'during'].includes(c.marker)
    )
    if (targetPP && (deltaVerb?.sign === -1 || ['stay', 'duration', 'quantity', 'money'].includes(sem.field || fieldHint))) {
      resolvedRole = ['before', 'after'].includes(targetPP.marker)
        ? `${targetPP.marker} ${targetPP.text}`
        : targetPP.text.replace(/^(?:the|a|an|my|our)\s+/i, '').trim()
      resolutions.push({slot: 'role', from: '', to: resolvedRole, evidence: 'strong:first-person-target-pp'})
    }
  }

  // --- Step C: Validate / Infer `field` from `knowledgeBase` semantic description ---
  let resolvedField = fieldHint
  if (matchedExisting?.field) {
    // Preserve the exact field name of the slot being corrected so recall on that field sees the update!
    if (resolvedField !== matchedExisting.field) {
      resolutions.push({slot: 'field', from: resolvedField, to: matchedExisting.field, evidence: 'strong:match-corrected-slot-field'})
      resolvedField = matchedExisting.field
    }
  } else if (sem.category && sem.category !== 'other' && sem.category !== 'unknown') {
    const allowed = new Set(sem.compatibleFields ?? [])
    if (!resolvedField || !allowed.has(resolvedField)) {
      const nextField = sem.field || [...allowed][0] || resolvedField
      if (nextField && nextField !== resolvedField) {
        resolutions.push({slot: 'field', from: resolvedField, to: nextField, evidence: `strong:kb-value-semantics-${sem.category}`})
        resolvedField = nextField
      }
    }
  }

  const semanticCategory =
    sem.category && sem.category !== 'other' && sem.category !== 'unknown'
      ? sem.category
      : FIELD_TO_CATEGORY[resolvedField] || ''

  const deltaInfo = deltaVerb
    ? {deltaSign: deltaVerb.sign, deltaRole: deltaVerb.role, verb: clause.verbLemma}
    : null

  return {
    subject: resolvedSubject,
    field: resolvedField,
    semanticCategory,
    role: resolvedRole,
    aliases: resolvedAliases,
    value: resolvedValue,
    explicitUnit,
    quantityFromKb: sem.quantity ?? null,
    deltaInfo,
    matchedExisting,
    resolutions
  }
}

export function executeSessionRemember(
  call,
  {sessionState, resolveWireText, turnIndex = 0, reading = [], kb = null}
) {
  const subjectHint = strip(call.args?.subject ?? 'party.user', 'party.') || 'user'
  const fieldHint = strip(call.args?.field ?? '', 'field.')
  const rawValue = resolveWireText(call.args?.value)
  const rawRole = call.args?.role && call.args.role !== 'arg.none' ? resolveWireText(call.args.role) : ''
  const explicitUnit = call.args?.unit && call.args.unit !== 'arg.none' ? resolveWireText(call.args.unit) : ''

  const resolved = resolveSyntacticToldFact({
    subjectHint,
    fieldHint,
    rawValue,
    rawRole,
    explicitUnit,
    reading,
    kb,
    sessionState,
    turnIndex
  })

  const {subject, field, semanticCategory, role, aliases, value, deltaInfo, matchedExisting, resolutions} = resolved

  if (!field || !value) {
    return {
      status: 'rejected',
      reason: 'missing-field-or-value',
      origin: 'tool.session-remember'
    }
  }
  if (field === 'age' && parsePlausibleAge(value) === null) {
    return {
      status: 'rejected',
      reason: 'invalid-age-value',
      origin: 'tool.session-remember'
    }
  }
  if (field === 'name' && isPureNumber(value)) {
    return {
      status: 'rejected',
      reason: 'numeric-name-rejected',
      origin: 'tool.session-remember'
    }
  }

  const parsedQty =
    resolved.quantityFromKb ??
    parseQuantityPhrase(explicitUnit && isPureNumber(value) ? `${value} ${explicitUnit}` : value)

  const unifiedList = unifiedActiveFacts(sessionState, kb)
  const targetGroup = semanticSlotGroup(field, semanticCategory)
  const previous =
    matchedExisting ??
    [...unifiedList].reverse().find(
      f =>
        lower(f.subject) === lower(subject) &&
        entityMatchesRole(f, role) &&
        (semanticSlotGroup(f.field, f.semanticCategory) === targetGroup || lower(f.field) === lower(field))
    ) ??
    null

  const mergedAliases = [
    ...new Set(
      [...aliases, ...(previous?.aliases ?? []), ...(previous?.role && cleanRoleKey(previous.role) !== cleanRoleKey(role) ? [previous.role] : [])]
        .map(a => String(a ?? '').trim())
        .filter(a => a && cleanRoleKey(a) !== cleanRoleKey(role))
    )
  ]

  // Check if any world-scope `reasonState` premise is superseded by this update/correction!
  const retractedPremiseIds = []
  if (previous?.fromPremiseId) {
    retractedPremiseIds.push(previous.fromPremiseId)
  }
  for (const p of sessionState?.reasonState?.premises ?? []) {
    if (!p || p.retracted || (p.scope?.mode ?? 'world') !== 'world' || p.polarity <= 0) continue
    const pSubjKey = cleanRoleKey(p.rawSubject || p.subject)
    const roleMatchesPremise =
      role
        ? pSubjKey === cleanRoleKey(role) || mergedAliases.some(a => cleanRoleKey(a) === pSubjKey)
        : pSubjKey === 'visitor' || FIRST_PERSON.has(pSubjKey)
    if (!roleMatchesPremise) continue
    const relMatchesCategory =
      (targetGroup === 'place' && ['at_loc', 'moves_to', 'holds_at'].includes(p.rel)) ||
      (targetGroup === 'work' && p.rel === 'is_a') ||
      ((targetGroup === 'day' || targetGroup === 'time') && ['holds_at', 'at_loc'].includes(p.rel))
    if (relMatchesCategory && !retractedPremiseIds.includes(p.id)) {
      retractedPremiseIds.push(p.id)
    }
  }

  const factRecord = {
    id: `sf.${turnIndex}.${(sessionState?.facts?.length ?? 0) + 1}`,
    subject,
    field,
    ...(semanticCategory ? {semanticCategory} : {}),
    role: role || '',
    ...(mergedAliases.length ? {aliases: mergedAliases} : {}),
    value,
    ...(parsedQty
      ? {
          numValue: parsedQty.value,
          unit: parsedQty.unit || explicitUnit || '',
          ...(parsedQty.countNoun ? {countNoun: parsedQty.countNoun} : {}),
          scale: parsedQty.scale,
          canonicalValue: parsedQty.canonicalValue
        }
      : explicitUnit
        ? {unit: explicitUnit}
        : {}),
    ...(deltaInfo ? deltaInfo : {}),
    turn: turnIndex,
    origin: 'told',
    previousValue: previous ? previous.value : null
  }

  const updated = Boolean(previous && lower(previous.value) !== lower(value))
  return {
    status: 'found',
    count: 1,
    items: [factRecord],
    updated,
    previousValue: previous ? previous.value : null,
    committedFact: factRecord,
    ...(retractedPremiseIds.length ? {retractedPremiseIds} : {}),
    originalHints: {subject: subjectHint, field: fieldHint, role: rawRole, value: rawValue, unit: explicitUnit},
    ...(resolutions.length ? {resolutions} : {}),
    origin: 'tool.session-remember',
    reply: formatRememberAcknowledgement(factRecord, updated)
  }
}

function formatRememberAcknowledgement(fact, updated) {
  const prefix = updated ? 'Updated: ' : 'Noted: '
  if (fact.field === 'stay' && fact.role) {
    const qty =
      fact.numValue !== undefined && fact.unit
        ? humanizeQuantity(fact.numValue, fact.unit, {prose: true})
        : fact.value
    return `${prefix}${qty} in ${fact.role}.`
  }
  if (fact.field === 'name') {
    return fact.subject === 'assistant'
      ? `Got it — you can call me ${fact.value}.`
      : updated
        ? `Got it, I will call you ${fact.value}.`
        : `Nice to meet you, ${fact.value}.`
  }
  if (fact.role) {
    if (fact.field === 'work') {
      return `${prefix}${fact.role} works as ${withIndefiniteArticle(fact.value)}.`
    }
    if (fact.field === 'age') {
      return /\bold\b/i.test(fact.value)
        ? `${prefix}${fact.role} is ${fact.value}.`
        : `${prefix}${fact.role}'s age is ${fact.value}.`
    }
    if (fact.field === 'time') {
      return `${prefix}${fact.role} is at ${fact.value}.`
    }
    if (fact.field === 'day' || (fact.field === 'schedule' && fact.semanticCategory === 'day')) {
      return `${prefix}${fact.role} is on ${fact.value}.`
    }
    if (fact.field === 'place' || fact.field === 'location') {
      return `${prefix}${fact.role} is in ${fact.value}.`
    }
    return `${prefix}your ${fact.role}'s ${fact.field} is ${fact.value}.`
  }
  if (fact.field === 'city' || fact.field === 'place' || fact.field === 'location') {
    return `${prefix}you live in ${fact.value}.`
  }
  if (fact.field === 'work') return `${prefix}you work as ${withIndefiniteArticle(fact.value)}.`
  if (fact.field === 'hobby') return `${prefix}your hobby is ${fact.value}.`
  if (fact.field === 'likes') return `${prefix}you like ${fact.value}.`
  if (fact.field === 'schedule' || fact.field === 'day' || fact.field === 'time') {
    return `${prefix}${fact.role || 'your schedule'} is ${fact.value}.`
  }
  return `${prefix}${fact.field} is ${fact.value}.`
}

function allocateStableOfferId(sessionState) {
  const nextSeq = Number(sessionState?.nextOfferSeq ?? 0)
  if (nextSeq >= 1) return {offerId: `offer.${nextSeq}`, nextOfferSeq: nextSeq + 1}
  const existing = Array.isArray(sessionState?.pendingOffers)
    ? sessionState.pendingOffers
    : sessionState?.pendingOffer
      ? [sessionState.pendingOffer]
      : []
  let maxSeen = 0
  for (const o of existing) {
    const m = String(o?.offerId ?? '').match(/^offer\.(\d+)$/)
    if (m) maxSeen = Math.max(maxSeen, Number(m[1]))
  }
  const seq = Math.max(maxSeen + 1, existing.length + 1)
  return {offerId: `offer.${seq}`, nextOfferSeq: seq + 1}
}

export function executeSessionOfferCorrection(call, {sessionState, turnIndex = 0, resolveWireText, kb = null}) {
  const kind = strip(call.args?.kind ?? 'corr.swap_recent', 'corr.')
  const fieldFilter =
    call.args?.field && call.args.field !== 'arg.none' ? strip(call.args.field, 'field.') : null
  const currentFacts = unifiedActiveFacts(sessionState, kb)
  const {offerId, nextOfferSeq} = allocateStableOfferId(sessionState)

  if (kind === 'swap_recent') {
    const candidates = fieldFilter
      ? currentFacts.filter(f => areFieldsCompatibleForRecall(fieldFilter, f.field, f.semanticCategory))
      : currentFacts
    let pair = null
    for (let i = candidates.length - 1; i >= 1 && !pair; i--) {
      const b = candidates[i]
      for (let j = i - 1; j >= 0; j--) {
        const a = candidates[j]
        if (
          a.subject === b.subject &&
          a.field === b.field &&
          a.role &&
          b.role &&
          cleanRoleKey(a.role) !== cleanRoleKey(b.role)
        ) {
          pair = [a, b]
          break
        }
      }
    }
    if (!pair) {
      return {
        status: 'miss',
        count: 0,
        items: [],
        reason: 'no-swappable-fact-pair',
        origin: 'tool.session-offer-correction',
        reply: 'Which two details would you like me to swap?'
      }
    }

    const [first, second] = pair
    const replacementA = {
      ...first,
      value: second.value,
      numValue: second.numValue,
      unit: second.unit,
      scale: second.scale,
      canonicalValue: second.canonicalValue,
      previousValue: first.value,
      turn: turnIndex
    }
    const replacementB = {
      ...second,
      value: first.value,
      numValue: first.numValue,
      unit: first.unit,
      scale: first.scale,
      canonicalValue: first.canonicalValue,
      previousValue: second.value,
      turn: turnIndex
    }

    const valAText =
      replacementA.numValue !== undefined && replacementA.unit
        ? humanizeQuantity(replacementA.numValue, replacementA.unit, {prose: true})
        : replacementA.value
    const valBText =
      replacementB.numValue !== undefined && replacementB.unit
        ? humanizeQuantity(replacementB.numValue, replacementB.unit, {prose: true})
        : replacementB.value

    const sameUnit = replacementA.unit && replacementA.unit === replacementB.unit && replacementB.numValue !== undefined
    const valBQuestionText = sameUnit ? humanizeNumber(replacementB.numValue, {prose: true}) : valBText

    const question =
      first.field === 'stay'
        ? `Do you mean ${valAText} in ${first.role} and ${valBQuestionText} in ${second.role}?`
        : `Do you mean ${first.role} is ${valAText} and ${second.role} is ${valBText}?`

    const questionId = `q.${offerId}`
    const offer = {
      offerId,
      id: offerId,
      questionId,
      kind: 'swap_recent',
      field: first.field,
      turn: turnIndex,
      question,
      summary: `${first.role}=${valAText}, ${second.role}=${valBText}`,
      targets: [
        {subject: first.subject, field: first.field, role: first.role, before: first.value, after: second.value},
        {subject: second.subject, field: second.field, role: second.role, before: second.value, after: first.value}
      ],
      replacements: [replacementA, replacementB]
    }
    return {
      status: 'pending',
      count: 2,
      items: [replacementA, replacementB],
      pendingOffer: offer,
      nextOfferSeq,
      openQuestion: {
        id: questionId,
        kind: 'confirm-correction',
        text: question,
        offerId,
        options: [`${first.role}: ${valAText}`, `${second.role}: ${valBText}`],
        turn: turnIndex
      },
      origin: 'tool.session-offer-correction',
      reply: question
    }
  }

  // Single-fact replacement offer ("Do you mean ...?")
  const newVal = call.args?.value && call.args.value !== 'arg.none' ? resolveWireText(call.args.value) : ''
  const rawRole = call.args?.role && call.args.role !== 'arg.none' ? resolveWireText(call.args.role) : ''
  const field = fieldFilter || currentFacts.at(-1)?.field || ''
  if (!field || !newVal) {
    return {
      status: 'ambiguous',
      count: 0,
      items: [],
      reason: 'unspecified-correction-target',
      origin: 'tool.session-offer-correction',
      reply: 'What should I update it to?'
    }
  }

  const existingMatch = [...currentFacts].reverse().find(
    f =>
      areFieldsCompatibleForRecall(field, f.field, f.semanticCategory) &&
      (!rawRole || entityMatchesRole(f, rawRole))
  ) ?? null
  const role = existingMatch?.role || rawRole
  const effectiveField = existingMatch?.field || field

  const parsedQty = parseQuantityPhrase(newVal)
  const replacement = {
    id: `sf.${offerId}`,
    subject: existingMatch?.subject || 'user',
    field: effectiveField,
    ...(existingMatch?.semanticCategory ? {semanticCategory: existingMatch.semanticCategory} : {}),
    role,
    ...(existingMatch?.aliases?.length ? {aliases: existingMatch.aliases} : {}),
    value: newVal,
    previousValue: existingMatch ? existingMatch.value : null,
    ...(parsedQty
      ? {
          numValue: parsedQty.value,
          unit: parsedQty.unit,
          ...(parsedQty.countNoun ? {countNoun: parsedQty.countNoun} : {}),
          scale: parsedQty.scale,
          canonicalValue: parsedQty.canonicalValue
        }
      : {}),
    turn: turnIndex,
    origin: 'told'
  }
  const label = role ? `${newVal} for ${role}` : `${effectiveField} as ${newVal}`
  const question = `Do you mean ${label}?`
  const questionId = `q.${offerId}`
  const offer = {
    offerId,
    id: offerId,
    questionId,
    kind: 'replace',
    field: effectiveField,
    role,
    turn: turnIndex,
    question,
    summary: label,
    targets: [
      {
        subject: replacement.subject,
        field: effectiveField,
        role,
        before: existingMatch ? existingMatch.value : null,
        after: newVal
      }
    ],
    replacements: [replacement]
  }
  return {
    status: 'pending',
    count: 1,
    items: [replacement],
    pendingOffer: offer,
    nextOfferSeq,
    openQuestion: {
      id: questionId,
      kind: 'confirm-correction',
      text: question,
      offerId,
      options: [label],
      turn: turnIndex
    },
    origin: 'tool.session-offer-correction',
    reply: question
  }
}

export function executeSessionApplyCorrection(call, {sessionState, workingMemory, turnIndex = 0}) {
  const decision = strip(call.args?.decision ?? 'confirm.accept', 'confirm.')
  const wmRef = call.args?.offer
  const sessionOffers = Array.isArray(sessionState?.pendingOffers)
    ? sessionState.pendingOffers
    : sessionState?.pendingOffer
      ? [sessionState.pendingOffer]
      : []

  // Map temporary `workingMemory` ref (`wm.offer1`, `wm.offer2`) explicitly to stable `offerId` in `sessionState`!
  const wmOffer = (workingMemory?.offers ?? []).find(o => o.id === wmRef || o.offerId === wmRef) ?? null
  const targetStableId = wmOffer?.offerId ?? workingMemory?.offerIdByWmRef?.[wmRef] ?? wmRef ?? null

  let activeOffer = null
  if (targetStableId) {
    activeOffer =
      sessionOffers.find(o => o.offerId && o.offerId === targetStableId) ??
      sessionOffers.find(o => o.id === targetStableId) ??
      wmOffer
  } else if (!wmRef || wmRef === 'arg.none') {
    activeOffer = sessionOffers.at(-1) ?? null
  }

  if (!activeOffer) {
    return {
      status: 'rejected',
      reason: 'no-open-offer',
      origin: 'tool.session-apply-correction'
    }
  }

  const stableOfferId = activeOffer.offerId || activeOffer.id
  const selectedRef = wmOffer?.id || wmRef || stableOfferId

  if (decision === 'reject') {
    return {
      status: 'found',
      count: 0,
      items: [],
      selectedRef,
      resolvedOfferId: stableOfferId,
      appliedOffer: null,
      rejectedOffer: activeOffer,
      closedOfferId: stableOfferId,
      closedOfferSummary: activeOffer.summary,
      closeOffer: true,
      origin: 'tool.session-apply-correction',
      reply: 'Okay, I kept the original details as they were.'
    }
  }

  const committedFacts = (activeOffer.replacements ?? []).map((r, idx) => ({
    ...r,
    id: `sf.${turnIndex}.corr.${idx + 1}`,
    turn: turnIndex,
    confirmedFromOffer: stableOfferId
  }))

  const retractedPremiseIds = []
  for (const r of committedFacts) {
    if (r.fromPremiseId) retractedPremiseIds.push(r.fromPremiseId)
  }

  return {
    status: 'found',
    count: committedFacts.length,
    items: committedFacts,
    selectedRef,
    resolvedOfferId: stableOfferId,
    committedFacts,
    ...(retractedPremiseIds.length ? {retractedPremiseIds} : {}),
    appliedOffer: activeOffer,
    closedOfferId: stableOfferId,
    closedOfferSummary: activeOffer.summary,
    closeOffer: true,
    origin: 'tool.session-apply-correction',
    reply: `Updated to ${activeOffer.summary}.`
  }
}

export function executeSessionRecall(call, {sessionState, resolveWireText, turnIndex = 0, reading = [], kb = null}) {
  const subject = strip(call.args?.subject ?? 'party.user', 'party.') || 'user'
  const field = strip(call.args?.field ?? '', 'field.')
  let role = call.args?.role && call.args.role !== 'arg.none' ? resolveWireText(call.args.role) : ''

  // If `role` was omitted or bound to a function-word/possessive fragment while the question names an entity
  // ("What is my cousin's job?", "Where is the workshop?"), check syntactic nominals in `reading` against unified entities!
  const allUnified = unifiedActiveFacts(sessionState, kb).filter(f => f.subject === subject)
  if (!role && Array.isArray(reading) && reading.length && allUnified.some(f => f.role)) {
    const qWords = reading
      .flatMap(r => (r?.sourceOrder ?? []).map(o => String(o?.value ?? '')))
      .filter(Boolean)
    const candidateEntities = allUnified.filter(f => {
      if (!f.role) return false
      const handles = [f.role, ...(f.aliases ?? [])]
      return handles.some(h => {
        const hToks = cleanRoleKey(h).split(/\s+/).filter(Boolean)
        if (!hToks.length) return false
        const qLow = qWords.map(w => w.toLowerCase().replace(/(?:'s|’s)$/u, ''))
        return hToks.every(ht => qLow.includes(ht))
      })
    })
    const distinctRoles = [...new Set(candidateEntities.map(f => f.role))]
    if (distinctRoles.length === 1) {
      role = distinctRoles[0]
    }
  }

  const facts = allUnified.filter(
    f =>
      areFieldsCompatibleForRecall(field, f.field, f.semanticCategory) &&
      (!role || entityMatchesRole(f, role))
  )

  if (!facts.length) {
    const relatedFacts = allUnified.filter(f => (!role ? !f.role : entityMatchesRole(f, role)))
    const knownFields = [...new Set(relatedFacts.map(f => f.field).filter(Boolean))]
    const cleanRoleLabel = role.replace(/^(?:my|your|our|the|a|an)\s+/i, '').replace(/(?:'s|’s)$/u, '').trim()
    const targetDesc = cleanRoleLabel ? `${cleanRoleLabel}'s ${field}` : `your ${field}`
    const abstentionBody =
      subject === 'assistant' && field === 'name'
        ? "You haven't given me a personal name yet — I'm vsaLLM."
        : knownFields.length > 0 && cleanRoleLabel
          ? `You haven't told me ${targetDesc} yet (only ${knownFields.join(', ')}).`
          : `You haven't told me ${targetDesc} yet.`
    return {
      status: 'miss',
      count: 0,
      items: [],
      subject,
      field,
      role: cleanRoleLabel,
      origin: 'tool.session-recall',
      reply: abstentionBody
    }
  }

  // Group multi-slot schedule facts on the SAME single entity (e.g. `day: Thursday` + `time: 18:30` when asked `schedule`)
  const distinctEntityKeys = [...new Set(facts.map(f => cleanRoleKey(f.role) || '__self__'))]
  if (facts.length > 1 && distinctEntityKeys.length === 1 && field === 'schedule') {
    const ownerLabel = facts[0].role || 'Your schedule'
    const dayFact = facts.find(f => f.semanticCategory === 'day' || f.field === 'day')
    const timeFact = facts.find(f => f.semanticCategory === 'time' || f.field === 'time')
    if (dayFact && timeFact) {
      return {
        status: 'found',
        count: facts.length,
        items: facts,
        origin: 'tool.session-recall',
        reply: `${ownerLabel} is on ${dayFact.value} at ${timeFact.value}.`
      }
    }
  }

  if (distinctEntityKeys.length > 1 && !role) {
    if (field === 'stay' || field === 'duration') {
      const parts = facts.map(f => {
        const q = f.numValue !== undefined && f.unit ? humanizeQuantity(f.numValue, f.unit, {prose: true}) : f.value
        return f.role ? `${q} in ${f.role}` : q
      })
      return {
        status: 'found',
        count: facts.length,
        items: facts,
        origin: 'tool.session-recall',
        reply: `You stayed ${parts.join(' and ')}.`
      }
    }
    const candidates = [...new Set(facts.map(f => f.role || f.value))]
    const reply = `Which one do you mean: ${candidates.join(' or ')}?`
    return {
      status: 'ambiguous',
      count: candidates.length,
      items: facts,
      candidates,
      openQuestion: {
        id: `q.${turnIndex}`,
        kind: 'clarification',
        field,
        text: reply,
        options: candidates,
        turn: turnIndex
      },
      talkUpdate: {askedQuestion: true, lastQuestion: reply, field, askedTurn: turnIndex},
      origin: 'tool.session-recall',
      reply
    }
  }

  const hit = facts.at(-1)
  let reply = `${hit.value}.`
  if (subject === 'assistant' && field === 'name') reply = `My name is ${hit.value}.`
  else if (hit.role && hit.field === 'stay') {
    const q = hit.numValue !== undefined && hit.unit ? humanizeQuantity(hit.numValue, hit.unit, {prose: true}) : hit.value
    reply = `You stayed ${q} in ${hit.role}.`
  } else if (hit.role) {
    const matchedViaAlias =
      role &&
      cleanRoleKey(role) !== cleanRoleKey(hit.role) &&
      (hit.aliases ?? []).some(a => cleanRoleKey(a) === cleanRoleKey(role))
    const displayOwner = matchedViaAlias
      ? `${role.replace(/^(?:my|your|our|the)\s+/i, '').replace(/(?:'s|’s)$/u, '')} ${hit.role}`
      : hit.role
    if (hit.field === 'work') reply = `Your ${displayOwner} works as ${withIndefiniteArticle(hit.value)}.`
    else if (hit.field === 'age') {
      reply = /\bold\b/i.test(hit.value) ? `Your ${displayOwner} is ${hit.value}.` : `Your ${displayOwner} is ${hit.value} years old.`
    } else if (hit.field === 'location' || hit.field === 'place' || hit.field === 'city') {
      reply = `${hit.role} is in ${hit.value}.`
    } else if (hit.field === 'time') {
      reply = `${hit.role} is at ${hit.value}.`
    } else if (hit.field === 'day' || (hit.field === 'schedule' && hit.semanticCategory === 'day')) {
      reply = `${hit.role} is on ${hit.value}.`
    } else {
      reply = `Your ${displayOwner}'s ${hit.field} is ${hit.value}.`
    }
  } else if (field === 'name') reply = `Your name is ${hit.value}.`
  else if (field === 'city' || field === 'place' || field === 'location') reply = `You live in ${hit.value}.`
  else if (field === 'work') reply = `You work as ${withIndefiniteArticle(hit.value)}.`
  else if (field === 'hobby') reply = `Your hobby is ${hit.value}.`
  else if (field === 'likes') reply = `You like ${hit.value}.`

  return {
    status: 'found',
    count: 1,
    items: [hit],
    origin: 'tool.session-recall',
    reply
  }
}
