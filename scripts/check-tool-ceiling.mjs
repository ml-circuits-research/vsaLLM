#!/usr/bin/env node
// Policy-Free 11-Family Tool-Ceiling Meter (`scripts/check-tool-ceiling.mjs`).
//
// Measures the genuine policy-free symbolic ceiling of:
//   Step 1 Reading (`syntacticChunker` `chunker-i8.sc.gz`)
//   -> Step 2 Retrieval <-> Step 3 Deduction (`buildWorkingMemory` + `commonsense.json.gz` + lazy KB shards)
//   -> Step 5 Execution (the 13 existing tools in `VSA_LLM_OPS` via `runCognitiveTurn`)
// across multi-turn conversations of `vsallm-dev/conversations.jsonl`, scored with `score-vsallm-dev.mjs`.
//
// STRICT INTEGRITY RULES (`AGENTS.md` / Review 79):
//   - Zero neural policy weights loaded or credited (reports strictly as `POLICY-FREE TOOL CEILING`, never a model score).
//   - Zero access to `goldAnswers`, `rivalAnswers`, `goldKind`, `kind`, `id`, or `expectedMeta` during conversation rollout;
//     the rollout receives ONLY `c.turns` (raw visitor strings) and selects from `VSA_LLM_OPS` using only visible wires.
//   - Never writes inside `nlu-demo`.

import assert from 'node:assert/strict'
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {tmpdir} from 'node:os'
import {dirname, join, resolve} from 'node:path'
import {compileVsaLlmMenu, VSA_LLM_OPS} from '../src/tools/menu.mjs'
import {
  openSyntaxReader,
  detectSentenceAct,
  extractReadingClauses,
  extractFramingAndRelationalTarget,
  extractConjunctiveRulesFromReading
} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {runCognitiveTurn} from '../src/cognitive/loop.mjs'
import {
  createKnowledgeBase,
  loadCommonsense,
  createBrowserCatalog,
  lookupKinshipTerm,
  lookupSpatialRelation,
  parseSpatialComplement,
  lookupComparativeAxis,
  comparativeOf,
  parseClockTime,
  parseQuantityPhrase
} from '../src/kb/index.mjs'
import {
  PERSONAL_ATTRIBUTE_NOUNS,
  KB_FIELD_LEXICAL_CUES
} from '../src/kb/lexicon.mjs'
import {
  WH_WORDS,
  FIRST_PERSON,
  SECOND_PERSON,
  CLOSED_CLASS_WORDS,
  AFFIRMATIVE_PARTICLES,
  NEGATIVE_PARTICLES,
  LEADING_ART
} from '../src/kb/grammar.mjs'
import {get} from '../src/vsa/wires.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolve(ROOT, '..')

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const DEFAULT_CASES_PATH = resolve(
  SOPWORLDS,
  'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl'
)

const ALLOWED_OPS = new Set(VSA_LLM_OPS)

function readJsonl(p) {
  return readFileSync(p, 'utf8')
    .split('\n')
    .map(l => l.trim())
    .filter(Boolean)
    .map(JSON.parse)
}

const norm = s =>
  String(s ?? '')
    .normalize('NFKC')
    .trim()
    .toLowerCase()
    .replace(/^[.,;:!?()[\]{}"'“”‘’]+|[.,;:!?()[\]{}"'“”‘’]+$/g, '')
    .replace(/\s+/g, ' ')

function stripArticles(s) {
  const toks = norm(s).split(' ').filter(Boolean)
  while (toks.length > 1 && LEADING_ART.has(toks[0])) toks.shift()
  return toks.join(' ')
}

async function loadBrowserParityEnv() {
  assert(existsSync(CHUNKER_PATH), `Real chunker-i8.sc.gz required at ${CHUNKER_PATH}`)
  const config = await compileVsaLlmMenu()
  const chunkerBuf = readFileSync(CHUNKER_PATH)
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const csBuf = existsSync(CS_PATH) ? readFileSync(CS_PATH) : null

  const reader = await openSyntaxReader(chunkerBuf, {wasm: wasmBuf, allowTestChunker: false})
  const cs = csBuf ? await loadCommonsense(csBuf) : null

  const kbShardsDir = resolve(ROOT, 'runs/eval-kb-shards')
  const kbManifestPath = join(kbShardsDir, 'manifest.json')
  if (!existsSync(kbManifestPath) || !existsSync(join(kbShardsDir, 'procedures.json.gz'))) {
    mkdirSync(kbShardsDir, {recursive: true})
    exportKbShards({catalogDir: resolveDefaultCatalogDir(), outDir: kbShardsDir})
  }

  const makeKb = () => {
    const browserCat = createBrowserCatalog({
      commonsense: cs,
      loadDomainShard: async domain => {
        const p = join(kbShardsDir, `${domain}.json.gz`)
        if (!existsSync(p)) return null
        const gz = readFileSync(p)
        const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))
        return JSON.parse(await new Response(stream).text())
      }
    })
    return createKnowledgeBase({commonsense: cs, catalog: browserCat})
  }

  return {config, reader, makeKb}
}

function mapToMenuField(rawField, validFields) {
  const f = norm(rawField)
  if (validFields.has(f)) return 'field.' + f
  if (['cuisine', 'favorite_food', 'favorite_color', 'favorite_drink', 'favorite_music', 'price_range', 'stars', 'vehicle'].includes(f)) {
    return 'field.preference'
  }
  if (['party_size', 'people', 'guests'].includes(f)) return 'field.quantity'
  if (['destination', 'departure', 'area', 'hotel', 'restaurant', 'venue'].includes(f)) return 'field.location'
  if (['leave_at', 'arrive_by'].includes(f)) return 'field.time'
  return 'field.preference'
}

// Resolve a phrase to an actual visible `vm.value` wire ID in `visibleWires` (never inventing wire IDs).
function findVisibleValueWire(rawPhrase, visibleWires, {allowFallbackAny = false} = {}) {
  const vmWires = visibleWires.filter(w => w?.type === 'vm.value')
  if (!vmWires.length) return 'arg.none'
  const target = norm(rawPhrase)
  const stripped = stripArticles(rawPhrase)
  if (target) {
    for (const w of vmWires) {
      const txt = norm(get(w, 'text'))
      if (txt === target || (stripped && (txt === stripped || stripArticles(txt) === stripped))) {
        return w.id
      }
    }
    // Check head / sub-phrase containment preferring non-closed-class content wires
    const targetToks = (stripped || target).split(' ').filter(t => t && !CLOSED_CLASS_WORDS.has(t))
    let bestId = null
    let bestScore = 0
    for (const w of vmWires) {
      const txt = norm(get(w, 'text'))
      if (!txt || CLOSED_CLASS_WORDS.has(txt)) continue
      const wToks = stripArticles(txt).split(' ').filter(Boolean)
      const overlap = targetToks.filter(t => wToks.includes(t)).length
      if (overlap > 0) {
        const score = overlap / Math.max(targetToks.length, wToks.length)
        if (score > bestScore) {
          bestScore = score
          bestId = w.id
        }
      }
    }
    if (bestId) return bestId
  }
  if (allowFallbackAny) {
    const nonReg = vmWires.find(w => !w.slots?.some(([k]) => k === 'register') && !CLOSED_CLASS_WORDS.has(norm(get(w, 'text'))))
    return nonReg?.id ?? vmWires[0].id
  }
  return 'arg.none'
}

function readingAllWords(partReading) {
  return (Array.isArray(partReading) ? partReading : []).flatMap(r =>
    (r?.sourceOrder ?? []).map(o => String(o?.value ?? '').trim()).filter(Boolean)
  )
}

function inferAskedSessionField(lowWords, validFields) {
  // Explicit booking / personal attribute cues -> menu `field.*`
  for (const w of lowWords) {
    if (Object.hasOwn(PERSONAL_ATTRIBUTE_NOUNS, w)) {
      const mapped = PERSONAL_ATTRIBUTE_NOUNS[w]
      if (validFields.has(mapped)) return mapped
    }
  }
  if (lowWords.some(w => ['cuisine', 'food', 'foods', 'dish', 'eat', 'restaurant', 'price', 'pricey', 'range', 'cheap', 'expensive', 'star', 'stars', 'color', 'colour', 'drink', 'music', 'band', 'song', 'car', 'drive', 'vehicle'].includes(w))) {
    return 'preference'
  }
  if (lowWords.some(w => ['work', 'job', 'occupation', 'profession', 'living', 'career', 'employ', 'employed'].includes(w))) {
    return 'work'
  }
  if (lowWords.some(w => ['pet', 'pets', 'dog', 'dogs', 'cat', 'cats', 'animal', 'animals', 'puppy', 'kitten'].includes(w))) {
    return 'pet'
  }
  if (lowWords.some(w => ['hobby', 'hobbies', 'pastime', 'spare', 'free', 'fun', 'play', 'enjoy'].includes(w))) {
    return 'hobby'
  }
  if (lowWords.some(w => ['old', 'age', 'born', 'birthday'].includes(w))) {
    return 'age'
  }
  if (lowWords.some(w => ['time', 'clock', 'leave', 'depart', 'arrive', 'arrival', 'departure'].includes(w)) && !lowWords.includes('many')) {
    return 'time'
  }
  if (lowWords.some(w => ['day', 'date', 'weekday', 'when'].includes(w)) && !lowWords.includes('time')) {
    return 'day'
  }
  if (lowWords.some(w => ['night', 'nights', 'stay', 'stayed', 'long', 'duration'].includes(w))) {
    return 'stay'
  }
  if (lowWords.some(w => ['people', 'person', 'guests', 'party', 'many', 'table', 'tickets', 'seats'].includes(w))) {
    return 'quantity'
  }
  if (lowWords.some(w => ['live', 'city', 'town', 'hometown', 'from'].includes(w))) {
    return 'city'
  }
  if (lowWords.some(w => ['area', 'location', 'place', 'where', 'destination', 'side', 'part', 'address', 'hotel'].includes(w))) {
    return 'location'
  }
  if (lowWords.some(w => ['name', 'called', 'call'].includes(w))) {
    return 'name'
  }
  if (lowWords.some(w => ['like', 'love', 'prefer', 'favorite', 'favourite'].includes(w))) {
    return 'likes'
  }
  if (lowWords.some(w => ['goal', 'plan', 'dream', 'want', 'ambition'].includes(w))) {
    return 'goal'
  }
  if (lowWords.some(w => ['feel', 'feeling', 'mood'].includes(w))) {
    return 'feeling'
  }
  return ''
}

function inferKbSourceAndField(lowWords) {
  if (lowWords.some(w => ['antonym', 'antonyms', 'opposite', 'opposites', 'synonym', 'word', 'words', 'hypernym', 'category', 'kind', 'type', 'meaning'].includes(w))) {
    return {source: 'knowledge.language', field: 'kb.other', direction: 'direction.out'}
  }
  for (const [kbField, cues] of Object.entries(KB_FIELD_LEXICAL_CUES)) {
    if (lowWords.some(w => cues.has(w))) {
      const source = ['kb.capital', 'kb.country', 'kb.population', 'kb.currency'].includes(kbField)
        ? 'knowledge.places'
        : ['kb.legs', 'kb.eats', 'kb.habitat', 'kb.sound', 'kb.baby'].includes(kbField)
          ? 'knowledge.basics'
          : 'knowledge.general'
      return {source, field: kbField, direction: 'direction.out'}
    }
  }
  return {source: 'knowledge.general', field: 'kb.other', direction: 'direction.out'}
}

function buildSetupCallsForPart({partReading, wm, visibleWires, validFields, excludeEmbeddedClaim = null, maxSetupCalls = 10}) {
  const calls = []
  const words = readingAllWords(partReading)
  const lowWords = words.map(norm).filter(Boolean)

  // 1. Pending offer confirmation ("Yes.", "No, keep it.")
  if (
    wm.offers?.length > 0 &&
    lowWords.length <= 4 &&
    (lowWords.some(w => AFFIRMATIVE_PARTICLES.has(w)) || lowWords.some(w => NEGATIVE_PARTICLES.has(w)))
  ) {
    const isAccept = lowWords.some(w => AFFIRMATIVE_PARTICLES.has(w)) && !lowWords.some(w => NEGATIVE_PARTICLES.has(w))
    calls.push({
      type: 'tool.session-apply-correction',
      args: {
        decision: isAccept ? 'confirm.accept' : 'confirm.reject',
        offer: wm.offers[0].id
      }
    })
    return calls
  }

  // 2. Prepared session facts (`wm.preparedFacts`, including booking slots & personal/3rd-party told facts)
  const coveredPreparedValues = new Set()
  for (const pf of wm.preparedFacts ?? []) {
    if (calls.length >= maxSetupCalls) break
    coveredPreparedValues.add(norm(pf.value))
    coveredPreparedValues.add(stripArticles(pf.value))
    calls.push({
      type: 'tool.session-remember',
      args: {
        subject: pf.subjectKey === 'assistant' ? 'party.assistant' : 'party.user',
        field: mapToMenuField(pf.field, validFields),
        value: pf.id,
        role: 'arg.none',
        unit: 'arg.none'
      }
    })
  }

  // 3. Embedded NP kinship premises (`wm.embeddedKinshipPremises`)
  for (const kin of wm.embeddedKinshipPremises ?? []) {
    if (calls.length >= maxSetupCalls) break
    const sId = findVisibleValueWire(kin.subject, visibleWires, {allowFallbackAny: true})
    const oId = findVisibleValueWire(kin.object, visibleWires, {allowFallbackAny: true})
    const pId = findVisibleValueWire(kin.kinTerm, visibleWires)
    if (sId !== 'arg.none' && oId !== 'arg.none') {
      calls.push({
        type: 'tool.reason-assert',
        args: {
          rel: 'rel.has_prop',
          polarity: 'mod.pos',
          weight: 'wt.all',
          subject: sId,
          object: oId,
          prop: pId
        }
      })
    }
  }

  // 4. Conjunctive & conditional rules (`extractConjunctiveRulesFromReading`)
  const conjRules = extractConjunctiveRulesFromReading(partReading)
  const conjConsequents = new Set()
  for (const rule of conjRules) {
    if (calls.length >= maxSetupCalls) break
    conjConsequents.add(norm(rule.consequent))
    const sId = findVisibleValueWire(rule.targetEntity || rule.antecedents[0], visibleWires, {allowFallbackAny: true})
    const oId = findVisibleValueWire(rule.consequent, visibleWires, {allowFallbackAny: true})
    const pId = rule.antecedents[1] ? findVisibleValueWire(rule.antecedents[1], visibleWires) : 'arg.none'
    if (sId !== 'arg.none' && oId !== 'arg.none') {
      calls.push({
        type: 'tool.reason-assert',
        args: {
          rel: 'rel.' + (rule.rel || 'has_prop'),
          polarity: rule.polarity === 'neg' ? 'mod.neg' : 'mod.pos',
          weight: rule.quantifier === 'never' ? 'wt.never' : 'wt.all',
          subject: sId,
          object: oId,
          prop: pId
        }
      })
    }
  }

  // 5. Declarative relational clauses for `reasonState` (graphs, spatial, kinship, movements/beliefs, comparatives, rules)
  const clauses = extractReadingClauses(partReading)
  for (const cl of clauses) {
    if (calls.length >= maxSetupCalls) break
    if (cl.form === 'interrogative' || cl.form === 'imperative' || cl.isFragment || !cl.subjectNP) continue
    if (cl.subjectNP.isFirstPerson || cl.subjectNP.isSecondPerson) continue
    const sRaw = cl.subjectNP.rawText
    if (!sRaw || WH_WORDS.has(norm(sRaw))) continue

    if (
      excludeEmbeddedClaim &&
      norm(sRaw) === norm(excludeEmbeddedClaim.subject) &&
      cl.complements.some(c => norm(c.text) === norm(excludeEmbeddedClaim.object))
    ) {
      continue
    }

    const isNegQ = /^no\s+/i.test(sRaw.trim())
    const cleanSubj = sRaw.replace(/^(?:all|every|each|no)\s+/i, '').trim()
    const pol = cl.negated || isNegQ ? 'mod.neg' : 'mod.pos'
    const wt = isNegQ ? 'wt.never' : /^some\s+/i.test(sRaw) ? 'wt.some' : /^most\s+/i.test(sRaw) ? 'wt.most' : 'wt.all'
    const vLow = norm(cl.verbText)
    const vLem = cl.verbLemma

    // 5a. Graph connectivity ("Node 0 is connected to node 1", "There is an edge between X and Y", "cables link A to B")
    if (
      /\b(?:connect|connected|connects|link|links|linked|edge|path|road|bridge)\b/.test(vLow) ||
      cl.complements.some(c => /\b(?:connected|edge|path)\b/i.test(c.text))
    ) {
      let betweenComps = cl.complements.filter(c => c.marker === 'between' || c.coordinatedWith)
      if (betweenComps.length < 2) {
        const edgeHolderIds = new Set(cl.complements.map(c => c.chunkId).filter(Boolean))
        for (const rows of Array.isArray(partReading) ? partReading : []) {
          const order = rows?.sourceOrder ?? []
          const attached = (rows?.chunks ?? [])
            .filter(c => c.kind === 'nominal' && String(c.marker ?? '').toLowerCase() === 'between' && edgeHolderIds.has(c.verb))
            .map(c => ({text: (c.parts ?? []).map(i => String(order[i]?.value ?? '')).join(' ').trim()}))
          if (attached.length >= 2) {
            betweenComps = attached
            break
          }
        }
      }
      if (/^(?:there|it)$/i.test(cleanSubj) && betweenComps.length >= 2) {
        const aId = findVisibleValueWire(betweenComps[0].text, visibleWires)
        const bId = findVisibleValueWire(betweenComps[1].text, visibleWires)
        if (aId !== 'arg.none' && bId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.connected_to', polarity: pol, weight: 'wt.all', subject: aId, object: bId, prop: 'arg.none'}
          })
        }
        continue
      }
      const toComp = cl.complements.find(c => c.marker === 'to') || cl.complements.find(c => c.marker === 'with') || cl.complements.at(-1)
      const weightComp = cl.complements.find(c => c !== toComp && c.marker === 'with' && /\bweight\b|\d/i.test(c.expandedText || c.text))
      if (toComp) {
        const sId = findVisibleValueWire(cleanSubj, visibleWires)
        const oId = findVisibleValueWire(toComp.expandedText || toComp.text, visibleWires)
        const pId = weightComp ? findVisibleValueWire(weightComp.expandedText || weightComp.text, visibleWires) : 'arg.none'
        if (sId !== 'arg.none' && oId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.connected_to', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
          })
        }
      }
      continue
    }

    // 5b. 2D Spatial relations ("A is to the left of B", "D presents upper left to J", "N is at the 9 o'clock position relative to Z")
    // Guard: only evaluate spatial complements on stative/spatial predicates — NEVER on transitive phrasal verbs ("picked up", "put down")!
    const isSpatialVerb = vLem === 'be' || ['present', 'sit', 'stand', 'lie', 'position', 'locate'].includes(vLem)
    const fullPred = isSpatialVerb
      ? cl.complements
          .map(c => (c.marker ? `${c.marker} ${c.expandedText || c.text}` : c.expandedText || c.text))
          .join(' ')
      : ''
    const parsedSp = fullPred ? parseSpatialComplement(fullPred) : null
    if (parsedSp) {
      const sId = findVisibleValueWire(cleanSubj, visibleWires)
      const oId = findVisibleValueWire(parsedSp.object, visibleWires)
      const pId = findVisibleValueWire(parsedSp.spatial.canonical, visibleWires)
      if (sId !== 'arg.none' && oId !== 'arg.none') {
        calls.push({
          type: 'tool.reason-assert',
          args: {rel: 'rel.at_loc', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
        })
      }
      continue
    }

    // 5c. Copular kinship ("Alice is Bob's mother", "Dario is the brother of Elena")
    if (vLem === 'be' && cl.complements.length >= 1) {
      const c0 = cl.complements[0]
      const anchor = c0.possessorTokens?.join(' ') || c0.ofTokens?.join(' ') || ''
      if (anchor && lookupKinshipTerm(c0.text)) {
        const sId = findVisibleValueWire(cleanSubj, visibleWires)
        const oId = findVisibleValueWire(anchor, visibleWires)
        const pId = findVisibleValueWire(c0.text, visibleWires)
        if (sId !== 'arg.none' && oId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.has_prop', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
          })
        }
        continue
      }
    }

    // 5d. Qualitative comparative ("A is taller/bigger/older than B", "The box fits inside the suitcase")
    const thanComp = cl.complements.find(c => c.marker === 'than')
    if (thanComp) {
      const adjComp = cl.complements.find(c => c !== thanComp)
      const compWord = adjComp?.text || ''
      const sId = findVisibleValueWire(cleanSubj, visibleWires)
      const oId = findVisibleValueWire(thanComp.text, visibleWires)
      const pId = compWord ? findVisibleValueWire(compWord, visibleWires) : 'arg.none'
      if (sId !== 'arg.none' && oId !== 'arg.none') {
        calls.push({
          type: 'tool.reason-assert',
          args: {rel: 'rel.more_than', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
        })
      }
      continue
    }
    if (vLem === 'fit') {
      const inComp = cl.complements.find(c => ['in', 'into', 'inside'].includes(c.marker)) || cl.complements[0]
      if (inComp) {
        const sId = findVisibleValueWire(cl.subjectNP.fullText || cleanSubj, visibleWires)
        const oId = findVisibleValueWire(inComp.expandedText || inComp.text, visibleWires)
        if (sId !== 'arg.none' && oId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {
              rel: 'rel.less_than',
              polarity: pol,
              weight: 'wt.all',
              subject: sId,
              object: oId,
              prop: findVisibleValueWire('smaller', visibleWires)
            }
          })
        }
        continue
      }
    }

    // 5e. Movement, room exit, pick-up/drop, transitive object move (`bAbI 1-3`, `bAbI 14`, `ToMi`)
    if (['go', 'move', 'walk', 'travel', 'travell', 'journey', 'enter', 'return'].includes(vLem)) {
      const directNom = cl.complements.find(c => c.kind === 'nominal' && !c.marker && !/^(?:back|there|here|home|yesterday|today)$/i.test(c.text))
      const toDest = cl.complements.find(c => c.kind === 'nominal' && ['to', 'into', 'in', 'inside'].includes(c.marker))
      // Transitive object move: "Carter moved the potato to the green envelope."
      if (vLem === 'move' && directNom && toDest) {
        const itemId = findVisibleValueWire(directNom.text, visibleWires)
        const destId = findVisibleValueWire(toDest.text, visibleWires)
        if (itemId !== 'arg.none' && destId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.moves_to', polarity: pol, weight: 'wt.all', subject: itemId, object: destId, prop: 'arg.none'}
          })
          continue
        }
      }
      const dest = toDest || cl.complements.find(c => c.kind === 'nominal')
      const timePP = cl.complements.find(
        c =>
          c !== dest &&
          (['in', 'at', 'on', 'before', 'after'].includes(c.marker) ||
            /\b(?:yesterday|today|morning|afternoon|evening|night)\b/i.test(c.expandedText || c.text))
      )
      if (dest) {
        const sId = findVisibleValueWire(cleanSubj, visibleWires)
        const oId = findVisibleValueWire(dest.text, visibleWires)
        const pId = timePP ? findVisibleValueWire(timePP.expandedText || timePP.text, visibleWires) : 'arg.none'
        if (sId !== 'arg.none' && oId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.moves_to', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
          })
        }
        continue
      }
    }
    if (vLem === 'leave' || vLem === 'exit') {
      const targetNom = cl.complements.find(c => c.kind === 'nominal')
      if (targetNom && !parseClockTime(targetNom.text)) {
        const tStrip = stripArticles(targetNom.text)
        const isHeldObject =
          vLem === 'leave' &&
          (wm?.reasonState?.premises ?? []).some(
            p => p?.rel === 'holds_at' && p.polarity > 0 && (stripArticles(p.rawSubject || p.subject) === tStrip || stripArticles(p.rawObject || p.object) === tStrip)
          )
        if (isHeldObject) {
          const itemId = findVisibleValueWire(targetNom.text, visibleWires)
          const agId = findVisibleValueWire(cleanSubj, visibleWires)
          if (itemId !== 'arg.none' && agId !== 'arg.none') {
            calls.push({
              type: 'tool.reason-assert',
              args: {rel: 'rel.holds_at', polarity: 'mod.neg', weight: 'wt.all', subject: itemId, object: agId, prop: 'arg.none'}
            })
            continue
          }
        }
        const sId = findVisibleValueWire(cleanSubj, visibleWires)
        const oId = findVisibleValueWire(targetNom.text, visibleWires)
        if (sId !== 'arg.none' && oId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.at_loc', polarity: 'mod.neg', weight: 'wt.all', subject: sId, object: oId, prop: 'arg.none'}
          })
          continue
        }
      }
    }
    if (['pick', 'grab', 'take', 'get'].includes(vLem) && cl.complements.length >= 1) {
      const item = cl.complements.find(c => c.kind === 'nominal' && !c.marker) || cl.complements.find(c => c.kind === 'nominal')
      if (item && !parseQuantityPhrase(item.text)) {
        const itemId = findVisibleValueWire(item.text, visibleWires)
        const agId = findVisibleValueWire(cleanSubj, visibleWires)
        if (itemId !== 'arg.none' && agId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.holds_at', polarity: 'mod.pos', weight: 'wt.all', subject: itemId, object: agId, prop: 'arg.none'}
          })
          continue
        }
      }
    }
    if (['drop', 'put', 'discard', 'place'].includes(vLem) && cl.complements.length >= 1) {
      const item = cl.complements.find(c => c.kind === 'nominal' && !c.marker)
      const intoLoc = cl.complements.find(c => c.kind === 'nominal' && ['in', 'into', 'on', 'inside', 'to'].includes(c.marker))
      if (item) {
        const itemId = findVisibleValueWire(item.text, visibleWires)
        if (intoLoc) {
          const locId = findVisibleValueWire(intoLoc.text, visibleWires)
          if (itemId !== 'arg.none' && locId !== 'arg.none') {
            calls.push({
              type: 'tool.reason-assert',
              args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: itemId, object: locId, prop: 'arg.none'}
            })
            continue
          }
        } else {
          const agId = findVisibleValueWire(cleanSubj, visibleWires)
          if (itemId !== 'arg.none' && agId !== 'arg.none') {
            calls.push({
              type: 'tool.reason-assert',
              args: {rel: 'rel.holds_at', polarity: 'mod.neg', weight: 'wt.all', subject: itemId, object: agId, prop: 'arg.none'}
            })
            continue
          }
        }
      }
    }

    // 5f. Simple copular / property / category / location rules ("Gary is green.", "The apple is in the kitchen.", "All white things are green.")
    if (vLem === 'be' && cl.complements.length >= 1 && !cl.subjectNP.conjunctiveModifiers?.length && !cl.subjectNP.hasFirstPersonPossessive) {
      const c0 = cl.complements[0]
      if (!conjConsequents.has(norm(c0.text)) && !parseClockTime(c0.text) && !parseQuantityPhrase(c0.text)) {
        const isQuantRule = /^(?:all|every|each|no|some|most)\b/i.test(sRaw.trim()) || /\bthings\b/i.test(sRaw)
        if ((!coveredPreparedValues.has(norm(c0.text)) && !coveredPreparedValues.has(stripArticles(c0.text))) || isQuantRule || ['in', 'at', 'on', 'inside'].includes(c0.marker)) {
          const rel = ['in', 'at', 'on', 'inside'].includes(c0.marker)
            ? 'rel.at_loc'
            : c0.kind === 'modifier'
              ? 'rel.has_prop'
              : /^(?:a|an)\s+/i.test(c0.text) || isQuantRule
                ? 'rel.is_a'
                : 'rel.has_prop'
          const sId = findVisibleValueWire(cleanSubj, visibleWires)
          const oId = findVisibleValueWire(c0.text, visibleWires)
          if (sId !== 'arg.none' && oId !== 'arg.none') {
            calls.push({
              type: 'tool.reason-assert',
              args: {rel, polarity: pol, weight: wt, subject: sId, object: oId, prop: 'arg.none'}
            })
          }
        }
      }
      continue
    }

    // 5g. Transitive relational facts in formal-rule deductive worlds ("The bear chases the mouse.", "The lion does not see the dog.")
    const inFormalRuleWorld =
      conjRules.length > 0 ||
      Boolean(excludeEmbeddedClaim?.isTruthFrame) ||
      (wm?.reasonState?.premises ?? []).some(p => Array.isArray(p?.antecedents) && p.antecedents.length >= 1)
    if (
      inFormalRuleWorld &&
      vLem &&
      !['be', 'have'].includes(vLem) &&
      cl.complements.length === 1 &&
      !cl.complements[0].marker &&
      !cl.subjectNP.hasFirstPersonPossessive &&
      !coveredPreparedValues.has(norm(cl.complements[0].text)) &&
      !parseClockTime(cl.complements[0].text) &&
      !parseQuantityPhrase(cl.complements[0].text)
    ) {
      const sId = findVisibleValueWire(cleanSubj, visibleWires)
      const oId = findVisibleValueWire(cl.complements[0].text, visibleWires)
      const pId = findVisibleValueWire(cl.verbText, visibleWires)
      if (sId !== 'arg.none' && oId !== 'arg.none') {
        calls.push({
          type: 'tool.reason-assert',
          args: {rel: 'rel.has_prop', polarity: pol, weight: wt, subject: sId, object: oId, prop: pId}
        })
      }
    }
  }

  return calls
}

function isPersonalOrBookingRecallQuery(partReading, lowWords, sessionState) {
  const hasBookingFacts = (sessionState?.facts ?? []).some(f => !f?.retracted && f?.role === 'booking')
  // Booking retrospective question ("What time did I settle on for the booking?", "How many people should the reservation be for?")
  if (
    hasBookingFacts &&
    (lowWords.some(w => FIRST_PERSON.has(w)) || lowWords.some(w => ['booking', 'reservation'].includes(w))) &&
    lowWords.some(w => ['decide', 'decided', 'settle', 'settled', 'choose', 'chose', 'pick', 'picked', 'book', 'booked', 'booking', 'reservation', 'end'].includes(w))
  ) {
    return {isRecall: true, isBooking: true}
  }

  // First-person personal attribute / episodic recall ("What do I do for work?", "What is my husband's job?", "Do I have any pets?", "Where did I go to college?")
  const clauses = extractReadingClauses(partReading)
  const hasFirstPersonTarget = clauses.some(
    cl =>
      cl.subjectNP?.isFirstPerson ||
      cl.subjectNP?.hasFirstPersonPossessive ||
      cl.complements?.some(
        c =>
          (c.words?.[0] && FIRST_PERSON.has(c.words[0].toLowerCase())) ||
          (c.possessorTokens?.[0] && FIRST_PERSON.has(c.possessorTokens[0].toLowerCase()))
      )
  )
  // Exclude graph/comparison queries like "Can I get from A to B?" or "Which one did I stay in longer?"
  const hasComp = lowWords.some(w => Boolean(comparativeOf(w)))
  const isGraphGet = lowWords.includes('from') && lowWords.includes('to') && lowWords.includes('get')
  if (hasFirstPersonTarget && !hasComp && !isGraphGet) {
    return {isRecall: true, isBooking: false}
  }
  return {isRecall: false, isBooking: false}
}

// Create the deterministic, zero-neural, zero-gold-access 13-tool policy driver.
function createPolicyFreeCeilingDriver(config) {
  const validFields = new Set(config.labels.field)

  return {
    mode: 'policy-free-ceiling',
    untrained: false,
    begin({reading: partReading, workingMemory: wm} = {}) {
      let plan = null
      let cursor = 0
      let pendingKbGet = null

      return (_enc, stepCtx = {}) => {
        const visible = stepCtx.allVisibleWires ?? []
        const sessionState = stepCtx.sessionState ?? createEmptySessionState()
        const stepNum = stepCtx.stepNumber ?? 1

        // Dynamic 2nd-step follow-up after `tool.knowledge-find` (check if batch wire has total > 0!)
        if (pendingKbGet) {
          const info = pendingKbGet
          pendingKbGet = null
          const batchWire = visible.find(w => w?.type === 'knowledge.batch' && w.id === info.batchId)
          const total = Number(batchWire ? get(batchWire, 'total') : 0)
          if (total > 0) {
            return {
              call: {
                type: 'tool.knowledge-get',
                args: {
                  batch: info.batchId,
                  field: info.field,
                  direction: info.direction
                }
              },
              stop: false
            }
          }
          // `knowledge-find` already emitted a clean `miss` abstention reply; stop cleanly.
          return {call: null, stop: true}
        }

        // Dynamic 2nd-step follow-up after `tool.reason-query`: render the newly emitted `verdict.<prevStep>` wire!
        const prevVerdictId = `verdict.${stepNum - 1}`
        if (plan && cursor === plan.length && plan.at(-1)?._renderVerdictNext) {
          plan.at(-1)._renderVerdictNext = false
          if (visible.some(w => w?.id === prevVerdictId)) {
            return {
              call: {
                type: 'tool.reason-render',
                args: {
                  format: 'rout.answer',
                  verdict: prevVerdictId,
                  focus: 'arg.none'
                }
              },
              stop: false
            }
          }
        }

        if (!plan) {
          plan = []
          const words = readingAllWords(partReading)
          const lowWords = words.map(norm).filter(Boolean)
          const sentenceAct = detectSentenceAct(partReading)
          const {relationalPair, embeddedClaim} = extractFramingAndRelationalTarget(partReading)

          const hasQuestionMark = words.includes('?') || (partReading?.[0]?.sourceOrder ?? []).some(o => o?.ask)
          const hasTruthColonHeader =
            lowWords.slice(0, 5).includes('true') &&
            lowWords.slice(0, 5).includes('false') &&
            (partReading?.[0]?.sourceOrder ?? []).some(o => o?.listSep === ':')
          const isBookingConstraintTurn =
            Boolean(wm?.preparedFacts?.some(f => f.isBookingSlot)) &&
            !isPersonalOrBookingRecallQuery(partReading, lowWords, sessionState).isBooking
          const isPoliteActionRequest =
            !embeddedClaim?.isTruthFrame &&
            Boolean(wm?.preparedFacts?.length) &&
            ['can', 'could', 'would', 'will'].includes(lowWords[0] || '') &&
            SECOND_PERSON.has(lowWords[1] || '')

          const isAnswerSeekingQuery =
            !isBookingConstraintTurn &&
            !isPoliteActionRequest &&
            (sentenceAct === 'interrogative' ||
              hasQuestionMark ||
              Boolean(embeddedClaim?.isTruthFrame) ||
              hasTruthColonHeader)

          if (!isAnswerSeekingQuery) {
            // Pure setup / statement / constraint part
            const setupCalls = buildSetupCallsForPart({
              partReading,
              wm,
              visibleWires: visible,
              validFields,
              maxSetupCalls: config.limit
            })
            if (setupCalls.length > 0) {
              plan.push(...setupCalls)
            } else {
              plan.push({
                type: 'tool.dialog-say',
                args: {
                  act: 'act.interest',
                  topic: 'topic.other',
                  tone: 'tone.neutral',
                  move: 'move.none',
                  field: 'arg.none',
                  kind: 'kind.none',
                  about: 'arg.none'
                }
              })
            }
          } else {
            // Answer-seeking query part!
            // 0. If the query part ALSO carries inline declarative setup premises before the question, commit up to 6 first
            const inlineSetup = buildSetupCallsForPart({
              partReading,
              wm,
              visibleWires: visible,
              validFields,
              excludeEmbeddedClaim: embeddedClaim,
              maxSetupCalls: 6
            })

            const recallCheck = isPersonalOrBookingRecallQuery(partReading, lowWords, sessionState)

            // 1. Check if `workingMemory.conclusions` (`@wm.c*`) already derived a grounded conclusion
            const nonUnknownConc = (wm?.conclusions ?? []).find(c => c.verdict !== 'unknown')
            const anyConc = nonUnknownConc ?? (wm?.conclusions ?? [])[0] ?? null

            if (anyConc && !(recallCheck.isRecall && anyConc.verdict === 'unknown')) {
              plan.push({
                type: 'tool.reason-render',
                args: {
                  format: 'rout.answer',
                  verdict: anyConc.id,
                  focus: 'arg.none'
                }
              })
            } else if (recallCheck.isRecall) {
              // 2. Personal / booking `tool.session-recall`
              plan.push(...inlineSetup)
              const askedField = inferAskedSessionField(lowWords, validFields) || 'preference'
              let roleId = 'arg.none'
              if (recallCheck.isBooking) {
                roleId = findVisibleValueWire('booking', visible)
                if (roleId === 'arg.none') {
                  // Look for `register.role.*` wire for `'booking'`
                  const regBooking = visible.find(
                    w => w?.type === 'vm.value' && norm(get(w, 'text')) === 'booking'
                  )
                  if (regBooking) roleId = regBooking.id
                }
              }
              plan.push({
                type: 'tool.session-recall',
                args: {
                  subject: 'party.user',
                  field: mapToMenuField(askedField, validFields),
                  role: roleId
                }
              })
            } else if (wm?.nothings?.length > 0) {
              // 3. Explicit scoped missing-information (`@wm.n*`)
              plan.push({
                type: 'tool.reason-render',
                args: {
                  format: 'rout.answer',
                  verdict: wm.nothings[0].id,
                  focus: 'arg.none'
                }
              })
            } else if (
              (sessionState?.reasonState?.premises?.length > 0 || inlineSetup.length > 0) &&
              (Boolean(embeddedClaim) ||
                Boolean(relationalPair) ||
                (sessionState?.reasonState?.premises ?? []).some(p => {
                  const ps = stripArticles(p?.rawSubject || p?.subject || '')
                  const po = stripArticles(p?.rawObject || p?.object || '')
                  return (ps && lowWords.some(w => ps.split(' ').includes(w))) || (po && lowWords.some(w => po.split(' ').includes(w)))
                }))
            ) {
              // 4. Symbolic solver query (`tool.reason-query` -> `tool.reason-render`)
              plan.push(...inlineSetup)
              const hasConn = (sessionState?.reasonState?.premises ?? []).some(p => p?.rel === 'connected_to')
              const asksBelief = lowWords.some(w => ['think', 'thinks', 'believe', 'believes', 'look'].includes(w))
              const op = asksBelief ? 'rop.belief' : lowWords[0] === 'where' ? 'rop.temporal' : 'rop.check'
              const rel = hasConn
                ? 'rel.connected_to'
                : lowWords[0] === 'where' || asksBelief
                  ? 'rel.at_loc'
                  : 'rel.has_prop'
              const sPhrase = embeddedClaim?.subject || relationalPair?.endpointA || ''
              const oPhrase = embeddedClaim?.object || relationalPair?.endpointB || ''
              const sId = findVisibleValueWire(sPhrase, visible, {allowFallbackAny: true})
              const oId = oPhrase ? findVisibleValueWire(oPhrase, visible) : 'arg.none'
              const qCall = {
                type: 'tool.reason-query',
                args: {
                  op,
                  rel,
                  subject: sId,
                  object: oId,
                  prop: 'arg.none'
                },
                _renderVerdictNext: true
              }
              plan.push(qCall)
            } else {
              // 5. Public / Lexical `knowledgeBase` lookup (`tool.knowledge-find` -> `tool.knowledge-get`),
              //    falling back to honest `tool.dialog-say(act.no-answer)` when no content query term exists.
              const {source, field, direction} = inferKbSourceAndField(lowWords)
              // Pick the most specific non-question content literal wire in `visible`
              const contentLiterals = visible
                .filter(w => w?.type === 'vm.value' && !w.slots?.some(([k]) => k === 'register'))
                .map(w => ({id: w.id, text: String(get(w, 'text') ?? '').trim()}))
                .filter(e => {
                  const lw = norm(e.text)
                  if (!lw || CLOSED_CLASS_WORDS.has(lw) || WH_WORDS.has(lw)) return false
                  const toks = lw.split(' ')
                  if (toks.every(t => CLOSED_CLASS_WORDS.has(t) || WH_WORDS.has(t))) return false
                  return true
                })
                .sort((a, b) => {
                  const aProper = /^[A-Z]/.test(a.text) && !WH_WORDS.has(norm(a.text.split(' ')[0])) ? 1 : 0
                  const bProper = /^[A-Z]/.test(b.text) && !WH_WORDS.has(norm(b.text.split(' ')[0])) ? 1 : 0
                  return bProper - aProper || b.text.length - a.text.length
                })

              if (contentLiterals.length > 0) {
                const findStep = plan.length + 1
                pendingKbGet = {
                  batchId: `batch.t${findStep}`,
                  field,
                  direction
                }
                plan.push({
                  type: 'tool.knowledge-find',
                  args: {
                    query: contentLiterals[0].id,
                    source
                  }
                })
              } else {
                plan.push({
                  type: 'tool.dialog-say',
                  args: {
                    act: 'act.no-answer',
                    topic: 'topic.other',
                    tone: 'tone.neutral',
                    move: 'move.none',
                    field: 'arg.none',
                    kind: 'kind.none',
                    about: 'arg.none'
                  }
                })
              }
            }
          }
        }

        if (cursor >= plan.length) {
          return {call: null, stop: true}
        }
        const nextCall = plan[cursor++]
        assert(ALLOWED_OPS.has(nextCall.type), `Ceiling driver emitted non-menu op: ${nextCall.type}`)
        return {call: {type: nextCall.type, args: nextCall.args}, stop: false}
      }
    }
  }
}

export async function runPolicyFreeToolCeiling({
  casesPath = DEFAULT_CASES_PATH,
  enableDeduction = true,
  outPath = null,
  predsOutPath = null
} = {}) {
  assert(existsSync(casesPath), `Missing cases JSONL at ${casesPath}`)
  const scorerPath = join(dirname(casesPath), 'score-vsallm-dev.mjs')
  assert(existsSync(scorerPath), `Missing official scorer at ${scorerPath}`)

  const env = await loadBrowserParityEnv()
  const kb = env.makeKb()
  const driver = createPolicyFreeCeilingDriver(env.config)
  const rawCases = readJsonl(casesPath)

  const preds = []
  for (const row of rawCases) {
    // STRICT ISOLATION: pass ONLY raw visitor turn strings (`turnsOnly`) into the rollout!
    const turnsOnly = [...(row.turns ?? [])]
    let sessionState = createEmptySessionState()
    let history = createEmptyHistory()
    let lastRes = null
    let convMs = 0

    for (const msg of turnsOnly) {
      lastRes = await runCognitiveTurn({
        message: msg,
        policy: driver,
        reader: env.reader,
        kb,
        config: env.config,
        sessionState,
        history,
        enableDeduction,
        maxCallsPerPart: env.config.limit,
        policyOrigin: 'policy-free-ceiling'
      })
      sessionState = lastRes.sessionState
      history = lastRes.history
      convMs += lastRes.exchange?.timings?.totalMs ?? 0
    }

    preds.push({
      id: row.id,
      reply: String(lastRes?.replyText ?? ''),
      ms: Number((lastRes?.exchange?.timings?.totalMs ?? convMs).toFixed(2)),
      convTotalMs: Number(convMs.toFixed(2))
    })
  }

  const tmpDir = mkdtempSync(join(tmpdir(), 'vsallm-ceiling-'))
  try {
    const tmpPreds = predsOutPath ? resolve(predsOutPath) : join(tmpDir, 'ceiling-preds.jsonl')
    const tmpReport = join(tmpDir, 'ceiling-report.json')
    writeFileSync(tmpPreds, preds.map(p => JSON.stringify(p)).join('\n') + '\n', 'utf8')

    const scorerStdout = execFileSync(
      process.execPath,
      [scorerPath, casesPath, tmpPreds, '--out', tmpReport],
      {encoding: 'utf8'}
    )
    const report = JSON.parse(readFileSync(tmpReport, 'utf8'))
    const annotated = {
      meter: 'policy-free-13-tool-ceiling',
      disclosure:
        'POLICY-FREE TOOL CEILING (zero neural policy; deterministic symbolic execution of VSA_LLM_OPS over Reading + knowledgeBase + buildWorkingMemory). Never report or credit as a learned model score.',
      deductionEnabled: enableDeduction,
      opsMenu: [...VSA_LLM_OPS],
      casesPath,
      ...report
    }

    if (outPath) {
      mkdirSync(dirname(resolve(outPath)), {recursive: true})
      writeFileSync(resolve(outPath), JSON.stringify(annotated, null, 2) + '\n', 'utf8')
    }

    return {report: annotated, scorerStdout, preds}
  } finally {
    rmSync(tmpDir, {recursive: true, force: true})
  }
}

if (import.meta.url === `file://${resolve(process.argv[1])}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def = null) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const casesPath = resolve(opt('--cases', DEFAULT_CASES_PATH))
  const outPath = opt('--out', null)
  const predsOutPath = opt('--preds', null)
  const enableDeduction = !args.includes('--no-deduction')

  const {scorerStdout} = await runPolicyFreeToolCeiling({
    casesPath,
    enableDeduction,
    outPath,
    predsOutPath
  })
  console.log('=== POLICY-FREE 13-TOOL CEILING (ZERO NEURAL POLICY — NOT A MODEL SCORE) ===')
  console.log(scorerStdout.trim())
  if (outPath) {
    console.log(`Saved policy-free ceiling report to ${resolve(outPath)}`)
  }
}
