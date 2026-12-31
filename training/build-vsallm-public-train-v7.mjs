#!/usr/bin/env node
// Track 1 · Verbatim Public-`train` Batch Builder & Dual-Oracle Verifier
// (`training/build-vsallm-public-train-v7.mjs` -> `runs/batches/vsallm-public-train-v7/`).
//
// Admits ONLY real human-worded conversations from permissive open-license public `train` splits
// that pass ALL FOUR gates:
//   1. Exhaustive Zero-Leak Gate: 0 item-ID, 0 normalized-turn, and 0 sliding 5-word span overlap
//      against `nlu-demo/benchmarks/webmeet/cases/**`, `eval/independent-everyday-val.jsonl`,
//      `PROPOSAL.md`, `opus-review.md`, and `astra-review.md`; plus 0 5-word overlap between `train` and `val`.
//   2. Live Cognitive Loop Gate: `runCognitiveTurn` (`Stage 2E-3` + `Track 4` 180,118-entity KB)
//      executes with 0 rejected tool outcomes using only `VSA_LLM_OPS` over visible wires.
//   3. Strict Upstream Gold Gate: `scoreSingleCase` (`score-vsallm-dev.mjs`) === `'right'` against
//      the exact upstream gold answer/verdict and rival answers (zero relaxed matching).
//   4. Episode Replay & Outcome Gate: `replayConversation` (`training/replay-and-pack.mjs`, including
//      `verifyReplayedTurnOutcome`) === `ok: true` with 0 contradictions and 0 Turn-0 collisions.

import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync} from 'node:fs'
import {cpus} from 'node:os'
import {dirname, join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads'
import {gunzipSync, gzipSync} from 'node:zlib'

import {compileVsaLlmMenu, VSA_LLM_OPS, KNOWLEDGE_FIELDS} from '../src/tools/menu.mjs'
import {
  openSyntaxReader,
  readVisitorMessage,
  projectPartReading,
  detectSentenceAct,
  isInterrogativePartReading,
  extractReadingClauses,
  extractFramingAndRelationalTarget,
  extractConjunctiveRulesFromReading
} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {runCognitiveTurn, encodePartForDecision} from '../src/cognitive/loop.mjs'
import {
  createKnowledgeBase,
  loadCommonsense,
  lookupKinshipTerm,
  parseSpatialComplement,
  comparativeOf,
  parseClockTime,
  parseQuantityPhrase,
  lookupUnit
} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {PERSONAL_ATTRIBUTE_NOUNS, FAVORITE_ATTRIBUTE_NOUNS} from '../src/kb/lexicon.mjs'
import {
  WH_WORDS,
  FIRST_PERSON,
  SECOND_PERSON,
  CLOSED_CLASS_WORDS,
  LEADING_ART
} from '../src/kb/grammar.mjs'
import {areFieldsCompatibleForRecall} from '../src/tools/session-facts.mjs'
import {get} from '../src/vsa/wires.mjs'
import {replayConversation} from './replay-and-pack.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../wireVM-webmeet')) ? resolve(ROOT, '..') : resolve(ROOT, '../..')

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const SCORER_PATH = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs')
const CHECK_BATCH_PY = resolve(SOPWORLDS, 'wireVM-webmeet/tools/check-batch.py')
const NLP_PYTHON = '/home/salboaie/nlp-venv/bin/python3'
const EXTRACTOR_PY = resolve(ROOT, 'training/extract-public-train-v7.py')

const TMP_EXTRACT_DIR = resolve(ROOT, 'runs/tmp-public-train-v7')
const DEFAULT_BATCH_OUT = resolve(ROOT, 'runs/batches/vsallm-public-train-v7')

const ALLOWED_OPS = new Set(VSA_LLM_OPS)

const norm = s =>
  String(s ?? '')
    .normalize('NFKC')
    .trim()
    .toLowerCase()
    .replace(/^[.,;:!?()[\]{}"'“”‘’]+|[.,;:!?()[\]{}"'“”‘’]+$/g, '')
    .replace(/\s+/g, ' ')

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

function stripArticles(s) {
  const toks = norm(s).split(' ').filter(Boolean)
  while (toks.length > 1 && LEADING_ART.has(toks[0])) toks.shift()
  return toks.join(' ')
}

function mapToMenuField(rawField, validFields) {
  const f = norm(rawField)
  if (validFields.has(f)) return `field.${f}`
  if (areFieldsCompatibleForRecall('preference', f)) return 'field.preference'
  if (areFieldsCompatibleForRecall('quantity', f)) return 'field.quantity'
  if (areFieldsCompatibleForRecall('location', f)) return 'field.location'
  if (areFieldsCompatibleForRecall('time', f)) return 'field.time'
  if (areFieldsCompatibleForRecall('stay', f)) return 'field.stay'
  if (areFieldsCompatibleForRecall('day', f)) return 'field.day'
  return 'field.preference'
}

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

// Classify which sessionState menu field a real human question asks for using ONLY
// syntacticChunker (`projectPartReading`) + `src/kb/` semantic predicates (ZERO open-class word lists).
async function inferSessionFieldFromReading(partReading, kb, validFields) {
  const proj = projectPartReading(partReading)
  const wordsLow = proj.contentWords.map(cw => cw.low.replace(/(?:'s|’s)$/u, ''))
  const lemmas = proj.contentLemmas ?? []
  const s0 = proj.sentences?.[0] ?? null

  for (const w of [...wordsLow, ...lemmas]) {
    if (Object.hasOwn(PERSONAL_ATTRIBUTE_NOUNS, w)) {
      const mapped = PERSONAL_ATTRIBUTE_NOUNS[w]
      if (validFields.has(mapped)) return mapped
    }
    if (Object.hasOwn(FAVORITE_ATTRIBUTE_NOUNS, w)) {
      return 'preference'
    }
  }

  if (s0?.howDegree === 'old') return 'age'
  if (s0?.howDegree === 'long') return 'stay'

  if (kb?.bookingSubslotConceptsOf) {
    const bList = [...(await kb.bookingSubslotConceptsOf([...wordsLow, ...lemmas]))]
    if (bList.some(k => areFieldsCompatibleForRecall('preference', k))) return 'preference'
    if (bList.some(k => areFieldsCompatibleForRecall('location', k))) return 'location'
    if (bList.some(k => areFieldsCompatibleForRecall('quantity', k))) return 'quantity'
  }

  for (const w of [...wordsLow, ...lemmas]) {
    if (w.startsWith('star') || w.startsWith('color') || w.startsWith('colou')) return 'preference'
    const u = lookupUnit(w)
    if (u?.scale === 'duration') return 'stay'
    if (u?.unit === 'person') return 'quantity'
    if (await kb?.classifyPriceTier?.(w)) return 'preference'
    if (await kb?.isKindOf?.(w, 'food_or_beverage')) return 'preference'
    if (await kb?.isKindOf?.(w, 'vehicle')) return 'preference'
    if (await kb?.isKindOf?.(w, 'animal')) return 'pet'
    if (await kb?.isKindOf?.(w, 'occupation')) return 'work'
    if (await kb?.isKindOf?.(w, 'sport_or_game')) return 'hobby'
  }

  for (const v of proj.verbMentions ?? []) {
    const vp = kb?.verbSemanticProfile ? await kb.verbSemanticProfile(v.lemma) : null
    if (!vp) continue
    if (vp.isEmployment) return 'work'
    if (vp.isResidence) return 'city'
    if (vp.isPreference) return 'likes'
  }

  if (s0?.howDegree === 'many') return 'quantity'
  if (s0?.howDegree === 'much') return 'money'
  if (s0?.whWord === 'where') return 'location'
  if (s0?.whWord === 'when') return 'schedule'
  return ''
}

// Build deterministic setup calls (`tool.session-remember` / `tool.reason-assert` / `tool.dialog-say`)
// from `partReading`, `wm`, and `visibleWires` using ONLY closed grammar/KB predicates (ZERO open-class word lists).
async function buildSetupCallsForPart({partReading, wm, visibleWires, validFields, kb, excludeEmbeddedClaim = null, maxSetupCalls = 10}) {
  const calls = []
  const proj = projectPartReading(partReading)

  // 1. Prepared session facts (`wm.preparedFacts`, covering personal told facts & booking slots)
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

  // Never emit `tool.reason-assert` on an interrogative part (`executor.mjs` rejects `interrogative-clause-cannot-be-stored`)!
  if (isInterrogativePartReading(partReading)) {
    return calls
  }

  // 2. Pure entity-declaration framing sentence ("G describes a graph among nodes 0, 1, ..., 7.")
  if (
    calls.length === 0 &&
    proj.declaredEntities?.length > 0 &&
    proj.sentences?.length > 0 &&
    proj.sentences.every(s => s.isEntityDeclaration)
  ) {
    const firstVm = findVisibleValueWire('', visibleWires, {allowFallbackAny: true})
    if (firstVm !== 'arg.none') {
      calls.push({
        type: 'tool.reason-assert',
        args: {
          rel: 'rel.is_a',
          polarity: 'mod.pos',
          weight: 'wt.all',
          subject: firstVm,
          object: firstVm,
          prop: 'arg.none'
        }
      })
      return calls
    }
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
        args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: sId, object: oId, prop: pId}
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
          rel: `rel.${rule.rel || 'has_prop'}`,
          polarity: rule.polarity === 'neg' ? 'mod.neg' : 'mod.pos',
          weight: rule.quantifier === 'never' ? 'wt.never' : 'wt.all',
          subject: sId,
          object: oId,
          prop: pId
        }
      })
    }
  }

  // 5. Declarative 3rd-person relational & story clauses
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

    const sTok0 = cl.subjectNP.rawTokens?.[0]?.toLowerCase() ?? ''
    const isNegQ = sTok0 === 'no'
    const cleanSubj = ['all', 'every', 'each', 'no'].includes(sTok0)
      ? cl.subjectNP.rawTokens.slice(1).join(' ').trim()
      : sRaw.trim()
    const pol = cl.negated || isNegQ ? 'mod.neg' : 'mod.pos'
    const wt = isNegQ ? 'wt.never' : sTok0 === 'some' ? 'wt.some' : sTok0 === 'most' ? 'wt.most' : 'wt.all'
    const vLem = cl.verbLemma || ''
    const vp = vLem && kb?.verbSemanticProfile ? await kb.verbSemanticProfile(vLem) : null
    const relConcepts = kb?.relationConceptsOf ? await kb.relationConceptsOf([vLem, ...proj.contentLemmas]) : new Set()

    // 5a. Graph connectivity (`rel.connected_to`)
    if (relConcepts.has('connectivity') || vLem.startsWith('connect')) {
      const toComp = cl.complements.find(c => c.marker === 'to' || c.marker === 'with') || cl.complements.at(-1)
      const weightComp = cl.complements.find(c => c !== toComp && c.marker === 'with' && /\d/.test(c.expandedText || c.text))
      if (toComp) {
        const sId = findVisibleValueWire(cleanSubj, visibleWires)
        const oId = findVisibleValueWire(toComp.expandedText || toComp.text, visibleWires)
        const pId = weightComp ? findVisibleValueWire(weightComp.expandedText || weightComp.text, visibleWires) : 'arg.none'
        if (sId !== 'arg.none' && oId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.connected_to', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
          })
          continue
        }
      }
    }

    // 5b. 2D Spatial predicate (`cl.spatialPredicate` or `parseSpatialComplement` on copular/positional clauses)
    const parsedSp =
      cl.spatialPredicate ||
      (vLem === 'be'
        ? parseSpatialComplement(
            cl.complements.map(c => (c.marker ? `${c.marker} ${c.expandedText || c.text}` : c.expandedText || c.text)).join(' ')
          )
        : null)
    if (parsedSp) {
      const sId = findVisibleValueWire(cleanSubj, visibleWires)
      const oId = findVisibleValueWire(parsedSp.object, visibleWires)
      const pId = findVisibleValueWire(parsedSp.spatial.canonical, visibleWires)
      if (sId !== 'arg.none' && oId !== 'arg.none') {
        calls.push({
          type: 'tool.reason-assert',
          args: {rel: 'rel.at_loc', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
        })
        continue
      }
    }

    // 5c. Copular kinship ("Alice is Bob's mother")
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
            args: {rel: 'rel.has_prop', polarity: pol, weight: pol === 'mod.neg' ? wt : 'wt.all', subject: sId, object: oId, prop: pId}
          })
          continue
        }
      }
    }

    // 5d. Comparative ("A is bigger than B" / containment)
    const thanComp = cl.complements.find(c => c.marker === 'than')
    if (thanComp) {
      const adjComp = cl.complements.find(c => c !== thanComp)
      const sId = findVisibleValueWire(cleanSubj, visibleWires)
      const oId = findVisibleValueWire(thanComp.text, visibleWires)
      const pId = adjComp?.text ? findVisibleValueWire(adjComp.text, visibleWires) : 'arg.none'
      if (sId !== 'arg.none' && oId !== 'arg.none') {
        calls.push({
          type: 'tool.reason-assert',
          args: {rel: 'rel.more_than', polarity: pol, weight: 'wt.all', subject: sId, object: oId, prop: pId}
        })
        continue
      }
    }

    // 5e. Movement / location transfer / object pickup-drop (`ToMi`, `bAbI`)
    const inToComp = cl.complements.find(c => c.kind === 'nominal' && ['to', 'into', 'in', 'inside'].includes(c.marker))
    const directNom = cl.complements.find(c => c.kind === 'nominal' && !c.marker && !CLOSED_CLASS_WORDS.has(norm(c.text)))
    if (vp?.isScheduleOrMotion || (inToComp && vLem !== 'be')) {
      if (directNom && inToComp) {
        // Transitive object move ("Carter moved the potato to the green envelope.")
        const itemId = findVisibleValueWire(directNom.text, visibleWires)
        const destId = findVisibleValueWire(inToComp.text, visibleWires)
        if (itemId !== 'arg.none' && destId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {rel: 'rel.moves_to', polarity: pol, weight: 'wt.all', subject: itemId, object: destId, prop: 'arg.none'}
          })
          continue
        }
      }
      const dest = inToComp || directNom
      if (dest && !parseQuantityPhrase(dest.text) && !parseClockTime(dest.text)) {
        const sId = findVisibleValueWire(cleanSubj, visibleWires)
        const oId = findVisibleValueWire(dest.text, visibleWires)
        const isDeparture = vp?.polarityDelta < 0 && !inToComp
        if (sId !== 'arg.none' && oId !== 'arg.none') {
          calls.push({
            type: 'tool.reason-assert',
            args: {
              rel: isDeparture ? 'rel.at_loc' : 'rel.moves_to',
              polarity: isDeparture ? 'mod.neg' : pol,
              weight: 'wt.all',
              subject: sId,
              object: oId,
              prop: 'arg.none'
            }
          })
          continue
        }
      }
    }

    // 5f. Copular category / property / location ("Gary is white.", "The potato is in the green suitcase.")
    if (vLem === 'be' && cl.complements.length >= 1 && !cl.subjectNP.conjunctiveModifiers?.length && !cl.subjectNP.hasFirstPersonPossessive) {
      const c0 = cl.complements[0]
      if (!conjConsequents.has(norm(c0.text))) {
        const isLoc = ['in', 'at', 'on', 'inside'].includes(c0.marker)
        const isQuantRule = ['all', 'every', 'each', 'no', 'some', 'most'].includes(sTok0)
        if (isLoc || isQuantRule || (!coveredPreparedValues.has(norm(c0.text)) && !coveredPreparedValues.has(stripArticles(c0.text)))) {
          const c0Tok0 = norm(c0.text).split(' ')[0]
          const rel = isLoc
            ? 'rel.at_loc'
            : c0.kind === 'modifier'
              ? 'rel.has_prop'
              : c0.kind === 'nominal' || LEADING_ART.has(c0Tok0) || isQuantRule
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
        continue
      }
    }

    // 5g. General 3rd-person narrative / story / formal-rule clause (`GSM8K`, `Calc-MAWPS`, `TRACIE`, `ProofWriter`, `SpaRTUN`)
    // Persists both relational premise and `committedStorySentences` into `sessionState.toldFacts`!
    if (
      calls.length === 0 &&
      vLem &&
      cl.complements.length >= 1 &&
      !cl.subjectNP.hasFirstPersonPossessive &&
      !['there', 'it'].includes(norm(cleanSubj))
    ) {
      const comp = cl.complements[0]
      const sId = findVisibleValueWire(cleanSubj, visibleWires)
      const oId = findVisibleValueWire(comp.expandedText || comp.text, visibleWires)
      const pId = cl.verbText ? findVisibleValueWire(cl.verbText, visibleWires) : 'arg.none'
      if (sId !== 'arg.none' && oId !== 'arg.none' && sId !== oId) {
        calls.push({
          type: 'tool.reason-assert',
          args: {rel: 'rel.has_prop', polarity: pol, weight: wt, subject: sId, object: oId, prop: pId}
        })
      }
    }
  }

  return calls
}

// Create a scripted policy driver that executes an explicit `partCalls` plan on a single turn
function createScriptedTurnPolicy(plannedPartCalls) {
  let partCursor = 0
  return {
    mode: 'v7-oracle-trajectory',
    untrained: false,
    begin() {
      const callsForPart = plannedPartCalls[partCursor++] ?? []
      let stepIdx = 0
      return () => {
        if (stepIdx >= callsForPart.length) return {call: null, stop: true}
        const nextCall = callsForPart[stepIdx++]
        assert(ALLOWED_OPS.has(nextCall.type), `Non-menu op ${nextCall.type}`)
        return {call: nextCall, stop: false}
      }
    }
  }
}

// Execute a single setup turn dynamically and return `{ok, res, partCalls, sessionState, history, committedFacts}`
async function runDynamicSetupTurn({say, sessionState, history, config, reader, kb, validFields}) {
  const readRes = readVisitorMessage(say, reader)
  const plannedByPart = []
  const turnIndex = sessionState.turnIndex ?? history.length

  // Build setup calls per part using a live rollout policy so multi-part messages see intra-turn state updates!
  const recordedPartCalls = []
  let hadRejection = false
  const policy = {
    mode: 'v7-setup-driver',
    untrained: false,
    begin({reading: partReading, workingMemory: wm} = {}) {
      let plan = null
      let cursor = 0
      const pIdx = recordedPartCalls.length
      recordedPartCalls.push([])

      // Note: policy step callback in `runCognitiveTurn` is synchronous, so precompute async KB hints beforehand if needed
      return (_enc, stepCtx = {}) => {
        if (!plan) {
          plan = plannedByPart[pIdx] ?? []
        }
        if (cursor >= plan.length) return {call: null, stop: true}
        const c = plan[cursor++]
        recordedPartCalls[pIdx].push(c)
        return {call: c, stop: false}
      }
    }
  }

  // Pre-compute `plannedByPart` asynchronously with `buildWorkingMemory` + `encodePartForDecision`
  let probeState = {...sessionState, turnIndex}
  for (let pIdx = 0; pIdx < readRes.parts.length; pIdx++) {
    const partReading = readRes.parts[pIdx]
    const partHistory =
      pIdx > 0
        ? [...history, {turn: turnIndex, reading: readRes.parts.slice(0, pIdx).flat(), calls: [], sameTurnPrefix: true}]
        : history
    const wm = await buildWorkingMemory({
      sessionState: probeState,
      history: partHistory,
      partReading,
      kb,
      enableDeduction: true
    })
    const encoded = encodePartForDecision(config, probeState, history, partReading, wm)
    let pCalls = await buildSetupCallsForPart({
      partReading,
      wm,
      visibleWires: encoded.allVisibleWires,
      validFields,
      kb,
      maxSetupCalls: config.limit
    })
    if (pCalls.length === 0) {
      pCalls = [
        {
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
        }
      ]
    }
    plannedByPart.push(pCalls)
  }

  let res = await runCognitiveTurn({
    message: say,
    policy,
    reader,
    kb,
    config,
    sessionState,
    history,
    enableDeduction: true,
    maxCallsPerPart: config.limit,
    policyOrigin: 'v7-setup'
  })

  // If a heuristic 3rd-person `tool.reason-assert` on an arithmetic/conversational setup clause was rejected
  // (e.g. `cross-clause-merged-assert-rejected` when no relational triple exists), check if retrying pure `dialog-say` is needed —
  // NO: never disguise an unstored premise turn as `dialog-say`! Only drop the rejected call if OTHER valid state calls in the part succeeded.
  if (res.exchange.outcomes.some(o => o.status === 'rejected')) {
    const filteredPlan = res.exchange.partTraces.map(pt =>
      pt.steps
        .filter(st => st.outcome && st.outcome.status !== 'rejected' && ALLOWED_OPS.has(st.action))
        .map(st => ({type: st.action, args: st.args}))
    )
    const hasAnyRemainingStateCall = filteredPlan.some(pl => pl.length > 0)
    if (!hasAnyRemainingStateCall) {
      return {ok: false, reason: `setup_call_rejected:${res.exchange.outcomes.find(o => o.status === 'rejected')?.reason || 'invalid'}`}
    }
    res = await runCognitiveTurn({
      message: say,
      policy: createScriptedTurnPolicy(filteredPlan),
      reader,
      kb,
      config,
      sessionState,
      history,
      enableDeduction: true,
      maxCallsPerPart: config.limit,
      policyOrigin: 'v7-setup'
    })
    if (res.exchange.outcomes.some(o => o.status === 'rejected')) {
      hadRejection = true
    }
  }

  if (hadRejection || res.exchange.outcomes.some(o => o.status === 'rejected')) {
    return {ok: false, reason: 'setup_call_rejected'}
  }

  const finalPartCalls = res.exchange.partTraces.map(pt =>
    pt.steps.filter(st => st.outcome && ALLOWED_OPS.has(st.action)).map(st => ({type: st.action, args: st.args}))
  )
  return {
    ok: true,
    res,
    partCalls: finalPartCalls,
    sessionState: res.sessionState,
    history: res.history
  }
}

// Verify a complete authored conversation through BOTH `scoreSingleCase` AND `replayConversation` (`verifyReplayedTurnOutcome`)
async function finalizeAndVerifyConversation({
  cand,
  authoredTurns,
  finalReplyText,
  goldKind,
  goldAnswers,
  rivalAnswers,
  expectedVerdict = null,
  expectedAnswer = null,
  scoreSingleCase,
  config,
  reader,
  kb
}) {
  const scorerCase = {
    id: cand.id,
    kind: cand.kind === 'public_knowledge' ? 'public_after_told_facts' : cand.kind,
    turns: authoredTurns.map(t => t.say),
    goldKind:
      goldKind === 'abstain'
        ? 'untold_personal'
        : goldKind === 'no_answer'
          ? 'no_answer'
          : goldKind,
    goldAnswers: goldAnswers ?? [],
    rivalAnswers: rivalAnswers ?? []
  }

  if (goldKind === 'no_answer') {
    // Honest KB abstention: verify reply explicitly states don't know / no record / no information AND asserts 0 rivals or concrete guesses!
    const lowR = String(finalReplyText ?? '').toLowerCase()
    const isHonestKbMiss =
      lowR.includes("don't have a public record") ||
      lowR.includes("don't have information about that") ||
      lowR.includes("haven't told me")
    if (!isHonestKbMiss) {
      return {ok: false, reason: 'kb_abstention_reply_invalid'}
    }
  } else {
    const verdict = scoreSingleCase(scorerCase, {reply: finalReplyText})
    if (verdict !== 'right') {
      return {ok: false, reason: `gold_scorer_${verdict}`}
    }
  }

  const replayGoldKind =
    goldKind === 'untold_personal'
      ? 'abstain'
      : goldKind === 'open_world_unknown'
        ? 'abstain'
        : goldKind

  const convObj = {
    id: cand.id,
    kind: cand.kind,
    group: cand.group,
    sourceDataset: cand.sourceDataset,
    sourceSplit: 'train',
    sourceLicense: cand.sourceLicense,
    sourceItemId: cand.sourceItemId,
    goldKind: replayGoldKind,
    ...(expectedVerdict !== null ? {expectedVerdict} : {}),
    ...(expectedAnswer !== null ? {expectedAnswer} : {}),
    goldAnswers: goldAnswers ?? [],
    rivalAnswers: rivalAnswers ?? [],
    turns: authoredTurns
  }

  const rep = await replayConversation(convObj, {
    config,
    reader,
    kb,
    enableDeduction: true
  })
  if (!rep.ok) {
    const firstReason = Object.keys(rep.droppedReasons ?? {})[0] || 'replay_failed'
    return {ok: false, reason: `replay_rejected:${firstReason}`}
  }
  return {
    ok: true,
    conv: convObj,
    replyText: finalReplyText,
    stepSignatures: rep.steps.map(st => ({
      sig: st.inputSignature,
      ops: st.decisions.map(d => d.call?.type ?? 'STOP').join('>')
    }))
  }
}

// Worker process evaluation for one candidate item
async function evaluateCandidate(cand, env) {
  const {config, reader, kb, validFields, scoreSingleCase, personaQuestionsByField, kbAbstentionBudget} = env

  // =========================================================================
  // GROUP 1: PersonaChat train (`needsPersonaQuestionPairing: true`)
  // =========================================================================
  if (cand.needsPersonaQuestionPairing) {
    let sessionState = createEmptySessionState()
    let history = createEmptyHistory()
    const authoredTurns = []
    const toldFacts = []

    for (const pSay of cand.turns.slice(0, 6)) {
      if (authoredTurns.length >= 4) break
      const st = await runDynamicSetupTurn({say: pSay, sessionState, history, config, reader, kb, validFields})
      if (!st.ok) continue
      const hasRemember = st.partCalls.some(pc => pc.some(c => c.type === 'tool.session-remember'))
      if (!hasRemember) continue
      const prevIds = new Set(toldFacts.map(f => f.id))
      const newFacts = (st.sessionState.facts ?? []).filter(f => !f.retracted && !prevIds.has(f.id))
      if (newFacts.length === 0) continue
      sessionState = st.sessionState
      history = st.history
      authoredTurns.push({say: pSay, partCalls: st.partCalls})
      for (const nf of newFacts) toldFacts.push(nf)
    }

    if (authoredTurns.length < 2 || toldFacts.length < 2) {
      return {ok: false, reason: 'insufficient_persona_facts'}
    }

    // Optional interleaved 0-fact conversational remark (`tool.dialog-say`) on ~25% of items
    if (cand.remarks?.length > 0 && Number(cand.id.slice(-3)) % 4 === 0) {
      const rSay = cand.remarks[0]
      const rRead = readVisitorMessage(rSay, reader)
      const rWm = await buildWorkingMemory({sessionState, history, partReading: rRead.parts[0], kb, enableDeduction: true})
      if ((rWm.preparedFacts?.length ?? 0) === 0 && rRead.parts.length === 1) {
        const sayPlan = [
          [
            {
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
            }
          ]
        ]
        const rRes = await runCognitiveTurn({
          message: rSay,
          policy: createScriptedTurnPolicy(sayPlan),
          reader,
          kb,
          config,
          sessionState,
          history,
          enableDeduction: true,
          maxCallsPerPart: config.limit
        })
        if (!rRes.exchange.outcomes.some(o => o.status === 'rejected')) {
          sessionState = rRes.sessionState
          history = rRes.history
          authoredTurns.push({say: rSay, partCalls: sayPlan})
        }
      }
    }

    const activeFacts = (sessionState.facts ?? []).filter(f => !f.retracted && !f.role)
    if (activeFacts.length < 2) {
      return {ok: false, reason: 'insufficient_self_persona_facts'}
    }

    const wantUntoldAbstain = Number(cand.id.slice(-2)) % 5 === 0
    if (wantUntoldAbstain) {
      const candidateUntoldFields = ['pet', 'work', 'city', 'hobby', 'age'].filter(
        uf =>
          (personaQuestionsByField.get(uf)?.length ?? 0) > 0 &&
          !(sessionState.facts ?? []).some(f => !f.retracted && areFieldsCompatibleForRecall(uf, f.field, f.semanticCategory))
      )
      for (const uf of candidateUntoldFields) {
        const qList = personaQuestionsByField.get(uf)
        const qSay = qList[Number(cand.id.slice(-4)) % qList.length]
        const qRead = readVisitorMessage(qSay, reader)
        if (qRead.parts.length !== 1) continue
        const qPlan = [[{type: 'tool.session-recall', args: {subject: 'party.user', field: mapToMenuField(uf, validFields), role: 'arg.none'}}]]
        const qRes = await runCognitiveTurn({
          message: qSay,
          policy: createScriptedTurnPolicy(qPlan),
          reader,
          kb,
          config,
          sessionState,
          history,
          enableDeduction: true,
          maxCallsPerPart: config.limit
        })
        if (qRes.exchange.outcomes.some(o => o.status === 'rejected')) continue
        const rivals = [...new Set(activeFacts.map(f => String(f.value ?? '').trim()).filter(Boolean))]
        const fin = await finalizeAndVerifyConversation({
          cand,
          authoredTurns: [...authoredTurns, {say: qSay, partCalls: qPlan}],
          finalReplyText: qRes.replyText,
          goldKind: 'untold_personal',
          goldAnswers: [],
          rivalAnswers: rivals,
          scoreSingleCase,
          config,
          reader,
          kb
        })
        if (fin.ok) return fin
      }
      return {ok: false, reason: 'no_matching_untold_persona_question'}
    }

    // Positive persona recall: test active self facts against matching real human PersonaChat questions
    for (const targetFact of activeFacts) {
      const menuF = mapToMenuField(targetFact.field, validFields).replace(/^field\./, '')
      const qList = personaQuestionsByField.get(menuF) ?? personaQuestionsByField.get(targetFact.field) ?? []
      if (!qList.length) continue
      const startIdx = Number(cand.id.slice(-4)) % qList.length
      for (let attempt = 0; attempt < Math.min(4, qList.length); attempt++) {
        const qSay = qList[(startIdx + attempt * 7) % qList.length]
        const qRead = readVisitorMessage(qSay, reader)
        if (qRead.parts.length !== 1) continue
        const qPlan = [[{type: 'tool.session-recall', args: {subject: 'party.user', field: `field.${menuF}`, role: 'arg.none'}}]]
        const qRes = await runCognitiveTurn({
          message: qSay,
          policy: createScriptedTurnPolicy(qPlan),
          reader,
          kb,
          config,
          sessionState,
          history,
          enableDeduction: true,
          maxCallsPerPart: config.limit
        })
        if (qRes.exchange.outcomes.some(o => o.status === 'rejected')) continue
        const goldVal = String(targetFact.value ?? '').trim()
        const rivals = activeFacts
          .filter(f => f !== targetFact)
          .map(f => String(f.value ?? '').trim())
          .filter(v => v && !goldVal.toLowerCase().includes(v.toLowerCase()) && !v.toLowerCase().includes(goldVal.toLowerCase()))
        if (!goldVal || rivals.length === 0) continue
        const fin = await finalizeAndVerifyConversation({
          cand,
          authoredTurns: [...authoredTurns, {say: qSay, partCalls: qPlan}],
          finalReplyText: qRes.replyText,
          goldKind: 'answer',
          goldAnswers: [goldVal],
          rivalAnswers: rivals,
          expectedAnswer: goldVal,
          scoreSingleCase,
          config,
          reader,
          kb
        })
        if (fin.ok) return fin
      }
    }
    return {ok: false, reason: 'persona_recall_mismatch'}
  }

  // =========================================================================
  // Common Setup Rollout for Groups 2, 3, 4, 5 (`turns[0 .. T-2]`)
  // =========================================================================
  let sessionState = createEmptySessionState()
  let history = createEmptyHistory()
  const authoredTurns = []
  const rawTurns = cand.turns ?? []
  if (!rawTurns.length) return {ok: false, reason: 'empty_turns'}

  for (let ti = 0; ti < rawTurns.length - 1; ti++) {
    const st = await runDynamicSetupTurn({
      say: rawTurns[ti],
      sessionState,
      history,
      config,
      reader,
      kb,
      validFields
    })
    if (!st.ok) return st
    sessionState = st.sessionState
    history = st.history
    authoredTurns.push({say: rawTurns[ti], partCalls: st.partCalls})
  }

  const finalSay = rawTurns.at(-1)
  const finalRead = readVisitorMessage(finalSay, reader)
  const turnIndex = sessionState.turnIndex ?? history.length

  // =========================================================================
  // GROUP 4: Encyclopedic KB (`WebQuestions train` & `NQ Open train`)
  // =========================================================================
  if (cand.group === 'encyclopedic_kb') {
    if (finalRead.parts.length !== 1) return {ok: false, reason: 'multipart_kb_question_skipped'}
    const partReading = finalRead.parts[0]
    const wm = await buildWorkingMemory({sessionState, history, partReading, kb, enableDeduction: true})
    const encoded = encodePartForDecision(config, {...sessionState, turnIndex}, history, partReading, wm)
    const precedingRivals = (sessionState.facts ?? [])
      .filter(f => !f.retracted)
      .map(f => String(f.value ?? '').trim())
      .filter(v => v && !cand.goldAnswers.some(g => g.toLowerCase().includes(v.toLowerCase()) || v.toLowerCase().includes(g.toLowerCase())))

    // 1. Check if `wm.conclusions` already has a public conclusion matching gold
    for (const conc of wm.conclusions ?? []) {
      if (conc.verdict === 'unknown') continue
      const plan = [[{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: conc.id, focus: 'arg.none'}}]]
      const qRes = await runCognitiveTurn({
        message: finalSay,
        policy: createScriptedTurnPolicy(plan),
        reader,
        kb,
        config,
        sessionState,
        history,
        enableDeduction: true,
        maxCallsPerPart: config.limit
      })
      if (!qRes.exchange.outcomes.some(o => o.status === 'rejected')) {
        const fin = await finalizeAndVerifyConversation({
          cand,
          authoredTurns: [...authoredTurns, {say: finalSay, partCalls: plan}],
          finalReplyText: qRes.replyText,
          goldKind: 'answer',
          goldAnswers: cand.goldAnswers,
          rivalAnswers: precedingRivals,
          scoreSingleCase,
          config,
          reader,
          kb
        })
        if (fin.ok) return fin
      }
    }

    // 2. Filter to clean 1..5-word entity `vm.value` wires, rank via memoized `kb.findAcrossDomains`, and test top KB hits!
    const hintNorm = norm(cand.subjectHint || '')
    const candidateEntityWires = encoded.partInput.wires
      .filter(w => w?.type === 'vm.value')
      .map(w => ({id: w.id, text: String(get(w, 'text') ?? '').trim(), low: norm(get(w, 'text'))}))
      .filter(w => {
        if (!w.low || CLOSED_CLASS_WORDS.has(w.low) || WH_WORDS.has(w.low)) return false
        const toks = w.low.split(' ').filter(Boolean)
        if (toks.length === 0 || toks.length > 5) return false
        if (WH_WORDS.has(toks[0]) || WH_WORDS.has(toks.at(-1))) return false
        if (CLOSED_CLASS_WORDS.has(toks.at(-1))) return false
        if (CLOSED_CLASS_WORDS.has(toks[0]) && !LEADING_ART.has(toks[0])) return false
        return !toks.every(t => CLOSED_CLASS_WORDS.has(t) || WH_WORDS.has(t))
      })

    const kbRankedWires = []
    for (const w of candidateEntityWires) {
      const fRes = await kb.findAcrossDomains(w.text, 'knowledge.general')
      const tokCount = stripArticles(w.low).split(' ').filter(Boolean).length
      const exactHint = hintNorm && (w.low === hintNorm || stripArticles(w.low) === stripArticles(hintNorm)) ? 1 : 0
      const subHint = hintNorm && (hintNorm.includes(w.low) || w.low.includes(hintNorm)) ? 1 : 0
      kbRankedWires.push({
        ...w,
        kbRes: fRes,
        hasHit: fRes.status === 'found' && Number(fRes.total) > 0,
        minP: Number.isFinite(fRes.minPriority) ? Number(fRes.minPriority) : 99,
        tokCount,
        exactHint,
        subHint
      })
    }
    kbRankedWires.sort(
      (a, b) =>
        Number(b.hasHit) - Number(a.hasHit) ||
        b.exactHint - a.exactHint ||
        a.minP - b.minP ||
        b.tokCount - a.tokCount ||
        b.subHint - a.subHint
    )

    const proj = projectPartReading(partReading)
    const qLemmas = new Set(proj.contentLemmas ?? [])
    const candidateKbFields = []
    for (const kf of KNOWLEDGE_FIELDS) {
      const bare = kf.slice(3)
      if (bare === 'other') continue
      if (qLemmas.has(bare) || (typeof kb.questionMatchesKbField === 'function' && (await kb.questionMatchesKbField(kf, proj, [])))) {
        candidateKbFields.push(kf)
      }
    }
    candidateKbFields.push('kb.other')

    for (const cw of kbRankedWires.filter(x => x.hasHit).slice(0, 4)) {
      for (const field of candidateKbFields) {
        const plan = [
          [
            {type: 'tool.knowledge-find', args: {query: cw.id, source: 'knowledge.general'}},
            {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field, direction: 'direction.out'}}
          ]
        ]
        const qRes = await runCognitiveTurn({
          message: finalSay,
          policy: createScriptedTurnPolicy(plan),
          reader,
          kb,
          config,
          sessionState,
          history,
          enableDeduction: true,
          maxCallsPerPart: config.limit
        })
        if (qRes.exchange.outcomes.some(o => o.status === 'rejected' || o.status === 'miss')) continue
        const fin = await finalizeAndVerifyConversation({
          cand,
          authoredTurns: [...authoredTurns, {say: finalSay, partCalls: plan}],
          finalReplyText: qRes.replyText,
          goldKind: 'answer',
          goldAnswers: cand.goldAnswers,
          rivalAnswers: precedingRivals,
          scoreSingleCase,
          config,
          reader,
          kb
        })
        if (fin.ok) return fin
      }
    }

    // 3. Honest KB abstention (`~400` total across workers): ONLY when queried entity or relation is genuinely absent from KB!
    if (kbAbstentionBudget.count < kbAbstentionBudget.max && kbRankedWires.length > 0) {
      const hintWire =
        kbRankedWires.find(w => w.exactHint === 1) ??
        (!hintNorm && kbRankedWires.every(w => !w.hasHit) ? kbRankedWires.sort((a, b) => b.tokCount - a.tokCount)[0] : null)
      if (hintWire) {
        const findRes = hintWire.kbRes
        if (findRes.status === 'miss' || !findRes.total) {
          // Entity genuinely absent from all 180,118 KB shards -> `[knowledge-find]` + `STOP`
          const missPlan = [[{type: 'tool.knowledge-find', args: {query: hintWire.id, source: 'knowledge.general'}}]]
          const qRes = await runCognitiveTurn({
            message: finalSay,
            policy: createScriptedTurnPolicy(missPlan),
            reader,
            kb,
            config,
            sessionState,
            history,
            enableDeduction: true,
            maxCallsPerPart: config.limit
          })
          if (!qRes.exchange.outcomes.some(o => o.status === 'rejected')) {
            const fin = await finalizeAndVerifyConversation({
              cand: {...cand, id: `${cand.id}-abstain`},
              authoredTurns: [...authoredTurns, {say: finalSay, partCalls: missPlan}],
              finalReplyText: qRes.replyText,
              goldKind: 'no_answer',
              goldAnswers: [],
              rivalAnswers: precedingRivals,
              scoreSingleCase,
              config,
              reader,
              kb
            })
            if (fin.ok) {
              kbAbstentionBudget.count++
              return {...fin, isKbAbstention: true}
            }
          }
        } else if (hintWire.minP <= 1 && Array.isArray(findRes.records)) {
          const blob = JSON.stringify(findRes.records).toLowerCase()
          const goldPresentAnywhere = cand.goldAnswers.some(ga => blob.includes(String(ga).toLowerCase()))
          if (!goldPresentAnywhere) {
            const relMissPlan = [
              [
                {type: 'tool.knowledge-find', args: {query: hintWire.id, source: 'knowledge.general'}},
                {type: 'tool.knowledge-get', args: {batch: 'batch.t1', field: 'kb.other', direction: 'direction.out'}}
              ]
            ]
            const qRes = await runCognitiveTurn({
              message: finalSay,
              policy: createScriptedTurnPolicy(relMissPlan),
              reader,
              kb,
              config,
              sessionState,
              history,
              enableDeduction: true,
              maxCallsPerPart: config.limit
            })
            if (
              !qRes.exchange.outcomes.some(o => o.status === 'rejected') &&
              qRes.exchange.outcomes.at(-1)?.guardrailBlocked
            ) {
              const fin = await finalizeAndVerifyConversation({
                cand: {...cand, id: `${cand.id}-relmiss`},
                authoredTurns: [...authoredTurns, {say: finalSay, partCalls: relMissPlan}],
                finalReplyText: qRes.replyText,
                goldKind: 'no_answer',
                goldAnswers: [],
                rivalAnswers: precedingRivals,
                scoreSingleCase,
                config,
                reader,
                kb
              })
              if (fin.ok) {
                kbAbstentionBudget.count++
                return {...fin, isKbAbstention: true}
              }
            }
          }
        }
      }
    }

    return {ok: false, reason: 'kb_gold_not_found'}
  }

  // =========================================================================
  // GROUP 2: MultiWOZ 2.2 & DSTC8 SGD Booking & Slot-Change Conversations
  // =========================================================================
  if (cand.group === 'booking_slots') {
    if (finalRead.parts.length !== 1) return {ok: false, reason: 'multipart_booking_query_skipped'}
    const partReading = finalRead.parts[0]
    const wm = await buildWorkingMemory({sessionState, history, partReading, kb, enableDeduction: true})
    const encoded = encodePartForDecision(config, {...sessionState, turnIndex}, history, partReading, wm)
    const inferredF = (await inferSessionFieldFromReading(partReading, kb, validFields)) || cand.targetSlotKind || 'preference'
    const menuField = mapToMenuField(inferredF, validFields)
    let roleId = findVisibleValueWire('booking', encoded.allVisibleWires)
    if (roleId === 'arg.none') {
      const regBooking = encoded.allVisibleWires.find(w => w?.type === 'vm.value' && norm(get(w, 'text')) === 'booking')
      if (regBooking) roleId = regBooking.id
    }
    const plan = [[{type: 'tool.session-recall', args: {subject: 'party.user', field: menuField, role: roleId}}]]
    const qRes = await runCognitiveTurn({
      message: finalSay,
      policy: createScriptedTurnPolicy(plan),
      reader,
      kb,
      config,
      sessionState,
      history,
      enableDeduction: true,
      maxCallsPerPart: config.limit
    })
    if (qRes.exchange.outcomes.some(o => o.status === 'rejected')) {
      return {ok: false, reason: 'booking_recall_rejected'}
    }
    return finalizeAndVerifyConversation({
      cand,
      authoredTurns: [...authoredTurns, {say: finalSay, partCalls: plan}],
      finalReplyText: qRes.replyText,
      goldKind: cand.goldKind,
      goldAnswers: cand.goldAnswers,
      rivalAnswers: cand.rivalAnswers,
      expectedAnswer: cand.goldAnswers?.[0] ?? null,
      scoreSingleCase,
      config,
      reader,
      kb
    })
  }

  // =========================================================================
  // GROUPS 3 & 5: Story Arithmetic, Deductive Rules, Graphs, Spatial, Temporal & Beliefs
  // =========================================================================
  // Build per-part plan on `finalSay` (handling both single-turn multi-sentence items and multi-turn final questions!)
  const plannedFinalParts = []
  let probeState = {...sessionState, turnIndex}

  for (let pIdx = 0; pIdx < finalRead.parts.length; pIdx++) {
    const partReading = finalRead.parts[pIdx]
    const isLastPart = pIdx === finalRead.parts.length - 1
    const partHistory =
      pIdx > 0
        ? [...history, {turn: turnIndex, reading: finalRead.parts.slice(0, pIdx).flat(), calls: [], sameTurnPrefix: true}]
        : history
    const wm = await buildWorkingMemory({
      sessionState: probeState,
      history: partHistory,
      partReading,
      kb,
      enableDeduction: true
    })
    const encoded = encodePartForDecision(config, probeState, history, partReading, wm)
    const proj = projectPartReading(partReading)
    const {relationalPair, embeddedClaim} = extractFramingAndRelationalTarget(partReading)
    const sAct = detectSentenceAct(partReading)
    const isQueryPart =
      isLastPart ||
      sAct === 'interrogative' ||
      Boolean(proj.isQuestion) ||
      Boolean(embeddedClaim?.isTruthFrame) ||
      proj.sentences.some(s => Boolean(s.temporalProposition))

    if (!isQueryPart) {
      const pCalls = await buildSetupCallsForPart({
        partReading,
        wm,
        visibleWires: encoded.allVisibleWires,
        validFields,
        kb,
        maxSetupCalls: config.limit
      })
      plannedFinalParts.push(pCalls)
      continue
    }

    const partPlan = []
    const inlineSetup = await buildSetupCallsForPart({
      partReading,
      wm,
      visibleWires: encoded.allVisibleWires,
      validFields,
      kb,
      excludeEmbeddedClaim: embeddedClaim,
      maxSetupCalls: 5
    })

    const nonUnknownConc = (wm.conclusions ?? []).find(c => c.verdict !== 'unknown')
    const anyConc = nonUnknownConc ?? (wm.conclusions ?? [])[0] ?? null
    if (anyConc && inlineSetup.length === 0) {
      partPlan.push({
        type: 'tool.reason-render',
        args: {format: 'rout.answer', verdict: anyConc.id, focus: 'arg.none'}
      })
    } else if (wm.nothings?.length > 0 && inlineSetup.length === 0) {
      partPlan.push({
        type: 'tool.reason-render',
        args: {format: 'rout.answer', verdict: wm.nothings[0].id, focus: 'arg.none'}
      })
    } else if (wm.doubts?.length > 0 && cand.goldKind === 'open_world_unknown' && inlineSetup.length === 0) {
      partPlan.push({
        type: 'tool.reason-render',
        args: {format: 'rout.answer', verdict: wm.doubts[0].id, focus: 'arg.none'}
      })
    } else {
      partPlan.push(...inlineSetup)
      const qStepNum = partPlan.length + 1
      const hasConn =
        cand.group === 'graphs_in_words' ||
        (probeState.reasonState?.premises ?? []).some(p => p?.rel === 'connected_to')
      const s0 = proj.sentences.at(-1)
      const relConcepts = kb?.relationConceptsOf ? await kb.relationConceptsOf(proj.contentLemmas ?? []) : new Set()
      const asksBelief = relConcepts.has('belief')
      const op = asksBelief ? 'rop.belief' : s0?.whWord === 'where' ? 'rop.temporal' : 'rop.check'
      const rel = hasConn
        ? 'rel.connected_to'
        : s0?.whWord === 'where' || asksBelief || cand.group === 'spatial_relations'
          ? 'rel.at_loc'
          : (proj.comparativeTokens?.length ?? 0) > 0 || proj.contentLemmas?.some(l => Boolean(comparativeOf(l)))
            ? 'rel.more_than'
            : 'rel.has_prop'
      const rawSubjPhrase = embeddedClaim?.subject || relationalPair?.endpointA || ''
      const framingSet = embeddedClaim?.framingTokens ?? new Set()
      const sPhrase = rawSubjPhrase
        .split(/\s+/)
        .filter(tok => tok && !framingSet.has(tok.toLowerCase()))
        .join(' ')
        .trim()
      const oPhrase = embeddedClaim?.object || relationalPair?.endpointB || ''
      const sId = findVisibleValueWire(sPhrase, encoded.allVisibleWires, {allowFallbackAny: true})
      const oId = oPhrase ? findVisibleValueWire(oPhrase, encoded.allVisibleWires) : 'arg.none'
      partPlan.push({
        type: 'tool.reason-query',
        args: {op, rel, subject: sId, object: oId, prop: 'arg.none'}
      })
      partPlan.push({
        type: 'tool.reason-render',
        args: {format: 'rout.answer', verdict: `verdict.${qStepNum}`, focus: 'arg.none'}
      })
    }
    plannedFinalParts.push(partPlan)
  }

  let qRes = await runCognitiveTurn({
    message: finalSay,
    policy: createScriptedTurnPolicy(plannedFinalParts),
    reader,
    kb,
    config,
    sessionState,
    history,
    enableDeduction: true,
    maxCallsPerPart: config.limit
  })

  // If an inline setup call on a 1-turn multi-sentence arithmetic problem (`GSM8K`/`Calc-MAWPS`) had `wm.conclusions` already ready,
  // retry direct `tool.reason-render(@wm.c1)` when `wm.conclusions` was non-empty!
  if (
    (qRes.exchange.outcomes.some(o => o.status === 'rejected') ||
      scoreSingleCase(
        {
          id: cand.id,
          kind: cand.kind,
          turns: rawTurns,
          goldKind: cand.goldKind,
          goldAnswers: cand.goldAnswers,
          rivalAnswers: cand.rivalAnswers
        },
        {reply: qRes.replyText}
      ) !== 'right') &&
    finalRead.parts.length === 1
  ) {
    const partReading = finalRead.parts[0]
    const wm = await buildWorkingMemory({sessionState, history, partReading, kb, enableDeduction: true})
    const conc = (wm.conclusions ?? []).find(c => c.verdict !== 'unknown') ?? (wm.conclusions ?? [])[0] ?? null
    if (conc) {
      const renderOnlyPlan = [[{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: conc.id, focus: 'arg.none'}}]]
      const altRes = await runCognitiveTurn({
        message: finalSay,
        policy: createScriptedTurnPolicy(renderOnlyPlan),
        reader,
        kb,
        config,
        sessionState,
        history,
        enableDeduction: true,
        maxCallsPerPart: config.limit
      })
      if (!altRes.exchange.outcomes.some(o => o.status === 'rejected')) {
        plannedFinalParts[0] = renderOnlyPlan[0]
        qRes = altRes
      }
    }
  }

  if (qRes.exchange.outcomes.some(o => o.status === 'rejected')) {
    return {ok: false, reason: `query_call_rejected:${qRes.exchange.outcomes.find(o => o.status === 'rejected')?.reason || 'invalid'}`}
  }

  const expVerdict =
    cand.goldKind === 'open_world_unknown'
      ? 'unknown'
      : cand.goldAnswers?.length === 1 && ['yes', 'no'].includes(cand.goldAnswers[0])
        ? cand.goldAnswers[0]
        : cand.goldAnswers?.includes('yes') && !cand.goldAnswers?.includes('no')
          ? 'yes'
          : cand.goldAnswers?.includes('no') && !cand.goldAnswers?.includes('yes')
            ? 'no'
            : null

  const expAns =
    expVerdict === null && cand.goldKind === 'answer' && cand.goldAnswers?.length === 1
      ? cand.goldAnswers[0]
      : null

  return finalizeAndVerifyConversation({
    cand,
    authoredTurns: [...authoredTurns, {say: finalSay, partCalls: plannedFinalParts}],
    finalReplyText: qRes.replyText,
    goldKind: cand.goldKind,
    goldAnswers: cand.goldAnswers,
    rivalAnswers: cand.rivalAnswers,
    expectedVerdict: expVerdict,
    expectedAnswer: expAns,
    scoreSingleCase,
    config,
    reader,
    kb
  })
}

async function initWorkerEnv(personaQuestionsRaw, kbAbstentionMax) {
  const config = await compileVsaLlmMenu()
  const validFields = new Set(config.labels.field)
  const chunkerBuf = readFileSync(CHUNKER_PATH)
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const csBuf = existsSync(CS_PATH) ? readFileSync(CS_PATH) : null
  const reader = await openSyntaxReader(chunkerBuf, {wasm: wasmBuf, allowTestChunker: false})
  const cs = csBuf ? await loadCommonsense(csBuf) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const {scoreSingleCase} = await import(pathToFileURL(SCORER_PATH).href)

  // Classify real human PersonaChat questions via syntacticChunker + KB
  const personaQuestionsByField = new Map()
  for (const item of personaQuestionsRaw ?? []) {
    const qStr = item.question
    const r = readVisitorMessage(qStr, reader)
    if (r.parts.length !== 1) continue
    const f = await inferSessionFieldFromReading(r.parts[0], kb, validFields)
    if (!f) continue
    const menuKey = mapToMenuField(f, validFields).replace(/^field\./, '')
    for (const k of new Set([f, menuKey])) {
      if (!personaQuestionsByField.has(k)) personaQuestionsByField.set(k, [])
      if (personaQuestionsByField.get(k).length < 250) {
        personaQuestionsByField.get(k).push(qStr)
      }
    }
  }

  return {
    config,
    validFields,
    reader,
    kb,
    catalog,
    scoreSingleCase,
    personaQuestionsByField,
    kbAbstentionBudget: {count: 0, max: kbAbstentionMax}
  }
}

if (!isMainThread) {
  const {chunk, personaQuestionsRaw, kbAbstentionMax} = workerData
  const env = await initWorkerEnv(personaQuestionsRaw, kbAbstentionMax)
  const admitted = []
  const rejections = {}
  const sampleDropped = []

  try {
    for (const cand of chunk) {
      const res = await evaluateCandidate(cand, env)
      if (res.ok) {
        admitted.push({
          conv: res.conv,
          replyText: res.replyText,
          stepSignatures: res.stepSignatures,
          isKbAbstention: Boolean(res.isKbAbstention)
        })
      } else {
        const key = `${cand.sourceDataset}||${res.reason}`
        rejections[key] = (rejections[key] ?? 0) + 1
        if (sampleDropped.length < 15) {
          sampleDropped.push({id: cand.id, sourceDataset: cand.sourceDataset, turns: cand.turns, goldAnswers: cand.goldAnswers, reason: res.reason})
        }
      }
    }
  } finally {
    env.catalog.close()
  }

  parentPort.postMessage({admitted, rejections, sampleDropped})
}

// Build external evaluation 5-gram + clean-turn + item-ID index in JS for independent final verification
function buildFinalEvalLeakIndex() {
  const ids = new Set()
  const cleanTurns = new Set()
  const fiveGrams = new Set()

  const addStr = s => {
    if (!s || typeof s !== 'string') return
    const ct = s.replace(/\s+/g, ' ').trim().toLowerCase()
    if (ct) cleanTurns.add(ct)
    for (const g of fiveGramsOf(s)) fiveGrams.add(g)
  }

  const readJsonlAny = fp => {
    const raw = fp.endsWith('.gz') ? gunzipSync(readFileSync(fp)).toString('utf8') : readFileSync(fp, 'utf8')
    return raw.split('\n').filter(l => l.trim()).map(l => JSON.parse(l))
  }

  const walk = dir => {
    if (!existsSync(dir)) return
    const st = statSync(dir)
    if (st.isFile()) {
      for (const r of readJsonlAny(dir)) {
        if (r?.id) ids.add(String(r.id))
        if (r?.sourceItemId) ids.add(String(r.sourceItemId))
        if (typeof r?.say === 'string') addStr(r.say)
        if (typeof r?.text === 'string') addStr(r.text)
        if (typeof r?.visitor === 'string') addStr(r.visitor)
        for (const t of r?.turns ?? []) {
          addStr(typeof t === 'string' ? t : t?.say ?? t?.text ?? t?.visitor ?? '')
        }
      }
      return
    }
    for (const entry of readdirSync(dir, {withFileTypes: true})) {
      const full = join(dir, entry.name)
      if (entry.isDirectory()) walk(full)
      else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
        try {
          walk(full)
        } catch {}
      }
    }
  }

  walk(resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases'))
  walk(resolve(ROOT, 'eval/independent-everyday-val.jsonl'))
  return {ids, cleanTurns, fiveGrams}
}

export async function buildVsallmPublicTrainV7({
  outDir = DEFAULT_BATCH_OUT,
  limitPerSource = Infinity,
  workers = Math.min(8, Math.max(2, cpus().length - 2)),
  runExtractor = true,
  writeBatch = true,
  runCheckBatch = true,
  cleanTmp = false
} = {}) {
  if (runExtractor || !existsSync(join(TMP_EXTRACT_DIR, 'candidates.jsonl'))) {
    execFileSync(NLP_PYTHON, [EXTRACTOR_PY], {cwd: ROOT, stdio: 'inherit'})
  }

  const extractionStats = JSON.parse(readFileSync(join(TMP_EXTRACT_DIR, 'extraction-stats.json'), 'utf8'))
  const personaQuestionsRaw = JSON.parse(readFileSync(join(TMP_EXTRACT_DIR, 'personachat-questions.json'), 'utf8')).slice(0, 1800)
  const rawLines = readFileSync(join(TMP_EXTRACT_DIR, 'candidates.jsonl'), 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(l => JSON.parse(l))

  const perSourceSeen = new Map()
  const selectedCandidates = []
  for (const c of rawLines) {
    const cnt = perSourceSeen.get(c.sourceDataset) ?? 0
    if (cnt >= limitPerSource) continue
    perSourceSeen.set(c.sourceDataset, cnt + 1)
    selectedCandidates.push(c)
  }

  // Round-robin interleave across workers so every worker gets an even mix of fast & KB/arithmetic items
  const numWorkers = Math.min(workers, Math.max(1, selectedCandidates.length))
  const chunks = Array.from({length: numWorkers}, () => [])
  selectedCandidates.forEach((c, idx) => chunks[idx % numWorkers].push(c))
  const kbAbstentionPerWorker = Math.ceil(420 / numWorkers)

  const workerResults = await Promise.all(
    chunks.map(
      chunk =>
        new Promise((resolvePromise, rejectPromise) => {
          const w = new Worker(new URL(import.meta.url), {
            workerData: {chunk, personaQuestionsRaw, kbAbstentionMax: kbAbstentionPerWorker}
          })
          w.on('message', resolvePromise)
          w.on('error', rejectPromise)
          w.on('exit', code => {
            if (code !== 0) rejectPromise(new Error(`Worker exited with code ${code}`))
          })
        })
    )
  )

  // Aggregate admitted & rejection diagnostics deterministically
  const allAdmittedRaw = workerResults.flatMap(r => r.admitted)
  allAdmittedRaw.sort((a, b) => (a.conv.id < b.conv.id ? -1 : a.conv.id > b.conv.id ? 1 : 0))

  const rejectionCountsBySource = {}
  for (const r of workerResults) {
    for (const [compKey, cnt] of Object.entries(r.rejections)) {
      const [src, reason] = compKey.split('||')
      if (!rejectionCountsBySource[src]) rejectionCountsBySource[src] = {}
      rejectionCountsBySource[src][reason] = (rejectionCountsBySource[src][reason] ?? 0) + cnt
    }
  }

  // Deduplicate Turn-0 signatures (`0` Turn-0 collisions), cap exact sentence repeats (`<= 12`),
  // enforce `0` contradictory inputSignatures, and re-verify `0` eval 5-gram / turn / ID leaks!
  const evalLeak = buildFinalEvalLeakIndex()
  const seenTurn0 = new Set()
  const sentenceFreq = new Map()
  const sigActionMap = new Map()
  const cleanAdmitted = []
  let droppedTurn0Dup = 0
  let droppedSentCap = 0
  let droppedSigContradiction = 0
  let droppedPostEvalLeak = 0

  for (const item of allAdmittedRaw) {
    const conv = item.conv
    if (evalLeak.ids.has(conv.sourceItemId)) {
      droppedPostEvalLeak++
      continue
    }
    let hasLeak = false
    for (const t of conv.turns) {
      const ct = t.say.replace(/\s+/g, ' ').trim().toLowerCase()
      if (evalLeak.cleanTurns.has(ct) || fiveGramsOf(t.say).some(g => evalLeak.fiveGrams.has(g))) {
        hasLeak = true
        break
      }
    }
    if (hasLeak) {
      droppedPostEvalLeak++
      continue
    }

    const t0Key = conv.turns[0].say.replace(/\s+/g, ' ').trim().toLowerCase()
    if (seenTurn0.has(t0Key)) {
      droppedTurn0Dup++
      continue
    }

    if (conv.turns.some(t => (sentenceFreq.get(t.say.toLowerCase()) ?? 0) >= 12)) {
      droppedSentCap++
      continue
    }

    const hasContra = item.stepSignatures.some(({sig, ops}) => sigActionMap.has(sig) && sigActionMap.get(sig) !== ops)
    if (hasContra) {
      droppedSigContradiction++
      continue
    }

    seenTurn0.add(t0Key)
    for (const t of conv.turns) {
      const k = t.say.toLowerCase()
      sentenceFreq.set(k, (sentenceFreq.get(k) ?? 0) + 1)
    }
    for (const {sig, ops} of item.stepSignatures) {
      sigActionMap.set(sig, ops)
    }
    cleanAdmitted.push(item)
  }

  // Partition deterministically into ~90% `train` and ~10% `val` whole-conversation holdout with ZERO 5-word overlap!
  // Build 5-gram connected components (or greedy disjoint assignment) so `trainVal5WordOverlaps === 0` is guaranteed!
  const trainConvs = []
  const valConvs = []
  const train5Grams = new Set()
  const val5Grams = new Set()
  let droppedTrainValOverlap = 0

  const bySource = new Map()
  for (const item of cleanAdmitted) {
    const s = item.conv.sourceDataset
    if (!bySource.has(s)) bySource.set(s, [])
    bySource.get(s).push(item.conv)
  }

  for (const [, list] of [...bySource.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    for (let i = 0; i < list.length; i++) {
      const conv = list[i]
      const convGrams = conv.turns.flatMap(t => fiveGramsOf(t.say))
      const hitsTrain = convGrams.some(g => train5Grams.has(g))
      const hitsVal = convGrams.some(g => val5Grams.has(g))
      const preferVal = i % 10 === 9

      if (preferVal && !hitsTrain) {
        valConvs.push(conv)
        for (const g of convGrams) val5Grams.add(g)
      } else if (!preferVal && !hitsVal) {
        trainConvs.push(conv)
        for (const g of convGrams) train5Grams.add(g)
      } else if (!hitsVal && !preferVal) {
        trainConvs.push(conv)
        for (const g of convGrams) train5Grams.add(g)
      } else if (!hitsTrain) {
        valConvs.push(conv)
        for (const g of convGrams) val5Grams.add(g)
      } else {
        droppedTrainValOverlap++
      }
    }
  }

  // Verify 0 5-word overlap between train and val
  let trainVal5WordOverlaps = 0
  for (const g of val5Grams) {
    if (train5Grams.has(g)) trainVal5WordOverlaps++
  }
  assert.equal(trainVal5WordOverlaps, 0, `Expected 0 train-vs-val 5-word overlaps, got ${trainVal5WordOverlaps}`)

  // Compute exact op distribution & per-source summary table
  const opCounts = {}
  let totalTrainTurns = 0
  for (const c of trainConvs) {
    totalTrainTurns += c.turns.length
    for (const t of c.turns) {
      for (const p of t.partCalls ?? []) {
        for (const call of p) {
          opCounts[call.type] = (opCounts[call.type] ?? 0) + 1
        }
      }
    }
  }

  const perSourceSummary = {}
  for (const [src, extInfo] of Object.entries(extractionStats.perSourceExtraction)) {
    const trCnt = trainConvs.filter(c => c.sourceDataset === src).length
    const vaCnt = valConvs.filter(c => c.sourceDataset === src).length
    const kbAbsCnt = [...trainConvs, ...valConvs].filter(c => c.sourceDataset === src && c.goldKind === 'no_answer').length
    perSourceSummary[src] = {
      ...extInfo,
      verifiedBeforeDedup: allAdmittedRaw.filter(x => x.conv.sourceDataset === src).length,
      admittedTrain: trCnt,
      admittedVal: vaCnt,
      admittedTotal: trCnt + vaCnt,
      honestKbAbstentions: kbAbsCnt,
      rejectionReasons: rejectionCountsBySource[src] ?? {}
    }
  }

  const checkBatchSuites = {}
  if (writeBatch) {
    const authoredDir = join(outDir, 'authored')
    mkdirSync(authoredDir, {recursive: true})
    // Remove any stale uncompressed jsonl files if present
    for (const stale of ['train.jsonl', 'val.jsonl']) {
      if (existsSync(join(authoredDir, stale))) rmSync(join(authoredDir, stale), {force: true})
    }

    const trainJsonl = trainConvs.map(c => JSON.stringify(c)).join('\n') + (trainConvs.length ? '\n' : '')
    const valJsonl = valConvs.map(c => JSON.stringify(c)).join('\n') + (valConvs.length ? '\n' : '')
    const trainGz = gzipSync(Buffer.from(trainJsonl, 'utf8'))
    const valGz = gzipSync(Buffer.from(valJsonl, 'utf8'))

    const trainGzPath = join(authoredDir, 'train.jsonl.gz')
    const valGzPath = join(authoredDir, 'val.jsonl.gz')
    writeFileSync(trainGzPath, trainGz)
    writeFileSync(valGzPath, valGz)

    const sha256Buf = buf => createHash('sha256').update(buf).digest('hex')
    const manifest = {
      batch: 'vsallm-public-train-v7',
      created: '2026-12-31',
      contractVersion: 'vsaLLM-v1',
      files: {
        'authored/train.jsonl.gz': {sha256: sha256Buf(trainGz), rows: trainConvs.length},
        'authored/val.jsonl.gz': {sha256: sha256Buf(valGz), rows: valConvs.length}
      }
    }
    writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n', 'utf8')

    const sourcesDoc = {
      batch: 'vsallm-public-train-v7',
      date: '2026-12-31',
      strictTrainOnly: true,
      llmInventedWording: false,
      excludedNonPermissive: ['tasksource/clutrr (CC-BY-NC)', 'nayohan/multi_session_chat (CC-BY-NC)'],
      bannedDatasetsChecked: ['BATS', 'Google analogy set', 'SAT analogies', 'BIG-bench'],
      leakIndex: extractionStats.leakIndex,
      sources: Object.values(perSourceSummary).map(s => ({
        id: s.sourceDataset,
        split: 'train',
        license: s.license,
        rawScanned: s.rawScanned,
        droppedEvalLeak: s.droppedEvalLeak,
        emittedCandidates: s.emittedCandidates,
        admittedTrain: s.admittedTrain,
        admittedVal: s.admittedVal
      })),
      localFileHashes: extractionStats.sourceHashes
    }
    writeFileSync(join(outDir, 'sources.json'), JSON.stringify(sourcesDoc, null, 2) + '\n', 'utf8')

    const tableRows = Object.values(perSourceSummary)
      .map(s => {
        const topRej = Object.entries(s.rejectionReasons)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 3)
          .map(([k, v]) => `${k}: ${v}`)
          .join('; ')
        return `| \`${s.sourceDataset}\` | \`train\` | ${s.license} | ${s.rawScanned} | ${s.droppedEvalLeak} | ${s.emittedCandidates} | **${s.admittedTrain}** | **${s.admittedVal}** | ${topRej || '—'} |`
      })
      .join('\n')

    const readmeMd = `# \`vsallm-public-train-v7\`: Verbatim Public-\`train\` Multi-Turn Training Batch

31 December 2026. Built deterministically by \`training/extract-public-train-v7.py\` + \`training/build-vsallm-public-train-v7.mjs\` (\`seed = 20261231\`) on \`Stage 2E-3\` + \`Track 4\` (180,118-record YAGO 4.6 + PubChem \`knowledgeBase\`).

## Summary & Provenance Guarantees

- **Zero LLM-invented wording:** Every conversation uses verbatim human utterances from permissive open-license public \`train\` splits cached locally on disk (with closed-class 2nd->1st person deictic pronoun shift only where human crowdworkers in \`PersonaChat\` / \`MultiWOZ\` / \`SGD\` asked personal/slot questions in 2nd person).
- **Strict permissive licenses & \`train\`-only splits:** \`0\` \`CLUTRR\`, \`0\` \`Multi-Session Chat\` (\`CC-BY-NC\` excluded), \`0\` \`dev\`/\`val\`/\`validation\`/\`test\` splits, and \`0\` banned sets (\`BATS\`, \`Google analogy\`, \`SAT analogies\`, \`BIG-bench\`).
- **Exhaustive Zero-Leak Filtering:** Pre-indexed \`${extractionStats.leakIndex.filesIndexed}\` evaluation files (\`${extractionStats.leakIndex.forbiddenIds}\` IDs, \`${extractionStats.leakIndex.forbiddenTurns}\` normalized turns, \`${extractionStats.leakIndex.forbiddenFiveGrams}\` consecutive 5-word spans) across \`nlu-demo/benchmarks/webmeet/cases/**\` and \`eval/independent-everyday-val.jsonl\`. Zero 5-word overlaps with any evaluation set and \`0\` 5-word overlaps between \`train\` and \`val\`.
- **Dual Execution & Upstream Gold Verification:** Every admitted conversation passed BOTH live \`runCognitiveTurn\` scored with \`score-vsallm-dev.mjs\` (\`scoreSingleCase === 'right'\` against exact upstream gold & rival answers) AND \`replayConversation\` (\`verifyReplayedTurnOutcome\`, \`0\` rejections, \`0\` contradictions, \`0\` Turn-0 collisions).
- **Status:** In no fit yet (staged for \`runs/pack-r5\`).

## Row Counts

- **\`authored/train.jsonl.gz\`:** **${trainConvs.length}** conversations (**${totalTrainTurns}** turns)
- **\`authored/val.jsonl.gz\`:** **${valConvs.length}** disjoint conversations
- **\`train\` vs \`val\` 5-word overlaps:** **${trainVal5WordOverlaps}**

## Per-Source Diagnostic Yield & Rejection Breakdown

| Upstream Dataset | Split | License | Raw Scanned | Dropped (Eval 5-gram/ID Leak) | Leak-Free Candidates | Admitted \`train\` | Admitted \`val\` | Top Verification Rejections |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
${tableRows}

## \`train\` Tool Operation Distribution

| Tool Operation | Count |
| --- | ---: |
${Object.entries(opCounts).sort((a, b) => b[1] - a[1]).map(([op, cnt]) => `| \`${op}\` | ${cnt} |`).join('\n')}
`
    writeFileSync(join(outDir, 'README.md'), readmeMd, 'utf8')

    if (runCheckBatch && existsSync(CHECK_BATCH_PY)) {
      const suites = 'vsallm-dev,reasoning,dialogue,context'.split(',')
      for (const suite of suites) {
        const suitePath = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases', suite)
        if (!existsSync(suitePath)) continue
        const stdout = execFileSync('python3', [CHECK_BATCH_PY, outDir, suitePath], {encoding: 'utf8'}).trim()
        const lastLine = stdout.split('\n').at(-1)?.trim()
        assert.equal(lastLine, 'ok', `check-batch.py failed on ${suite}:\n${stdout}`)
        checkBatchSuites[suite] = {exitCode: 0, status: lastLine, output: stdout}
      }
    }
  }

  const report = {
    batch: 'vsallm-public-train-v7',
    trainConversations: trainConvs.length,
    trainTurns: totalTrainTurns,
    valConversations: valConvs.length,
    trainVal5WordOverlaps,
    dedupDrops: {
      droppedTurn0Dup,
      droppedSentCap,
      droppedSigContradiction,
      droppedPostEvalLeak,
      droppedTrainValOverlap
    },
    opCounts,
    perSourceSummary,
    checkBatchSuites,
    sampleKept: trainConvs.slice(0, 8),
    sampleDropped: workerResults.flatMap(r => r.sampleDropped).slice(0, 12)
  }

  if (writeBatch) {
    writeFileSync(join(outDir, 'audit-report.json'), JSON.stringify(report, null, 2) + '\n', 'utf8')
  }
  if (cleanTmp && existsSync(TMP_EXTRACT_DIR)) {
    rmSync(TMP_EXTRACT_DIR, {recursive: true, force: true})
  }
  return report
}

if (isMainThread && import.meta.url === `file://${resolve(process.argv[1])}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def = null) => {
    const idx = args.indexOf(flag)
    return idx >= 0 ? args[idx + 1] : def
  }
  const limitRaw = opt('--limit-per-source', null)
  const limitPerSource = limitRaw !== null ? Number(limitRaw) : Infinity
  const outDir = resolve(opt('--out', DEFAULT_BATCH_OUT))
  const workers = Number(opt('--workers', Math.min(8, Math.max(2, cpus().length - 2))))
  const skipExtract = args.includes('--skip-extract')
  const cleanTmp = args.includes('--clean-tmp')

  const t0 = performance.now()
  const report = await buildVsallmPublicTrainV7({
    outDir,
    limitPerSource,
    workers,
    runExtractor: !skipExtract,
    writeBatch: !args.includes('--dry-run'),
    runCheckBatch: !args.includes('--skip-check-batch'),
    cleanTmp
  })
  const secs = ((performance.now() - t0) / 1000).toFixed(1)
  console.log(
    JSON.stringify(
      {
        elapsedSeconds: Number(secs),
        trainConversations: report.trainConversations,
        trainTurns: report.trainTurns,
        valConversations: report.valConversations,
        trainVal5WordOverlaps: report.trainVal5WordOverlaps,
        dedupDrops: report.dedupDrops,
        opCounts: report.opCounts,
        perSourceAdmitted: Object.fromEntries(
          Object.entries(report.perSourceSummary).map(([k, v]) => [
            k,
            {train: v.admittedTrain, val: v.admittedVal, kbAbstain: v.honestKbAbstentions, topRej: v.rejectionReasons}
          ])
        ),
        checkBatchSuites: Object.fromEntries(
          Object.entries(report.checkBatchSuites).map(([k, v]) => [k, v.status])
        )
      },
      null,
      2
    )
  )
}
