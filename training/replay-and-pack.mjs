// Standalone 6-Step Episode Replayer & Parallel Binary Shard Packer (`training/replay-and-pack.mjs`) — vsaLLM-proposal.md §6.3–§6.6.
// Replays conversations from `sop-llm-dataset` (read-only) through vsaLLM's real 6-step cognitive loop
// using the EXACT same per-part partitioning (`readVisitorMessage(say, reader).parts`) and per-step state updates
// (`applyPartUpdatesToSessionState`) as `runCognitiveTurn` (`src/cognitive/loop.mjs`):
//   Reading -> workingMemory (Retrieval <-> Deduction) -> Decision target -> Execution -> Update -> STOP.
//
// Scalability & Hygiene:
//   1. Parallelized across `8-12` worker threads (`node:worker_threads`) with WASM-accelerated `syntacticChunker`.
//   2. NEVER materializes dense `[seq_len, 1024]` float32 bundles in CPU RAM or on disk — stores compact binary
//      `(role_seed, val_seed)` uint32 pairs, edges, and WordPiece token IDs (`< 4 GB` RAM, fast `np.memmap` streaming).
//   3. Enforces corpus diet hygiene: caps exact repeated KB follow-up sentences (`ti > 0`) at `<= 15`, balances
//      single-turn KB template clones so KB turns sit at `~10-12%`, drops Turn-0 single-known-field `session-recall`
//      shortcuts, and drops contradictory targets on identical circuit signatures (`0` contradictions).

import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
  writeSync
} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {resolve, join} from 'node:path'
import {createHash} from 'node:crypto'
import {Worker, isMainThread, parentPort, workerData} from 'node:worker_threads'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {mapLegacyBatchCall} from './batch-contract.mjs'
import {openSyntaxReader, readVisitorMessage, projectPartReading} from '../src/cognitive/reading.mjs'
import {scoreSingleCase} from '../../nlu-demo/benchmarks/webmeet/cases/vsallm-dev/score-vsallm-dev.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {
  encodePartForDecision,
  applyPartUpdatesToSessionState,
  appendStepResultWires
} from '../src/cognitive/loop.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {vsaTarget, allowedPointer} from '../src/vsa/contract.mjs'
import {get} from '../src/vsa/wires.mjs'
import {seed, constantFeatures, space, wireKeys, holes} from '../src/vsa/encoder.mjs'
import {spans, takenOut, weightedWordPieces, MAX_WORD_PIECES} from '../src/vsa/words.mjs'
import {byDependency} from '../src/vsa/propagation.mjs'
import {buildWireKeyList} from '../src/vsa/network.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {COURTESY_PARTICLES, WH_WORDS} from '../src/kb/grammar.mjs'
import {lemmatiseWord} from '../src/vendor/nlu/morph.mjs'
import {TARGET_BATCHES, GRAPH_COMPOSITION_BATCH, classifyConversation} from './inventory-batches.mjs'
import mentionTokensList from '../src/vsa/mention-tokens.json' with {type: 'json'}

const lower = s => String(s ?? '').trim().toLowerCase()
const MAX_PIECES_PER_CELL = MAX_WORD_PIECES

function normLemmaPhrase(raw) {
  return lower(raw)
    .replace(/(?:'s|’s)\b/gu, '')
    .replace(/^(?:the|a|an)\s+/u, '')
    .replace(/[^a-z0-9\s:.-]/gu, ' ')
    .split(/\s+/u)
    .filter(Boolean)
    .map(w => {
      const forms = lemmatiseWord(w)
      return forms.length > 1 ? forms[1] : forms[0] ?? w
    })
    .join(' ')
}

function findValueWireId(wires, rawText) {
  const target = String(rawText ?? '').trim()
  if (!target) return null
  const vals = wires.filter(w => w.type === 'vm.value')
  // Prefer utterance `literal.*` wires over `register.*` state wires whenever spoken in the current part!
  const spoken = vals.filter(w => !w.slots?.some(([k]) => k === 'register'))
  const registers = vals.filter(w => w.slots?.some(([k]) => k === 'register'))

  for (const pool of [spoken, registers]) {
    const exact = pool.find(w => get(w, 'text') === target)
    if (exact) return exact.id
    const fold = lower(target)
    const ci = pool.find(w => lower(get(w, 'text')) === fold)
    if (ci) return ci.id
    const tight = fold.replace(/\s+/g, '')
    const tg = pool.find(w => lower(get(w, 'text')).replace(/\s+/g, '') === tight)
    if (tg) return tg.id
  }

  // Morphological singular/plural & possessive span binding (e.g. spoken "lions" <-> label "lion", "Peru's" <-> "Peru")
  const targetLem = normLemmaPhrase(target)
  if (targetLem) {
    for (const pool of [spoken, registers]) {
      const morphHit = pool.find(w => normLemmaPhrase(get(w, 'text')) === targetLem)
      if (morphHit) return morphHit.id
    }
  }
  return null
}

function factParty(subject) {
  if (subject === 'assistant' || subject === 'party.assistant') return 'party.assistant'
  if (subject === 'user' || subject === 'party.user') return 'party.user'
  return null
}

// Execution takes a prepared fact's subjectKey over the hint. A replay target
// must not pair one party's hint with the other party's prepared fact.
function matchesFactParty(wire, subject) {
  if (!subject || wire.type !== 'wm.fact') return true
  const key = factParty(wire.payload?.subjectKey)
  if (key) return key === subject
  const owner = get(wire, 'ownerKind')
  if (owner === 'assistant') return subject === 'party.assistant'
  if (owner === 'self') return subject === 'party.user'
  return true
}

function resolveSemanticWmSelector(selector, visibleWires, subject) {
  // Format: `wm.c@token1|token2` or `wm.n@token1` or `wm.offer@token1` or `wm.f@token1` / `wm.fact@token1`
  const atIdx = selector.indexOf('@')
  if (atIdx < 0) return null
  const rawPrefix = selector.slice(0, atIdx)
  const prefix = rawPrefix === 'wm.fact' ? 'wm.f' : rawPrefix
  const mustTokens = selector
    .slice(atIdx + 1)
    .split('|')
    .map(t => lower(t).replace(/^(?:the|a|an)\s+/u, '').trim())
    .filter(Boolean)
  const candidates = visibleWires.filter(w => typeof w.id === 'string' && w.id.startsWith(prefix))
  for (const w of candidates) {
    if (!matchesFactParty(w, subject)) continue
    const p = w.payload ?? null
    const textBlob = lower(
      [
        p?.summary,
        p?.owner,
        ...(Array.isArray(p?.aliases) ? p.aliases : []),
        p?.field,
        p?.subject,
        p?.object,
        p?.answer,
        p?.spanLabel,
        p?.value,
        p?.relation,
        p?.rel,
        p?.question,
        get(w, 'summary'),
        get(w, 'owner'),
        get(w, 'field'),
        get(w, 'subject'),
        get(w, 'answer'),
        get(w, 'spanLabel'),
        get(w, 'value'),
        get(w, 'relation'),
        get(w, 'rel')
      ]
        .filter(Boolean)
        .join(' ')
    )
    if (mustTokens.every(tok => textBlob.includes(tok))) return w.id
  }
  return null
}

// Extract normalized vsaLLM tool sequence from a batch turn record.
export function extractTurnCalls(turn) {
  const calls = []

  // 1. Explicit `facts` pairs (`[["hobby", "running"]]` or `[{subject, field, value, role, unit}]`)
  for (const f of turn.facts ?? []) {
    const field = Array.isArray(f) ? f[0] : f?.field
    const value = Array.isArray(f) ? f[1] : f?.value
    const role = Array.isArray(f) ? f[2] : f?.role
    const unit = Array.isArray(f) ? f[3] : f?.unit
    if (field && value) {
      const subject = factParty(f.subjectKey ?? f.subject ?? 'party.user')
      if (!subject) return {ok: false, reason: 'unsupported-fact-subject'}
      calls.push({
        type: 'tool.session-remember',
        args: {
          subject,
          field: field.startsWith('field.') ? field : 'field.' + field,
          value: String(value),
          ...(role ? {role: String(role)} : {}),
          ...(unit ? {unit: String(unit)} : {})
        }
      })
    }
  }

  // 2. Explicit `calls` or `reason` sequences
  const rawSeq = [...(Array.isArray(turn.reason) ? turn.reason : []), ...(Array.isArray(turn.calls) ? turn.calls : [])]
  for (const rc of rawSeq) {
    const mapped = mapLegacyBatchCall(rc)
    if (!mapped.supported) {
      if (mapped.reason === 'personality-profiling-excluded') continue
      return {ok: false, reason: mapped.reason}
    }
    if (
      mapped.call.type === 'tool.session-remember' &&
      calls.some(
        c =>
          c.type === 'tool.session-remember' &&
          c.args.subject === mapped.call.args.subject &&
          c.args.field === mapped.call.args.field &&
          (c.args.unit ?? 'arg.none') === (mapped.call.args.unit ?? 'arg.none') &&
          lower(c.args.role ?? '') === lower(mapped.call.args.role ?? '') &&
          lower(c.args.value) === lower(mapped.call.args.value)
      )
    ) {
      continue
    }
    calls.push(mapped.call)
  }

  // 3. Dialogue act supervision (`act`, `topic`, `tone`, `move`, `field`, `kind`, `about`)
  const VALID_TONES = new Set(['cheerful', 'neutral', 'low', 'worried', 'annoyed', 'playful'])
  if (turn.act && !calls.some(c => c.type === 'tool.dialog-say')) {
    const move = turn.move === 'offer' ? 'none' : turn.move || 'none'
    const topic = turn.topic === 'drawing' ? 'other' : turn.topic || 'other'
    const tone = VALID_TONES.has(turn.tone) ? turn.tone : 'neutral'
    calls.push({
      type: 'tool.dialog-say',
      args: {
        act: 'act.' + turn.act,
        topic: 'topic.' + topic,
        tone: 'tone.' + tone,
        move: 'move.' + move,
        ...(move === 'ask' && turn.field ? {field: 'field.' + turn.field} : {}),
        kind: 'kind.' + (turn.kind || 'none'),
        ...(turn.kind && turn.kind !== 'none' && turn.about ? {about: String(turn.about)} : {})
      }
    })
  }

  return {ok: true, calls}
}

// Normalize shorthand handle aliases (`@b1` / `b1` / `batch.1` -> `batch.t1`, `@wm.fact1` -> `wm.f1`, `@v1` -> `v1`).
function resolveExplicitWireHandle(rawHandle, visibleWires) {
  const clean = String(rawHandle ?? '').trim().replace(/^@/, '')
  if (!clean) return null
  const direct = visibleWires.find(w => w.id === clean)
  if (direct) return direct
  const bMatch = clean.match(/^(?:b|batch\.)(\d+)$/)
  if (bMatch) {
    return visibleWires.find(w => w.id === `batch.t${bMatch[1]}`) ?? null
  }
  const wmFactMatch = clean.match(/^wm\.fact(\d+)$/)
  if (wmFactMatch) {
    return visibleWires.find(w => w.id === `wm.f${wmFactMatch[1]}`) ?? null
  }
  return null
}

function isExplicitHandleSyntax(strVal) {
  if (!strVal) return false
  if (strVal.startsWith('@') && !strVal.includes('@', 1)) return true
  return /^(?:batch\.(?:t)?\d+|verdict\.\d+|v\d+|wm\.(?:c|n|d|f|fact|r|offer)\d+)$/.test(strVal)
}

// Resolve literal string hints & typed execution handles (`@b*`, `@v*`, `@verdict.*`, `@wm.*`) against `visibleWires`.
// Strictly honors explicit earlier handle references (`@b1` vs `@b2`, `@v1` vs `@v2`) — NEVER overwriting with `lastBatchId`
// or `lastVerdictId`! Omitted references fall back ONLY when there is strictly ONE type-compatible candidate (Astra §3).
export function bindCallArgumentsToHandles(call, visibleWires, _lastVerdictId, _lastBatchId, config) {
  // Explicit partCalls reach the binder directly without extractTurnCalls.
  if (call.type === 'tool.frame-confirm') return {ok: false, reason: mapLegacyBatchCall(call).reason}
  const op = config.ops.indexOf(call.type)
  if (op <= 0) return {ok: false, reason: 'unknown-op:' + call.type}
  const boundArgs = {}
  const optSlots = new Set(config.optional?.[call.type] ?? [])
  const publicIds = new Set(config.public.map(w => w.id))
  const classIndexOf = type => Math.max(0, config.classes.indexOf(type))
  const isWireAllowedForSlot = (w, slotIdx) =>
    Boolean(w && allowedPointer(config, op, slotIdx, [classIndexOf(w.type)], 0))

  for (const [slotIdx, slot] of config.slots[op].entries()) {
    const party = call.type === 'tool.session-remember' && slot === 'value' ? call.args?.subject : null
    const raw = call.args?.[slot]
    const strVal = raw === undefined || raw === null ? '' : String(raw).trim()
    const isOmitted = !strVal || strVal === 'arg.none'

    // 1. `batch` slot on `tool.knowledge-get`
    if (slot === 'batch') {
      if (!isOmitted) {
        const hit = resolveExplicitWireHandle(strVal, visibleWires)
        if (hit && isWireAllowedForSlot(hit, slotIdx)) {
          boundArgs[slot] = hit.id
          continue
        }
        return {ok: false, reason: `missing-explicit-batch-handle:${strVal}`}
      }
      const batches = visibleWires.filter(w => w.type === 'knowledge.batch')
      if (batches.length === 1) {
        boundArgs[slot] = batches[0].id
        continue
      }
      if (batches.length > 1) {
        return {ok: false, reason: `ambiguous-omitted-batch-handle:${batches.map(b => b.id).join(',')}`}
      }
      return {ok: false, reason: 'missing-batch-handle'}
    }

    // 2. `verdict` slot on `tool.reason-render`
    if (slot === 'verdict') {
      if (!isOmitted) {
        const cleanSel = strVal.startsWith('@') ? strVal.slice(1) : strVal
        if (cleanSel.includes('@') && cleanSel.startsWith('wm.')) {
          const resolvedWm = resolveSemanticWmSelector(cleanSel, visibleWires)
          if (resolvedWm) {
            boundArgs[slot] = resolvedWm
            continue
          }
          return {ok: false, reason: 'unmatched-wm-selector:' + strVal}
        }
        const hit = resolveExplicitWireHandle(strVal, visibleWires)
        if (hit && isWireAllowedForSlot(hit, slotIdx)) {
          boundArgs[slot] = hit.id
          continue
        }
        return {ok: false, reason: `missing-explicit-verdict-handle:${strVal}`}
      }
      const stepVerdicts = visibleWires.filter(w => w.type === 'reason.verdict')
      if (stepVerdicts.length === 1) {
        boundArgs[slot] = stepVerdicts[0].id
        continue
      }
      if (stepVerdicts.length > 1) {
        return {ok: false, reason: `ambiguous-omitted-verdict-handle:${stepVerdicts.map(v => v.id).join(',')}`}
      }
      const stepQuantities = visibleWires.filter(w => w.type === 'value.quantity')
      if (stepQuantities.length === 1) {
        boundArgs[slot] = stepQuantities[0].id
        continue
      }
      if (stepQuantities.length > 1) {
        return {ok: false, reason: `ambiguous-omitted-verdict-handle:${stepQuantities.map(v => v.id).join(',')}`}
      }
      return {ok: false, reason: 'missing-verdict-handle'}
    }

    // 3. Omitted general slots
    if (isOmitted) {
      if (optSlots.has(slot)) {
        boundArgs[slot] = 'arg.none'
        continue
      }
      // Single-candidate fallback for required typed execution/offer handles (e.g. single open `wm.offer`)
      const compatibleDynamic = visibleWires.filter(
        w => w.type !== 'vm.value' && w.type !== 'channel.turn' && isWireAllowedForSlot(w, slotIdx) && matchesFactParty(w, party)
      )
      if (compatibleDynamic.length === 1) {
        boundArgs[slot] = compatibleDynamic[0].id
        continue
      }
      if (compatibleDynamic.length > 1) {
        return {ok: false, reason: `ambiguous-omitted-${call.type}.${slot}:${compatibleDynamic.map(w => w.id).join(',')}`}
      }
      return {ok: false, reason: `missing-required:${call.type}.${slot}`}
    }

    // 4. Public menu constant (`field.*`, `rel.*`, `calcop.*`, `party.*`, etc.)
    if (publicIds.has(strVal)) {
      boundArgs[slot] = strVal
      continue
    }

    // 5. Semantic `@wm.*` content selector (`wm.c@token1|token2`, `wm.fact@owner|value`, etc.)
    const cleanSel = strVal.startsWith('@') ? strVal.slice(1) : strVal
    if (cleanSel.includes('@') && cleanSel.startsWith('wm.')) {
      const resolvedWm = resolveSemanticWmSelector(cleanSel, visibleWires, party)
      if (resolvedWm) {
        boundArgs[slot] = resolvedWm
        continue
      }
      return {ok: false, reason: 'unmatched-wm-selector:' + strVal}
    }

    // 6. Explicit wire handle (`@v1`, `v1`, `@v2`, `@wm.f1`, `@wm.fact1`, `@wm.offer1`, `literal.*`, `register.*`)
    const explicitHit = resolveExplicitWireHandle(strVal, visibleWires)
    if (explicitHit) {
      if (!matchesFactParty(explicitHit, party)) return {ok: false, reason: 'wm-fact-subject-mismatch'}
      if (!isWireAllowedForSlot(explicitHit, slotIdx)) {
        return {ok: false, reason: `incompatible-handle-type:${call.type}.${slot}=${strVal}(${explicitHit.type})`}
      }
      boundArgs[slot] = explicitHit.id
      continue
    }
    if (isExplicitHandleSyntax(strVal)) {
      // Do NOT fall back to another handle when an explicit `@v*` / `@b*` / `verdict.*` / `wm.*` handle is missing!
      // (Check spoken literal ONLY if not prefixed with `@`, e.g. parking level "v1" if literally spoken)
      if (!strVal.startsWith('@')) {
        const spokenOnly = findValueWireId(
          visibleWires.filter(w => w.type === 'vm.value' && !w.slots?.some(([k]) => k === 'register')),
          strVal
        )
        if (spokenOnly) {
          boundArgs[slot] = spokenOnly
          continue
        }
      }
      return {ok: false, reason: `missing-explicit-handle:${call.type}.${slot}=${strVal}`}
    }

    // 7. Utterance or state `vm.value` literal text lookup
    const litId = findValueWireId(visibleWires, strVal)
    if (litId) {
      boundArgs[slot] = litId
      continue
    }
    if (optSlots.has(slot)) {
      boundArgs[slot] = 'arg.none'
      continue
    }
    return {ok: false, reason: `ungrounded-span:${call.type}.${slot}=${strVal}`}
  }
  return {ok: true, call: {type: call.type, args: boundArgs}}
}

function seedInitialKnownFacts(known, assistantKnown) {
  const facts = []
  let idx = 0
  if (known && typeof known === 'object') {
    for (const [field, val] of Object.entries(known)) {
      if (val !== null && val !== undefined && String(val).trim()) {
        facts.push({
          id: `sf.init.${++idx}`,
          subject: 'user',
          field,
          role: '',
          value: String(val).trim(),
          turn: 0,
          origin: 'told'
        })
      }
    }
  }
  if (assistantKnown && typeof assistantKnown === 'object') {
    for (const [field, val] of Object.entries(assistantKnown)) {
      if (val !== null && val !== undefined && String(val).trim()) {
        facts.push({
          id: `sf.init.${++idx}`,
          subject: 'assistant',
          field,
          role: '',
          value: String(val).trim(),
          turn: 0,
          origin: 'told'
        })
      }
    }
  }
  return facts
}

function partWordsLow(partReading) {
  return (Array.isArray(partReading) ? partReading : []).flatMap(rows =>
    (rows?.sourceOrder ?? []).map(o => lower(o?.value))
  )
}

function isPartQuestion(partReading) {
  return (Array.isArray(partReading) ? partReading : []).some(
    rows =>
      (rows?.sourceOrder ?? []).some(o => o?.ask || o?.value === '?') ||
      (rows?.chunks ?? []).some(c => c?.kind === 'verb' && c.form === 'interrogative') ||
      (rows?.sourceOrder ?? []).some(o => WH_WORDS.has(lower(o?.value)))
  )
}

// Deterministically select the slice of remaining turn calls that belong to `pIdx` when a turn has >1 parts
// (e.g. "Yes. So which was longer?" -> Part 0 gets `[session-apply-correction]`, Part 1 gets `[reason-render]`;
//  "I am Yory. Who are you?" -> Part 0 gets `[session-remember(Yory)]`, Part 1 gets `[dialog-say(about-assistant)]`).
function chooseCallsForPart(remainingCalls, pIdx, allParts, encoded, config) {
  if (pIdx === allParts.length - 1) return remainingCalls
  if (!remainingCalls.length) return []

  const curWords = partWordsLow(allParts[pIdx]).filter(Boolean)
  const curIsQuestion = isPartQuestion(allParts[pIdx])
  const laterHasQuestion = allParts.slice(pIdx + 1).some(isPartQuestion)
  const isConfirmOpener =
    curWords.length <= 3 && curWords.some(w => ['yes', 'yeah', 'yep', 'sure', 'correct', 'right', 'no', 'nope'].includes(w))
  const isCourtesyOpener = curWords.length <= 3 && curWords.every(w => COURTESY_PARTICLES.has(w))

  if (isConfirmOpener && remainingCalls[0]?.type === 'tool.session-apply-correction') {
    return [remainingCalls[0]]
  }

  const taken = []
  const probeVisible = [...encoded.allVisibleWires]
  for (let i = 0; i < remainingCalls.length; i++) {
    const c = remainingCalls[i]
    if (c.type === 'tool.session-apply-correction') {
      if (isConfirmOpener && taken.length === 0) {
        taken.push(c)
        break
      }
      break
    }

    if (c.type === 'tool.session-remember') {
      const probe = bindCallArgumentsToHandles(c, probeVisible, null, null, config)
      if (!probe.ok) break
      // Ensure the remembered value actually comes from this part's spoken literals or prepared wm.fact wires (not a later part)
      const vWireId = probe.call.args.value
      const isSpokenOrPreparedHere =
        encoded.partInput.wires.some(w => w.id === vWireId) ||
        encoded.selectableWmWires.some(w => w.id === vWireId && w.type === 'wm.fact')
      if (!isSpokenOrPreparedHere) break
      taken.push(c)
      continue
    }

    if (
      !curIsQuestion &&
      laterHasQuestion &&
      (c.type === 'tool.session-recall' ||
        c.type === 'tool.knowledge-find' ||
        c.type === 'tool.knowledge-get' ||
        c.type === 'tool.reason-query' ||
        c.type === 'tool.reason-calc' ||
        c.type === 'tool.reason-render' ||
        (c.type === 'tool.dialog-say' &&
          ['act.about-assistant', 'act.no-answer'].includes(String(c.args?.act ?? ''))))
    ) {
      break
    }

    if (c.type === 'tool.dialog-say') {
      if (
        isCourtesyOpener &&
        ['act.greeting', 'act.thanks', 'act.apology', 'act.farewell'].includes(String(c.args?.act ?? ''))
      ) {
        taken.push(c)
        break
      }
      if (laterHasQuestion && !curIsQuestion) break
    }

    const probe = bindCallArgumentsToHandles(c, probeVisible, null, null, config)
    if (!probe.ok) break
    const stepNo = taken.length + 1
    if (c.type === 'tool.knowledge-find') {
      probeVisible.push({id: `batch.t${stepNo}`, type: 'knowledge.batch', slots: []})
    }
    if (c.type === 'tool.reason-query' || c.type === 'tool.reason-calc') {
      probeVisible.push({id: `verdict.${stepNo}`, type: 'reason.verdict', slots: []})
    }
    if (c.type === 'tool.session-recall' || c.type === 'tool.knowledge-get' || c.type === 'tool.reason-calc') {
      probeVisible.push({id: `v${stepNo}`, type: 'value.quantity', slots: []})
    }
    taken.push(c)
  }

  return taken
}

// Astra §6: Verify replayed turn outcome & state delta against the episode's expected answer / verdict / state target
// BEFORE admitting packed training targets (separating label-verified, state-delta-verified, unlabeled, and tool-corrected cases!).
function replyContainsExpectedToken(replyLow, expectedStr) {
  const expLow = String(expectedStr ?? '').trim().toLowerCase()
  if (!expLow) return true
  if (/^[+-]?\d+(?:\.\d+)?$/.test(expLow)) {
    const esc = expLow.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    const commaNum = Number(expLow).toLocaleString('en-US').toLowerCase()
    const escComma = commaNum.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    const numRe = new RegExp(`(?<![0-9.])${esc}(?![0-9])|(?<![0-9.])${escComma}(?![0-9])`, 'i')
    return numRe.test(replyLow)
  }
  if (/^[a-z0-9]+$/i.test(expLow)) {
    const esc = expLow.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    return new RegExp(`\\b${esc}\\b`, 'i').test(replyLow)
  }
  return replyLow.includes(expLow)
}

export function verifyReplayedTurnOutcome({
  conv,
  turn,
  turnIndex,
  isFinalTurn,
  prevState,
  nextState,
  calls,
  outcomes
} = {}) {
  // A fallback resolution can add a premise even with intact argument hints.
  const toolResolutions = outcomes.flatMap(o => o?.resolutions ?? [])
  const toolCorrected = toolResolutions.length > 0

  const stateMutatingTypes = new Set([
    'tool.session-remember',
    'tool.reason-assert',
    'tool.session-apply-correction'
  ])
  const answerProducingTypes = new Set([
    'tool.knowledge-get',
    'tool.session-recall',
    'tool.reason-render'
  ])

  const lastReplyOutcome = [...outcomes].reverse().find(o => typeof o?.reply === 'string' && o.reply.trim().length > 0)
  const replyText = String(lastReplyOutcome?.reply ?? '').trim()
  const replyLow = replyText.toLowerCase()

  // 1. State-mutation delta check: any turn calling a state-mutating tool must actually commit or confirm state (or duplicate an active fact)
  const hasStateMutatingCall = calls.some(c => stateMutatingTypes.has(c?.type))
  let stateDeltaVerified = false
  if (hasStateMutatingCall) {
    const prevToldLen = Array.isArray(prevState?.toldFacts) ? prevState.toldFacts.length : 0
    const nextToldLen = Array.isArray(nextState?.toldFacts) ? nextState.toldFacts.length : 0
    const prevPremLen = Array.isArray(prevState?.reasonState?.premises) ? prevState.reasonState.premises.length : 0
    const nextPremLen = Array.isArray(nextState?.reasonState?.premises) ? nextState.reasonState.premises.length : 0
    const hadStateEffect =
      nextToldLen > prevToldLen ||
      nextPremLen > prevPremLen ||
      outcomes.some(
        o =>
          o?.updated === true ||
          o?.duplicate === true ||
          Boolean(o?.closedOfferId) ||
          (Array.isArray(o?.retractedFactIds) && o.retractedFactIds.length > 0) ||
          (Array.isArray(o?.retractedPremiseIds) && o.retractedPremiseIds.length > 0)
      )
    if (!hadStateEffect) {
      return {ok: false, reason: 'outcome-mismatch:missing-state-delta', verificationKind: 'failed', toolCorrected}
    }
    stateDeltaVerified = true
  }

  // 2. Determine explicit gold expectations on this turn (or final turn of conversation)
  const turnGoldKind = turn?.goldKind ?? (isFinalTurn ? conv?.goldKind : null) ?? null
  const turnExpVerdict =
    turn?.expectedVerdict ??
    (isFinalTurn ? conv?.expectedVerdict ?? conv?.entails : null) ??
    null
  const turnExpAnswer =
    turn?.expectedAnswer ??
    (isFinalTurn && conv?.expectedAnswer !== undefined ? conv.expectedAnswer : null) ??
    (isFinalTurn && conv?.expectedTotal !== undefined ? String(conv.expectedTotal) : null)
  const mustIncludeList = [
    ...(Array.isArray(turn?._mustInclude) ? turn._mustInclude : []),
    ...(isFinalTurn && Array.isArray(conv?._mustInclude) ? conv._mustInclude : [])
  ]
  const expectsAbstainOrUnknown =
    turnGoldKind === 'abstain' ||
    turnGoldKind === 'no_answer' ||
    String(turnExpVerdict ?? '').toLowerCase() === 'unknown' ||
    String(turnExpAnswer ?? '').toLowerCase() === 'unknown'

  const scriptedAbstentionCall = calls.some(
    (c, idx) =>
      (c?.type === 'tool.dialog-say' &&
        (String(c.args?.act ?? '').endsWith('no-answer') || String(c.args?.about ?? '').replace(/^@/, '').startsWith('wm.n'))) ||
      (c?.type === 'tool.reason-render' && outcomes[idx]?.status === 'miss' && expectsAbstainOrUnknown)
  )

  // 2b. Reject noisy multi-clause legacy `act.farewell` calls rewritten by `Reading.farewellCheck` guard (Opus Review 16 §3.1)
  for (let i = 0; i < calls.length; i++) {
    const o = outcomes[i]
    if (
      Array.isArray(o?.resolutions) &&
      o.resolutions.some(r => r?.slot === 'act' && r?.from === 'act.farewell' && r?.evidence === 'strong:non-farewell-request-clause')
    ) {
      return {ok: false, reason: 'noisy-legacy-non-farewell-act', verificationKind: 'failed', toolCorrected}
    }
  }

  // 3. Answer-producing calls must never produce an empty reply, nor an unintended lookup/query `miss` unless abstention/unknown is expected!
  const hasAnswerCall =
    calls.some(c => answerProducingTypes.has(c?.type)) ||
    (calls.length > 0 && calls.at(-1)?.type === 'tool.reason-calc')
  if (hasAnswerCall && !replyText) {
    return {ok: false, reason: 'outcome-mismatch:empty-answer-reply', verificationKind: 'failed', toolCorrected}
  }
  if (!expectsAbstainOrUnknown && !scriptedAbstentionCall) {
    for (let i = 0; i < calls.length; i++) {
      const c = calls[i]
      const o = outcomes[i]
      if (!c || !o) continue
      if (o.status === 'miss') {
        const isPostRetractionRecall =
          c.type === 'tool.session-recall' &&
          turnExpAnswer === null &&
          mustIncludeList.length === 0 &&
          turnGoldKind !== 'answer' &&
          (() => {
            const reqSubj = String(o.subject || c.args?.subject || '').replace(/^party\./, '') || 'user'
            const reqField = String(o.field || c.args?.field || '').replace(/^field\./, '')
            const reqRole = String(o.role ?? '').trim().toLowerCase()
            const factsList = Array.isArray(prevState?.facts) ? prevState.facts : []
            const hasExplicitRetract = factsList.some(
              f =>
                f?.retracted === true &&
                (!reqSubj || f.subject === reqSubj) &&
                (!reqField || f.field === reqField) &&
                (!reqRole || String(f.role ?? '').trim().toLowerCase() === reqRole)
            )
            const hasActiveMatch = factsList.some(
              f =>
                f &&
                !f.retracted &&
                (!reqSubj || f.subject === reqSubj) &&
                (!reqField || f.field === reqField) &&
                (!reqRole || String(f.role ?? '').trim().toLowerCase() === reqRole)
            )
            return hasExplicitRetract && !hasActiveMatch
          })()
        if (isPostRetractionRecall) continue
        const missReason =
          c.type === 'tool.knowledge-get' && o.guardrailBlocked
            ? 'outcome-mismatch:kb-guard-blocked'
            : `outcome-mismatch:${String(c.type || 'tool').replace(/^tool\./, '')}-miss`
        return {
          ok: false,
          reason: missReason,
          verificationKind: 'failed',
          toolCorrected
        }
      }
    }
  }

  // 4. Verify explicit gold labels when present (`expectedVerdict`, `entails`, `expectedAnswer`, `_mustInclude`, `goldKind`)
  let hasExplicitLabel = Boolean(turnGoldKind || turnExpVerdict !== null || turnExpAnswer !== null || mustIncludeList.length > 0)
  if (expectsAbstainOrUnknown) {
    const looksConfidentYesNo = /^(?:yes|no)\b[,.\s—–-]/i.test(replyText)
    if (looksConfidentYesNo) {
      return {ok: false, reason: 'outcome-mismatch:confident-answer-on-unknown-target', verificationKind: 'failed', toolCorrected}
    }
  } else {
    if (turnExpVerdict !== null) {
      const evLow = String(turnExpVerdict).trim().toLowerCase()
      const queryVerdicts = outcomes.filter(o => o?.verdict).map(o => String(o.verdict).toLowerCase())
      const replyStartsOppositeYes = /^(?:no|not\s+directly)\b/i.test(replyText)
      const replyStartsOppositeNo = /^yes\b/i.test(replyText)
      if (evLow === 'yes' && (replyStartsOppositeYes || !(/^yes\b/i.test(replyText) || queryVerdicts.includes('yes')))) {
        return {ok: false, reason: 'outcome-mismatch:expected-yes', verificationKind: 'failed', toolCorrected}
      }
      if (evLow === 'no' && (replyStartsOppositeNo || !(/^no\b/i.test(replyText) || /^not directly\b/i.test(replyText) || queryVerdicts.includes('no')))) {
        return {ok: false, reason: 'outcome-mismatch:expected-no', verificationKind: 'failed', toolCorrected}
      }
      if (evLow === 'contradiction' && !(queryVerdicts.includes('contradiction') || /conflict|contradict/i.test(replyText))) {
        return {ok: false, reason: 'outcome-mismatch:expected-contradiction', verificationKind: 'failed', toolCorrected}
      }
    }
    if (turnExpAnswer !== null && String(turnExpAnswer).trim() !== '') {
      if (!replyContainsExpectedToken(replyLow, String(turnExpAnswer))) {
        return {ok: false, reason: 'outcome-mismatch:expected-answer-missing', verificationKind: 'failed', toolCorrected}
      }
    }
    for (const group of mustIncludeList) {
      const alts = Array.isArray(group) ? group : [group]
      if (alts.length > 0 && !alts.some(alt => replyContainsExpectedToken(replyLow, String(alt)))) {
        return {ok: false, reason: 'outcome-mismatch:must-include-missing', verificationKind: 'failed', toolCorrected}
      }
    }
    // Astra Review 18 §3: Verify `goldAnswers` / `rivalAnswers` via non-LLM `scoreSingleCase` on positive answer turns
    // (catches `v7-nq-00083`, `v7-nq-00125`, and unverified positive KB rows!).
    const effGoldAnswers = Array.isArray(turn?.goldAnswers)
      ? turn.goldAnswers
      : isFinalTurn && Array.isArray(conv?.goldAnswers)
        ? conv.goldAnswers
        : null
    if (effGoldAnswers && effGoldAnswers.length > 0 && !expectsAbstainOrUnknown) {
      const effRivals = Array.isArray(turn?.rivalAnswers)
        ? turn.rivalAnswers
        : isFinalTurn && Array.isArray(conv?.rivalAnswers)
          ? conv.rivalAnswers
          : []
      const scored = scoreSingleCase(
        {
          id: conv?.id ?? 'conv',
          goldKind: turnGoldKind ?? 'answer',
          goldAnswers: effGoldAnswers,
          rivalAnswers: effRivals
        },
        {id: conv?.id ?? 'conv', reply: replyText, replyText}
      )
      if (scored !== 'right') {
        return {
          ok: false,
          reason: 'outcome-mismatch:gold-answers-mismatch',
          verificationKind: 'failed',
          toolCorrected
        }
      }
      hasExplicitLabel = true
    }
  }

  // 5. Verify `conv.confirmed` correction contract on the final turn when present
  if (isFinalTurn && typeof conv?.confirmed === 'boolean') {
    hasExplicitLabel = true
    const appliedAny = outcomes.some(o => Boolean(o?.appliedOffer))
    const rejectedAny = outcomes.some(o => Boolean(o?.rejectedOffer))
    if (conv.confirmed === true && rejectedAny && !appliedAny) {
      return {ok: false, reason: 'outcome-mismatch:confirmed-offer-was-rejected', verificationKind: 'failed', toolCorrected}
    }
    if (conv.confirmed === false && appliedAny) {
      return {ok: false, reason: 'outcome-mismatch:unconfirmed-offer-was-applied', verificationKind: 'failed', toolCorrected}
    }
  }

  const verificationKind = hasExplicitLabel
    ? 'label_verified'
    : stateDeltaVerified
      ? 'state_delta_verified'
      : 'unlabeled_dialogue'

  return {ok: true, verificationKind, toolCorrected, toolResolutions}
}

export async function replayConversation(
  conv,
  {config, reader, kb, enableDeduction = true, featureHelper = null, initialSessionState = null, initialHistory = null}
) {
  const helper = featureHelper ?? createEpisodeFeatureExtractor(config)
  let sessionState = initialSessionState ? {...initialSessionState} : createEmptySessionState()
  let history = initialHistory ? [...initialHistory] : createEmptyHistory()

  const firstTurn = conv.turns?.[0] ?? {}
  if (!initialSessionState) {
    if (firstTurn.known || firstTurn.assistantKnown) {
      sessionState = {
        ...sessionState,
        facts: seedInitialKnownFacts(firstTurn.known, firstTurn.assistantKnown)
      }
    }
    if (firstTurn.pendingOffer) {
      sessionState = {...sessionState, pendingOffer: firstTurn.pendingOffer}
    }
    if (firstTurn.openQuestion) {
      sessionState = {
        ...sessionState,
        openQuestion: firstTurn.openQuestion,
        talk: {
          ...sessionState.talk,
          askedQuestion: true,
          lastQuestion: firstTurn.openQuestion.text ?? null,
          field: firstTurn.openQuestion.field ?? null
        }
      }
    }
  }

  const steps = []
  const droppedReasons = {}

  for (let idx = 0; idx < (conv.turns ?? []).length; idx++) {
    const turn = conv.turns[idx]
    const turnIndex = sessionState.turnIndex ?? history.length

    // Support explicit multi-part supervision (`turn.partCalls = [[...], [...]]`) or automatic part partitioning!
    let extractedCalls = null
    if (!Array.isArray(turn.partCalls)) {
      const extracted = extractTurnCalls(turn)
      if (!extracted.ok) {
        droppedReasons[extracted.reason] = (droppedReasons[extracted.reason] ?? 0) + 1
        return {ok: false, steps: [], droppedReasons}
      }
      extractedCalls = extracted.calls
    }

    const readRes = readVisitorMessage(turn.say, reader)
    if (Array.isArray(turn.partCalls) && turn.partCalls.length > readRes.parts.length) {
      const reason = 'unallocated-explicit-part-calls'
      return {
        ok: false, steps: [], droppedReasons: {[reason]: 1},
        bindingDetail: {
          convId: conv.id ?? 'conv', turnIndex, reason,
          readingParts: readRes.parts.length, targetParts: turn.partCalls.length
        }
      }
    }
    let currentState = {...sessionState, turnIndex}
    let remainingCalls = extractedCalls ? [...extractedCalls] : []
    const turnAllCalls = []
    const turnAllOutcomes = []
    const turnPriorValues = []

    for (let pIdx = 0; pIdx < readRes.parts.length; pIdx++) {
      const partReading = readRes.parts[pIdx]
      const partHistory =
        pIdx > 0
          ? [...history, {turn: turnIndex, reading: readRes.parts.slice(0, pIdx).flat(), calls: [], sameTurnPrefix: true}]
          : history
      const wm = await buildWorkingMemory({
        sessionState: currentState,
        history: partHistory,
        partReading,
        kb,
        enableDeduction
      })
      const encoded = encodePartForDecision(config, currentState, history, partReading, wm)

      let rawPartCalls
      if (Array.isArray(turn.partCalls)) {
        rawPartCalls = turn.partCalls[pIdx] ?? []
      } else {
        rawPartCalls = chooseCallsForPart(remainingCalls, pIdx, readRes.parts, encoded, config)
        remainingCalls = remainingCalls.slice(rawPartCalls.length)
      }

      // Expand legacy standalone follow-up `tool.knowledge-get` (without `batch` in the same part)
      // using `currentState.knowledgeFocus` (`register.kf.term`) so anaphoric KB follow-ons bind cleanly!
      const expandedPartCalls = []
      let sawFindInPart = false
      for (const rc of rawPartCalls) {
        if (rc.type === 'tool.knowledge-find') {
          sawFindInPart = true
          expandedPartCalls.push(rc)
        } else if (
          rc.type === 'tool.knowledge-get' &&
          !sawFindInPart &&
          (!rc.args?.batch || !String(rc.args.batch).startsWith('batch.t')) &&
          (rc.args?.subject || rc.args?.query || currentState.knowledgeFocus?.term)
        ) {
          const inlineQuery = rc.args?.subject || rc.args?.query || 'register.kf.term'
          const inlineSource =
            (rc.args?.source
              ? String(rc.args.source).startsWith('knowledge.')
                ? String(rc.args.source)
                : `knowledge.${rc.args.source}`
              : null) ||
            currentState.knowledgeFocus?.source ||
            'knowledge.general'
          expandedPartCalls.push({
            type: 'tool.knowledge-find',
            args: {
              query: inlineQuery,
              source: inlineSource
            }
          })
          sawFindInPart = true
          expandedPartCalls.push({
            ...rc,
            args: {...rc.args, batch: `batch.t${expandedPartCalls.length}`}
          })
        } else {
          expandedPartCalls.push(rc)
        }
      }
      rawPartCalls = expandedPartCalls

      const executedCalls = []
      const executedOutcomes = []
      const batchStore = new Map()
      let reasonState = currentState.reasonState
      let lastVerdictId = null
      let lastBatchId = null
      const decisionTargets = []

      for (let sIdx = 0; sIdx < rawPartCalls.length; sIdx++) {
        const rawCall = rawPartCalls[sIdx]
        const bound = bindCallArgumentsToHandles(
          rawCall,
          encoded.allVisibleWires,
          lastVerdictId,
          lastBatchId,
          config
        )
        if (!bound.ok) {
          droppedReasons[bound.reason] = (droppedReasons[bound.reason] ?? 0) + 1
          return {
            ok: false,
            steps: [],
            droppedReasons,
            bindingDetail: {
              convId: conv.id ?? 'conv',
              turnIndex,
              partIndex: pIdx,
              stepNumber: sIdx + 1,
              say: turn.say,
              call: rawCall,
              reason: bound.reason
            }
          }
        }

        const targetVec = vsaTarget(config, encoded.enc, bound.call)

        // Execute BEFORE committing the training target (Astra §2): NEVER teach the policy a rejected call!
        const execRes = await executeSelectedTool(bound.call, {
          stepNumber: sIdx + 1,
          turnIndex,
          sessionState: currentState,
          history: partHistory,
          reasonState,
          workingMemory: wm,
          kb,
          inputWires: encoded.allVisibleWires,
          reading: partReading,
          batchStore
        })
        if (execRes.outcome.status === 'rejected') {
          const rejReason = `rejected:${bound.call.type}:${execRes.outcome.reason || 'invalid'}`
          droppedReasons[rejReason] = (droppedReasons[rejReason] ?? 0) + 1
          return {
            ok: false,
            steps: [],
            droppedReasons,
            rejectedDetail: {
              convId: conv.id ?? 'conv',
              turnIndex,
              partIndex: pIdx,
              stepNumber: sIdx + 1,
              say: turn.say,
              call: bound.call,
              reason: execRes.outcome.reason || 'invalid'
            }
          }
        }

        decisionTargets.push({
          stepNumber: sIdx + 1,
          call: bound.call,
          target: targetVec
        })

        reasonState = execRes.reasonState
        if (execRes.outcome.verdictId) lastVerdictId = execRes.outcome.verdictId
        if (execRes.outcome.batchId) lastBatchId = execRes.outcome.batchId

        appendStepResultWires(encoded, execRes.wires)

        // Commit state updates after every executed tool step (exact parity with `runCognitiveTurn`!)
        const stepUpdate = applyPartUpdatesToSessionState(currentState, {
          partCalls: [bound.call],
          partOutcomes: [execRes.outcome],
          reasonState,
          turnIndex
        })
        currentState = stepUpdate.nextState
        reasonState = currentState.reasonState
        turnPriorValues.push(...stepUpdate.priorValues)

        executedCalls.push(bound.call)
        executedOutcomes.push(execRes.outcome)
      }

      // Final STOP decision step for this part
      const stopTarget = vsaTarget(config, encoded.enc, null)
      decisionTargets.push({
        stepNumber: rawPartCalls.length + 1,
        call: null,
        target: stopTarget
      })

      turnAllCalls.push(...executedCalls)
      turnAllOutcomes.push(...executedOutcomes)

      const inputSignature = createHash('sha256')
        .update(
          JSON.stringify({
            words: encoded.partInput.words,
            stateWires: encoded.stateWires,
            summaryWires: encoded.summaryWires,
            selectableWmWires: encoded.selectableWmWires
          })
        )
        .digest('hex')

      const packedFeatures = helper.extract(encoded.enc)
      // Astra Review 18 §2: Keep fallback `dialog-say(act.interest)` prior declarative turns in `history`
      // as conversation context, but mark them UNSUPERVISED so the model is NEVER trained to answer
      // human personal statements (e.g. `"I like to swim."`, `"I have an mba degree."`) with social filler!
      const isNonSocialMultiTurnConv =
        turnIndex < (conv.turns?.length ?? 0) - 1 &&
        (String(conv.id ?? '').startsWith('v7-') ||
          Boolean(conv.sourceDataset) ||
          Boolean(Array.isArray(conv.goldAnswers) && conv.goldAnswers.length > 0))
      const isInterestFallbackOnly =
        executedCalls.length === 1 &&
        executedCalls[0]?.type === 'tool.dialog-say' &&
        String(executedCalls[0]?.args?.act ?? '') === 'act.interest'
      const partProj = projectPartReading(partReading)
      const isZeroCallDelegationPart = executedCalls.length === 0
      const unsupervisedSetupFallback = Boolean(
        isZeroCallDelegationPart ||
          (isNonSocialMultiTurnConv &&
            isInterestFallbackOnly &&
            !partProj.isQuestion &&
            !partProj.farewellCheck?.isFarewellAct)
      )

      steps.push({
        convId: conv.id ?? 'conv',
        turnIndex,
        partIndex: pIdx,
        partsInTurn: readRes.parts.length,
        say: turn.say,
        words: encoded.partInput.words,
        pauses: encoded.partInput.pauses,
        inputSignature,
        handles: encoded.enc.handles,
        types: encoded.enc.types,
        worldCount: encoded.enc.worldCount,
        featuresCount: encoded.enc.features.length,
        packed: packedFeatures,
        decisions: decisionTargets,
        ...(unsupervisedSetupFallback ? {unsupervisedSetupFallback: true} : {}),
        outcomes: executedOutcomes.map(o => ({status: o.status, origin: o.origin, reply: o.reply ?? ''}))
      })
    }

    if (!Array.isArray(turn.partCalls) && remainingCalls.length > 0) {
      droppedReasons['unallocated-multipart-calls'] = (droppedReasons['unallocated-multipart-calls'] ?? 0) + 1
      return {ok: false, steps: [], droppedReasons}
    }

    const turnStartIdx = steps.findIndex(st => st.turnIndex === turnIndex)
    const outcomeCheck = verifyReplayedTurnOutcome({
      conv,
      turn,
      turnIndex,
      isFinalTurn: turnIndex === (conv.turns?.length ?? 0) - 1,
      prevState: sessionState,
      nextState: currentState,
      calls: turnAllCalls,
      outcomes: turnAllOutcomes
    })
    if (!outcomeCheck.ok) {
      droppedReasons[outcomeCheck.reason] = (droppedReasons[outcomeCheck.reason] ?? 0) + 1
      return {
        ok: false,
        steps: [],
        droppedReasons,
        outcomeDetail: {
          convId: conv.id ?? 'conv',
          turnIndex,
          say: turn.say,
          reason: outcomeCheck.reason
        }
      }
    }
    if (turnStartIdx >= 0) {
      for (let si = turnStartIdx; si < steps.length; si++) {
        steps[si].verificationKind = outcomeCheck.verificationKind
        steps[si].toolCorrected = outcomeCheck.toolCorrected
      }
    }

    sessionState = {...currentState, turnIndex: turnIndex + 1}
    history = [
      ...history,
      {
        exchangeId: `ex.${turnIndex + 1}`,
        turnIndex,
        visitorText: readRes.text,
        reading: readRes.fullReading,
        calls: turnAllCalls,
        outcomes: turnAllOutcomes,
        openQuestionAfter: sessionState.openQuestion,
        pendingOfferAfter: sessionState.pendingOffer,
        priorValues: turnPriorValues
      }
    ]
  }

  return {ok: true, steps, droppedReasons, finalState: sessionState, history}
}

export function createEpisodeFeatureExtractor(config) {
  const wireNames = buildWireKeyList(config)
  const roles = wireNames.map(name => seed('r' + JSON.stringify([...name, 0])))
  const roleIdxMap = new Map(roles.map((k, i) => [k, i + 1]))
  const transform = space(config)
  const form = wireKeys(wireNames)
  const base = constantFeatures(config)
  const carried = holes(wireNames, base)
  const constCells = base.map((f, at) => {
    const z = transform(f)
    const pairs = form(z.linked, z.edges, carried.constants, carried.constants[at])
    return {pairs, edges: z.edges.map(([to, r]) => [to, roleIdxMap.get(r) ?? 0])}
  })
  const posSeed = seed('rposition')
  const beforePair = [seed('rpause'), seed('vbefore')]
  const afterPair = [seed('rpause'), seed('vafter')]

  return {
    wireNames,
    roles,
    constCells,
    extract(enc) {
      const first = enc.handles.length - enc.features.length
      const atMap = new Map(enc.handles.map((h, i) => [h, i - first]))
      const gone = new Set()
      const texts = new Map()
      const placesMap = new Map()
      const msg = enc.message ?? {}
      const words = msg.words ?? []
      const pauses = msg.pauses ?? []

      for (const w of msg.wires ?? []) {
        const cell = atMap.get(w.id)
        if (!(cell >= 0)) continue
        if (takenOut(w.type)) {
          gone.add(cell)
          continue
        }
        if (w.type === 'vm.value') {
          const txt = String(w.slots.find(([k]) => k === 'text')?.[2] ?? '')
          const isRegister = w.slots.some(([k]) => k === 'register')
          texts.set(cell, txt)
          const pl = []
          if (!isRegister) {
            for (const [from, to] of spans(words, txt)) {
              for (let k = from; k <= to; k++) pl.push([posSeed, seed('vPLACE ' + Math.min(k, 2047))])
              if (pauses[from]) pl.push(beforePair)
              if (pauses[to + 1] ?? true) pl.push(afterPair)
            }
          }
          placesMap.set(cell, pl)
        }
        // Note (V3): `@wm.*` and `@v*` (`value.quantity`) carry strictly de-lexicalized template & `ref` features
        // (zero open-class WordPiece text), matching `src/vsa/words.mjs` 100%!
      }

      const say = carried.begin()(enc)
      const seqCells = []
      const mockInput = constCells.map(c => ({edges: c.edges}))
      for (let cell = 0; cell < enc.features.length; cell++) {
        if (gone.has(cell)) {
          seqCells.push({gone: true, pairs: [], edges: [], text: ''})
          mockInput.push({edges: []})
          continue
        }
        const at = constCells.length + cell
        const z = transform(enc.features[cell])
        const basePairs = form(z.linked, z.edges, say.held, say.own[at] ? say.held[at] : 0)
        const extra = placesMap.get(cell) ?? []
        const rawCleanEdges = z.edges.filter(([to]) => !gone.has(to - constCells.length))
        const cleanEdges = rawCleanEdges.map(([to, r]) => [to, roleIdxMap.get(r) ?? 0])
        seqCells.push({
          gone: false,
          pairs: basePairs.concat(extra),
          edges: cleanEdges,
          text: texts.get(cell) ?? ''
        })
        mockInput.push({edges: rawCleanEdges})
      }
      const depOrder = byDependency(mockInput, constCells.length).filter(cell => !gone.has(cell))
      return {cells: seqCells, order: depOrder}
    }
  }
}

export async function replayConversationsAndAudit(
  conversations,
  {config, reader, kb, dropContradictions = true, allowTestChunker = false} = {}
) {
  const activeConfig = config ?? (await compileVsaLlmMenu())
  let activeReader = reader
  if (!activeReader) {
    const defaultChunker = resolve(import.meta.dirname, '../../wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
    const defaultWasm = resolve(import.meta.dirname, '../../wireVM-webmeet/models/common/assets/kernels.wasm')
    activeReader = await openSyntaxReader(
      existsSync(defaultChunker) ? readFileSync(defaultChunker) : null,
      {
        wasm: existsSync(defaultWasm) ? readFileSync(defaultWasm) : null,
        allowTestChunker
      }
    )
  }
  const activeKb = kb ?? createKnowledgeBase()
  const featureHelper = createEpisodeFeatureExtractor(activeConfig)

  const replayedEpisodes = []
  const dropped = {}
  const signatureTargets = new Map()
  let contradictoryTargets = 0
  let contradictionsDropped = 0

  for (const conv of conversations) {
    const res = await replayConversation(conv, {
      config: activeConfig,
      reader: activeReader,
      kb: activeKb,
      featureHelper
    })
    for (const [k, n] of Object.entries(res.droppedReasons)) {
      dropped[k] = (dropped[k] ?? 0) + n
    }
    if (!res.ok) continue

    let convHasContradiction = false
    for (const step of res.steps) {
      if (step.unsupervisedSetupFallback) continue
      const targetKey = JSON.stringify(step.decisions.map(d => d.call ?? 'STOP'))
      const prev = signatureTargets.get(step.inputSignature)
      if (prev && prev !== targetKey) {
        if (dropContradictions) {
          contradictionsDropped++
          convHasContradiction = true
          break
        } else {
          contradictoryTargets++
        }
      }
    }
    if (convHasContradiction) {
      dropped['contradictory-signature'] = (dropped['contradictory-signature'] ?? 0) + 1
      continue
    }
    for (const step of res.steps) {
      if (step.unsupervisedSetupFallback) continue
      const targetKey = JSON.stringify(step.decisions.map(d => d.call ?? 'STOP'))
      signatureTargets.set(step.inputSignature, targetKey)
      replayedEpisodes.push(step)
    }
  }

  const outcomeAudit = {
    labelVerifiedEpisodes: replayedEpisodes.filter(e => e.verificationKind === 'label_verified').length,
    stateDeltaVerifiedEpisodes: replayedEpisodes.filter(e => e.verificationKind === 'state_delta_verified').length,
    unlabeledDialogueEpisodes: replayedEpisodes.filter(e => e.verificationKind === 'unlabeled_dialogue').length,
    exactCallEpisodes: replayedEpisodes.filter(e => !e.toolCorrected).length,
    toolCorrectedEpisodes: replayedEpisodes.filter(e => Boolean(e.toolCorrected)).length
  }

  return {
    conversationsInput: conversations.length,
    episodesPacked: replayedEpisodes.length,
    decisionsPacked: replayedEpisodes.reduce((s, e) => s + e.decisions.length, 0),
    contradictoryTargets,
    contradictionsDropped,
    outcomeAudit,
    dropped,
    episodes: replayedEpisodes
  }
}

// Categorize a turn for Run A / Run B turn-mix balance reporting & corpus diet hygiene.
export function categorizeTurnRecord(turn) {
  const flatPartCalls = Array.isArray(turn?.partCalls) ? turn.partCalls.flatMap(pc => (Array.isArray(pc) ? pc : [])) : []
  const calls = [...(Array.isArray(turn?.reason) ? turn.reason : []), ...(Array.isArray(turn?.calls) ? turn.calls : []), ...flatPartCalls]
  const types = calls.map(c => c?.type).filter(Boolean)
  if (types.some(t => t.startsWith('tool.knowledge-'))) return 'knowledge'
  if (types.includes('tool.session-offer-correction') || types.includes('tool.session-apply-correction')) {
    return 'correction'
  }
  if (types.some(t => t.startsWith('tool.reason-'))) return 'reasoning'
  if (types.includes('tool.frame-confirm')) return 'unsupported-op:tool.frame-confirm'
  if (types.includes('tool.frame-lookup') || types.includes('tool.session-recall')) return 'session-recall'
  if (
    types.includes('tool.frame-set') ||
    types.includes('tool.session-remember') ||
    (Array.isArray(turn?.facts) && turn.facts.length > 0)
  ) {
    return 'session-remember'
  }
  return 'dialogue'
}

function hasTurn0SingleKnownRecallShortcut(conv) {
  const t0 = conv?.turns?.[0]
  if (!t0) return false
  const calls = [...(Array.isArray(t0.reason) ? t0.reason : []), ...(Array.isArray(t0.calls) ? t0.calls : [])]
  const types = calls.map(c => c?.type)
  const hasRecall = types.includes('tool.frame-lookup') || types.includes('tool.session-recall')
  if (!hasRecall) return false
  const hasSet =
    types.includes('tool.frame-set') ||
    types.includes('tool.session-remember') ||
    (Array.isArray(t0.facts) && t0.facts.length > 0)
  if (hasSet) return false
  const userKnownEntries = Object.entries(t0.known ?? {}).filter(
    ([, v]) => v !== null && v !== undefined && String(v).trim() !== ''
  )
  const asstKnownEntries = Object.entries(t0.assistantKnown ?? {}).filter(
    ([, v]) => v !== null && v !== undefined && String(v).trim() !== ''
  )
  const totalKnown = userKnownEntries.length + asstKnownEntries.length
  // Drop Turn-0 recall when only 1 field is known (teaches a blind "pick the only known slot" shortcut)
  if (totalKnown === 1) return true
  if (userKnownEntries.length === 1 && asstKnownEntries.length === 0) return true
  return false
}

function normAuditUtterance(s) {
  return String(s ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

function turn0CollisionSignature(turn0) {
  const cleanObj = obj => {
    if (!obj || typeof obj !== 'object') return null
    const entries = Object.entries(obj)
      .filter(([, v]) => v !== null && v !== undefined && String(v).trim() !== '')
      .sort((a, b) => (a[0] < b[0] ? -1 : 1))
    return entries.length ? Object.fromEntries(entries) : null
  }
  return JSON.stringify([
    normAuditUtterance(turn0?.say),
    cleanObj(turn0?.known),
    cleanObj(turn0?.assistantKnown)
  ])
}

function kbSingleTurnTemplateKey(turn) {
  const calls = [...(Array.isArray(turn?.reason) ? turn.reason : []), ...(Array.isArray(turn?.calls) ? turn.calls : [])]
  const findCall = calls.find(c => c?.type === 'tool.knowledge-find')
  const getCall = calls.find(c => c?.type === 'tool.knowledge-get')
  if (!findCall && !getCall) return null
  const rawQ = findCall?.args?.query ?? getCall?.args?.subject ?? getCall?.args?.query ?? ''
  const q = lower(String(rawQ).replace(/^literal\./, '').replace(/_20/g, ' '))
  let masked = lower(turn?.say ?? '')
  if (q && q.length >= 2) masked = masked.replaceAll(q, '<q>')
  return `${findCall?.args?.source ?? getCall?.args?.source ?? ''}|${getCall?.args?.field ?? ''}|${masked}`
}

// Apply deterministic corpus diet hygiene so KB turns stay balanced at ~10-12% with <= 15 max repeat,
// 0 Turn-0 collisions, and 0% Turn-0 single-known-field recall shortcuts.
export function filterCorpusForRun(
  rawCandidates,
  {
    maxKbFollowupRepeats = 15,
    maxKbSingleTemplateRepeats = 4,
    maxExactSentenceRepeats = 15,
    maxSocialShare = null
  } = {}
) {
  const kbFollowupCounts = new Map()
  const kbTemplateCounts = new Map()
  const exactSentenceCounts = new Map()
  const seenTurn0Signatures = new Set()
  const kept = []
  const keptByBatch = {}
  const dietDrops = {
    turn0SingleKnownRecallShortcut: 0,
    turn0CollisionDuplicate: 0,
    kbFollowupRepeatCap: 0,
    kbSingleTurnTemplateCap: 0,
    exactSentenceRepeatCap: 0,
    socialShareCap: 0
  }

  for (const item of rawCandidates) {
    const {conv, batchName} = item

    if (hasTurn0SingleKnownRecallShortcut(conv)) {
      dietDrops.turn0SingleKnownRecallShortcut++
      continue
    }

    const t0Sig = turn0CollisionSignature(conv.turns?.[0])
    if (seenTurn0Signatures.has(t0Sig)) {
      dietDrops.turn0CollisionDuplicate++
      continue
    }

    if (batchName !== 'vsallm-core-v1') {
      let exceedFollowup = false
      for (let ti = 1; ti < (conv.turns ?? []).length; ti++) {
        const t = conv.turns[ti]
        if (categorizeTurnRecord(t) === 'knowledge') {
          const key = normAuditUtterance(t.say)
          if ((kbFollowupCounts.get(key) ?? 0) >= maxKbFollowupRepeats) {
            exceedFollowup = true
            break
          }
        }
      }
      if (exceedFollowup) {
        dietDrops.kbFollowupRepeatCap++
        continue
      }

      if ((conv.turns ?? []).length === 1 && categorizeTurnRecord(conv.turns[0]) === 'knowledge') {
        const tKey = kbSingleTurnTemplateKey(conv.turns[0])
        if (tKey && (kbTemplateCounts.get(tKey) ?? 0) >= maxKbSingleTemplateRepeats) {
          dietDrops.kbSingleTurnTemplateCap++
          continue
        }
      }
    }

    // Cap exact normalized sentence repeats across legacy batch turns at `<= maxExactSentenceRepeats` (`15`),
    // while keeping 100% of curated `vsallm-core-v1` conversations intact (`0` Turn-0 collisions still enforced above!)
    if (batchName !== 'vsallm-core-v1') {
      let exceedExactSent = false
      for (const t of conv.turns ?? []) {
        const sKey = normAuditUtterance(t.say)
        if (sKey && (exactSentenceCounts.get(sKey) ?? 0) >= maxExactSentenceRepeats) {
          exceedExactSent = true
          break
        }
      }
      if (exceedExactSent) {
        dietDrops.exactSentenceRepeatCap++
        continue
      }
    }

    // Commit counts for accepted conversation
    seenTurn0Signatures.add(t0Sig)
    if (batchName !== 'vsallm-core-v1' && (conv.turns ?? []).length === 1 && categorizeTurnRecord(conv.turns[0]) === 'knowledge') {
      const tKey = kbSingleTurnTemplateKey(conv.turns[0])
      if (tKey) kbTemplateCounts.set(tKey, (kbTemplateCounts.get(tKey) ?? 0) + 1)
    }
    for (let ti = 0; ti < (conv.turns ?? []).length; ti++) {
      const t = conv.turns[ti]
      const sKey = normAuditUtterance(t.say)
      if (batchName !== 'vsallm-core-v1' && sKey) {
        exactSentenceCounts.set(sKey, (exactSentenceCounts.get(sKey) ?? 0) + 1)
      }
      if (ti > 0 && categorizeTurnRecord(t) === 'knowledge') {
        kbFollowupCounts.set(sKey, (kbFollowupCounts.get(sKey) ?? 0) + 1)
      }
    }

    kept.push(conv)
    keptByBatch[batchName] = (keptByBatch[batchName] ?? 0) + 1
  }

  // Optional pure-social turn-share cap (`--max-social-share 0.20`): cap pure-social `smalltalk*`
  // (`["tool.dialog-say"]`-only) conversations deterministically so casual social turns never drown out tool calls.
  let finalKept = kept
  if (typeof maxSocialShare === 'number' && maxSocialShare > 0 && maxSocialShare < 1) {
    const isPureSocialItem = item => {
      const bn = item.batchName
      if (!bn.startsWith('smalltalk') || bn === 'smalltalk-coherence186') return false
      const turns = item.conv?.turns ?? []
      return (
        turns.length > 0 &&
        turns.every(t => {
          const cat = categorizeTurnRecord(t)
          return cat === 'social' || cat === 'dialogue' || cat === 'other'
        })
      )
    }
    // Re-tag kept items with batchName using parallel metadata scan
    const itemByConv = new Map()
    for (const item of rawCandidates) itemByConv.set(item.conv, item)
    const coreItems = []
    const socialItems = []
    let coreTurns = 0
    for (const conv of kept) {
      const item = itemByConv.get(conv) ?? {conv, batchName: ''}
      if (isPureSocialItem(item)) socialItems.push(item)
      else {
        coreItems.push(item)
        coreTurns += (conv.turns ?? []).length
      }
    }
    const maxSocialTurns = Math.floor((maxSocialShare / (1 - maxSocialShare)) * coreTurns)
    let socialTurnsKept = 0
    // Deterministic spread across socialItems so all legacy social sources remain represented
    const step = socialItems.length > 0 ? Math.max(1, socialItems.length) : 1
    const keptSocial = []
    for (let i = 0; i < socialItems.length; i++) {
      const it = socialItems[i]
      const nt = (it.conv?.turns ?? []).length
      if (socialTurnsKept + nt <= maxSocialTurns) {
        keptSocial.push(it)
        socialTurnsKept += nt
      } else {
        dietDrops.socialShareCap++
        keptByBatch[it.batchName] = Math.max(0, (keptByBatch[it.batchName] ?? 1) - 1)
      }
    }
    void step
    finalKept = [...coreItems.map(x => x.conv), ...keptSocial.map(x => x.conv)]
  }

  const turnMix = {}
  let totalTurns = 0
  for (const conv of finalKept) {
    for (const t of conv.turns ?? []) {
      const cat = categorizeTurnRecord(t)
      turnMix[cat] = (turnMix[cat] ?? 0) + 1
      totalTurns++
    }
  }

  let maxObservedSentenceRepeat = 0
  let maxObservedKbFollowupRepeat = 0
  for (const v of exactSentenceCounts.values()) {
    if (v > maxObservedSentenceRepeat) maxObservedSentenceRepeat = v
  }
  for (const v of kbFollowupCounts.values()) {
    if (v > maxObservedKbFollowupRepeat) maxObservedKbFollowupRepeat = v
  }

  return {
    kept: finalKept,
    keptByBatch,
    dietDrops,
    turnMix,
    totalTurns,
    maxObservedSentenceRepeat,
    maxObservedKbFollowupRepeat
  }
}

// Build standalone vocabulary from word frequencies across packed training texts + ASCII subword fallback + mention tokens.
export function buildStandaloneVocabFromTexts(textCountsMap, maxVocab = 16384) {
  const tokenFreq = new Map()
  for (const [txt, epCount] of textCountsMap.entries()) {
    const plain = String(txt ?? '')
      .replace(/[\u0000\ufffd]/gu, '')
      .toLowerCase()
      .normalize('NFD')
      .replace(/\p{Mn}/gu, '')
    for (const tok of plain.split(/\s+/u)) {
      if (!tok) continue
      const clean = tok.replace(/^[.,;:!?()[\]{}"'“”‘’]+|[.,;:!?()[\]{}"'“”‘’]+$/gu, '')
      if (clean) tokenFreq.set(clean, (tokenFreq.get(clean) ?? 0) + epCount)
      tokenFreq.set(tok, (tokenFreq.get(tok) ?? 0) + epCount)
    }
  }

  const vocab = ['[PAD]', '[UNK]']
  for (const ch of 'abcdefghijklmnopqrstuvwxyz0123456789-_/.:,?!\'"+=()[]@#%&*') {
    vocab.push(ch)
    vocab.push('##' + ch)
  }
  const seen = new Set(vocab)
  for (const mt of mentionTokensList) {
    if (!seen.has(mt) && vocab.length < maxVocab) {
      seen.add(mt)
      vocab.push(mt)
    }
  }
  const sorted = [...tokenFreq.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))
  for (const [tok] of sorted) {
    if (!seen.has(tok) && vocab.length < maxVocab) {
      seen.add(tok)
      vocab.push(tok)
    }
  }
  return vocab
}

// Tokenize every unique cell text using `src/vsa/words.mjs` `weightedWordPieces()` directly for 100.0% JS/PyTorch parity!
export function encodeUniqueTextsToPieces(uniqueTexts, vocabList, maxPieces = MAX_PIECES_PER_CELL) {
  const vocabMap = new Map(vocabList.map((w, i) => [w, i]))
  const n = uniqueTexts.length
  const pieceIds = new Int32Array(n * maxPieces)
  const pieceWts = new Float32Array(n * maxPieces)
  let incompleteWordpieceSums = 0

  for (let ti = 0; ti < n; ti++) {
    const pairs = weightedWordPieces(uniqueTexts[ti], vocabMap, maxPieces)
    if (!pairs.length) continue
    const base = ti * maxPieces
    let rowSum = 0
    for (let slot = 0; slot < pairs.length; slot++) {
      pieceIds[base + slot] = pairs[slot][0]
      pieceWts[base + slot] = pairs[slot][1]
      rowSum += pairs[slot][1]
    }
    if (Math.abs(rowSum - 1.0) > 1e-4) incompleteWordpieceSums++
  }
  return {pieceIds, pieceWts, maxPieces, incompleteWordpieceSums}
}

function align8(offset) {
  return (offset + 7) & ~7
}

function writeAlignedSections(binPath, metaPath, extraMeta, namedArrays) {
  const fd = openSync(binPath, 'w')
  let offset = 0
  const sections = {}
  try {
    for (const [name, dtype, typedArr] of namedArrays) {
      const aligned = align8(offset)
      if (aligned > offset) {
        writeSync(fd, Buffer.alloc(aligned - offset))
        offset = aligned
      }
      const buf = Buffer.from(typedArr.buffer, typedArr.byteOffset, typedArr.byteLength)
      if (buf.length > 0) {
        writeSync(fd, buf)
      }
      sections[name] = {
        dtype,
        offset,
        length: typedArr.length,
        byteLength: buf.length
      }
      offset += buf.length
    }
  } finally {
    closeSync(fd)
  }
  writeFileSync(metaPath, JSON.stringify({...extraMeta, totalBytes: offset, sections}, null, 2) + '\n')
}

// The experiment appends three training conversations per graph. Validate the
// source before applying the ordinary leak, eligibility, limit and diet filters.
export function parseGraphComposition(raw) {
  const rows = raw.split('\n').filter(line => line.trim()).map(line => JSON.parse(line))
  if (!rows.length) throw Error('Empty --graph-composition training file')
  const variants = new Map()
  for (const conv of rows) {
    const match = /^(g9-\d+)-(combined|split|separate)$/.exec(conv?.id)
    if (!match) throw Error('Invalid --graph-composition conversation ID: ' + conv?.id)
    if ([conv.split, conv.sourceSplit].some(s => s !== undefined && s !== 'train')) {
      throw Error('Non-training --graph-composition row: ' + conv.id)
    }
    const [, group, variant] = match
    if (!variants.has(group)) variants.set(group, new Set())
    const seen = variants.get(group)
    if (seen.has(variant)) throw Error('Duplicate --graph-composition conversation: ' + conv.id)
    seen.add(variant)
  }
  for (const [group, seen] of variants) {
    if (seen.size !== 3) throw Error('Incomplete --graph-composition group: ' + group)
  }
  return {rows, groups: variants.size, sha256: createHash('sha256').update(raw).digest('hex')}
}

export function trainingSources(runKind, graphComposition = false) {
  if (!graphComposition) return TARGET_BATCHES
  if (runKind !== 'A' && runKind !== 'B') throw Error('--graph-composition requires --run A or B')
  return [...TARGET_BATCHES, GRAPH_COMPOSITION_BATCH]
}

export function loadGraphComposition(batchesDir) {
  const path = join(batchesDir, GRAPH_COMPOSITION_BATCH.name, GRAPH_COMPOSITION_BATCH.trainFiles[0])
  if (!existsSync(path)) throw Error('Missing --graph-composition training file: ' + path)
  return parseGraphComposition(readFileSync(path, 'utf8'))
}

// Match the exact source objects so a different batch with the same ID cannot
// conceal a missing variant. The optional social cap can reorder conversations.
export function keepCompositionAtEnd(conversations, composition) {
  const expected = new Set(composition.rows)
  const base = []
  const retained = []
  for (const conv of conversations) {
    if (expected.delete(conv)) retained.push(conv)
    else base.push(conv)
  }
  if (expected.size) {
    const example = expected.values().next().value.id
    throw Error(`--graph-composition retained ${retained.length}/${composition.rows.length} after filters and --limit, missing ${example}`)
  }
  return base.concat(retained)
}

// Worker offsets are transient. Verify every graph part against the same
// majority decision as the final shard writer before writing any final shard.
export function auditCompositionEpisodes(composition, summaries, workerTexts, canonicalSigTarget) {
  const ids = new Set(composition.rows.map(c => c.id))
  let conversationsPacked = 0, episodesPacked = 0, decisionsPacked = 0
  for (const [wi, summary] of summaries.entries()) {
    for (const {id, start, episodes, decisions} of summary.compositionEpisodes ?? []) {
      if (!ids.delete(id) || !episodes) throw Error('Unexpected or empty --graph-composition replay: ' + id)
      for (let ei = start; ei < start + episodes; ei++) {
        const [sig, target] = workerTexts[wi].signatures[ei]
        if (canonicalSigTarget.get(sig) !== target) {
          throw Error(`--graph-composition ${id} would lose part ${ei - start} to a contradictory signature`)
        }
      }
      conversationsPacked++
      episodesPacked += episodes
      decisionsPacked += decisions
    }
  }
  if (ids.size) throw Error('Missing --graph-composition replay: ' + ids.values().next().value)
  return {
    batch: GRAPH_COMPOSITION_BATCH.name, file: GRAPH_COMPOSITION_BATCH.trainFiles[0],
    sha256: composition.sha256, groups: composition.groups, conversationsInput: composition.rows.length,
    conversationsPacked, episodesPacked, decisionsPacked
  }
}

// Worker thread implementation: replays an assigned slice of conversations and writes compact binary buffers!
async function runWorkerShard({
  shardIndex,
  conversations,
  compositionStart = Infinity,
  outDir,
  chunkerPath,
  wasmPath,
  csPath,
  catalogDir
}) {
  if (!chunkerPath || !existsSync(chunkerPath)) {
    throw Error(`Missing required syntacticChunker file at ${chunkerPath} — refusing fallback chunker during packing`)
  }
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {
    wasm: wasmBytes,
    allowTestChunker: false
  })
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = openNodeCatalog(catalogDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  const helper = createEpisodeFeatureExtractor(config)
  const nConst = config.constants
  const arity = Math.max(...config.slots.map(s => s.length))

  // Pre-growable typed array builders
  const epCellStarts = [0]
  const epWorldCounts = []
  const epDecisionStarts = [0]
  const epSignatures = []

  const cellGone = []
  const cellTypes = []
  const cellLocalTextIds = []
  const cellPairStarts = [0]
  const cellEdgeStarts = [0]
  const depOrders = []
  const epOrderStarts = [0]

  let pairsCap = 65536
  let pairsLen = 0
  let pairsBuf = new Uint32Array(pairsCap * 2)
  const pushPair = (r, v) => {
    if (pairsLen >= pairsCap) {
      pairsCap *= 2
      const next = new Uint32Array(pairsCap * 2)
      next.set(pairsBuf)
      pairsBuf = next
    }
    pairsBuf[pairsLen * 2] = r >>> 0
    pairsBuf[pairsLen * 2 + 1] = v >>> 0
    pairsLen++
  }

  let edgesCap = 16384
  let edgesLen = 0
  let edgesBuf = new Int32Array(edgesCap * 2)
  const pushEdge = (to, roleIdx) => {
    if (edgesLen >= edgesCap) {
      edgesCap *= 2
      const next = new Int32Array(edgesCap * 2)
      next.set(edgesBuf)
      edgesBuf = next
    }
    edgesBuf[edgesLen * 2] = to
    edgesBuf[edgesLen * 2 + 1] = roleIdx
    edgesLen++
  }

  const decStride = 3 + arity
  const decisionsFlat = []

  const localTextMap = new Map()
  const localTexts = []
  const localTextCounts = []
  const dropped = {}
  const compositionEpisodes = []
  let conversationsOk = 0

  for (const [index, conv] of conversations.entries()) {
    const res = await replayConversation(conv, {config, reader, kb, featureHelper: helper})
    for (const [k, n] of Object.entries(res.droppedReasons)) {
      dropped[k] = (dropped[k] ?? 0) + n
    }
    if (index >= compositionStart) {
      if (!res.ok || !res.steps.length || res.steps.some(step => step.unsupervisedSetupFallback)) {
        const reason = Object.keys(res.droppedReasons).join(', ') || 'unsupervised or empty part'
        catalog.close()
        throw Error(`--graph-composition replay failed for ${conv.id}: ${reason}`)
      }
      compositionEpisodes.push({
        id: conv.id, start: epWorldCounts.length, episodes: res.steps.length,
        decisions: res.steps.reduce((sum, step) => sum + step.decisions.length, 0)
      })
    }
    if (!res.ok) continue
    conversationsOk++

    for (const step of res.steps) {
      if (step.unsupervisedSetupFallback) continue
      const epIdx = epWorldCounts.length
      const targetKey = JSON.stringify(step.decisions.map(d => d.call ?? 'STOP'))
      epSignatures.push([step.inputSignature, targetKey])
      epWorldCounts.push(step.worldCount)

      const cells = step.packed.cells
      for (let ci = 0; ci < cells.length; ci++) {
        const c = cells[ci]
        cellGone.push(c.gone ? 1 : 0)
        cellTypes.push(step.types[nConst + ci] ?? 0)
        if (c.text && !c.gone) {
          let tid = localTextMap.get(c.text)
          if (tid === undefined) {
            tid = localTexts.length
            localTextMap.set(c.text, tid)
            localTexts.push(c.text)
            localTextCounts.push(0)
          }
          localTextCounts[tid]++
          cellLocalTextIds.push(tid)
        } else {
          cellLocalTextIds.push(-1)
        }

        for (const [r, v] of c.pairs) pushPair(r, v)
        cellPairStarts.push(pairsLen)

        for (const [to, rIdx] of c.edges) pushEdge(to, rIdx)
        cellEdgeStarts.push(edgesLen)
      }
      epCellStarts.push(cellGone.length)

      for (const ordIdx of step.packed.order) depOrders.push(ordIdx)
      epOrderStarts.push(depOrders.length)

      for (const dec of step.decisions) {
        const t = dec.target // [stepPos, op, arg0, ...]
        decisionsFlat.push(epIdx, t[0], t[1])
        for (let a = 0; a < arity; a++) {
          decisionsFlat.push(t[2 + a] ?? -1)
        }
      }
      epDecisionStarts.push(decisionsFlat.length / decStride)
    }
  }

  catalog.close()

  const tmpPrefix = join(outDir, `_worker-${String(shardIndex).padStart(2, '0')}`)
  writeAlignedSections(`${tmpPrefix}.raw.bin`, `${tmpPrefix}.raw.meta.json`, {shardIndex}, [
    ['ep_cell_starts', 'int32', Int32Array.from(epCellStarts)],
    ['ep_world_counts', 'int32', Int32Array.from(epWorldCounts)],
    ['ep_decision_starts', 'int32', Int32Array.from(epDecisionStarts)],
    ['ep_order_starts', 'int32', Int32Array.from(epOrderStarts)],
    ['dep_orders', 'int32', Int32Array.from(depOrders)],
    ['cell_gone', 'uint8', Uint8Array.from(cellGone)],
    ['cell_types', 'uint16', Uint16Array.from(cellTypes)],
    ['cell_local_text_ids', 'int32', Int32Array.from(cellLocalTextIds)],
    ['cell_pair_starts', 'int32', Int32Array.from(cellPairStarts)],
    ['pairs', 'uint32', pairsBuf.subarray(0, pairsLen * 2)],
    ['cell_edge_starts', 'int32', Int32Array.from(cellEdgeStarts)],
    ['edges', 'int32', edgesBuf.subarray(0, edgesLen * 2)],
    ['decisions', 'int32', Int32Array.from(decisionsFlat)]
  ])
  writeFileSync(
    `${tmpPrefix}.texts.json`,
    JSON.stringify({texts: localTexts, counts: localTextCounts, signatures: epSignatures})
  )

  return {
    shardIndex,
    conversationsInput: conversations.length,
    conversationsOk,
    ...(compositionEpisodes.length ? {compositionEpisodes} : {}),
    episodesRaw: epWorldCounts.length,
    decisionsRaw: decisionsFlat.length / decStride,
    dropped
  }
}

if (!isMainThread && workerData?.kind === 'replay-shard') {
  const summary = await runWorkerShard(workerData)
  parentPort.postMessage(summary)
  process.exit(0)
}

function readTypedSection(buf, sec) {
  const slice = buf.subarray(sec.offset, sec.offset + sec.byteLength)
  const ab = slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength)
  if (sec.dtype === 'int32') return new Int32Array(ab)
  if (sec.dtype === 'uint32') return new Uint32Array(ab)
  if (sec.dtype === 'uint16') return new Uint16Array(ab)
  if (sec.dtype === 'uint8') return new Uint8Array(ab)
  throw Error('Unknown section dtype: ' + sec.dtype)
}

// Pack a conversation list in parallel across `numWorkers` into compact binary shards (`< 4 GB` RAM!).
export async function packConversationsToBinaryShards(
  conversations,
  {
    outDir,
    numWorkers = 10,
    existingVocab = null,
    graphComposition = null,
    maxVocab = 16384,
    chunkerPath,
    wasmPath,
    csPath,
    catalogDir
  }
) {
  if (graphComposition) conversations = keepCompositionAtEnd(conversations, graphComposition)
  rmSync(outDir, {recursive: true, force: true})
  mkdirSync(outDir, {recursive: true})

  const config = await compileVsaLlmMenu()
  const arity = Math.max(...config.slots.map(s => s.length))
  const decStride = 3 + arity
  const activeWorkers = Math.max(1, Math.min(numWorkers, Math.ceil(Math.max(1, conversations.length) / 32)))
  const sliceSize = Math.ceil(conversations.length / activeWorkers)

  const workerPromises = []
  for (let w = 0; w < activeWorkers; w++) {
    const slice = conversations.slice(w * sliceSize, (w + 1) * sliceSize)
    if (!slice.length) continue
    workerPromises.push(
      new Promise((resolvePromise, rejectPromise) => {
        const worker = new Worker(new URL(import.meta.url), {
          workerData: {
            kind: 'replay-shard',
            shardIndex: w,
            conversations: slice,
            ...(graphComposition ? {compositionStart: conversations.length - graphComposition.rows.length - w * sliceSize} : {}),
            outDir,
            chunkerPath,
            wasmPath,
            csPath,
            catalogDir
          }
        })
        worker.on('message', resolvePromise)
        worker.on('error', rejectPromise)
        worker.on('exit', code => {
          if (code !== 0) rejectPromise(new Error(`Replay worker ${w} exited with code ${code}`))
        })
      })
    )
  }

  const workerSummaries = (await Promise.all(workerPromises)).sort((a, b) => a.shardIndex - b.shardIndex)

  // First pass across worker metadata: determine canonical target for each inputSignature (majority vote)
  // and collect global unique texts & frequencies!
  const sigVotes = new Map() // sig -> Map(targetKey -> count)
  const workerTextsMeta = []
  for (const ws of workerSummaries) {
    const tmpPrefix = join(outDir, `_worker-${String(ws.shardIndex).padStart(2, '0')}`)
    const tm = JSON.parse(readFileSync(`${tmpPrefix}.texts.json`, 'utf8'))
    workerTextsMeta.push(tm)
    for (const [sig, targetKey] of tm.signatures) {
      let m = sigVotes.get(sig)
      if (!m) {
        m = new Map()
        sigVotes.set(sig, m)
      }
      m.set(targetKey, (m.get(targetKey) ?? 0) + 1)
    }
  }

  const canonicalSigTarget = new Map()
  for (const [sig, m] of sigVotes.entries()) {
    let bestKey = ''
    let bestCnt = -1
    for (const [k, cnt] of m.entries()) {
      if (cnt > bestCnt) {
        bestCnt = cnt
        bestKey = k
      }
    }
    canonicalSigTarget.set(sig, bestKey)
  }

  const compositionAudit = graphComposition
    ? auditCompositionEpisodes(graphComposition, workerSummaries, workerTextsMeta, canonicalSigTarget)
    : null
  const globalTextMap = new Map()
  const globalTexts = []
  const globalTextFreq = new Map()
  const workerLocalToGlobalText = []

  for (let wi = 0; wi < workerSummaries.length; wi++) {
    const tm = workerTextsMeta[wi]
    const remap = new Int32Array(tm.texts.length)
    for (let ti = 0; ti < tm.texts.length; ti++) {
      const txt = tm.texts[ti]
      let gid = globalTextMap.get(txt)
      if (gid === undefined) {
        gid = globalTexts.length
        globalTextMap.set(txt, gid)
        globalTexts.push(txt)
      }
      remap[ti] = gid
      globalTextFreq.set(txt, (globalTextFreq.get(txt) ?? 0) + (tm.counts[ti] ?? 1))
    }
    workerLocalToGlobalText.push(remap)
  }

  const vocab = existingVocab ?? buildStandaloneVocabFromTexts(globalTextFreq, maxVocab)
  writeFileSync(join(outDir, 'vocab.json'), JSON.stringify(vocab) + '\n')

  const {pieceIds, pieceWts, maxPieces, incompleteWordpieceSums} = encodeUniqueTextsToPieces(
    globalTexts,
    vocab,
    MAX_PIECES_PER_CELL
  )
  writeAlignedSections(
    join(outDir, 'texts.bin'),
    join(outDir, 'texts.meta.json'),
    {uniqueTexts: globalTexts.length, maxPieces, vocabSize: vocab.length, incompleteWordpieceSums},
    [
      ['piece_ids', 'int32', pieceIds],
      ['piece_wts', 'float32', pieceWts]
    ]
  )

  // Second pass: stream one worker raw file at a time, filter out any episode whose target disagrees with
  // canonicalSigTarget (guaranteeing 0 contradictory targets!), remap text IDs to global IDs, write final shard,
  // and immediately delete the temporary worker file!
  const dropped = {}
  let conversationsOk = 0
  let totalEpisodesPacked = 0
  let totalDecisionsPacked = 0
  let contradictionsDropped = 0
  const shardManifests = []

  for (let wi = 0; wi < workerSummaries.length; wi++) {
    const ws = workerSummaries[wi]
    conversationsOk += ws.conversationsOk
    for (const [k, n] of Object.entries(ws.dropped)) {
      dropped[k] = (dropped[k] ?? 0) + n
    }

    const tmpPrefix = join(outDir, `_worker-${String(ws.shardIndex).padStart(2, '0')}`)
    const rawMeta = JSON.parse(readFileSync(`${tmpPrefix}.raw.meta.json`, 'utf8'))
    const rawBuf = readFileSync(`${tmpPrefix}.raw.bin`)
    const s = rawMeta.sections

    const epCellStarts = readTypedSection(rawBuf, s.ep_cell_starts)
    const epWorldCounts = readTypedSection(rawBuf, s.ep_world_counts)
    const epDecisionStarts = readTypedSection(rawBuf, s.ep_decision_starts)
    const epOrderStarts = readTypedSection(rawBuf, s.ep_order_starts)
    const depOrders = readTypedSection(rawBuf, s.dep_orders)
    const cellGone = readTypedSection(rawBuf, s.cell_gone)
    const cellTypes = readTypedSection(rawBuf, s.cell_types)
    const cellLocalTextIds = readTypedSection(rawBuf, s.cell_local_text_ids)
    const cellPairStarts = readTypedSection(rawBuf, s.cell_pair_starts)
    const pairs = readTypedSection(rawBuf, s.pairs)
    const cellEdgeStarts = readTypedSection(rawBuf, s.cell_edge_starts)
    const edges = readTypedSection(rawBuf, s.edges)
    const decisions = readTypedSection(rawBuf, s.decisions)

    const sigs = workerTextsMeta[wi].signatures
    const textRemap = workerLocalToGlobalText[wi]

    const outEpCellStarts = [0]
    const outEpWorldCounts = []
    const outEpOrderStarts = [0]
    const outDepOrders = []
    const outCellGone = []
    const outCellTypes = []
    const outCellTextIds = []
    const outCellPairStarts = [0]
    const outCellEdgeStarts = [0]
    const outDecisions = []

    const pairChunks = []
    let outPairsCount = 0
    const edgeChunks = []
    let outEdgesCount = 0

    for (let ei = 0; ei < epWorldCounts.length; ei++) {
      const [sig, targetKey] = sigs[ei]
      if (canonicalSigTarget.get(sig) !== targetKey) {
        contradictionsDropped++
        continue
      }
      const newEpIdx = outEpWorldCounts.length
      outEpWorldCounts.push(epWorldCounts[ei])

      const cStart = epCellStarts[ei]
      const cEnd = epCellStarts[ei + 1]
      for (let ci = cStart; ci < cEnd; ci++) {
        outCellGone.push(cellGone[ci])
        outCellTypes.push(cellTypes[ci])
        const ltid = cellLocalTextIds[ci]
        outCellTextIds.push(ltid >= 0 ? textRemap[ltid] : -1)

        const pStart = cellPairStarts[ci]
        const pEnd = cellPairStarts[ci + 1]
        outPairsCount += pEnd - pStart
        outCellPairStarts.push(outPairsCount)

        const eStart = cellEdgeStarts[ci]
        const eEnd = cellEdgeStarts[ci + 1]
        outEdgesCount += eEnd - eStart
        outCellEdgeStarts.push(outEdgesCount)
      }
      if (cEnd > cStart) {
        const epP0 = cellPairStarts[cStart] * 2
        const epP1 = cellPairStarts[cEnd] * 2
        if (epP1 > epP0) pairChunks.push(pairs.subarray(epP0, epP1))
        const epE0 = cellEdgeStarts[cStart] * 2
        const epE1 = cellEdgeStarts[cEnd] * 2
        if (epE1 > epE0) edgeChunks.push(edges.subarray(epE0, epE1))
      }
      outEpCellStarts.push(outCellGone.length)

      const oStart = epOrderStarts[ei]
      const oEnd = epOrderStarts[ei + 1]
      for (let oi = oStart; oi < oEnd; oi++) outDepOrders.push(depOrders[oi])
      outEpOrderStarts.push(outDepOrders.length)

      const dStart = epDecisionStarts[ei]
      const dEnd = epDecisionStarts[ei + 1]
      for (let di = dStart; di < dEnd; di++) {
        const base = di * decStride
        outDecisions.push(newEpIdx)
        for (let k = 1; k < decStride; k++) outDecisions.push(decisions[base + k])
      }
    }

    const mergedPairs = new Uint32Array(outPairsCount * 2)
    let pCursor = 0
    for (const ch of pairChunks) {
      mergedPairs.set(ch, pCursor)
      pCursor += ch.length
    }
    const mergedEdges = new Int32Array(outEdgesCount * 2)
    let eCursor = 0
    for (const ch of edgeChunks) {
      mergedEdges.set(ch, eCursor)
      eCursor += ch.length
    }

    const shardName = `shard-${String(shardManifests.length).padStart(2, '0')}`
    const epCnt = outEpWorldCounts.length
    const decCnt = outDecisions.length / decStride
    writeAlignedSections(
      join(outDir, `${shardName}.bin`),
      join(outDir, `${shardName}.meta.json`),
      {shard: shardName, episodes: epCnt, decisions: decCnt, arity, decisionStride: decStride},
      [
        ['ep_cell_starts', 'int32', Int32Array.from(outEpCellStarts)],
        ['ep_world_counts', 'int32', Int32Array.from(outEpWorldCounts)],
        ['ep_order_starts', 'int32', Int32Array.from(outEpOrderStarts)],
        ['dep_orders', 'int32', Int32Array.from(outDepOrders)],
        ['cell_gone', 'uint8', Uint8Array.from(outCellGone)],
        ['cell_types', 'uint16', Uint16Array.from(outCellTypes)],
        ['cell_text_ids', 'int32', Int32Array.from(outCellTextIds)],
        ['cell_pair_starts', 'int32', Int32Array.from(outCellPairStarts)],
        ['pairs', 'uint32', mergedPairs],
        ['cell_edge_starts', 'int32', Int32Array.from(outCellEdgeStarts)],
        ['edges', 'int32', mergedEdges],
        ['decisions', 'int32', Int32Array.from(outDecisions)]
      ]
    )

    totalEpisodesPacked += epCnt
    totalDecisionsPacked += decCnt
    shardManifests.push({
      shard: shardName,
      binFile: `${shardName}.bin`,
      metaFile: `${shardName}.meta.json`,
      episodes: epCnt,
      decisions: decCnt,
      bytes: statSync(join(outDir, `${shardName}.bin`)).size
    })

    // Delete temporary worker files immediately so disk & RAM stay minimal
    rmSync(`${tmpPrefix}.raw.bin`, {force: true})
    rmSync(`${tmpPrefix}.raw.meta.json`, {force: true})
    rmSync(`${tmpPrefix}.texts.json`, {force: true})
  }

  if (contradictionsDropped > 0) {
    dropped['contradictory-signature'] = contradictionsDropped
  }

  const featureHelper = createEpisodeFeatureExtractor(config)
  const menuSpec = {
    menu: {
      dataset: config.dataset,
      dim: config.dim,
      constants: config.constants,
      ops: config.ops,
      slots: config.slots,
      optional: config.optional,
      classes: config.classes,
      public: config.public,
      domain: config.domain
    },
    wires: featureHelper.wireNames,
    roles: featureHelper.roles,
    constCells: featureHelper.constCells
  }
  writeFileSync(join(outDir, 'menu.json'), JSON.stringify(menuSpec) + '\n')

  // Compute actual post-pack diagnostics directly over packed binary shards (`packDataSha256`, per-op decision counts,
  // `@wm.*` target position shares, `hostRejectionTargets`, and `duplicateWmConclusions`/`duplicateWmNothings`)!
  const packHasher = createHash('sha256')
  packHasher.update(readFileSync(join(outDir, 'vocab.json')))
  packHasher.update(readFileSync(join(outDir, 'texts.bin')))

  const postPackOpCounts = Object.fromEntries(
    config.ops.map((opName, idx) => [idx === 0 ? 'STOP' : opName, 0])
  )
  const nConst = config.constants
  const clsHostRej = config.classes.indexOf('host.rejection')
  const clsWmConc = config.classes.indexOf('wm.conclusion')
  const clsWmNothing = config.classes.indexOf('wm.nothing')
  const clsWmOffer = config.classes.indexOf('wm.offer')
  const clsWmFact = config.classes.indexOf('wm.fact')
  const clsWmDoubt = config.classes.indexOf('wm.doubt')
  const clsValQuantity = config.classes.indexOf('value.quantity')
  const wmTypeSet = new Set([clsWmConc, clsWmNothing, clsWmOffer, clsWmFact, clsWmDoubt].filter(x => x > 0))
  const pubIdByIndex = config.public.map(w => w.id)
  const opReasonCalc = config.ops.indexOf('tool.reason-calc')
  const opReasonAssert = config.ops.indexOf('tool.reason-assert')
  const opReasonQuery = config.ops.indexOf('tool.reason-query')
  const opOfferCorr = config.ops.indexOf('tool.session-offer-correction')

  let hostRejectionCells = 0
  let hostRejectionTargets = 0
  let duplicateWmConclusions = 0
  let duplicateWmNothings = 0
  const astraInventory = {
    reasonCalcWithValueQuantityRef: 0,
    reasonCalcMinCount: 0,
    reasonCalcMaxCount: 0,
    reasonCalcMinMaxTotal: 0,
    relConnectedToAssertCount: 0,
    relConnectedToQueryCount: 0,
    relConnectedToTotal: 0,
    ropBeliefCount: 0,
    corrRetractCount: 0,
    wmFactSelectedCount: 0
  }
  const wmPosCounts = {pos1: 0, pos2: 0, pos3Plus: 0, total: 0}
  const wmPosByType = {}

  for (const sm of shardManifests) {
    const binBytes = readFileSync(join(outDir, sm.binFile))
    packHasher.update(binBytes)
    const metaJson = JSON.parse(readFileSync(join(outDir, sm.metaFile), 'utf8'))
    const sec = metaJson.sections
    const epStarts = readTypedSection(binBytes, sec.ep_cell_starts)
    const cGone = readTypedSection(binBytes, sec.cell_gone)
    const cTypes = readTypedSection(binBytes, sec.cell_types)
    const cTextIds = readTypedSection(binBytes, sec.cell_text_ids)
    const decs = readTypedSection(binBytes, sec.decisions)

    // Check every episode for host.rejection cells and duplicate wm.conclusion / wm.nothing texts
    for (let ei = 0; ei < sm.episodes; ei++) {
      const c0 = epStarts[ei]
      const c1 = epStarts[ei + 1]
      const seenConcText = new Set()
      const seenNothingText = new Set()
      let epHadRej = false
      for (let ci = c0; ci < c1; ci++) {
        if (cGone[ci]) continue
        const t = cTypes[ci]
        if (t === clsHostRej) {
          hostRejectionCells++
          epHadRej = true
        } else if (t === clsWmConc) {
          const tid = cTextIds[ci]
          if (tid >= 0 && seenConcText.has(tid)) duplicateWmConclusions++
          if (tid >= 0) seenConcText.add(tid)
        } else if (t === clsWmNothing) {
          const tid = cTextIds[ci]
          if (tid >= 0 && seenNothingText.has(tid)) duplicateWmNothings++
          if (tid >= 0) seenNothingText.add(tid)
        }
      }
      if (epHadRej) hostRejectionTargets++
    }

    // Count post-pack operations and `@wm.*` target candidate positions (1-indexed within same `wm.*` class in the episode!)
    for (let di = 0; di < sm.decisions; di++) {
      const base = di * decStride
      const epIdx = decs[base]
      const opIdx = decs[base + 2]
      const opLabel = opIdx === 0 ? 'STOP' : config.ops[opIdx] ?? `op_${opIdx}`
      postPackOpCounts[opLabel] = (postPackOpCounts[opLabel] ?? 0) + 1

      const c0 = epStarts[epIdx]
      const c1 = epStarts[epIdx + 1]

      // Astra §1 packed-shard capability inventory counters
      if (opIdx === opReasonCalc) {
        const calcOpAddr = decs[base + 3]
        const calcOpId = calcOpAddr >= 0 && calcOpAddr < nConst ? pubIdByIndex[calcOpAddr] : ''
        if (calcOpId === 'calcop.min') {
          astraInventory.reasonCalcMinCount++
          astraInventory.reasonCalcMinMaxTotal++
        } else if (calcOpId === 'calcop.max') {
          astraInventory.reasonCalcMaxCount++
          astraInventory.reasonCalcMinMaxTotal++
        }
        let usedValueQty = false
        for (const slotOff of [1, 2]) {
          const opndAddr = decs[base + 3 + slotOff]
          if (opndAddr >= nConst) {
            const absOpnd = c0 + (opndAddr - nConst)
            if (absOpnd >= c0 && absOpnd < c1 && cTypes[absOpnd] === clsValQuantity) usedValueQty = true
          }
        }
        if (usedValueQty) astraInventory.reasonCalcWithValueQuantityRef++
      } else if (opIdx === opReasonAssert) {
        const relAddr = decs[base + 3]
        if (relAddr >= 0 && relAddr < nConst && pubIdByIndex[relAddr] === 'rel.connected_to') {
          astraInventory.relConnectedToAssertCount++
          astraInventory.relConnectedToTotal++
        }
      } else if (opIdx === opReasonQuery) {
        const ropAddr = decs[base + 3]
        const relAddr = decs[base + 4]
        if (ropAddr >= 0 && ropAddr < nConst && pubIdByIndex[ropAddr] === 'rop.belief') {
          astraInventory.ropBeliefCount++
        }
        if (relAddr >= 0 && relAddr < nConst && pubIdByIndex[relAddr] === 'rel.connected_to') {
          astraInventory.relConnectedToQueryCount++
          astraInventory.relConnectedToTotal++
        }
      } else if (opIdx === opOfferCorr) {
        const kindAddr = decs[base + 3]
        if (kindAddr >= 0 && kindAddr < nConst && pubIdByIndex[kindAddr] === 'corr.retract') {
          astraInventory.corrRetractCount++
        }
      }

      for (let a = 0; a < arity; a++) {
        const argAddr = decs[base + 3 + a]
        if (argAddr < nConst) continue
        const locCell = argAddr - nConst
        const absCell = c0 + locCell
        if (absCell < c0 || absCell >= c1) continue
        const argType = cTypes[absCell]
        if (argType === clsWmFact) astraInventory.wmFactSelectedCount++
        if (!wmTypeSet.has(argType)) continue

        // Compute 1-based rank among selectable `@wm.*` wires of the SAME class in this episode
        let rankInClass = 0
        for (let ci = c0; ci <= absCell; ci++) {
          if (!cGone[ci] && cTypes[ci] === argType) rankInClass++
        }
        wmPosCounts.total++
        if (rankInClass === 1) wmPosCounts.pos1++
        else if (rankInClass === 2) wmPosCounts.pos2++
        else wmPosCounts.pos3Plus++

        const clsName = config.classes[argType] ?? `cls_${argType}`
        if (!wmPosByType[clsName]) wmPosByType[clsName] = {pos1: 0, pos2: 0, pos3Plus: 0, total: 0}
        wmPosByType[clsName].total++
        if (rankInClass === 1) wmPosByType[clsName].pos1++
        else if (rankInClass === 2) wmPosByType[clsName].pos2++
        else wmPosByType[clsName].pos3Plus++
      }
    }
  }

  const packDataSha256 = packHasher.digest('hex')
  const pos1Share = wmPosCounts.total > 0 ? Number((wmPosCounts.pos1 / wmPosCounts.total).toFixed(4)) : 0
  const item2PlusShare =
    wmPosCounts.total > 0
      ? Number(((wmPosCounts.pos2 + wmPosCounts.pos3Plus) / wmPosCounts.total).toFixed(4))
      : 0

  return {
    config,
    vocab,
    packDataSha256,
    incompleteWordpieceSums,
    hostRejectionCells,
    hostRejectionTargets,
    duplicateWmConclusions,
    duplicateWmNothings,
    postPackOpCounts,
    astraInventory,
    wmTargetPositions: {
      ...wmPosCounts,
      pos1Share,
      item2PlusShare,
      byClass: wmPosByType
    },
    conversationsInput: conversations.length,
    conversationsPacked: conversationsOk,
    ...(compositionAudit ? {graphComposition: compositionAudit} : {}),
    episodesPacked: totalEpisodesPacked,
    decisionsPacked: totalDecisionsPacked,
    uniqueTexts: globalTexts.length,
    contradictoryTargets: 0,
    contradictionsDropped,
    dropped,
    shards: shardManifests
  }
}

function slidingFiveGrams(normStr) {
  const toks = normStr.split(' ').filter(Boolean)
  const out = []
  for (let i = 0; i + 5 <= toks.length; i++) {
    out.push(toks.slice(i, i + 5).join(' '))
  }
  return out
}

function convOpsSet(conv) {
  const ops = new Set()
  for (const t of conv?.turns ?? []) {
    if (Array.isArray(t?.facts) && t.facts.length > 0) ops.add('tool.session-remember')
    if (t?.act) ops.add('tool.dialog-say')
    for (const rc of [...(t?.reason ?? []), ...(t?.calls ?? [])]) {
      const m = mapLegacyBatchCall(rc)
      if (m.supported && m.call?.type) ops.add(m.call.type)
    }
  }
  return ops
}

// Flatten calls from either `turn.partCalls` (e.g. `vsallm-public-train-v7`) or `turn.facts/reason/calls/act`.
export function extractAnyTurnCalls(turn) {
  if (Array.isArray(turn?.partCalls)) {
    const calls = []
    for (const pc of turn.partCalls) {
      if (!Array.isArray(pc)) continue
      for (const rc of pc) {
        const mapped = mapLegacyBatchCall(rc)
        if (!mapped.supported) {
          if (mapped.reason === 'personality-profiling-excluded') continue
          return {ok: false, reason: mapped.reason}
        }
        calls.push(mapped.call)
      }
    }
    return {ok: true, calls}
  }
  return extractTurnCalls(turn)
}

// Replay & pack pairwise preference records `(state_prefix, chosen_decision, rejected_decision, pref_reason, value_target)`
// into compact binary preference shards (`pref-00.bin` + `pref-00.meta.json` + `texts.bin` + `manifest.json`) sharing `vocab`.
export async function packPreferencesToBinaryShards(
  preferenceRecords,
  {
    outDir,
    vocab,
    enableStepWmRefresh = false,
    chunkerPath,
    wasmPath,
    csPath,
    catalogDir
  }
) {
  if (enableStepWmRefresh) {
    throw new Error('enableStepWmRefresh=true is not enabled on vsaLLM main (use exp/agentic-wm-runc worktree)')
  }
  rmSync(outDir, {recursive: true, force: true})
  mkdirSync(outDir, {recursive: true})

  const config = await compileVsaLlmMenu()
  const wasmBytes = wasmPath && existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: wasmBytes, allowTestChunker: false})
  const cs = csPath && existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = catalogDir && existsSync(catalogDir) ? openNodeCatalog(catalogDir) : null
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()
  const helper = createEpisodeFeatureExtractor(config)
  const nConst = config.constants
  const arity = Math.max(...config.slots.map(s => s.length))
  const prefStride = 6 + 2 * arity

  const epCellStarts = [0]
  const epWorldCounts = []
  const epOrderStarts = [0]
  const depOrders = []
  const cellGone = []
  const cellTypes = []
  const cellTextIds = []
  const cellPairStarts = [0]
  const cellEdgeStarts = [0]
  const epValueLabels = []
  const prefsFlat = []

  let pairsCap = 65536
  let pairsLen = 0
  let pairsBuf = new Uint32Array(pairsCap * 2)
  const pushPair = (r, v) => {
    if (pairsLen >= pairsCap) {
      pairsCap *= 2
      const next = new Uint32Array(pairsCap * 2)
      next.set(pairsBuf)
      pairsBuf = next
    }
    pairsBuf[pairsLen * 2] = r >>> 0
    pairsBuf[pairsLen * 2 + 1] = v >>> 0
    pairsLen++
  }

  let edgesCap = 16384
  let edgesLen = 0
  let edgesBuf = new Int32Array(edgesCap * 2)
  const pushEdge = (to, roleIdx) => {
    if (edgesLen >= edgesCap) {
      edgesCap *= 2
      const next = new Int32Array(edgesCap * 2)
      next.set(edgesBuf)
      edgesBuf = next
    }
    edgesBuf[edgesLen * 2] = to
    edgesBuf[edgesLen * 2 + 1] = roleIdx
    edgesLen++
  }

  const textMap = new Map()
  const uniqueTexts = []
  const reasonList = []
  const reasonMap = new Map()
  const reasonCounts = {}
  const dropped = {}

  const getReasonCode = reasonStr => {
    const key = String(reasonStr || 'preference')
    let code = reasonMap.get(key)
    if (code === undefined) {
      code = reasonList.length
      reasonMap.set(key, code)
      reasonList.push(key)
    }
    return code
  }

  try {
    for (const rec of preferenceRecords) {
      let sessionState = createEmptySessionState()
      let history = createEmptyHistory()

      if (rec.known || rec.assistantKnown) {
        sessionState = {...sessionState, facts: seedInitialKnownFacts(rec.known, rec.assistantKnown)}
      }
      if (rec.pendingOffer) {
        sessionState = {...sessionState, pendingOffer: rec.pendingOffer, pendingOffers: [rec.pendingOffer]}
      }
      if (Array.isArray(rec.pendingOffers) && rec.pendingOffers.length) {
        sessionState = {...sessionState, pendingOffers: rec.pendingOffers, pendingOffer: rec.pendingOffers.at(-1)}
      }
      if (rec.openQuestion) {
        sessionState = {
          ...sessionState,
          openQuestion: rec.openQuestion,
          talk: {
            ...sessionState.talk,
            askedQuestion: true,
            lastQuestion: rec.openQuestion.text ?? null,
            field: rec.openQuestion.field ?? null
          }
        }
      }

      if (Array.isArray(rec.prior_turns) && rec.prior_turns.length > 0) {
        const priorRes = await replayConversation(
          {id: `${rec.id || 'pref'}.prior`, turns: rec.prior_turns},
          {
            config,
            reader,
            kb,
            featureHelper: helper,
            initialSessionState: sessionState,
            initialHistory: history
          }
        )
        if (!priorRes.ok) {
          dropped['prior-turn-replay-failed'] = (dropped['prior-turn-replay-failed'] ?? 0) + 1
          continue
        }
        sessionState = priorRes.finalState
        history = priorRes.history
      }

      const stTurn = rec.state_turn ?? {}
      const say = String(stTurn.say ?? '')
      if (!say.trim()) {
        dropped['empty-state-turn'] = (dropped['empty-state-turn'] ?? 0) + 1
        continue
      }
      const readRes = readVisitorMessage(say, reader)
      const pIdx = Math.min(Math.max(0, Number(stTurn.partIndex ?? 0)), readRes.parts.length - 1)
      const turnIndex = sessionState.turnIndex ?? history.length
      let currentState = {...sessionState, turnIndex}

      const priorPartCalls = Array.isArray(stTurn.prior_part_calls) ? stTurn.prior_part_calls : []
      let priorPartFailed = false
      for (let ep = 0; ep < pIdx; ep++) {
        const epReading = readRes.parts[ep]
        const epWm = await buildWorkingMemory({sessionState: currentState, history, partReading: epReading, kb, enableDeduction: true})
        const epEnc = encodePartForDecision(config, currentState, history, epReading, epWm)
        const epBatchStore = new Map()
        let epReasonState = currentState.reasonState
        for (const [si, rawC] of (priorPartCalls[ep] ?? []).entries()) {
          const mapped = mapLegacyBatchCall(rawC)
          if (!mapped.supported) {
            priorPartFailed = true
            break
          }
          const bound = bindCallArgumentsToHandles(mapped.call, epEnc.allVisibleWires, null, null, config)
          if (!bound.ok) {
            priorPartFailed = true
            break
          }
          const ex = await executeSelectedTool(bound.call, {
            stepNumber: si + 1,
            turnIndex,
            sessionState: currentState,
            reasonState: epReasonState,
            workingMemory: epWm,
            kb,
            inputWires: epEnc.allVisibleWires,
            reading: epReading,
            batchStore: epBatchStore
          })
          epReasonState = ex.reasonState
          appendStepResultWires(epEnc, ex.wires)
          const upd = applyPartUpdatesToSessionState(currentState, {
            partCalls: [bound.call],
            partOutcomes: [ex.outcome],
            reasonState: epReasonState,
            turnIndex
          })
          currentState = upd.nextState
          epReasonState = currentState.reasonState
        }
        if (priorPartFailed) break
      }
      if (priorPartFailed) {
        dropped['prior-part-failed'] = (dropped['prior-part-failed'] ?? 0) + 1
        continue
      }

      const partReading = readRes.parts[pIdx]
      const wm = await buildWorkingMemory({
        sessionState: currentState,
        history,
        partReading,
        kb,
        enableDeduction: true
      })
      const encoded = encodePartForDecision(config, currentState, history, partReading, wm)
      const batchStore = new Map()
      let reasonState = currentState.reasonState

      let prefixOk = true
      for (const [sIdx, rawPrefCall] of (stTurn.prefix_calls ?? []).entries()) {
        const mapped = mapLegacyBatchCall(rawPrefCall)
        if (!mapped.supported) {
          prefixOk = false
          break
        }
        const bound = bindCallArgumentsToHandles(mapped.call, encoded.allVisibleWires, null, null, config)
        if (!bound.ok) {
          prefixOk = false
          break
        }
        const execRes = await executeSelectedTool(bound.call, {
          stepNumber: sIdx + 1,
          turnIndex,
          sessionState: currentState,
          reasonState,
          workingMemory: wm,
          kb,
          inputWires: encoded.allVisibleWires,
          reading: partReading,
          batchStore
        })
        if (execRes.outcome.status === 'rejected' && !rawPrefCall.allowRejectedPrefix) {
          prefixOk = false
          break
        }
        reasonState = execRes.reasonState
        appendStepResultWires(encoded, execRes.wires)
        const stepUpdate = applyPartUpdatesToSessionState(currentState, {
          partCalls: [bound.call],
          partOutcomes: [execRes.outcome],
          reasonState,
          turnIndex
        })
        currentState = stepUpdate.nextState
        reasonState = currentState.reasonState
      }
      if (!prefixOk) {
        dropped['prefix-call-failed'] = (dropped['prefix-call-failed'] ?? 0) + 1
        continue
      }

      const resolveDecisionTarget = rawDec => {
        if (rawDec === null || rawDec === 'STOP') {
          return {ok: true, target: vsaTarget(config, encoded.enc, null)}
        }
        const mapped = mapLegacyBatchCall(rawDec)
        if (!mapped.supported) return {ok: false, reason: mapped.reason}
        if (rawDec?.opOnly === true) {
          const opIdx = config.ops.indexOf(mapped.call.type)
          if (opIdx <= 0) return {ok: false, reason: `unknown-op:${mapped.call.type}`}
          const stepPos = encoded.enc.features.length - 1
          return {ok: true, target: [stepPos, opIdx, ...Array(arity).fill(-1)]}
        }
        const bound = bindCallArgumentsToHandles(mapped.call, encoded.allVisibleWires, null, null, config)
        if (!bound.ok) return {ok: false, reason: bound.reason}
        return {ok: true, target: vsaTarget(config, encoded.enc, bound.call)}
      }

      const chosenRes = resolveDecisionTarget(rec.chosen_decision)
      const rejRes = resolveDecisionTarget(rec.rejected_decision)
      if (!chosenRes.ok || !rejRes.ok) {
        const key = !chosenRes.ok ? `chosen:${chosenRes.reason}` : `rejected:${rejRes.reason}`
        dropped[key] = (dropped[key] ?? 0) + 1
        continue
      }

      const cT = chosenRes.target
      const rT = rejRes.target
      if (JSON.stringify(cT.slice(1)) === JSON.stringify(rT.slice(1))) {
        dropped['identical-chosen-and-rejected'] = (dropped['identical-chosen-and-rejected'] ?? 0) + 1
        continue
      }

      const epIdx = epWorldCounts.length
      const valTarget = Math.min(1.0, Math.max(0.0, Number(rec.value_target ?? 1.0)))
      const valX1000 = Math.round(valTarget * 1000)
      epWorldCounts.push(encoded.enc.worldCount)
      epValueLabels.push(valTarget)

      const packed = helper.extract(encoded.enc)
      const cells = packed.cells
      for (let ci = 0; ci < cells.length; ci++) {
        const c = cells[ci]
        cellGone.push(c.gone ? 1 : 0)
        cellTypes.push(encoded.enc.types[nConst + ci] ?? 0)
        if (c.text && !c.gone) {
          let tid = textMap.get(c.text)
          if (tid === undefined) {
            tid = uniqueTexts.length
            textMap.set(c.text, tid)
            uniqueTexts.push(c.text)
          }
          cellTextIds.push(tid)
        } else {
          cellTextIds.push(-1)
        }
        for (const [r, v] of c.pairs) pushPair(r, v)
        cellPairStarts.push(pairsLen)
        for (const [to, rIdx] of c.edges) pushEdge(to, rIdx)
        cellEdgeStarts.push(edgesLen)
      }
      epCellStarts.push(cellGone.length)
      for (const ordIdx of packed.order) depOrders.push(ordIdx)
      epOrderStarts.push(depOrders.length)

      const rCode = getReasonCode(rec.pref_reason)
      reasonCounts[rec.pref_reason || 'preference'] = (reasonCounts[rec.pref_reason || 'preference'] ?? 0) + 1

      prefsFlat.push(epIdx, cT[0], cT[1])
      for (let a = 0; a < arity; a++) prefsFlat.push(cT[2 + a] ?? -1)
      prefsFlat.push(rT[1])
      for (let a = 0; a < arity; a++) prefsFlat.push(rT[2 + a] ?? -1)
      prefsFlat.push(rCode, valX1000)
    }
  } finally {
    catalog?.close?.()
  }

  const {pieceIds, pieceWts, maxPieces, incompleteWordpieceSums} = encodeUniqueTextsToPieces(
    uniqueTexts,
    vocab,
    MAX_PIECES_PER_CELL
  )
  writeAlignedSections(
    join(outDir, 'texts.bin'),
    join(outDir, 'texts.meta.json'),
    {uniqueTexts: uniqueTexts.length, maxPieces, vocabSize: vocab.length, incompleteWordpieceSums},
    [
      ['piece_ids', 'int32', pieceIds],
      ['piece_wts', 'float32', pieceWts]
    ]
  )

  const epCnt = epWorldCounts.length
  const prefCnt = prefsFlat.length / prefStride
  const shardName = 'pref-00'
  writeAlignedSections(
    join(outDir, `${shardName}.bin`),
    join(outDir, `${shardName}.meta.json`),
    {shard: shardName, episodes: epCnt, preferences: prefCnt, arity, preferenceStride: prefStride},
    [
      ['ep_cell_starts', 'int32', Int32Array.from(epCellStarts)],
      ['ep_world_counts', 'int32', Int32Array.from(epWorldCounts)],
      ['ep_order_starts', 'int32', Int32Array.from(epOrderStarts)],
      ['dep_orders', 'int32', Int32Array.from(depOrders)],
      ['cell_gone', 'uint8', Uint8Array.from(cellGone)],
      ['cell_types', 'uint16', Uint16Array.from(cellTypes)],
      ['cell_text_ids', 'int32', Int32Array.from(cellTextIds)],
      ['cell_pair_starts', 'int32', Int32Array.from(cellPairStarts)],
      ['pairs', 'uint32', pairsBuf.subarray(0, pairsLen * 2)],
      ['cell_edge_starts', 'int32', Int32Array.from(cellEdgeStarts)],
      ['edges', 'int32', edgesBuf.subarray(0, edgesLen * 2)],
      ['ep_value_labels', 'float32', Float32Array.from(epValueLabels)],
      ['preferences', 'int32', Int32Array.from(prefsFlat)]
    ]
  )

  const shardEntry = {
    shard: shardName,
    binFile: `${shardName}.bin`,
    metaFile: `${shardName}.meta.json`,
    episodes: epCnt,
    preferences: prefCnt,
    bytes: statSync(join(outDir, `${shardName}.bin`)).size
  }

  const prefManifest = {
    format: 'vsallm-preference-shards-v1',
    enableStepWmRefresh: false,
    preferencesInput: preferenceRecords.length,
    preferencesPacked: prefCnt,
    episodesPacked: epCnt,
    uniqueTexts: uniqueTexts.length,
    reasons: reasonList,
    reasonCounts,
    dropped,
    shards: [shardEntry]
  }
  writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(prefManifest, null, 2) + '\n')
  return prefManifest
}

function* readTrainingRows(path) {
  if (!existsSync(path)) return
  const raw = path.endsWith('.gz') ? gunzipSync(readFileSync(path)).toString('utf8') : readFileSync(path, 'utf8')
  for (const line of raw.split('\n')) {
    if (line.trim()) yield JSON.parse(line)
  }
}

// CLI entry point: `node training/replay-and-pack.mjs --run A|B [--graph-composition] [--workers 10] [--limit N] [--pref-jsonl PATH] [--out runs/pack-runA]`
if (isMainThread && import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const runKind = opt('--run', 'A').toUpperCase()
  const enableStepWmRefresh = opt('--step-wm-refresh', 'false') === 'true'
  if (enableStepWmRefresh) {
    throw new Error('--step-wm-refresh true is not enabled on vsaLLM main (use exp/agentic-wm-runc worktree)')
  }
  const prefJsonl = opt('--pref-jsonl', '')
  if (args.includes('--pref-jsonl') && (!prefJsonl || !existsSync(resolve(prefJsonl)) ||
      !readFileSync(resolve(prefJsonl), 'utf8').trim())) {
    throw Error('Expected a nonempty preference file for --pref-jsonl')
  }
  const limit = Number(opt('--limit', '0')) || Infinity
  const numWorkers = Number(opt('--workers', '10')) || 10
  const withHoldout = opt('--with-holdout', 'true') !== 'false'
  const maxSocialShareRaw = opt('--max-social-share', '')
  const maxSocialShare = maxSocialShareRaw ? Number(maxSocialShareRaw) : null
  const withComposition = args.includes('--graph-composition')
  const outDir = resolve(opt('--out', resolve(import.meta.dirname, `../runs/pack-run${runKind}${withComposition ? '-graph-composition' : ''}`)))
  const datasetRoot = resolve(opt('--dataset', resolve(import.meta.dirname, '../../sop-llm-dataset')))
  const chunkerPath = resolve(
    opt('--chunker', resolve(import.meta.dirname, '../../wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'))
  )
  const wasmPath = resolve(
    opt('--wasm', resolve(import.meta.dirname, '../../wireVM-webmeet/models/common/assets/kernels.wasm'))
  )
  const csPath = resolve(
    opt('--commonsense', resolve(import.meta.dirname, '../../wireVM-webmeet/models/textVSA/weights/commonsense.json.gz'))
  )
  const benchmarksRoot = resolve(
    opt('--benchmarks', resolve(import.meta.dirname, '../../nlu-demo/benchmarks/webmeet/cases'))
  )
  const catalogDir = join(datasetRoot, 'worlds/common/catalog')
  const batchesDir = join(datasetRoot, 'datasets/common/simulation/batches')
  const trainingBatches = trainingSources(runKind, withComposition)
  const composition = withComposition ? loadGraphComposition(batchesDir) : null

  if (!existsSync(chunkerPath)) {
    throw Error(`Missing required syntacticChunker file at ${chunkerPath} — refusing to pack without chunker-i8.sc.gz`)
  }

  // 1. Build benchmark & PROPOSAL §4 forbidden utterances + sliding 5-grams FIRST!
  const benchmarkUtterances = new Set()
  const benchmarkFiveGrams = new Set()
  const proposal4FiveGrams = new Set()
  const normUtt = s =>
    String(s ?? '')
      .normalize('NFKC')
      .toLowerCase()
      .replace(/[^a-z0-9\s]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()

  for (const p4 of [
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
  ]) {
    for (const g of slidingFiveGrams(normUtt(p4))) proposal4FiveGrams.add(g)
  }

  if (existsSync(benchmarksRoot)) {
    const {readdirSync: rdSync} = await import('node:fs')
    const walkBench = dir => {
      for (const entry of rdSync(dir, {withFileTypes: true})) {
        const full = join(dir, entry.name)
        if (entry.isDirectory()) walkBench(full)
        else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
          try {
            const raw = full.endsWith('.gz') ? gunzipSync(readFileSync(full)).toString('utf8') : readFileSync(full, 'utf8')
            for (const line of raw.split('\n')) {
              if (!line.trim()) continue
              const r = JSON.parse(line)
              for (const msg of [
                r.say,
                r.text,
                r.prompt,
                r.input,
                r.message,
                ...(r.messages ?? []),
                ...(r.turns ?? []).map(t => (typeof t === 'string' ? t : Array.isArray(t) ? t.map(x => x?.text ?? '').join('') : t?.say ?? t?.text ?? ''))
              ]) {
                if (typeof msg === 'string') {
                  const n = normUtt(msg)
                  if (n.split(' ').filter(Boolean).length >= 4) benchmarkUtterances.add(n)
                  for (const g of slidingFiveGrams(n)) benchmarkFiveGrams.add(g)
                }
              }
            }
          } catch {}
        }
      }
    }
    walkBench(benchmarksRoot)
  }

  const hasBenchmarkOrProposalLeak = conv => {
    for (const t of conv?.turns ?? []) {
      const n = normUtt(t?.say)
      const toks = n.split(' ').filter(Boolean)
      if (toks.length >= 4 && benchmarkUtterances.has(n)) return 'benchmark'
      for (let gi = 0; gi + 5 <= toks.length; gi++) {
        const g = toks.slice(gi, gi + 5).join(' ')
        if (proposal4FiveGrams.has(g)) return 'proposal4'
        if (benchmarkFiveGrams.has(g)) return 'benchmark'
      }
    }
    return null
  }

  // 2. Build Stratified Whole-Conversation Validation Split (`~1,200` conversations covering ALL 13 / 13 ops!)
  //    Identical across Run A and Run B!
  const holdoutConvs = []
  const holdoutIds = new Set()
  const holdoutSeenT0 = new Set()
  const valOpConvCounts = {}

  const addValidationConv = (conv, keyId) => {
    if (hasTurn0SingleKnownRecallShortcut(conv)) return false
    if (hasBenchmarkOrProposalLeak(conv)) return false
    const t0Sig = turn0CollisionSignature(conv.turns?.[0])
    if (holdoutSeenT0.has(t0Sig)) return false
    holdoutSeenT0.add(t0Sig)
    if (keyId) holdoutIds.add(keyId)
    holdoutConvs.push(conv)
    for (const op of convOpsSet(conv)) {
      valOpConvCounts[op] = (valOpConvCounts[op] ?? 0) + 1
    }
    return true
  }

  // 2a. Explicit holdout files (`vsallm-core-v1/authored/val.jsonl`, `reasoning185/fit/holdout-r185.jsonl`,
  //     and up to 220 diverse conversations from `smalltalk181/fit/holdout.jsonl.gz`)
  for (const spec of TARGET_BATCHES) {
    let addedFromSpec = 0
    const capForSpec = spec.name === 'smalltalk181' ? 220 : Infinity
    for (const hf of spec.holdoutFiles) {
      const p = join(batchesDir, spec.name, hf)
      if (!existsSync(p)) continue
      const raw = p.endsWith('.gz') ? gunzipSync(readFileSync(p)).toString('utf8') : readFileSync(p, 'utf8')
      for (const line of raw.split('\n')) {
        if (!line.trim()) continue
        const conv = JSON.parse(line)
        const keyId = conv.id ? `${spec.name}:${conv.id}` : null
        if (keyId) holdoutIds.add(keyId)
        const cls = classifyConversation(conv, {batchName: spec.name, relFile: hf})
        if (!cls.usable) continue
        if (!spec.excludeFromPackVal && addedFromSpec < capForSpec) {
          if (addValidationConv(conv, keyId)) addedFromSpec++
        }
      }
    }
  }

  // 2b. Deterministic stratified carve-out for any under-represented operations (e.g. `reason-scope`, `moved-objects`,
  //     `smalltalk-coherence186` KB/calc/memory/deductive) so EVERY one of the 13 operations has >= 45 validation examples!
  //     Whole-conversation carve-out happens BEFORE building `holdoutFiveGrams`, so any 5-gram siblings are excluded from train!
  const CARVE_TARGETS = [
    {batch: 'moved-objects-v53', file: 'authored/train.jsonl', cap: 70, mod: 19},
    {batch: 'reasoning-v9-188', file: 'authored/train.jsonl', cap: 80, mod: 23, preferOp: 'tool.reason-scope'},
    {batch: 'reasoning185', file: 'authored/slice2-solver-skills.jsonl', cap: 60, mod: 17, preferOp: 'tool.reason-scope'},
    {batch: 'smalltalk-coherence186', file: 'authored/type-e-property-contrast.jsonl', cap: 50, mod: 19},
    {batch: 'smalltalk-coherence186', file: 'authored/type-f-calc-time-compare.jsonl', cap: 50, mod: 19},
    {batch: 'smalltalk-coherence186', file: 'authored/type-b-followon-register.jsonl', cap: 40, mod: 23}
  ]

  for (const ct of CARVE_TARGETS) {
    const p = join(batchesDir, ct.batch, ct.file)
    if (!existsSync(p)) continue
    const raw = p.endsWith('.gz') ? gunzipSync(readFileSync(p)).toString('utf8') : readFileSync(p, 'utf8')
    let taken = 0
    let rowIdx = 0
    for (const line of raw.split('\n')) {
      if (!line.trim()) continue
      rowIdx++
      if (taken >= ct.cap) break
      const conv = JSON.parse(line)
      const cls = classifyConversation(conv, {batchName: ct.batch, relFile: ct.file})
      if (!cls.usable || !cls.inRunA) continue
      const ops = convOpsSet(conv)
      const keyId = `${ct.batch}:${conv.id ?? rowIdx}`
      const h = seed(keyId)
      const pick =
        (ct.preferOp && ops.has(ct.preferOp) && (valOpConvCounts[ct.preferOp] ?? 0) < 55 && h % 5 === 0) ||
        h % ct.mod === 0
      if (!pick) continue
      if (addValidationConv(conv, keyId)) taken++
    }
  }

  // Index ALL utterances (>= 4 words) and ALL sliding 5-grams of the complete validation split!
  const holdoutUtterances = new Set()
  const holdoutFiveGrams = new Set()
  for (const conv of holdoutConvs) {
    for (const t of conv.turns ?? []) {
      const n = normUtt(t?.say)
      if (n.split(' ').filter(Boolean).length >= 4) holdoutUtterances.add(n)
      for (const g of slidingFiveGrams(n)) holdoutFiveGrams.add(g)
    }
  }

  // 3. Collect eligible training conversations for Run A or Run B (enforcing TRUE SLIDING 5-GRAM LEAK FILTERING across ALL batches!)
  const rawCandidates = []
  let holdoutLeaksExcluded = 0
  let benchmarkLeaksExcluded = 0
  let proposal4LeaksExcluded = 0
  for (const spec of trainingBatches) {
    for (const relFile of spec.trainFiles) {
      if (rawCandidates.length >= limit) break
      const p = join(batchesDir, spec.name, relFile)
      const rows = spec === GRAPH_COMPOSITION_BATCH ? composition.rows : readTrainingRows(p)
      let rowIdx = 0
      for (const conv of rows) {
        rowIdx++
        const keyId = `${spec.name}:${conv.id ?? rowIdx}`
        if (holdoutIds.has(keyId)) {
          holdoutLeaksExcluded++
          continue
        }
        let leakKind = hasBenchmarkOrProposalLeak(conv)
        if (!leakKind) {
          for (const t of conv.turns ?? []) {
            const n = normUtt(t?.say)
            const toks = n.split(' ').filter(Boolean)
            if (toks.length >= 4 && holdoutUtterances.has(n)) {
              leakKind = 'holdout'
              break
            }
            for (let gi = 0; gi + 5 <= toks.length; gi++) {
              if (holdoutFiveGrams.has(toks.slice(gi, gi + 5).join(' '))) {
                leakKind = 'holdout'
                break
              }
            }
            if (leakKind) break
          }
        }
        if (leakKind === 'holdout') {
          holdoutLeaksExcluded++
          continue
        }
        if (leakKind === 'benchmark') {
          benchmarkLeaksExcluded++
          continue
        }
        if (leakKind === 'proposal4') {
          proposal4LeaksExcluded++
          continue
        }
        const cls = classifyConversation(conv, {batchName: spec.name, relFile})
        if (!cls.usable) continue
        if (runKind === 'A' && !cls.inRunA) continue
        rawCandidates.push({conv, batchName: spec.name, relFile})
        if (rawCandidates.length >= limit) break
      }
    }
  }

  // 4. Apply corpus diet hygiene (<= 15 max repeat, 0 Turn-0 collisions, ~10-12% KB turn balance, 0% single-known recall shortcuts)
  const {
    kept: filteredTrain,
    keptByBatch,
    dietDrops,
    turnMix,
    totalTurns,
    maxObservedSentenceRepeat,
    maxObservedKbFollowupRepeat
  } = filterCorpusForRun(rawCandidates, {maxSocialShare})

  // Post-filter verification of 0 Turn-0 collisions, 0 single-known recall shortcuts, and 0 sliding 5-gram leaks!
  const verifyT0 = new Set()
  let verifyTurn0Collisions = 0
  let verifySingleKnownShortcuts = 0
  let verifyEvalLeaks = 0
  for (const conv of filteredTrain) {
    const sig = turn0CollisionSignature(conv.turns?.[0])
    if (verifyT0.has(sig)) verifyTurn0Collisions++
    verifyT0.add(sig)
    if (hasTurn0SingleKnownRecallShortcut(conv)) verifySingleKnownShortcuts++
    for (const t of conv.turns ?? []) {
      const n = normUtt(t?.say)
      const toks = n.split(' ').filter(Boolean)
      if (toks.length >= 4 && (holdoutUtterances.has(n) || benchmarkUtterances.has(n))) {
        verifyEvalLeaks++
      }
      for (let gi = 0; gi + 5 <= toks.length; gi++) {
        const g = toks.slice(gi, gi + 5).join(' ')
        if (holdoutFiveGrams.has(g) || benchmarkFiveGrams.has(g) || proposal4FiveGrams.has(g)) {
          verifyEvalLeaks++
        }
      }
    }
  }

  const t0 = performance.now()
  const trainPacked = await packConversationsToBinaryShards(filteredTrain, {
    outDir,
    numWorkers,
    graphComposition: composition,
    chunkerPath,
    wasmPath,
    csPath,
    catalogDir
  })

  let holdoutSummary = null
  if (withHoldout && holdoutConvs.length > 0) {
    const holdoutDir = join(outDir, 'holdout')
    // Pack validation with 1 deterministic worker so `holdout/shard-00.bin` episodes align 1-to-1
    // in exact sequential order with `validation-conversations.jsonl` for Python-vs-JS Parity verification!
    const hPacked = await packConversationsToBinaryShards(holdoutConvs, {
      outDir: holdoutDir,
      numWorkers: 1,
      existingVocab: trainPacked.vocab,
      chunkerPath,
      wasmPath,
      csPath,
      catalogDir
    })
    writeFileSync(
      join(holdoutDir, 'validation-conversations.jsonl'),
      holdoutConvs.map(c => JSON.stringify(c)).join('\n') + '\n'
    )
    holdoutSummary = {
      packDataSha256: hPacked.packDataSha256,
      incompleteWordpieceSums: hPacked.incompleteWordpieceSums,
      hostRejectionCells: hPacked.hostRejectionCells,
      hostRejectionTargets: hPacked.hostRejectionTargets,
      duplicateWmConclusions: hPacked.duplicateWmConclusions,
      duplicateWmNothings: hPacked.duplicateWmNothings,
      postPackOpCounts: hPacked.postPackOpCounts,
      astraInventory: hPacked.astraInventory,
      wmTargetPositions: hPacked.wmTargetPositions,
      conversationsInput: hPacked.conversationsInput,
      conversationsPacked: hPacked.conversationsPacked,
      episodesPacked: hPacked.episodesPacked,
      decisionsPacked: hPacked.decisionsPacked,
      contradictoryTargets: hPacked.contradictoryTargets,
      contradictionsDropped: hPacked.contradictionsDropped,
      dropped: hPacked.dropped,
      shards: hPacked.shards
    }
    writeFileSync(join(holdoutDir, 'manifest.json'), JSON.stringify(holdoutSummary, null, 2) + '\n')
  }

  let preferencesSummary = null
  if (prefJsonl) {
    const rawPrefs = readFileSync(resolve(prefJsonl), 'utf8')
      .split('\n')
      .filter(l => l.trim())
      .map(l => JSON.parse(l))
    const cleanPrefs = rawPrefs.filter(rec => {
      const checkTurns = [...(rec.prior_turns ?? []), ...(rec.state_turn ? [{say: rec.state_turn.say}] : [])]
      if (hasBenchmarkOrProposalLeak({turns: checkTurns})) return false
      for (const t of checkTurns) {
        const n = normUtt(t?.say)
        const toks = n.split(' ').filter(Boolean)
        if (toks.length >= 4 && holdoutUtterances.has(n)) return false
        for (let gi = 0; gi + 5 <= toks.length; gi++) {
          if (holdoutFiveGrams.has(toks.slice(gi, gi + 5).join(' '))) return false
        }
      }
      return true
    })
    if (!cleanPrefs.length) throw Error('No preference records survived the overlap checks')
    preferencesSummary = await packPreferencesToBinaryShards(cleanPrefs, {
      outDir: join(outDir, 'prefs'),
      vocab: trainPacked.vocab,
      enableStepWmRefresh: false,
      chunkerPath,
      wasmPath,
      csPath,
      catalogDir
    })
    if (!preferencesSummary?.preferencesPacked) throw Error('No preference records survived replay')
    preferencesSummary.sourceSha256 = createHash('sha256').update(readFileSync(resolve(prefJsonl))).digest('hex')
  }

  const turnMixPct = Object.fromEntries(
    Object.entries(turnMix).map(([k, v]) => [k, `${((100 * v) / Math.max(1, totalTurns)).toFixed(1)}% (${v})`])
  )

  const meta = {
    format: 'vsallm-binary-shards-v1',
    run: runKind,
    enableStepWmRefresh: false,
    ...(preferencesSummary ? {preferences: preferencesSummary} : {}),
    contractVersion: trainPacked.config.contractVersion,
    menuHash: trainPacked.config.dataset,
    datasetHash: trainPacked.config.dataset,
    packDataSha256: trainPacked.packDataSha256,
    readerName: 'syntacticChunker',
    vocabSize: trainPacked.vocab.length,
    uniqueTexts: trainPacked.uniqueTexts,
    incompleteWordpieceSums: trainPacked.incompleteWordpieceSums,
    hostRejectionCells: trainPacked.hostRejectionCells,
    hostRejectionTargets: trainPacked.hostRejectionTargets,
    duplicateWmConclusions: trainPacked.duplicateWmConclusions,
    duplicateWmNothings: trainPacked.duplicateWmNothings,
    rawEligibleConversations: rawCandidates.length,
    keptConversationsByBatch: keptByBatch,
    ...(trainPacked.graphComposition ? {graphComposition: trainPacked.graphComposition} : {}),
    dietDrops,
    leakExclusionsBeforePack: {
      holdoutLeaksExcluded,
      benchmarkLeaksExcluded,
      proposal4LeaksExcluded
    },
    hygieneAudit: {
      turn0Collisions: verifyTurn0Collisions,
      singleKnownRecallShortcuts: verifySingleKnownShortcuts,
      singleKnownRecallShortcutPct: 0,
      maxExactSentenceRepeat: maxObservedSentenceRepeat,
      maxKbFollowupSentenceRepeat: maxObservedKbFollowupRepeat,
      contradictoryTargets: trainPacked.contradictoryTargets,
      sliding5GramEvalLeaks: verifyEvalLeaks,
      hostRejectionTargets: trainPacked.hostRejectionTargets,
      incompleteWordpieceSums: trainPacked.incompleteWordpieceSums,
      duplicateWmConclusions: trainPacked.duplicateWmConclusions,
      duplicateWmNothings: trainPacked.duplicateWmNothings
    },
    conversationsInput: trainPacked.conversationsInput,
    conversationsPacked: trainPacked.conversationsPacked,
    turnsInput: totalTurns,
    turnCategoryCounts: turnMix,
    turnCategoryMix: turnMixPct,
    postPackOpCounts: trainPacked.postPackOpCounts,
    astraInventory: trainPacked.astraInventory,
    wmTargetPositions: trainPacked.wmTargetPositions,
    episodesPacked: trainPacked.episodesPacked,
    decisionsPacked: trainPacked.decisionsPacked,
    contradictoryTargets: trainPacked.contradictoryTargets,
    contradictionsDropped: trainPacked.contradictionsDropped,
    dropped: trainPacked.dropped,
    totalShardBytes: trainPacked.shards.reduce((s, x) => s + x.bytes, 0),
    shards: trainPacked.shards,
    holdout: holdoutSummary,
    wallSeconds: Number(((performance.now() - t0) / 1000).toFixed(2))
  }
  writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(meta, null, 2) + '\n')
  writeFileSync(join(outDir, 'pack-audit.json'), JSON.stringify(meta, null, 2) + '\n')
  console.log(JSON.stringify(meta, null, 2))
}
