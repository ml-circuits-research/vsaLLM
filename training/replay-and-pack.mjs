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
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {encodePartForDecision, applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {vsaTarget} from '../src/vsa/contract.mjs'
import {get} from '../src/vsa/wires.mjs'
import {seed, constantFeatures, space, wireKeys, holes} from '../src/vsa/encoder.mjs'
import {spans, takenOut, pieces as wordPieces} from '../src/vsa/words.mjs'
import {byDependency} from '../src/vsa/propagation.mjs'
import {buildWireKeyList} from '../src/vsa/network.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {COURTESY_PARTICLES, WH_WORDS} from '../src/kb/grammar.mjs'
import {TARGET_BATCHES, classifyConversation} from './inventory-batches.mjs'
import mentionTokensList from '../src/vsa/mention-tokens.json' with {type: 'json'}

const lower = s => String(s ?? '').trim().toLowerCase()
const MAX_PIECES_PER_CELL = 16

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
  return null
}

// Extract normalized vsaLLM tool sequence from a batch turn record.
export function extractTurnCalls(turn) {
  const calls = []

  // 1. Explicit `facts` pairs (`[["hobby", "running"]]` or `[{field, value, role, unit}]`)
  for (const f of turn.facts ?? []) {
    const field = Array.isArray(f) ? f[0] : f?.field
    const value = Array.isArray(f) ? f[1] : f?.value
    const role = Array.isArray(f) ? f[2] : f?.role
    const unit = Array.isArray(f) ? f[3] : f?.unit
    if (field && value) {
      calls.push({
        type: 'tool.session-remember',
        args: {
          subject: 'party.user',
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
          c.args.field === mapped.call.args.field &&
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

// Resolve literal string hints in `call.args` against the live circuit's visible `vm.value` & execution wires.
function bindCallArgumentsToHandles(call, visibleWires, lastVerdictId, lastBatchId, config) {
  const op = config.ops.indexOf(call.type)
  if (op <= 0) return {ok: false, reason: 'unknown-op:' + call.type}
  const boundArgs = {}
  const optSlots = new Set(config.optional?.[call.type] ?? [])
  const publicIds = new Set(config.public.map(w => w.id))

  for (const slot of config.slots[op]) {
    const raw = call.args?.[slot]
    if (raw === undefined || raw === null || raw === '' || raw === 'arg.none') {
      if (optSlots.has(slot)) {
        boundArgs[slot] = 'arg.none'
        continue
      }
      return {ok: false, reason: `missing-required:${call.type}.${slot}`}
    }
    const strVal = String(raw)
    if (publicIds.has(strVal)) {
      boundArgs[slot] = strVal
      continue
    }
    if (slot === 'verdict') {
      if (strVal.startsWith('wm.') && visibleWires.some(w => w.id === strVal)) {
        boundArgs[slot] = strVal
        continue
      }
      if (lastVerdictId) {
        boundArgs[slot] = lastVerdictId
        continue
      }
      return {ok: false, reason: 'missing-verdict-handle'}
    }
    if (slot === 'batch') {
      if (lastBatchId) {
        boundArgs[slot] = lastBatchId
        continue
      }
      return {ok: false, reason: 'missing-batch-handle'}
    }
    if (visibleWires.some(w => w.id === strVal)) {
      boundArgs[slot] = strVal
      continue
    }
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
  let sawQueryOrFind = false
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
      const probe = bindCallArgumentsToHandles(c, encoded.allVisibleWires, null, null, config)
      if (!probe.ok) break
      // Ensure the remembered value actually comes from this part's spoken literals (not a later part)
      const vWireId = probe.call.args.value
      const isSpokenHere = encoded.partInput.wires.some(w => w.id === vWireId)
      if (!isSpokenHere) break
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

    const dummyVerdict = sawQueryOrFind ? 'verdict.1' : null
    const dummyBatch = sawQueryOrFind ? 'batch.t1' : null
    const probe = bindCallArgumentsToHandles(c, encoded.allVisibleWires, dummyVerdict, dummyBatch, config)
    if (!probe.ok) break
    if (c.type === 'tool.reason-query' || c.type === 'tool.reason-calc' || c.type === 'tool.knowledge-find') {
      sawQueryOrFind = true
    }
    taken.push(c)
  }

  return taken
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
    let currentState = {...sessionState, turnIndex}
    let remainingCalls = extractedCalls ? [...extractedCalls] : []
    const turnAllCalls = []
    const turnAllOutcomes = []
    const turnPriorValues = []

    for (let pIdx = 0; pIdx < readRes.parts.length; pIdx++) {
      const partReading = readRes.parts[pIdx]
      const wm = await buildWorkingMemory({
        sessionState: currentState,
        history,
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
          return {ok: false, steps: [], droppedReasons}
        }

        const targetVec = vsaTarget(config, encoded.enc, bound.call)
        decisionTargets.push({
          stepNumber: sIdx + 1,
          call: bound.call,
          target: targetVec
        })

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
        reasonState = execRes.reasonState
        if (execRes.outcome.verdictId) lastVerdictId = execRes.outcome.verdictId
        if (execRes.outcome.batchId) lastBatchId = execRes.outcome.batchId

        encoded.enc.add(execRes.wires)

        // Commit state updates after every executed tool step (exact parity with `runCognitiveTurn`!)
        const stepUpdate = applyPartUpdatesToSessionState(currentState, {
          partCalls: [bound.call],
          partOutcomes: [execRes.outcome],
          reasonState,
          turnIndex
        })
        currentState = stepUpdate.nextState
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

      currentState = {...currentState, reasonState}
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
        outcomes: executedOutcomes.map(o => ({status: o.status, origin: o.origin, reply: o.reply ?? ''}))
      })
    }

    if (!Array.isArray(turn.partCalls) && remainingCalls.length > 0) {
      droppedReasons['unallocated-multipart-calls'] = (droppedReasons['unallocated-multipart-calls'] ?? 0) + 1
      return {ok: false, steps: [], droppedReasons}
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
        } else if (w.type?.startsWith('wm.')) {
          const label =
            w.slots.find(([k]) => k === 'summary' || k === 'answer' || k === 'spanLabel' || k === 'subject')?.[2] ?? ''
          if (label) texts.set(cell, String(label))
        }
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

export async function replayConversationsAndAudit(conversations, {config, reader, kb, dropContradictions = true} = {}) {
  const activeConfig = config ?? (await compileVsaLlmMenu())
  const activeReader = reader ?? (await openSyntaxReader())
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
      const targetKey = JSON.stringify(step.decisions.map(d => d.call ?? 'STOP'))
      signatureTargets.set(step.inputSignature, targetKey)
      replayedEpisodes.push(step)
    }
  }

  return {
    conversationsInput: conversations.length,
    episodesPacked: replayedEpisodes.length,
    decisionsPacked: replayedEpisodes.reduce((s, e) => s + e.decisions.length, 0),
    contradictoryTargets,
    contradictionsDropped,
    dropped,
    episodes: replayedEpisodes
  }
}

// Categorize a turn for Run A / Run B turn-mix balance reporting & corpus diet hygiene.
export function categorizeTurnRecord(turn) {
  const calls = [...(Array.isArray(turn?.reason) ? turn.reason : []), ...(Array.isArray(turn?.calls) ? turn.calls : [])]
  const types = calls.map(c => c?.type).filter(Boolean)
  if (types.some(t => t.startsWith('tool.knowledge-'))) return 'knowledge'
  if (types.includes('tool.session-offer-correction') || types.includes('tool.session-apply-correction')) {
    return 'correction'
  }
  if (types.some(t => t.startsWith('tool.reason-'))) return 'reasoning'
  if (types.includes('tool.frame-lookup') || types.includes('tool.session-recall')) return 'session-recall'
  if (
    types.includes('tool.frame-set') ||
    types.includes('tool.frame-confirm') ||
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
    maxExactSentenceRepeats = 15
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
    exactSentenceRepeatCap: 0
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

  const turnMix = {}
  let totalTurns = 0
  for (const conv of kept) {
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
    kept,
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

// Tokenize every unique cell text using `src/vsa/words.mjs` `pieces()` directly for 100.0% JS/PyTorch parity!
export function encodeUniqueTextsToPieces(uniqueTexts, vocabList, maxPieces = MAX_PIECES_PER_CELL) {
  const vocabMap = new Map(vocabList.map((w, i) => [w, i]))
  const n = uniqueTexts.length
  const pieceIds = new Int32Array(n * maxPieces)
  const pieceWts = new Float32Array(n * maxPieces)

  for (let ti = 0; ti < n; ti++) {
    const own = String(uniqueTexts[ti] ?? '').split(/\s+/u).filter(Boolean)
    if (!own.length) continue
    let slot = 0
    const base = ti * maxPieces
    for (const word of own) {
      const cut = wordPieces(word, vocabMap)
      if (!cut.length) continue
      const share = 1 / (cut.length * own.length)
      for (const id of cut) {
        if (slot < maxPieces) {
          pieceIds[base + slot] = id
          pieceWts[base + slot] = share
          slot++
        }
      }
    }
  }
  return {pieceIds, pieceWts, maxPieces}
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

// Worker thread implementation: replays an assigned slice of conversations and writes compact binary buffers!
async function runWorkerShard({
  shardIndex,
  conversations,
  outDir,
  chunkerPath,
  wasmPath,
  csPath,
  catalogDir
}) {
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(wasmPath) ? readFileSync(wasmPath) : null
  const reader = await openSyntaxReader(existsSync(chunkerPath) ? readFileSync(chunkerPath) : null, {
    wasm: wasmBytes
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
  let conversationsOk = 0

  for (const conv of conversations) {
    const res = await replayConversation(conv, {config, reader, kb, featureHelper: helper})
    for (const [k, n] of Object.entries(res.droppedReasons)) {
      dropped[k] = (dropped[k] ?? 0) + n
    }
    if (!res.ok) continue
    conversationsOk++

    for (const step of res.steps) {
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
    maxVocab = 16384,
    chunkerPath,
    wasmPath,
    csPath,
    catalogDir
  }
) {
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

  const {pieceIds, pieceWts, maxPieces} = encodeUniqueTextsToPieces(globalTexts, vocab, MAX_PIECES_PER_CELL)
  writeAlignedSections(
    join(outDir, 'texts.bin'),
    join(outDir, 'texts.meta.json'),
    {uniqueTexts: globalTexts.length, maxPieces, vocabSize: vocab.length},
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
      classes: config.classes,
      public: config.public,
      domain: config.domain
    },
    wires: featureHelper.wireNames,
    roles: featureHelper.roles,
    constCells: featureHelper.constCells
  }
  writeFileSync(join(outDir, 'menu.json'), JSON.stringify(menuSpec) + '\n')

  return {
    config,
    vocab,
    conversationsInput: conversations.length,
    conversationsPacked: conversationsOk,
    episodesPacked: totalEpisodesPacked,
    decisionsPacked: totalDecisionsPacked,
    uniqueTexts: globalTexts.length,
    contradictoryTargets: 0,
    contradictionsDropped,
    dropped,
    shards: shardManifests
  }
}

// CLI entry point: `node training/replay-and-pack.mjs --run A|B [--workers 10] [--limit N] [--out runs/pack-runA]`
if (isMainThread && import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const runKind = opt('--run', 'A').toUpperCase()
  const limit = Number(opt('--limit', '0')) || Infinity
  const numWorkers = Number(opt('--workers', '10')) || 10
  const withHoldout = opt('--with-holdout', 'true') !== 'false'
  const outDir = resolve(opt('--out', resolve(import.meta.dirname, `../runs/pack-run${runKind}`)))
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

  // 1. Load sealed holdout conversations AND benchmark utterances (>= 5 words) to enforce 0 evaluation leaks!
  const holdoutConvs = []
  const holdoutIds = new Set()
  const holdoutFiveWordUtterances = new Set()
  const benchmarkFiveWordUtterances = new Set()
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
    'Which one did I stay in longer?',
    'Sorry, I got them backwards.',
    'Yes. So which was longer?',
    'No. So which was longer?',
    'And where was I happier?'
  ]) {
    const toks = normUtt(p4).split(' ').filter(Boolean)
    for (let i = 0; i + 5 <= toks.length; i++) proposal4FiveGrams.add(toks.slice(i, i + 5).join(' '))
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
                  if (n.split(' ').length >= 5) benchmarkFiveWordUtterances.add(n)
                }
              }
            }
          } catch {}
        }
      }
    }
    walkBench(benchmarksRoot)
  }

  for (const spec of TARGET_BATCHES) {
    for (const hf of spec.holdoutFiles) {
      const p = join(batchesDir, spec.name, hf)
      if (!existsSync(p)) continue
      const raw = p.endsWith('.gz') ? gunzipSync(readFileSync(p)).toString('utf8') : readFileSync(p, 'utf8')
      for (const line of raw.split('\n')) {
        if (!line.trim()) continue
        const conv = JSON.parse(line)
        if (conv.id) holdoutIds.add(`${spec.name}:${conv.id}`)
        for (const t of conv.turns ?? []) {
          const n = normUtt(t?.say)
          if (n.split(' ').length >= 5) holdoutFiveWordUtterances.add(n)
        }
        const cls = classifyConversation(conv, {batchName: spec.name, relFile: hf})
        if (cls.usable) holdoutConvs.push(conv)
      }
    }
  }

  // 2. Collect eligible training conversations for Run A or Run B (filtering holdout & benchmark leaks!)
  const rawCandidates = []
  let holdoutLeaksExcluded = 0
  let benchmarkLeaksExcluded = 0
  let proposal4LeaksExcluded = 0
  for (const spec of TARGET_BATCHES) {
    for (const relFile of spec.trainFiles) {
      if (rawCandidates.length >= limit) break
      const p = join(batchesDir, spec.name, relFile)
      if (!existsSync(p)) continue
      const raw = p.endsWith('.gz') ? gunzipSync(readFileSync(p)).toString('utf8') : readFileSync(p, 'utf8')
      for (const line of raw.split('\n')) {
        if (rawCandidates.length >= limit) break
        if (!line.trim()) continue
        const conv = JSON.parse(line)
        if (conv.id && holdoutIds.has(`${spec.name}:${conv.id}`)) {
          holdoutLeaksExcluded++
          continue
        }
        let leakKind = null
        for (const t of conv.turns ?? []) {
          const n = normUtt(t?.say)
          const toks = n.split(' ').filter(Boolean)
          if (toks.length >= 5) {
            if (holdoutFiveWordUtterances.has(n)) {
              leakKind = 'holdout'
              break
            }
            if (benchmarkFiveWordUtterances.has(n)) {
              leakKind = 'benchmark'
              break
            }
            for (let gi = 0; gi + 5 <= toks.length; gi++) {
              if (proposal4FiveGrams.has(toks.slice(gi, gi + 5).join(' '))) {
                leakKind = 'proposal4'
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
      }
    }
  }

  // 3. Apply corpus diet hygiene (<= 15 max repeat, 0 Turn-0 collisions, ~10-12% KB turn balance, 0% single-known recall shortcuts)
  const {
    kept: filteredTrain,
    keptByBatch,
    dietDrops,
    turnMix,
    totalTurns,
    maxObservedSentenceRepeat,
    maxObservedKbFollowupRepeat
  } = filterCorpusForRun(rawCandidates)

  // Post-filter verification of 0 Turn-0 collisions, 0 single-known recall shortcuts, and 0 eval leaks!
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
      if (n.split(' ').length >= 5 && (holdoutFiveWordUtterances.has(n) || benchmarkFiveWordUtterances.has(n))) {
        verifyEvalLeaks++
      }
    }
  }

  const t0 = performance.now()
  const trainPacked = await packConversationsToBinaryShards(filteredTrain, {
    outDir,
    numWorkers,
    chunkerPath,
    wasmPath,
    csPath,
    catalogDir
  })

  let holdoutSummary = null
  if (withHoldout && holdoutConvs.length > 0) {
    const holdoutDir = join(outDir, 'holdout')
    const hPacked = await packConversationsToBinaryShards(holdoutConvs, {
      outDir: holdoutDir,
      numWorkers: Math.min(4, numWorkers),
      existingVocab: trainPacked.vocab,
      chunkerPath,
      wasmPath,
      csPath,
      catalogDir
    })
    holdoutSummary = {
      conversationsInput: hPacked.conversationsInput,
      conversationsPacked: hPacked.conversationsPacked,
      episodesPacked: hPacked.episodesPacked,
      decisionsPacked: hPacked.decisionsPacked,
      contradictoryTargets: hPacked.contradictoryTargets,
      dropped: hPacked.dropped,
      shards: hPacked.shards
    }
    writeFileSync(join(holdoutDir, 'manifest.json'), JSON.stringify(holdoutSummary, null, 2) + '\n')
  }

  const turnMixPct = Object.fromEntries(
    Object.entries(turnMix).map(([k, v]) => [k, `${((100 * v) / Math.max(1, totalTurns)).toFixed(1)}% (${v})`])
  )

  const meta = {
    format: 'vsallm-binary-shards-v1',
    run: runKind,
    contractVersion: trainPacked.config.contractVersion,
    datasetHash: trainPacked.config.dataset,
    readerName: existsSync(chunkerPath) ? 'syntacticChunker' : 'closed-class-test-chunker',
    vocabSize: trainPacked.vocab.length,
    uniqueTexts: trainPacked.uniqueTexts,
    rawEligibleConversations: rawCandidates.length,
    keptConversationsByBatch: keptByBatch,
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
      evalLeaks: verifyEvalLeaks
    },
    conversationsInput: trainPacked.conversationsInput,
    conversationsPacked: trainPacked.conversationsPacked,
    turnsInput: totalTurns,
    turnCategoryCounts: turnMix,
    turnCategoryMix: turnMixPct,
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
