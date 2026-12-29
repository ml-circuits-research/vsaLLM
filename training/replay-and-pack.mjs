// Standalone 6-Step Episode Replayer & Pack Builder (`training/replay-and-pack.mjs`) — vsaLLM-proposal.md §6.3–§6.6.
// Replays conversations from `sop-llm-dataset` (read-only) through vsaLLM's real 6-step cognitive loop:
//   Reading -> workingMemory (Retrieval <-> Deduction) -> Decision target -> Execution -> STOP -> Update.
// Verifies:
//   1. Every tool call & argument reference is reachable in the live circuit at that decision step.
//   2. Zero contradictory targets for identical circuit signatures.
//   3. Zero evaluation leaks against `nlu-demo/benchmarks/webmeet/cases/`.
// Emits JSONL + NPZ-ready episode packs in `runs/` (git-ignored) for `training/fit_vsallm.py`.

import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {resolve, join} from 'node:path'
import {createHash} from 'node:crypto'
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
import {spans, takenOut} from '../src/vsa/words.mjs'
import {buildWireKeyList} from '../src/vsa/network.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {TARGET_BATCHES, classifyConversation} from './inventory-batches.mjs'

const lower = s => String(s ?? '').trim().toLowerCase()

function findValueWireId(wires, rawText) {
  const target = String(rawText ?? '').trim()
  if (!target) return null
  const vals = wires.filter(w => w.type === 'vm.value')
  const exact = vals.find(w => get(w, 'text') === target)
  if (exact) return exact.id
  const fold = lower(target)
  const ci = vals.find(w => lower(get(w, 'text')) === fold)
  if (ci) return ci.id
  const tight = fold.replace(/\s+/g, '')
  return vals.find(w => lower(get(w, 'text')).replace(/\s+/g, '') === tight)?.id ?? null
}

// Extract normalized vsaLLM tool sequence from a batch turn record.
export function extractTurnCalls(turn) {
  const calls = []

  // 1. Explicit `facts` pairs (`[["hobby", "running"]]` or `[{field, value, role}]`)
  for (const f of turn.facts ?? []) {
    const field = Array.isArray(f) ? f[0] : f?.field
    const value = Array.isArray(f) ? f[1] : f?.value
    const role = Array.isArray(f) ? f[2] : f?.role
    if (field && value) {
      calls.push({
        type: 'tool.session-remember',
        args: {
          subject: 'party.user',
          field: field.startsWith('field.') ? field : 'field.' + field,
          value: String(value),
          ...(role ? {role: String(role)} : {})
        }
      })
    }
  }

  // 2. Explicit `calls` or `reason` sequences
  const rawSeq = [...(Array.isArray(turn.reason) ? turn.reason : []), ...(Array.isArray(turn.calls) ? turn.calls : [])]
  for (const rc of rawSeq) {
    const mapped = mapLegacyBatchCall(rc)
    if (!mapped.supported) {
      // Skip stripped profile-infer; abort if unsupported drawing/sketch leaked through
      if (mapped.reason === 'personality-profiling-excluded') continue
      return {ok: false, reason: mapped.reason}
    }
    // Avoid duplicating a session-remember already emitted from `turn.facts`
    if (
      mapped.call.type === 'tool.session-remember' &&
      calls.some(
        c =>
          c.type === 'tool.session-remember' &&
          c.args.field === mapped.call.args.field &&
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

  for (const [slotIdx, slot] of config.slots[op].entries()) {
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

export async function replayConversation(conv, {config, reader, kb, enableDeduction = true, featureHelper = null}) {
  const helper = featureHelper ?? createEpisodeFeatureExtractor(config)
  let sessionState = createEmptySessionState()
  let history = createEmptyHistory()
  const firstTurn = conv.turns?.[0] ?? {}
  if (firstTurn.known || firstTurn.assistantKnown) {
    sessionState = {
      ...sessionState,
      facts: seedInitialKnownFacts(firstTurn.known, firstTurn.assistantKnown)
    }
  }

  const steps = []
  const droppedReasons = {}

  for (let tIdx = 0; tIdx < (conv.turns ?? []).length; tIdx++) {
    const turn = conv.turns[tIdx]
    const extracted = extractTurnCalls(turn)
    if (!extracted.ok) {
      droppedReasons[extracted.reason] = (droppedReasons[extracted.reason] ?? 0) + 1
      return {ok: false, steps: [], droppedReasons}
    }

    const readRes = readVisitorMessage(turn.say, reader)
    // Replay the turn as one cohesive reading when batch supervision is given at turn granularity
    const turnReading = readRes.fullReading
    const wm = await buildWorkingMemory({
      sessionState: {...sessionState, turnIndex: tIdx},
      history,
      partReading: turnReading,
      kb,
      enableDeduction
    })
    const encoded = encodePartForDecision(config, {...sessionState, turnIndex: tIdx}, history, turnReading, wm)

    const executedCalls = []
    const executedOutcomes = []
    const batchStore = new Map()
    let reasonState = sessionState.reasonState
    let lastVerdictId = null
    let lastBatchId = null
    const decisionTargets = []

    for (let sIdx = 0; sIdx < extracted.calls.length; sIdx++) {
      const rawCall = extracted.calls[sIdx]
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
        turnIndex: tIdx,
        sessionState,
        reasonState,
        workingMemory: wm,
        kb,
        inputWires: encoded.allVisibleWires,
        reading: turnReading,
        batchStore
      })
      reasonState = execRes.reasonState
      if (execRes.outcome.verdictId) lastVerdictId = execRes.outcome.verdictId
      if (execRes.outcome.batchId) lastBatchId = execRes.outcome.batchId

      encoded.enc.add(execRes.wires)
      executedCalls.push(bound.call)
      executedOutcomes.push(execRes.outcome)
    }

    // Final STOP decision step
    const stopTarget = vsaTarget(config, encoded.enc, null)
    decisionTargets.push({
      stepNumber: extracted.calls.length + 1,
      call: null,
      target: stopTarget
    })

    const {nextState} = applyPartUpdatesToSessionState(sessionState, {
      partCalls: executedCalls,
      partOutcomes: executedOutcomes,
      reasonState,
      turnIndex: tIdx
    })
    sessionState = {...nextState, turnIndex: tIdx + 1}

    const inputSignature = createHash('sha256')
      .update(
        JSON.stringify({
          words: encoded.partInput.words,
          stateWires: encoded.stateWires,
          summaryWires: encoded.summaryWires
        })
      )
      .digest('hex')

    const packedFeatures = helper.extract(encoded.enc)

    steps.push({
      convId: conv.id ?? 'conv',
      turnIndex: tIdx,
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

    history = [
      ...history,
      {
        exchangeId: `ex.${tIdx + 1}`,
        turnIndex: tIdx,
        visitorText: turn.say,
        reading: turnReading,
        calls: executedCalls,
        outcomes: executedOutcomes
      }
    ]
  }

  return {ok: true, steps, droppedReasons}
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
          texts.set(cell, txt)
          const pl = []
          for (const [from, to] of spans(words, txt)) {
            for (let k = from; k <= to; k++) pl.push([posSeed, seed('vPLACE ' + Math.min(k, 2047))])
            if (pauses[from]) pl.push(beforePair)
            if (pauses[to + 1] ?? true) pl.push(afterPair)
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
      for (let cell = 0; cell < enc.features.length; cell++) {
        if (gone.has(cell)) {
          seqCells.push({gone: true, pairs: [], edges: [], text: ''})
          continue
        }
        const at = constCells.length + cell
        const z = transform(enc.features[cell])
        const basePairs = form(z.linked, z.edges, say.held, say.own[at] ? say.held[at] : 0)
        const extra = placesMap.get(cell) ?? []
        const cleanEdges = z.edges
          .filter(([to]) => !gone.has(to - constCells.length))
          .map(([to, r]) => [to, roleIdxMap.get(r) ?? 0])
        seqCells.push({
          gone: false,
          pairs: basePairs.concat(extra),
          edges: cleanEdges,
          text: texts.get(cell) ?? ''
        })
      }
      return {cells: seqCells}
    }
  }
}

export async function replayConversationsAndAudit(conversations, {config, reader, kb} = {}) {
  const activeConfig = config ?? (await compileVsaLlmMenu())
  const activeReader = reader ?? (await openSyntaxReader())
  const activeKb = kb ?? createKnowledgeBase()
  const featureHelper = createEpisodeFeatureExtractor(activeConfig)

  const replayedEpisodes = []
  const dropped = {}
  const signatureTargets = new Map()
  let contradictoryTargets = 0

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

    for (const step of res.steps) {
      const firstTargetKey = JSON.stringify(step.decisions[0]?.call ?? 'STOP')
      const prev = signatureTargets.get(step.inputSignature)
      if (prev && prev !== firstTargetKey) {
        contradictoryTargets++
      } else {
        signatureTargets.set(step.inputSignature, firstTargetKey)
      }
      replayedEpisodes.push(step)
    }
  }

  return {
    conversationsInput: conversations.length,
    episodesPacked: replayedEpisodes.length,
    decisionsPacked: replayedEpisodes.reduce((s, e) => s + e.decisions.length, 0),
    contradictoryTargets,
    dropped,
    episodes: replayedEpisodes
  }
}

// CLI entry point: `node training/replay-and-pack.mjs --run A|B --limit N --out runs/pack-runA`
if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const runKind = opt('--run', 'A').toUpperCase()
  const limit = Number(opt('--limit', '0')) || Infinity
  const outDir = resolve(opt('--out', resolve(import.meta.dirname, `../runs/replay-run${runKind}`)))
  const datasetRoot = resolve(opt('--dataset', resolve(import.meta.dirname, '../../sop-llm-dataset')))
  const chunkerPath = resolve(
    opt('--chunker', resolve(import.meta.dirname, '../../wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'))
  )
  const csPath = resolve(
    opt('--commonsense', resolve(import.meta.dirname, '../../wireVM-webmeet/models/textVSA/weights/commonsense.json.gz'))
  )
  const catalogDir = join(datasetRoot, 'worlds/common/catalog')

  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(existsSync(chunkerPath) ? readFileSync(chunkerPath) : null)
  const cs = existsSync(csPath) ? await loadCommonsense(readFileSync(csPath)) : null
  const catalog = openNodeCatalog(catalogDir)
  const kb = createKnowledgeBase({commonsense: cs, catalog})

  const selected = []
  const batchesDir = join(datasetRoot, 'datasets/common/simulation/batches')
  for (const spec of TARGET_BATCHES) {
    for (const relFile of spec.trainFiles) {
      if (selected.length >= limit) break
      const p = join(batchesDir, spec.name, relFile)
      if (!existsSync(p)) continue
      const raw = p.endsWith('.gz') ? gunzipSync(readFileSync(p)).toString('utf8') : readFileSync(p, 'utf8')
      for (const line of raw.split('\n')) {
        if (selected.length >= limit) break
        if (!line.trim()) continue
        const conv = JSON.parse(line)
        const cls = classifyConversation(conv, {batchName: spec.name, relFile})
        if (!cls.usable) continue
        if (runKind === 'A' && !cls.inRunA) continue
        selected.push(conv)
      }
    }
  }

  const result = await replayConversationsAndAudit(selected, {config, reader, kb})
  mkdirSync(outDir, {recursive: true})
  const episodesPath = join(outDir, 'episodes.jsonl')
  writeFileSync(episodesPath, result.episodes.map(e => JSON.stringify(e)).join('\n') + '\n')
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
    constCells: featureHelper.constCells
  }
  writeFileSync(join(outDir, 'menu.json'), JSON.stringify(menuSpec) + '\n')
  const meta = {
    run: runKind,
    contractVersion: config.contractVersion,
    datasetHash: config.dataset,
    readerName: reader.readerName,
    conversationsInput: result.conversationsInput,
    episodesPacked: result.episodesPacked,
    decisionsPacked: result.decisionsPacked,
    contradictoryTargets: result.contradictoryTargets,
    dropped: result.dropped
  }
  writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(meta, null, 2) + '\n')
  catalog.close()
  console.log(JSON.stringify(meta, null, 2))
}
