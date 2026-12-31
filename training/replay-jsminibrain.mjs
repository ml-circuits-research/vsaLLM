// Standalone Episode Replayer & Binary Shard Packer for jsMiniBrain (`training/replay-jsminibrain.mjs`) — jsMiniBrain.md §5 & §7.
// Replays verified SOPLang `js-ir` construction episodes AND single-mutation execution-feedback repair episodes
// through `src/jsminibrain/loop.mjs` (`encodeTurnStateForDecision` -> `vsaTarget` -> `executeJsMiniBrainTool` -> `appendJsStepResultWires`),
// verifies `0` overlap via `wireVM-webmeet/tools/check-batch.py` against `jsminibrain-dev` and `nlu-demo/benchmarks/webmeet/cases`,
// and writes compact binary shards (`runs/pack-jsminibrain-v1` + `holdout/`) compatible with `training/fit_vsallm.py`.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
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
import {join, resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {openSyntaxReader, readProgrammingRequest} from '../src/jsminibrain/reading.mjs'
import {
  createEmptyProgramGraph,
  registerReadingLiterals,
  parseProgramFromSop
} from '../src/jsminibrain/ir.mjs'
import {createCodeKnowledgeBase} from '../src/jsminibrain/kb-code.mjs'
import {
  createEmptyJsSessionState,
  buildJsMiniBrainWorkingMemory,
  encodeTurnStateForDecision,
  executeJsMiniBrainTool,
  appendJsStepResultWires
} from '../src/jsminibrain/loop.mjs'
import {generateSingleMutationRepairCases} from '../src/jsminibrain/decompose.mjs'
import {vsaTarget} from '../src/vsa/contract.mjs'
import {
  createEpisodeFeatureExtractor,
  buildStandaloneVocabFromTexts,
  encodeUniqueTextsToPieces
} from './replay-and-pack.mjs'
import {MAX_WORD_PIECES} from '../src/vsa/words.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const KJS_CATALOG_PATH = resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop')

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
      if (buf.length > 0) writeSync(fd, buf)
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

// Build a continuation-from-attempt repair episode record (`jsMiniBrain.md §7.6`: "Continue from the graph left by the attempt"):
// Pre-executes the spoiled construction calls into `initialCalls`, leaving the spoiled `ProgramGraph` in `sessionState`,
// and supervises `run-checks (fails with @obs.* & @mis.*) -> replace-op/replace-arg -> run-checks (passes) -> submit -> STOP`!
export function splitSpoiledAttemptIntoContinuationEpisode(repRecord) {
  const firstCheckIdx = repRecord.calls.findIndex(c => c.type === 'tool.js-run-checks')
  if (firstCheckIdx <= 0) return null
  return {
    id: repRecord.id,
    parentId: repRecord.parentId,
    dataset: repRecord.dataset,
    license: repRecord.license,
    split: repRecord.split,
    episodeKind: 'repair',
    mutationKind: repRecord.mutationKind,
    prompt: repRecord.prompt,
    visibleExamples: repRecord.visibleExamples,
    setupCalls: repRecord.calls.slice(0, firstCheckIdx),
    supervisedCalls: repRecord.calls.slice(firstCheckIdx)
  }
}

// Build verified whole-menu episodes (`bind-arg`, `wrap-branch`, `delete-node`, `knowledge-find`+`knowledge-get`, `ask`)
// strictly within each split's own verified task pool (`tasks` belongs 100% to `splitName` — zero cross-split leakage!).
export function buildSplitWholeMenuEpisodes(tasks, splitName, reader) {
  const extras = []

  // 1. `tool.js-bind-arg`: two-phase hole construction + binding on tasks with >= 2 operand nodes
  for (const t of tasks.slice(0, splitName === 'jsminibrain-train' ? 16 : 5)) {
    const nodeIdx = t.calls.findIndex(
      c =>
        c.type === 'tool.js-node-add' &&
        c.args.op !== 'op.return' &&
        c.args.a &&
        c.args.a !== 'arg.none' &&
        c.args.b &&
        c.args.b !== 'arg.none'
    )
    if (nodeIdx < 0) continue
    let createdNodesBefore = 0
    for (let i = 0; i <= nodeIdx; i++) {
      if (t.calls[i].type === 'tool.js-node-add') createdNodesBefore++
    }
    const targetNodeId = `node.${createdNodesBefore}`
    const origCall = t.calls[nodeIdx]
    const holeCalls = [
      ...t.calls.slice(0, nodeIdx),
      {type: 'tool.js-node-add', args: {...origCall.args, b: 'arg.none'}},
      {type: 'tool.js-bind-arg', args: {target: targetNodeId, slot: 'slot.b', value: origCall.args.b}},
      ...t.calls.slice(nodeIdx + 1)
    ]
    extras.push({
      id: `${t.id}-bind-hole`,
      dataset: t.dataset,
      license: t.license,
      split: splitName,
      episodeKind: 'construction',
      prompt: `${t.prompt} Construct the expression incrementally and bind open operand slots.`,
      visibleExamples: t.visibleExamples,
      setupCalls: [],
      supervisedCalls: holeCalls
    })
  }

  // 2. `tool.js-wrap-branch`: guard repair when a base/edge input triggers a mismatch on `run-checks`
  const outMap = new Map([
    [1, 'const.1'],
    [2, 'const.2'],
    [-1, 'const.neg1'],
    [10, 'const.10'],
    [true, 'const.true'],
    [false, 'const.false']
  ])
  let wrapAdded = 0
  const maxWrap = splitName === 'jsminibrain-train' ? 10 : 3
  for (const t of tasks) {
    if (wrapAdded >= maxWrap) break
    const ex0 = t.visibleExamples?.[0]
    if (!ex0 || ex0.inputs?.length !== 1) continue
    const targetConst = outMap.get(ex0.output)
    if (!targetConst) continue
    const setupCalls = [
      {type: 'tool.js-fn-def', args: {kind: 'fnkind.entry', returnType: 'type.any'}},
      {type: 'tool.js-param-add', args: {fn: 'fn.1', ptype: 'type.any', hint: 'spec.in1'}},
      {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.lit', a: 'const.null', b: 'arg.none', c: 'arg.none'}},
      {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.cmp_eq', a: 'var.1', b: 'var.1', c: 'arg.none'}},
      {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.return', a: 'node.1', b: 'arg.none', c: 'arg.none'}}
    ]
    wrapAdded++
    extras.push({
      id: `${t.id}-wrap-guard`,
      dataset: t.dataset,
      license: t.license,
      split: splitName,
      episodeKind: 'repair',
      prompt: `${t.prompt} Wrap the return in a branch guard if the check fails.`,
      visibleExamples: [ex0],
      setupCalls,
      supervisedCalls: [
        {type: 'tool.js-run-checks', args: {fn: 'fn.1'}},
        {
          type: 'tool.js-wrap-branch',
          args: {target: 'node.3', cond: 'node.2', whenTrue: targetConst, whenFalse: 'node.1'}
        },
        {type: 'tool.js-run-checks', args: {fn: 'fn.1'}},
        {type: 'tool.js-submit', args: {fn: 'fn.1'}}
      ]
    })
  }

  // 3. `tool.js-delete-node`: revision removing a redundant `op.group_unique` / dead node after rewiring via `tool.js-replace-arg`
  for (const t of tasks.slice(0, splitName === 'jsminibrain-train' ? 14 : 4)) {
    const firstNodeIdx = t.calls.findIndex(
      c => c.type === 'tool.js-node-add' && c.args.a === 'var.1' && c.args.op !== 'op.return'
    )
    if (firstNodeIdx < 0) continue
    // Insert a dead `node.1 = lit(var.1)` before the real computation, wire the consumer to `node.1`, then rewire to `var.1` and `delete-node(node.1)`!
    const preCalls = t.calls.filter(c => c.type === 'tool.js-fn-def' || c.type === 'tool.js-param-add')
    const bodyCalls = t.calls.filter(
      c => c.type === 'tool.js-node-add' || c.type === 'tool.js-literal-add'
    )
    if (bodyCalls.some(c => c.type === 'tool.js-literal-add')) continue
    const deadNodeCall = {
      type: 'tool.js-node-add',
      args: {fn: 'fn.1', op: 'op.lit', a: 'var.1', b: 'arg.none', c: 'arg.none'}
    }
    const shiftNodeRef = h => {
      if (!h || !h.startsWith('node.')) return h
      const k = Number(h.split('.')[1])
      return `node.${k + 1}`
    }
    const shiftedBody = bodyCalls.map((c, idx) => ({
      type: c.type,
      args: {
        ...c.args,
        a: idx === 0 && c.args.a === 'var.1' ? 'node.1' : shiftNodeRef(c.args.a),
        b: shiftNodeRef(c.args.b),
        c: shiftNodeRef(c.args.c)
      }
    }))
    if (shiftedBody[0]?.args?.a !== 'node.1') continue
    extras.push({
      id: `${t.id}-delete-dead`,
      dataset: t.dataset,
      license: t.license,
      split: splitName,
      episodeKind: 'repair',
      prompt: `${t.prompt} Reconnect the first expression directly to the input parameter and remove the unused intermediate node.`,
      visibleExamples: t.visibleExamples,
      setupCalls: [...preCalls, deadNodeCall, ...shiftedBody],
      supervisedCalls: [
        {type: 'tool.js-replace-arg', args: {target: 'node.2', slot: 'slot.a', value: 'var.1'}},
        {type: 'tool.js-delete-node', args: {target: 'node.1'}},
        ...(t.visibleExamples?.length ? [{type: 'tool.js-run-checks', args: {fn: 'fn.1'}}] : []),
        {type: 'tool.js-submit', args: {fn: 'fn.1'}}
      ]
    })
  }

  // 4. `tool.js-knowledge-find` + `tool.js-knowledge-get`: explicit `k-js` lookup before constructing sort/angle/sum programs
  for (const t of tasks.slice(0, splitName === 'jsminibrain-train' ? 14 : 4)) {
    const promptWithSort = `${t.prompt} Consult the programming catalogue for \`sort\` before building the function.`
    const rd = readProgrammingRequest(promptWithSort, reader, {examples: t.visibleExamples})
    const sortSpan = rd.codeSpans.find(s => s.content === 'sort')
    if (!sortSpan) continue
    const stepFind = 1
    const expectedKbWireId = `kb.s${stepFind}.c.sort_numeric`
    extras.push({
      id: `${t.id}-kb-lookup`,
      dataset: t.dataset,
      license: t.license,
      split: splitName,
      episodeKind: 'construction',
      prompt: promptWithSort,
      visibleExamples: t.visibleExamples,
      setupCalls: [],
      supervisedCalls: [
        {type: 'tool.js-knowledge-find', args: {query: sortSpan.spanId, domain: 'kbdom.collection'}},
        {type: 'tool.js-knowledge-get', args: {record: expectedKbWireId}},
        ...t.calls
      ]
    })
  }

  // 5. `tool.js-ask`: deliberate clarification when examples are omitted and ordering/duplicate policy is underspecified (`jsMiniBrain.md §4 & §5`)
  for (const t of tasks.slice(0, splitName === 'jsminibrain-train' ? 12 : 4)) {
    extras.push({
      id: `${t.id}-ask-clarify`,
      dataset: t.dataset,
      license: t.license,
      split: splitName,
      episodeKind: 'clarification',
      prompt: `The requirements for ${t.entryName} leave duplicate handling and tie ordering open, and no examples were provided yet.`,
      visibleExamples: [],
      setupCalls: [],
      supervisedCalls: [
        {type: 'tool.js-ask', args: {kind: 'qkind.missing_example', about: 'spec.out'}}
      ]
    })
  }

  return extras
}

export async function prepareInitialStateForEpisode(epRecord, {reader}) {
  const reading = readProgrammingRequest(epRecord.prompt, reader, {
    examples: epRecord.visibleExamples ?? []
  })
  let state = {
    ...createEmptyJsSessionState(),
    program: registerReadingLiterals(createEmptyProgramGraph(), reading),
    examples: reading.examples
  }

  for (let i = 0; i < (epRecord.setupCalls ?? []).length; i++) {
    const sc = epRecord.setupCalls[i]
    const knownIds = new Set([
      'arg.none',
      ...Object.keys(state.program.literals),
      ...state.program.functions.map(f => f.id),
      ...state.program.params.map(p => p.id),
      ...state.program.nodes.filter(n => !n.deleted).map(n => n.id)
    ])
    const res = await executeJsMiniBrainTool(sc, {
      stepNumber: i + 1,
      sessionState: state,
      reading,
      knownCircuitIds: knownIds
    })
    if (res.outcome.status === 'rejected') {
      return {ok: false, reason: `setup_rejected:${res.outcome.reason}`}
    }
    state = res.nextSessionState
  }

  return {ok: true, state, reading}
}

// Replay one `jsMiniBrain` episode (`construction` or `repair`) through the exact 6-step loop & extract VSA features + targets!
export async function replayJsMiniBrainEpisode(
  epRecord,
  {config, reader, codeKb, featureHelper}
) {
  const prep = await prepareInitialStateForEpisode(epRecord, {reader})
  if (!prep.ok) return {ok: false, reason: prep.reason}

  let currentState = prep.state
  const reading = prep.reading
  const wm = await buildJsMiniBrainWorkingMemory({
    sessionState: currentState,
    reading,
    codeKb,
    enableDeduction: true
  })
  const encoded = encodeTurnStateForDecision(config, currentState, reading, wm)
  const decisionTargets = []

  const calls = epRecord.supervisedCalls ?? epRecord.calls ?? []
  for (let sIdx = 0; sIdx < calls.length; sIdx++) {
    const call = calls[sIdx]
    let targetVec
    try {
      targetVec = vsaTarget(config, encoded.enc, call)
    } catch (err) {
      return {ok: false, reason: `unreachable_pointer:${err.message}`}
    }

    const knownCircuitIds = new Set(encoded.enc.handles.filter(Boolean))
    const execRes = await executeJsMiniBrainTool(call, {
      stepNumber: sIdx + 1,
      sessionState: currentState,
      reading,
      workingMemory: wm,
      codeKb,
      knownCircuitIds
    })
    if (execRes.outcome.status === 'rejected') {
      return {ok: false, reason: `rejected:${call.type}:${execRes.outcome.reason}`}
    }

    decisionTargets.push({
      stepNumber: sIdx + 1,
      call,
      target: targetVec
    })

    currentState = execRes.nextSessionState
    appendJsStepResultWires(encoded, execRes.wires)
  }

  // Final STOP decision (`op === 0`)
  const stopTarget = vsaTarget(config, encoded.enc, null)
  decisionTargets.push({
    stepNumber: calls.length + 1,
    call: null,
    target: stopTarget
  })

  if (encoded.enc.features.length > config.positions) {
    return {ok: false, reason: `exceeds_positions:${encoded.enc.features.length}`}
  }

  const inputSignature = createHash('sha256')
    .update(
      JSON.stringify({
        words: reading.words,
        stateWires: encoded.stateWires,
        summaryWires: encoded.summaryWires,
        selectableWmWires: encoded.selectableWmWires
      })
    )
    .digest('hex')

  const packed = featureHelper.extract(encoded.enc)
  return {
    ok: true,
    episode: {
      id: epRecord.id,
      episodeKind: epRecord.episodeKind || 'construction',
      inputSignature,
      worldCount: encoded.enc.worldCount,
      types: encoded.enc.types,
      packed,
      decisions: decisionTargets
    }
  }
}

export async function packJsMiniBrainEpisodeList(
  episodeRecords,
  {
    outDir,
    config,
    reader,
    codeKb,
    existingVocab = null,
    maxVocab = 8192
  }
) {
  rmSync(outDir, {recursive: true, force: true})
  mkdirSync(outDir, {recursive: true})

  const featureHelper = createEpisodeFeatureExtractor(config)
  const nConst = config.constants
  const arity = Math.max(...config.slots.map(s => s.length))
  const decStride = 3 + arity

  const replayed = []
  const dropped = {}
  const sigTargets = new Map()
  let contradictionsDropped = 0

  for (const rec of episodeRecords) {
    const res = await replayJsMiniBrainEpisode(rec, {
      config,
      reader,
      codeKb,
      featureHelper
    })
    if (!res.ok) {
      dropped[res.reason] = (dropped[res.reason] ?? 0) + 1
      continue
    }
    const ep = res.episode
    const tKey = JSON.stringify(ep.decisions.map(d => d.call ?? 'STOP'))
    const prev = sigTargets.get(ep.inputSignature)
    if (prev && prev !== tKey) {
      contradictionsDropped++
      dropped['contradictory-signature'] = (dropped['contradictory-signature'] ?? 0) + 1
      continue
    }
    sigTargets.set(ep.inputSignature, tKey)
    replayed.push({rec, ep})
  }

  // Collect unique texts & build standalone vocabulary
  const textMap = new Map()
  const uniqueTexts = []
  const textFreq = new Map()
  for (const {ep} of replayed) {
    for (const c of ep.packed.cells) {
      if (c.text && !c.gone) {
        if (!textMap.has(c.text)) {
          textMap.set(c.text, uniqueTexts.length)
          uniqueTexts.push(c.text)
        }
        textFreq.set(c.text, (textFreq.get(c.text) ?? 0) + 1)
      }
    }
  }

  const vocab = existingVocab ?? buildStandaloneVocabFromTexts(textFreq, maxVocab)
  writeFileSync(join(outDir, 'vocab.json'), JSON.stringify(vocab) + '\n')

  const {pieceIds, pieceWts, maxPieces, incompleteWordpieceSums} = encodeUniqueTextsToPieces(
    uniqueTexts,
    vocab,
    MAX_WORD_PIECES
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

  const epCellStarts = [0]
  const epWorldCounts = []
  const epOrderStarts = [0]
  const depOrders = []
  const cellGone = []
  const cellTypes = []
  const cellTextIds = []
  const cellPairStarts = [0]
  const cellEdgeStarts = [0]
  const pairsFlat = []
  const edgesFlat = []
  const decisionsFlat = []
  const opCounts = Object.fromEntries(config.ops.map((opName, idx) => [idx === 0 ? 'STOP' : opName, 0]))

  for (let ei = 0; ei < replayed.length; ei++) {
    const {ep} = replayed[ei]
    epWorldCounts.push(ep.worldCount)
    for (let ci = 0; ci < ep.packed.cells.length; ci++) {
      const c = ep.packed.cells[ci]
      cellGone.push(c.gone ? 1 : 0)
      cellTypes.push(ep.types[nConst + ci] ?? 0)
      cellTextIds.push(c.text && !c.gone ? textMap.get(c.text) : -1)
      for (const [r, v] of c.pairs) pairsFlat.push(r >>> 0, v >>> 0)
      cellPairStarts.push(pairsFlat.length / 2)
      for (const [to, rIdx] of c.edges) edgesFlat.push(to, rIdx)
      cellEdgeStarts.push(edgesFlat.length / 2)
    }
    epCellStarts.push(cellGone.length)
    for (const ord of ep.packed.order) depOrders.push(ord)
    epOrderStarts.push(depOrders.length)

    for (const dec of ep.decisions) {
      const t = dec.target
      const opKey = t[1] === 0 ? 'STOP' : config.ops[t[1]]
      opCounts[opKey] = (opCounts[opKey] ?? 0) + 1
      decisionsFlat.push(ei, t[0], t[1])
      for (let a = 0; a < arity; a++) decisionsFlat.push(t[2 + a] ?? -1)
    }
  }

  const shardName = 'shard-00'
  const epCnt = epWorldCounts.length
  const decCnt = decisionsFlat.length / decStride

  writeAlignedSections(
    join(outDir, `${shardName}.bin`),
    join(outDir, `${shardName}.meta.json`),
    {shard: shardName, episodes: epCnt, decisions: decCnt, arity, decisionStride: decStride},
    [
      ['ep_cell_starts', 'int32', Int32Array.from(epCellStarts)],
      ['ep_world_counts', 'int32', Int32Array.from(epWorldCounts)],
      ['ep_order_starts', 'int32', Int32Array.from(epOrderStarts)],
      ['dep_orders', 'int32', Int32Array.from(depOrders)],
      ['cell_gone', 'uint8', Uint8Array.from(cellGone)],
      ['cell_types', 'uint16', Uint16Array.from(cellTypes)],
      ['cell_text_ids', 'int32', Int32Array.from(cellTextIds)],
      ['cell_pair_starts', 'int32', Int32Array.from(cellPairStarts)],
      ['pairs', 'uint32', Uint32Array.from(pairsFlat)],
      ['cell_edge_starts', 'int32', Int32Array.from(cellEdgeStarts)],
      ['edges', 'int32', Int32Array.from(edgesFlat)],
      ['decisions', 'int32', Int32Array.from(decisionsFlat)]
    ]
  )

  const menuSpec = {
    menu: {
      mode: config.mode,
      contractVersion: config.contractVersion,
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

  const packHasher = createHash('sha256')
  packHasher.update(readFileSync(join(outDir, 'vocab.json')))
  packHasher.update(readFileSync(join(outDir, 'texts.bin')))
  packHasher.update(readFileSync(join(outDir, `${shardName}.bin`)))
  const packDataSha256 = packHasher.digest('hex')

  const shards = [
    {
      shard: shardName,
      binFile: `${shardName}.bin`,
      metaFile: `${shardName}.meta.json`,
      episodes: epCnt,
      decisions: decCnt,
      bytes: statSync(join(outDir, `${shardName}.bin`)).size
    }
  ]

  return {
    vocab,
    replayedRecords: replayed.map(r => r.rec),
    episodesInput: episodeRecords.length,
    episodesPacked: epCnt,
    decisionsPacked: decCnt,
    contradictionsDropped,
    incompleteWordpieceSums,
    opCounts,
    dropped,
    packDataSha256,
    shards
  }
}

export async function buildAndPackJsMiniBrainV1({
  canonicalBatchGzPath = resolve(
    SOPWORLDS,
    'sop-llm-dataset/datasets/common/simulation/batches/jsminibrain-v2/authored/train.jsonl.gz'
  ),
  canonicalDevCasesDir = resolve(
    SOPWORLDS,
    'nlu-demo/benchmarks/webmeet/cases/jsminibrain-dev'
  ),
  corpusPath = resolve(ROOT, 'runs/jsminibrain-verified-corpus.json'),
  compositionalPath = resolve(ROOT, 'runs/jsminibrain-v2-compositional.json'),
  outDir = resolve(ROOT, 'runs/pack-jsminibrain-v2'),
  rebuildFromRaw = process.argv.includes('--rebuild-from-raw')
} = {}) {
  const t0 = performance.now()
  const useCanonicalTrainGz = !rebuildFromRaw && existsSync(canonicalBatchGzPath)
  const corpus = existsSync(corpusPath) ? JSON.parse(readFileSync(corpusPath, 'utf8')) : {trainTasks: [], devTasks: [], repairEpisodes: []}
  if (!useCanonicalTrainGz) {
    assert(existsSync(corpusPath), `Missing verified corpus at ${corpusPath} and canonical ${canonicalBatchGzPath}`)
  }
  const compDoc = existsSync(compositionalPath)
    ? JSON.parse(readFileSync(compositionalPath, 'utf8'))
    : {compositionalTasks: [], compositionalDraftRepairs: [], publicTrainRephrased: [], publicDraftRepair: []}

  const config = await compileJsMiniBrainMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const codeKb = createCodeKnowledgeBase({sopText: readFileSync(KJS_CATALOG_PATH, 'utf8')})

  // 1. Load train episodes directly from canonical `sop-llm-dataset/.../jsminibrain-v2/authored/train.jsonl.gz` when available
  //    (or assemble from `runs/` during `--rebuild-from-raw`).
  let allTrainRecordsRaw
  let trainSource
  if (useCanonicalTrainGz) {
    trainSource = canonicalBatchGzPath
    allTrainRecordsRaw = gunzipSync(readFileSync(canonicalBatchGzPath))
      .toString('utf8')
      .split('\n')
      .filter(l => l.trim())
      .map(l => JSON.parse(l))
  } else {
    trainSource = 'raw_runs_corpus'
    const trainClean = [
      ...(corpus.trainTasks ?? []),
      ...(compDoc.publicTrainRephrased ?? []),
      ...(compDoc.compositionalTasks ?? [])
    ].map(t => ({
      id: t.id,
      dataset: t.dataset,
      license: t.license,
      split: 'jsminibrain-train',
      episodeKind: 'construction',
      prompt: t.prompt,
      visibleExamples: t.visibleExamples,
      setupCalls: [],
      supervisedCalls: t.calls
    }))

    const trainDraftRepairs = [
      ...(compDoc.publicDraftRepair ?? []),
      ...(compDoc.compositionalDraftRepairs ?? [])
    ]

    const trainRepairs = (corpus.repairEpisodes ?? [])
      .filter(r => r.split === 'jsminibrain-train')
      .map(splitSpoiledAttemptIntoContinuationEpisode)
      .filter(Boolean)
    const trainExtras = buildSplitWholeMenuEpisodes(corpus.trainTasks ?? [], 'jsminibrain-train', reader)

    allTrainRecordsRaw = [...trainClean, ...trainDraftRepairs, ...trainRepairs, ...trainExtras]
  }
  void trainSource

  // Populate `corpus.devTasks` from canonical `nlu-demo/benchmarks/webmeet/cases/jsminibrain-dev/cases.jsonl` if `runs/` is absent
  if (!corpus.devTasks?.length && existsSync(join(canonicalDevCasesDir, 'cases.jsonl'))) {
    const {decomposeProgramToCalls} = await import('../src/jsminibrain/decompose.mjs')
    corpus.devTasks = readFileSync(join(canonicalDevCasesDir, 'cases.jsonl'), 'utf8')
      .split('\n')
      .filter(l => l.trim())
      .map(l => JSON.parse(l))
      .filter(c => c.implementedInIr)
      .map(c => {
        const rd = readProgrammingRequest(c.prompt, reader, {examples: c.visibleExamples})
        const pg = parseProgramFromSop(c.referenceSop)
        return {
          ...c,
          sop: c.referenceSop,
          exportedJs: c.referenceCleanJs,
          calls: decomposeProgramToCalls(pg, {reading: rd, hasExamples: Boolean(c.visibleExamples?.length)}).calls
        }
      })
  }

  // 2. Assemble holdout (`jsminibrain-dev`) episodes (clean construction + dev repair episodes) strictly from `jsminibrain-dev`!
  const devClean = (corpus.devTasks ?? []).map(t => ({
    id: t.id,
    dataset: t.dataset,
    license: t.license,
    split: 'jsminibrain-dev',
    episodeKind: 'construction',
    prompt: t.prompt,
    visibleExamples: t.visibleExamples,
    setupCalls: [],
    supervisedCalls: t.calls
  }))
  const devRepairs = []
  for (const dt of corpus.devTasks ?? []) {
    if (!dt.visibleExamples?.length) continue
    const dtReading = readProgrammingRequest(dt.prompt, reader, {examples: dt.visibleExamples})
    const dtProg = parseProgramFromSop(dt.sop)
    const reps = await generateSingleMutationRepairCases(dtProg, dt.visibleExamples, {
      reading: dtReading,
      maxVariants: 1
    })
    for (const [ri, rep] of reps.entries()) {
      const cont = splitSpoiledAttemptIntoContinuationEpisode({
        id: `${dt.id}-dev-repair-${ri + 1}`,
        parentId: dt.id,
        dataset: dt.dataset,
        license: dt.license,
        split: 'jsminibrain-dev',
        mutationKind: rep.mutationKind,
        prompt: dt.prompt,
        visibleExamples: dt.visibleExamples,
        calls: rep.calls
      })
      if (cont) devRepairs.push(cont)
    }
  }
  const devExtras = buildSplitWholeMenuEpisodes(corpus.devTasks ?? [], 'jsminibrain-dev', reader)
  const allDevRecords = [...devClean, ...devRepairs, ...devExtras]

  // 3. Mandatory `check-batch.py` verification (`train` vs `dev`, `train` vs sealed `MBPP 11..510` prompts, AND `train` vs `WebMeet`) BEFORE packing!
  const checkWorkDir = resolve(ROOT, 'runs/jsminibrain-v2-batch-check')
  const batchDir = join(checkWorkDir, 'batch')
  const devCasesDir = join(checkWorkDir, 'dev-cases')
  const sealedMbppCasesDir = join(checkWorkDir, 'sealed-mbpp-test-cases')
  rmSync(checkWorkDir, {recursive: true, force: true})
  mkdirSync(join(batchDir, 'episodes'), {recursive: true})
  mkdirSync(devCasesDir, {recursive: true})
  mkdirSync(sealedMbppCasesDir, {recursive: true})

  // Also include ALL 74 raw `mbpp-dev` prompt texts (even unimplemented ones) in `devCasesDir`!
  const mbppRawPath = resolve(SOPWORLDS, 'external-data/mbpp/mbpp.jsonl')
  const splitDoc = JSON.parse(readFileSync(resolve(ROOT, 'training/data/mbpp-train-split.json'), 'utf8'))
  const devIdSet = new Set(splitDoc.devIds)
  const sealedRows = []
  const fullDevRows = [...allDevRecords.map(r => ({id: r.id, say: r.prompt}))]
  for (const line of readFileSync(mbppRawPath, 'utf8').split('\n')) {
    if (!line.trim()) continue
    const m = /"task_id"\s*:\s*(\d+)/.exec(line)
    const tid = m ? Number(m[1]) : -1
    const tm = /"text"\s*:\s*("(?:[^"\\]|\\.)*")/.exec(line)
    if (!tm) continue
    const rawTxt = JSON.parse(tm[1])
    if (tid >= 11 && tid <= 510) {
      sealedRows.push({id: `mbpp-sealed-${tid}-py`, say: rawTxt})
      sealedRows.push({id: `mbpp-sealed-${tid}-js`, say: rawTxt.replace(/\bWrite a python function\b/i, 'Write a JavaScript function')})
    } else if (devIdSet.has(tid)) {
      fullDevRows.push({id: `mbpp-dev-raw-${tid}`, say: rawTxt})
      fullDevRows.push({id: `mbpp-dev-js-${tid}`, say: rawTxt.replace(/\bWrite a python function\b/i, 'Write a JavaScript function')})
    }
  }

  const sealedPromptSet = new Set(sealedRows.map(r => r.say.trim().toLowerCase()))
  const devPromptSet = new Set(fullDevRows.map(r => r.say.trim().toLowerCase()))
  const excludedUpstreamPromptDuplicates = []
  const allTrainRecords = allTrainRecordsRaw.filter(r => {
    const norm = String(r.prompt ?? '').trim().toLowerCase()
    if (sealedPromptSet.has(norm) || devPromptSet.has(norm)) {
      excludedUpstreamPromptDuplicates.push(r.id)
      return false
    }
    return true
  })

  writeFileSync(
    join(batchDir, 'episodes/train.jsonl'),
    allTrainRecords.map(r => JSON.stringify({id: r.id, turns: [{say: r.prompt}]})).join('\n') + '\n'
  )
  writeFileSync(
    join(devCasesDir, 'dev.jsonl'),
    fullDevRows.map(r => JSON.stringify(r)).join('\n') + '\n'
  )
  writeFileSync(
    join(sealedMbppCasesDir, 'sealed-test.jsonl'),
    sealedRows.map(r => JSON.stringify(r)).join('\n') + '\n'
  )
  writeFileSync(join(batchDir, 'README.md'), '# jsminibrain-v2 train episodes\n')
  writeFileSync(join(devCasesDir, 'README.md'), '# jsminibrain-v2 dev holdout episodes\n')
  writeFileSync(join(sealedMbppCasesDir, 'README.md'), '# sealed MBPP test 11..510 prompt check\n')

  const checkBatchPy = resolve(SOPWORLDS, 'wireVM-webmeet/tools/check-batch.py')
  const webmeetCasesDir = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
  execFileSync('python3', [checkBatchPy, batchDir, devCasesDir, '--write'], {encoding: 'utf8'})
  execFileSync('python3', [checkBatchPy, batchDir, sealedMbppCasesDir, '--write'], {encoding: 'utf8'})
  const checkVsDev = execFileSync('python3', [checkBatchPy, batchDir, devCasesDir], {encoding: 'utf8'}).trim()
  const checkVsSealed = execFileSync('python3', [checkBatchPy, batchDir, sealedMbppCasesDir], {encoding: 'utf8'}).trim()
  const checkVsWebmeet = execFileSync('python3', [checkBatchPy, batchDir, webmeetCasesDir], {encoding: 'utf8'}).trim()
  assert(checkVsDev.endsWith('ok'), `check-batch.py train vs dev failed:\n${checkVsDev}`)
  assert(checkVsSealed.endsWith('ok'), `check-batch.py train vs sealed MBPP 11..510 failed:\n${checkVsSealed}`)
  assert(checkVsWebmeet.endsWith('ok'), `check-batch.py train vs webmeet failed:\n${checkVsWebmeet}`)

  // 4. Pack train & deterministic 1-shard holdout!
  const trainPacked = await packJsMiniBrainEpisodeList(allTrainRecords, {
    outDir,
    config,
    reader,
    codeKb
  })

  const holdoutDir = join(outDir, 'holdout')
  const holdoutPacked = await packJsMiniBrainEpisodeList(allDevRecords, {
    outDir: holdoutDir,
    config,
    reader,
    codeKb,
    existingVocab: trainPacked.vocab
  })

  // Save exact replayed validation episode records in 1-to-1 sequential order with `holdout/shard-00.bin`
  // for Python-vs-JS Float32 parity verification!
  writeFileSync(
    join(holdoutDir, 'validation-episodes.jsonl'),
    holdoutPacked.replayedRecords.map(r => JSON.stringify(r)).join('\n') + '\n'
  )

  const holdoutManifest = {
    format: 'jsminibrain-binary-shards-v1',
    split: 'holdout',
    contractVersion: config.contractVersion,
    datasetHash: config.dataset,
    packDataSha256: holdoutPacked.packDataSha256,
    episodesInput: holdoutPacked.episodesInput,
    episodesPacked: holdoutPacked.episodesPacked,
    constructionEpisodesPacked: holdoutPacked.replayedRecords.filter(r => r.episodeKind === 'construction').length,
    repairEpisodesPacked: holdoutPacked.replayedRecords.filter(r => r.episodeKind === 'repair').length,
    decisionsPacked: holdoutPacked.decisionsPacked,
    contradictionsDropped: holdoutPacked.contradictionsDropped,
    incompleteWordpieceSums: holdoutPacked.incompleteWordpieceSums,
    opCounts: holdoutPacked.opCounts,
    dropped: holdoutPacked.dropped,
    shards: holdoutPacked.shards
  }
  writeFileSync(join(holdoutDir, 'manifest.json'), JSON.stringify(holdoutManifest, null, 2) + '\n')

  const trainManifest = {
    format: 'jsminibrain-binary-shards-v1',
    split: 'train',
    mode: 'jsMiniBrain',
    contractVersion: config.contractVersion,
    datasetHash: config.dataset,
    packDataSha256: trainPacked.packDataSha256,
    vocabSize: trainPacked.vocab.length,
    checkBatchTrainVsDev: 'ok',
    checkBatchTrainVsSealedMbppTest: 'ok',
    checkBatchTrainVsWebmeet: 'ok',
    episodesInput: trainPacked.episodesInput,
    episodesPacked: trainPacked.episodesPacked,
    constructionEpisodesPacked: trainPacked.replayedRecords.filter(r => r.episodeKind === 'construction').length,
    draftCheckRepairEpisodesPacked: trainPacked.replayedRecords.filter(r => r.episodeKind === 'draft_check_repair').length,
    repairEpisodesPacked: trainPacked.replayedRecords.filter(r => r.episodeKind === 'repair').length,
    decisionsPacked: trainPacked.decisionsPacked,
    contradictionsDropped: trainPacked.contradictionsDropped,
    incompleteWordpieceSums: trainPacked.incompleteWordpieceSums,
    opCounts: trainPacked.opCounts,
    dropped: trainPacked.dropped,
    shards: trainPacked.shards,
    holdout: holdoutManifest,
    wallSeconds: Number(((performance.now() - t0) / 1000).toFixed(2))
  }
  writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(trainManifest, null, 2) + '\n')
  writeFileSync(join(outDir, 'pack-audit.json'), JSON.stringify(trainManifest, null, 2) + '\n')
  return trainManifest
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const rep = await buildAndPackJsMiniBrainV1()
  console.log(JSON.stringify(rep, null, 2))
}
