// Standalone read-only dataset inventory for vsaLLM (`training/inventory-batches.mjs`) — vsaLLM-proposal.md §5 & §6.
// Inventories the 7 target batches in `sop-llm-dataset` (read-only!), reports exact usable
// conversation/turn counts and exclusion reasons for Run A (Core) and Run B (Dialogue),
// and verifies conversation-level split integrity against holdout sets and nlu-demo benchmarks.

import {existsSync, readFileSync, readdirSync, statSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {resolve, join} from 'node:path'

const DEFAULT_DATASET_ROOT = resolve(import.meta.dirname, '../../sop-llm-dataset')
const DEFAULT_BENCHMARKS_ROOT = resolve(import.meta.dirname, '../../nlu-demo/benchmarks/webmeet/cases')

export const TARGET_BATCHES = Object.freeze([
  {
    name: 'vsallm-core-v1',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: ['authored/val.jsonl']
  },
  {
    name: 'vsallm-everyday-v2',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  },
  {
    name: 'vsallm-compositional-v3',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  },
  {
    name: 'vsallm-structural-v4',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  },
  {
    name: 'vsallm-capabilities-v5',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  },
  {
    name: 'vsallm-generic-v6',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: ['authored/val.jsonl']
  },
  {
    name: 'vsallm-public-train-v7',
    tier: 'core',
    trainFiles: ['authored/train.jsonl.gz'],
    holdoutFiles: ['authored/val.jsonl.gz'],
    excludeFromPackVal: true
  },
  {
    name: 'vsallm-review19-v8',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  },
  {
    name: 'reasoning185',
    tier: 'core',
    trainFiles: [
      'authored/cold-knowledge.jsonl',
      'authored/dialogue-board-safety.jsonl',
      'authored/identity-and-anaphora.jsonl',
      'authored/slice2-solver-skills.jsonl',
      'authored/syllogism-deductive.jsonl',
      'authored/v42-knowledge.jsonl'
    ],
    holdoutFiles: ['fit/holdout-r185.jsonl']
  },
  {
    name: 'reasoning-v9-188',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  },
  {
    name: 'moved-objects-v53',
    tier: 'core',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  },
  {
    name: 'smalltalk-coherence186',
    tier: 'core',
    trainFiles: [
      'authored/coherence-s8-supplements.jsonl',
      'authored/type-a-visitor-memory.jsonl',
      'authored/type-b-followon-register.jsonl',
      'authored/type-c-unanswerable.jsonl',
      'authored/type-d-deductive-chains.jsonl',
      'authored/type-e-property-contrast.jsonl',
      'authored/type-f-calc-time-compare.jsonl',
      'authored/type-g-quantifier-contrast.jsonl'
    ],
    holdoutFiles: []
  },
  {
    name: 'smalltalk181',
    tier: 'dialogue',
    trainFiles: ['fit/train.jsonl.gz', 'authored/balanced-r2.jsonl'],
    holdoutFiles: ['fit/holdout.jsonl.gz']
  },
  {
    name: 'smalltalk-plausible187',
    tier: 'mixed',
    trainFiles: [
      'authored/visitor-facts.jsonl',
      'authored/balanced-conversation.jsonl',
      'authored/sketch-stories.jsonl'
    ],
    holdoutFiles: []
  },
  {
    name: 'smalltalk-v9-188',
    tier: 'mixed',
    trainFiles: ['authored/train.jsonl'],
    holdoutFiles: []
  }
])

// Training only. Keep the default inventory and all validation sources unchanged.
export const GRAPH_COMPOSITION_BATCH = Object.freeze({
  name: 'vsallm-graph-composition-v9',
  tier: 'core',
  trainFiles: ['authored/train.jsonl'],
  holdoutFiles: []
})

const CORE_MINIMAL_ACTS = new Set([
  'greeting',
  'farewell',
  'thanks',
  'apology',
  'about-assistant',
  'no-answer'
])

function readJsonl(filePath) {
  const raw = filePath.endsWith('.gz')
    ? gunzipSync(readFileSync(filePath)).toString('utf8')
    : readFileSync(filePath, 'utf8')
  const rows = []
  for (const line of raw.split('\n')) {
    const trimmed = line.trim()
    if (!trimmed) continue
    rows.push(JSON.parse(trimmed))
  }
  return rows
}

function normUtterance(s) {
  return String(s ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

// Classify a single conversation for vsaLLM eligibility (whole-conversation filtering per §6.2!).
export function classifyConversation(conv, {batchName, relFile}) {
  const turns = Array.isArray(conv?.turns) ? conv.turns : []
  if (!turns.length) return {usable: false, reason: 'empty-turns', turns: 0}

  let strippedTraitAnnotations = 0
  let hasCoreCapability = false

  for (const t of turns) {
    if (!t || typeof t !== 'object' || Array.isArray(t)) {
      return {usable: false, reason: 'uncompiled-raw-turn-format', turns: turns.length}
    }
    if (t.drawn && t.drawn !== 'nothing') {
      return {usable: false, reason: 'diagram-drawn-state:' + t.drawn, turns: turns.length}
    }
    if (t.mentionsBoardNode === true) {
      return {usable: false, reason: 'mentions-board-node', turns: turns.length}
    }
    if (t.sketch !== null && t.sketch !== undefined && t.sketch !== '') {
      return {usable: false, reason: 'story-sketch-dependency', turns: turns.length}
    }
    if (t.topic === 'drawing') {
      return {usable: false, reason: 'drawing-topic', turns: turns.length}
    }
    if (t.move === 'offer') {
      return {usable: false, reason: 'sketch-offer-move', turns: turns.length}
    }

    const flatPartCalls = Array.isArray(t.partCalls) ? t.partCalls.flatMap(pc => (Array.isArray(pc) ? pc : [])) : []
    const calls = [...(Array.isArray(t.calls) ? t.calls : []), ...(Array.isArray(t.reason) ? t.reason : []), ...flatPartCalls]
    for (const c of calls) {
      if (!c?.type) continue
      if (c.type === 'tool.draw-sketch') {
        return {usable: false, reason: 'story-sketch-dependency', turns: turns.length}
      }
      if (c.type.startsWith('tool.draw-')) {
        return {usable: false, reason: 'diagram-tool-call', turns: turns.length}
      }
      if (c.type === 'tool.reason-render' && String(c.args?.format ?? '').endsWith('proof_graph')) {
        return {usable: false, reason: 'proof-graph-output', turns: turns.length}
      }
      if (c.type.startsWith('tool.reason-') || c.type.startsWith('tool.knowledge-') || c.type.startsWith('tool.frame-') || c.type.startsWith('tool.session-')) {
        hasCoreCapability = true
      }
    }

    if (Array.isArray(t.traits) && t.traits.length > 0) {
      strippedTraitAnnotations += t.traits.length
    }
    const nonProfileCalls = calls.filter(c => c?.type && !c.type.startsWith('tool.profile-'))
    const hasFacts = Array.isArray(t.facts) && t.facts.length > 0
    const hasAct = Boolean(t.act)
    if (!nonProfileCalls.length && !hasFacts && !hasAct) {
      return {usable: false, reason: 'profiling-only-turn', turns: turns.length}
    }
    if (hasFacts || CORE_MINIMAL_ACTS.has(t.act)) {
      hasCoreCapability = true
    }
  }

  // Decide Run A (Core) vs Run B (Dialogue) membership:
  // Run A gets all core reasoning/knowledge/memory batches + visitor-facts + minimal dialogue acts.
  // Run B gets everything in Run A PLUS reviewed social & multi-turn smallTalk conversations.
  const inRunA =
    batchName === 'vsallm-core-v1' ||
    batchName === 'vsallm-everyday-v2' ||
    batchName === 'vsallm-compositional-v3' ||
    batchName === 'vsallm-structural-v4' ||
    batchName === 'vsallm-capabilities-v5' ||
    batchName === 'vsallm-generic-v6' ||
    batchName === 'vsallm-public-train-v7' ||
    batchName === 'vsallm-review19-v8' ||
    batchName === GRAPH_COMPOSITION_BATCH.name ||
    batchName === 'reasoning185' ||
    batchName === 'reasoning-v9-188' ||
    batchName === 'moved-objects-v53' ||
    batchName === 'smalltalk-coherence186' ||
    relFile === 'authored/visitor-facts.jsonl' ||
    (batchName === 'smalltalk-v9-188' && hasCoreCapability) ||
    (batchName === 'smalltalk-plausible187' && relFile === 'authored/balanced-conversation.jsonl' && CORE_MINIMAL_ACTS.has(conv.act))

  return {
    usable: true,
    inRunA,
    inRunB: true,
    turns: turns.length,
    strippedTraitAnnotations
  }
}

function collectBenchmarkSentences(dir) {
  const sentences = new Set()
  if (!existsSync(dir)) return sentences
  function walk(cur) {
    for (const entry of readdirSync(cur)) {
      const full = join(cur, entry)
      const st = statSync(full)
      if (st.isDirectory()) walk(full)
      else if (entry.endsWith('.jsonl') || entry.endsWith('.json')) {
        try {
          if (entry.endsWith('.jsonl')) {
            for (const row of readJsonl(full)) {
              for (const msg of [row.say, row.prompt, row.input, row.message, ...(row.messages ?? []), ...(row.turns ?? []).map(t => t?.say ?? t?.text ?? t)]) {
                if (typeof msg === 'string') {
                  const n = normUtterance(msg)
                  if (n.split(' ').length >= 5) sentences.add(n)
                }
              }
            }
          }
        } catch {}
      }
    }
  }
  walk(dir)
  return sentences
}

export function runBatchInventory({
  datasetRoot = DEFAULT_DATASET_ROOT,
  benchmarksRoot = DEFAULT_BENCHMARKS_ROOT
} = {}) {
  const batchesDir = join(datasetRoot, 'datasets/common/simulation/batches')
  const benchmarkSentences = collectBenchmarkSentences(benchmarksRoot)

  const batchSummaries = []
  const exclusions = {}
  const trainConvIds = new Set()
  const holdoutConvIds = new Set()
  const holdoutSentences = new Set()
  const trainSentences = new Map() // normSent (>=5 words) -> batchName

  let runAConversations = 0
  let runATurns = 0
  let runBConversations = 0
  let runBTurns = 0
  let totalHoldoutConversations = 0
  let totalHoldoutTurns = 0
  let totalStrippedTraitAnnotations = 0

  // First pass: load holdout IDs & utterances to verify split integrity
  for (const spec of TARGET_BATCHES) {
    const dir = join(batchesDir, spec.name)
    for (const hf of spec.holdoutFiles) {
      const p = join(dir, hf)
      if (!existsSync(p)) continue
      for (const conv of readJsonl(p)) {
        if (conv.id) holdoutConvIds.add(`${spec.name}:${conv.id}`)
        const c = classifyConversation(conv, {batchName: spec.name, relFile: hf})
        if (c.usable) {
          totalHoldoutConversations++
          totalHoldoutTurns += c.turns
        }
        for (const t of conv.turns ?? []) {
          const n = normUtterance(t?.say)
          if (n.split(' ').length >= 5) holdoutSentences.add(n)
        }
      }
    }
  }

  let idOverlapWithHoldout = 0
  let utteranceLeakToHoldout = 0
  let utteranceLeakToBenchmarks = 0

  for (const spec of TARGET_BATCHES) {
    const dir = join(batchesDir, spec.name)
    let rawConversations = 0
    let rawTurns = 0
    let usableConversations = 0
    let usableTurns = 0
    let batchRunAConvs = 0
    let batchRunATurns = 0
    let batchRunBConvs = 0
    let batchRunBTurns = 0
    const batchExclusions = {}

    for (const relFile of spec.trainFiles) {
      const fullPath = join(dir, relFile)
      if (!existsSync(fullPath)) continue
      const rows = readJsonl(fullPath)
      for (const conv of rows) {
        rawConversations++
        const tLen = Array.isArray(conv?.turns) ? conv.turns.length : 0
        rawTurns += tLen

        if (conv.id && holdoutConvIds.has(`${spec.name}:${conv.id}`)) {
          idOverlapWithHoldout++
          batchExclusions['holdout-id-overlap'] = (batchExclusions['holdout-id-overlap'] ?? 0) + 1
          exclusions['holdout-id-overlap'] = (exclusions['holdout-id-overlap'] ?? 0) + 1
          continue
        }

        // Check benchmark & holdout utterance leaks (>= 5 words exact match)
        let leaked = null
        for (const t of conv.turns ?? []) {
          const n = normUtterance(t?.say)
          if (n.split(' ').length >= 5) {
            if (benchmarkSentences.has(n)) {
              leaked = 'benchmark-utterance-overlap'
              utteranceLeakToBenchmarks++
              break
            }
            if (holdoutSentences.has(n)) {
              leaked = 'holdout-utterance-overlap'
              utteranceLeakToHoldout++
            }
          }
        }
        if (leaked) {
          batchExclusions[leaked] = (batchExclusions[leaked] ?? 0) + 1
          exclusions[leaked] = (exclusions[leaked] ?? 0) + 1
          continue
        }

        const res = classifyConversation(conv, {batchName: spec.name, relFile})
        if (!res.usable) {
          batchExclusions[res.reason] = (batchExclusions[res.reason] ?? 0) + 1
          exclusions[res.reason] = (exclusions[res.reason] ?? 0) + 1
          continue
        }

        usableConversations++
        usableTurns += res.turns
        totalStrippedTraitAnnotations += res.strippedTraitAnnotations
        if (conv.id) trainConvIds.add(`${spec.name}:${conv.id}`)
        for (const t of conv.turns ?? []) {
          const n = normUtterance(t?.say)
          if (n.split(' ').length >= 5 && !trainSentences.has(n)) trainSentences.set(n, spec.name)
        }

        if (res.inRunA) {
          runAConversations++
          runATurns += res.turns
          batchRunAConvs++
          batchRunATurns += res.turns
        }
        if (res.inRunB) {
          runBConversations++
          runBTurns += res.turns
          batchRunBConvs++
          batchRunBTurns += res.turns
        }
      }
    }

    batchSummaries.push({
      batch: spec.name,
      tier: spec.tier,
      rawConversations,
      rawTurns,
      usableConversations,
      usableTurns,
      excludedConversations: rawConversations - usableConversations,
      runA: {conversations: batchRunAConvs, turns: batchRunATurns},
      runB: {conversations: batchRunBConvs, turns: batchRunBTurns},
      exclusions: batchExclusions
    })
  }

  return {
    datasetRoot,
    batches: batchSummaries,
    runs: {
      runA_Core: {conversations: runAConversations, turns: runATurns},
      runB_Dialogue: {conversations: runBConversations, turns: runBTurns},
      sealedHoldout: {conversations: totalHoldoutConversations, turns: totalHoldoutTurns}
    },
    exclusions,
    strippedTraitAnnotations: totalStrippedTraitAnnotations,
    splitIntegrity: {
      wholeConversationSplit: true,
      idOverlapWithHoldout,
      benchmarkLeaksExcluded: utteranceLeakToBenchmarks,
      holdoutFiveWordOverlapsFlagged: utteranceLeakToHoldout,
      benchmarkSentencesChecked: benchmarkSentences.size
    }
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const report = runBatchInventory()
  console.log(JSON.stringify(report, null, 2))
}
