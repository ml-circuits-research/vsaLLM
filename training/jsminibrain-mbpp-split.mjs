// Official MBPP Training Split Pre-Partitioner & Overlap Auditor (`training/jsminibrain-mbpp-split.mjs`).
// Strictly reads ONLY official MBPP train split (`task_id` 601..974, 374 tasks; CC BY 4.0) from
// `../external-data/mbpp/mbpp.jsonl`.
// NEVER reads `task_id` 1..10 (few-shot prompt), 11..510 (official test — SEALED), or 511..600 (upstream val).
// NEVER touches MultiPL-E.
//
// Splits BEFORE any JavaScript adaptation, decomposition, paraphrasing, or repair generation (`jsMiniBrain.md §7.1`):
//   1. Clusters tasks in 601..974 that share either the same Python function name or any 5-word sequence
//      in their problem body (after stripping fixed MBPP crowdworker framing prefixes/suffixes).
//   2. Assigns whole clusters deterministically to `jsminibrain-train` (300 tasks) and `jsminibrain-dev` (74 tasks).
//   3. Verifies 0 problem-body 5-word overlap across `train` vs `dev`, and verifies `ok` via
//      `wireVM-webmeet/tools/check-batch.py` against both `nlu-demo/benchmarks/webmeet/cases` and `jsminibrain-dev`.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
// Worktree lives at `<sopworlds>/.worktrees/vsallm-jsminibrain` (2 levels under `sopworlds`) or `<sopworlds>/vsaLLM` (1 level)
const WORKSPACE_ROOT = existsSync(resolve(ROOT, '../external-data/mbpp/mbpp.jsonl'))
  ? resolve(ROOT, '..')
  : SOPWORLDS

export const DEFAULT_MBPP_JSONL = resolve(WORKSPACE_ROOT, 'external-data/mbpp/mbpp.jsonl')
export const DEFAULT_SPLIT_JSON = resolve(ROOT, 'training/data/mbpp-train-split.json')

const sha256 = buf => createHash('sha256').update(buf).digest('hex')

export function stripMbppBoilerplate(rawText) {
  let t = String(rawText ?? '').toLowerCase().trim()
  t = t.replace(
    /^write a (?:python |javascript )?function (?:to |that )?(?:find |check |get |count |calculate |compute |remove |extract |convert |sort |return )?(?:whether |if )?(?:the )?/,
    ''
  )
  t = t.replace(
    /\s*(?:in|from|of|for) (?:a |the )?given (?:list|string|array|tuple|tuples|number|numbers|integer|integers|set|dictionary|dict|matrix)\.?$/,
    ''
  )
  return t.replace(/[^a-z0-9]+/g, ' ').replace(/\s+/g, ' ').trim()
}

export function extractFiveGrams(normText) {
  const toks = String(normText ?? '').split(/\s+/).filter(Boolean)
  const out = new Set()
  for (let i = 0; i + 5 <= toks.length; i++) {
    out.add(toks.slice(i, i + 5).join(' '))
  }
  return out
}

// Load ONLY `601 <= task_id <= 974` — skipping every other line by regex/ID check before inspecting content!
export function loadPermittedMbppTrainRows(mbppPath = DEFAULT_MBPP_JSONL) {
  assert(existsSync(mbppPath), `Missing MBPP file at ${mbppPath}`)
  const rawBytes = readFileSync(mbppPath)
  const fileSha256 = sha256(rawBytes)
  const lines = rawBytes.toString('utf8').split('\n').filter(l => l.trim())

  const permitted = []
  let sealedTestSkipped = 0
  let otherSkipped = 0
  for (const line of lines) {
    const idMatch = /"task_id"\s*:\s*(\d+)/.exec(line)
    const tid = idMatch ? Number(idMatch[1]) : -1
    if (tid >= 11 && tid <= 510) {
      sealedTestSkipped++
      continue
    }
    if (tid < 601 || tid > 974) {
      otherSkipped++
      continue
    }
    const row = JSON.parse(line)
    assert(row.task_id >= 601 && row.task_id <= 974, `Unexpected task_id ${row.task_id}`)
    permitted.push(row)
  }
  assert.equal(permitted.length, 374, `Expected 374 official MBPP train tasks (601..974), got ${permitted.length}`)
  assert.equal(sealedTestSkipped, 500, `Expected 500 sealed MBPP test tasks (11..510) skipped untouched`)
  return {
    fileSha256,
    totalFileRows: lines.length,
    sealedTestSkipped,
    otherSkipped,
    rows: permitted.sort((a, b) => a.task_id - b.task_id)
  }
}

export function buildMbppTrainDevSplit(rows, {targetDevCount = 74, seedSalt = 'jsminibrain-mbpp-v1-20261230'} = {}) {
  const byId = new Map(rows.map(r => [r.task_id, r]))
  const ids = rows.map(r => r.task_id)
  const metaById = new Map()
  for (const r of rows) {
    const bodyNorm = stripMbppBoilerplate(r.text)
    const bodyGrams = extractFiveGrams(bodyNorm)
    const fnMatch = /\bdef\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(/.exec(String(r.code ?? ''))
    const pyFnName = fnMatch ? fnMatch[1].toLowerCase() : ''
    metaById.set(r.task_id, {bodyNorm, bodyGrams, pyFnName})
  }

  // Connected-components clustering so duplicate problem bodies or identical function names never cross train/dev
  const parent = new Map(ids.map(id => [id, id]))
  const find = x => {
    let cur = x
    while (parent.get(cur) !== cur) cur = parent.get(cur)
    let p = x
    while (parent.get(p) !== cur) {
      const nxt = parent.get(p)
      parent.set(p, cur)
      p = nxt
    }
    return cur
  }
  const union = (a, b) => {
    const ra = find(a)
    const rb = find(b)
    if (ra !== rb) parent.set(Math.max(ra, rb), Math.min(ra, rb))
  }

  for (let i = 0; i < ids.length; i++) {
    const m1 = metaById.get(ids[i])
    for (let j = i + 1; j < ids.length; j++) {
      const m2 = metaById.get(ids[j])
      if (m1.pyFnName && m1.pyFnName === m2.pyFnName) {
        union(ids[i], ids[j])
        continue
      }
      let shared = false
      for (const g of m1.bodyGrams) {
        if (m2.bodyGrams.has(g)) {
          shared = true
          break
        }
      }
      if (shared) union(ids[i], ids[j])
    }
  }

  const clustersMap = new Map()
  for (const id of ids) {
    const root = find(id)
    if (!clustersMap.has(root)) clustersMap.set(root, [])
    clustersMap.get(root).push(id)
  }

  const clusters = [...clustersMap.entries()]
    .map(([clusterId, memberIds]) => ({
      clusterId,
      memberIds: memberIds.sort((a, b) => a - b),
      hashKey: sha256(`${seedSalt}:cluster:${clusterId}`)
    }))
    .sort((a, b) => (a.hashKey < b.hashKey ? -1 : a.hashKey > b.hashKey ? 1 : a.clusterId - b.clusterId))

  // Deterministic exact-sum subset selection for `targetDevCount` (74) using small clusters (<= 4 tasks) first
  const devSet = new Set()
  let devCount = 0
  for (const cl of clusters) {
    const sz = cl.memberIds.length
    if (sz <= 4 && devCount + sz <= targetDevCount) {
      for (const id of cl.memberIds) devSet.add(id)
      devCount += sz
    }
    if (devCount === targetDevCount) break
  }
  assert.equal(devCount, targetDevCount, `Expected exact dev split size ${targetDevCount}, got ${devCount}`)

  const trainIds = ids.filter(id => !devSet.has(id))
  const devIds = ids.filter(id => devSet.has(id))
  assert.equal(trainIds.length + devIds.length, 374)

  // Verify 0 problem-body 5-gram overlap and 0 Python function-name overlap between train and dev
  const devBodyGrams = new Set()
  const devFnNames = new Set()
  for (const id of devIds) {
    const m = metaById.get(id)
    for (const g of m.bodyGrams) devBodyGrams.add(g)
    if (m.pyFnName) devFnNames.add(m.pyFnName)
  }
  let bodyFiveGramOverlaps = 0
  let fnNameOverlaps = 0
  for (const id of trainIds) {
    const m = metaById.get(id)
    if (m.pyFnName && devFnNames.has(m.pyFnName)) fnNameOverlaps++
    for (const g of m.bodyGrams) {
      if (devBodyGrams.has(g)) bodyFiveGramOverlaps++
    }
  }
  assert.equal(bodyFiveGramOverlaps, 0, `Train/Dev problem-body 5-gram overlap must be 0, got ${bodyFiveGramOverlaps}`)
  assert.equal(fnNameOverlaps, 0, `Train/Dev function-name overlap must be 0, got ${fnNameOverlaps}`)

  return {
    schema: 'jsminibrain-mbpp-split-v1',
    source: 'google-research/google-research/master/mbpp/mbpp.jsonl',
    license: 'CC-BY-4.0',
    permittedUpstreamRange: [601, 974],
    sealedTestRange: [11, 510],
    multiPlEUsed: false,
    seedSalt,
    totalPermittedTasks: rows.length,
    clusterCount: clusters.length,
    trainCount: trainIds.length,
    devCount: devIds.length,
    trainDevProblemBody5GramOverlaps: bodyFiveGramOverlaps,
    trainDevFnNameOverlaps: fnNameOverlaps,
    trainIds,
    devIds,
    byId
  }
}

export function runCheckBatchVerification({trainRows, devRows, workDir = resolve(ROOT, 'runs/jsminibrain-split-check')}) {
  const batchDir = join(workDir, 'batch')
  const devCasesDir = join(workDir, 'dev-cases')
  mkdirSync(join(batchDir, 'authored'), {recursive: true})
  mkdirSync(devCasesDir, {recursive: true})

  // Write `train` prompts in batch format (removing generic crowdworker prefix so prompts are distinct JS requests)
  const formatJsPrompt = r => {
    const body = String(r.text ?? '')
      .replace(/\bWrite a python function\b/gi, 'Write a JavaScript function')
      .trim()
    return {
      id: `mbpp-train-${r.task_id}`,
      task_id: r.task_id,
      turns: [{say: body}]
    }
  }
  const formatDevCase = r => ({
    id: `mbpp-dev-${r.task_id}`,
    task_id: r.task_id,
    say: String(r.text ?? '')
      .replace(/\bWrite a python function\b/gi, 'Write a JavaScript function')
      .trim()
  })

  const trainJsonlPath = join(batchDir, 'authored/train.jsonl')
  const devJsonlPath = join(devCasesDir, 'dev.jsonl')
  writeFileSync(trainJsonlPath, trainRows.map(r => JSON.stringify(formatJsPrompt(r))).join('\n') + '\n')
  writeFileSync(devJsonlPath, devRows.map(r => JSON.stringify(formatDevCase(r))).join('\n') + '\n')
  writeFileSync(
    join(batchDir, 'README.md'),
    '# jsminibrain-train pre-split check\nSource: MBPP official train (601..974), CC BY 4.0. Zero MultiPL-E.\n'
  )
  writeFileSync(
    join(devCasesDir, 'README.md'),
    '# jsminibrain-dev held-out split\nSource: MBPP official train (601..974) held-out slice (74 tasks), CC BY 4.0.\n'
  )

  const checkBatchPy = resolve(WORKSPACE_ROOT, 'wireVM-webmeet/tools/check-batch.py')
  const webmeetCasesDir = resolve(WORKSPACE_ROOT, 'nlu-demo/benchmarks/webmeet/cases')
  assert(existsSync(checkBatchPy), `Missing check-batch.py at ${checkBatchPy}`)

  // Populate manifest.json for local temp check dirs (`--write`) WITHOUT ever writing to `nlu-demo`!
  execFileSync('python3', [checkBatchPy, batchDir, devCasesDir, '--write'], {encoding: 'utf8'})
  const vsDevOut = execFileSync('python3', [checkBatchPy, batchDir, devCasesDir], {encoding: 'utf8'}).trim()
  const vsWebmeetOut = execFileSync('python3', [checkBatchPy, batchDir, webmeetCasesDir], {encoding: 'utf8'}).trim()

  assert(vsDevOut.endsWith('ok'), `check-batch.py train vs dev failed:\n${vsDevOut}`)
  assert(vsWebmeetOut.endsWith('ok'), `check-batch.py train vs webmeet/cases failed:\n${vsWebmeetOut}`)

  return {
    checkBatchTrainVsDevStatus: 'ok',
    checkBatchTrainVsDevOutput: vsDevOut,
    checkBatchTrainVsWebmeetStatus: 'ok',
    checkBatchTrainVsWebmeetLines: vsWebmeetOut.split('\n').length
  }
}

export function ensureMbppSplitManifest({
  mbppPath = DEFAULT_MBPP_JSONL,
  outJsonPath = DEFAULT_SPLIT_JSON,
  verifyCheckBatch = true
} = {}) {
  const loaded = loadPermittedMbppTrainRows(mbppPath)
  const split = buildMbppTrainDevSplit(loaded.rows)
  const trainRows = split.trainIds.map(id => split.byId.get(id))
  const devRows = split.devIds.map(id => split.byId.get(id))

  let checkBatch = null
  if (verifyCheckBatch) {
    checkBatch = runCheckBatchVerification({trainRows, devRows})
  }

  const record = {
    schema: split.schema,
    source: split.source,
    sourceSha256: loaded.fileSha256,
    license: split.license,
    multiPlEUsed: false,
    permittedUpstreamRange: split.permittedUpstreamRange,
    sealedTestRange: split.sealedTestRange,
    sealedTestTasksUntouched: loaded.sealedTestSkipped,
    seedSalt: split.seedSalt,
    totalPermittedTasks: split.totalPermittedTasks,
    clusterCount: split.clusterCount,
    trainCount: split.trainCount,
    devCount: split.devCount,
    trainDevProblemBody5GramOverlaps: split.trainDevProblemBody5GramOverlaps,
    trainDevFnNameOverlaps: split.trainDevFnNameOverlaps,
    ...(checkBatch ? {checkBatch} : {}),
    trainIds: split.trainIds,
    devIds: split.devIds
  }

  mkdirSync(resolve(outJsonPath, '..'), {recursive: true})
  writeFileSync(outJsonPath, JSON.stringify(record, null, 2) + '\n')
  return {record, trainRows, devRows}
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const {record} = ensureMbppSplitManifest()
  console.log(
    JSON.stringify(
      {
        sourceSha256: record.sourceSha256,
        sealedTestTasksUntouched: record.sealedTestTasksUntouched,
        trainCount: record.trainCount,
        devCount: record.devCount,
        clusterCount: record.clusterCount,
        trainDevProblemBody5GramOverlaps: record.trainDevProblemBody5GramOverlaps,
        trainDevFnNameOverlaps: record.trainDevFnNameOverlaps,
        checkBatch: record.checkBatch
      },
      null,
      2
    )
  )
}
