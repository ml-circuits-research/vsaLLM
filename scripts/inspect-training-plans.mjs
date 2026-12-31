#!/usr/bin/env node
// Usage: node scripts/inspect-training-plans.mjs --pack runs/pack-r6c
// Audit Decision targets only. Each (shard, episode) is one supervised message
// part. There is no message/conversation identity in the selected section.
// Positions are feature offsets, so gaps are normal. STOP is a decision, never a call.
import {closeSync, openSync, readFileSync, readSync, readdirSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {parseArgs} from 'node:util'

const ASSERT = 'tool.reason-assert'
const QUERY = 'tool.reason-query'
const RENDER = 'tool.reason-render'
const GRAPH = 'rel.connected_to'
const STOP = 'STOP'

const increment = (counts, key) => { counts[key] = (counts[key] ?? 0) + 1 }
const readJson = path => JSON.parse(readFileSync(path, 'utf8'))

function readEpisodes(pack, shard, menu) {
  const meta = readJson(join(pack, shard + '.meta.json'))
  const {episodes, decisions, decisionStride: stride} = meta
  const section = meta.sections?.decisions
  if (![episodes, decisions, stride, section?.offset].every(n => Number.isSafeInteger(n) && n >= 0) ||
      stride !== 3 + meta.arity || menu.slots.some(slots => slots.length > meta.arity) ||
      section.dtype !== 'int32' || section.length !== decisions * stride || section.byteLength !== 4 * section.length) {
    throw Error(`${shard}: invalid decisions layout`)
  }

  const bytes = Buffer.alloc(section.byteLength)
  const fd = openSync(join(pack, shard + '.bin'), 'r')
  try {
    for (let done = 0; done < bytes.length;) {
      const n = readSync(fd, bytes, done, bytes.length - done, section.offset + done)
      if (!n) throw Error(`${shard}: truncated decisions section`)
      done += n
    }
  } finally {
    closeSync(fd)
  }

  const grouped = Array.from({length: episodes}, () => [])
  const field = i => bytes.readInt32LE(i * 4)
  for (let base = 0; base < section.length; base += stride) {
    const episode = field(base)
    if (!grouped[episode]) throw Error(`${shard}: invalid episode index ${episode}`)
    const position = field(base + 1)
    const index = field(base + 2)
    const op = index === 0 ? STOP : menu.ops[index]
    const slot = menu.slots[index]?.indexOf('rel')
    const rel = slot >= 0 ? menu.public[field(base + 3 + slot)]?.id : null
    grouped[episode].push({position, op, rel})
  }
  return grouped
}

function brokenReason(rows) {
  if (!rows.length) return 'empty'
  if (rows.some((r, i) => r.position < 0 || r.position === rows[i - 1]?.position)) return 'invalidPosition'
  if (rows.some(r => !r.op)) return 'unknownOperation'
  if (rows.some(r => r.rel !== null && !r.rel?.startsWith('rel.'))) return 'unresolvedRelation'
  if (rows.at(-1).op !== STOP) return 'missingFinalStop'
  if (rows.findIndex(r => r.op === STOP) !== rows.length - 1) return 'earlyStop'
}

function recordEpisode(report, rows) {
  const {totals, graph, assertThenQuery} = report
  totals.episodes++
  totals.decisions += rows.length
  rows.sort((a, b) => a.position - b.position)
  const problem = brokenReason(rows)
  if (problem) {
    totals.brokenEpisodes++
    increment(report.brokenByReason, problem)
    return
  }

  const calls = rows.slice(0, -1)
  const plan = rows.map(r => r.rel ? `${r.op}(${r.rel})` : r.op).join(' > ')
  increment(report.exactPlans, plan)
  for (const {op} of rows) increment(report.operations, op)
  totals.calls += calls.length
  increment(report.episodesByCallCount, calls.length)
  if (!calls.length) totals.stopOnlyEpisodes++
  if (calls.some(r => r.op === RENDER)) totals.renderEpisodes++
  if (calls.length > report.config.maxCallsPerPart) {
    totals.overLimitEpisodes++
    increment(report.overLimitPlans, plan)
  }

  // Count even mixed or interleaved graph plans separately from the exact forms below.
  if (calls.some(r => r.rel === GRAPH)) {
    graph.episodes++
    let asserted = 0
    let queriedAfterAssert = false
    for (const {op, rel} of calls) {
      if (rel !== GRAPH) continue
      if (op === ASSERT) asserted++
      if (op === QUERY) {
        graph.queryCalls++
        if (asserted) queriedAfterAssert = true
      }
    }
    graph.assertCalls += asserted
    if (queriedAfterAssert) graph.episodesWithAssertBeforeQuery++
    if (asserted === calls.length) increment(graph.assertStopByLength, asserted)
  }

  // Exact shape: zero or more asserts, one query, optional render, STOP.
  // Mixed assertion relations are grouped by the queried relation.
  const rendered = calls.at(-1)?.op === RENDER
  const count = calls.length - (rendered ? 2 : 1)
  const query = calls[count]
  if (query?.op !== QUERY) return
  const prefix = calls.slice(0, count)
  if (!prefix.every(r => r.op === ASSERT)) return
  if (count === 0) {
    const key = rendered ? 'queryRenderStopEpisodes' : 'queryStopEpisodes'
    totals[key]++
    if (query.rel === GRAPH) graph[key]++
    return
  }
  assertThenQuery.episodes++
  increment(assertThenQuery.byAssertCount, count)
  increment(assertThenQuery.byQueryRelation[query.rel] ??= {}, count)
  if (count >= 2) assertThenQuery.multipleAsserts++
  if (count >= 5) {
    assertThenQuery.atLeastFive++
    increment(assertThenQuery.atLeastFiveByQueryRelation, query.rel)
  }
  if (query.rel === GRAPH && prefix.every(r => r.rel === GRAPH)) {
    graph.assertThenQueryEpisodes++
    increment(rendered ? graph.assertQueryRenderStopByLength : graph.assertQueryStopByLength, count)
  }
}

export function inspectTrainingPlans(pack, maxCallsPerPart = 8) {
  const {menu} = readJson(join(pack, 'menu.json'))
  if (menu.ops[0] !== null || menu.ops.length !== menu.slots.length || !Array.isArray(menu.public) ||
      menu.ops.some((op, i) => (op === ASSERT || op === QUERY) && !menu.slots[i].includes('rel'))) {
    throw Error('Invalid decision menu')
  }
  // Limit discovery to top-level training shards. Never descend into holdout or prefs.
  const shards = readdirSync(pack).filter(s => /^shard-\d+\.meta\.json$/.test(s))
    .map(s => s.slice(0, -'.meta.json'.length)).sort()
  if (!shards.length) throw Error('No training shards found')
  const report = {
    config: {
      pack, shards, dataset: menu.dataset, maxCallsPerPart, modelRan: false,
      unit: 'packed episode (one supervised message part), sorted by feature position',
      coverage: 'complete episodes only, excluding broken sequences. Call counts exclude STOP.'
    },
    totals: {
      episodes: 0, decisions: 0, brokenEpisodes: 0, calls: 0, overLimitEpisodes: 0,
      stopOnlyEpisodes: 0, renderEpisodes: 0, queryStopEpisodes: 0, queryRenderStopEpisodes: 0
    },
    graph: {
      relation: GRAPH, episodes: 0, assertCalls: 0, queryCalls: 0, episodesWithAssertBeforeQuery: 0,
      queryStopEpisodes: 0, queryRenderStopEpisodes: 0, assertStopByLength: {}, assertThenQueryEpisodes: 0,
      assertQueryStopByLength: {}, assertQueryRenderStopByLength: {}
    },
    assertThenQuery: {
      episodes: 0, multipleAsserts: 0, atLeastFive: 0,
      byAssertCount: {}, byQueryRelation: {}, atLeastFiveByQueryRelation: {}
    },
    brokenByReason: {}, operations: {}, episodesByCallCount: {}, overLimitPlans: {}, exactPlans: {}
  }
  for (const shard of shards) {
    for (const rows of readEpisodes(pack, shard, menu)) recordEpisode(report, rows)
  }
  return report
}

if (process.argv[1] && resolve(process.argv[1]) === import.meta.filename) {
  const {values} = parseArgs({options: {pack: {type: 'string'}, 'max-calls': {type: 'string'}}})
  const limit = Number(values['max-calls'] ?? 8)
  if (!values.pack || !Number.isSafeInteger(limit) || limit < 0) {
    throw Error('Usage: node scripts/inspect-training-plans.mjs --pack DIR [--max-calls 8]')
  }
  console.log(JSON.stringify(inspectTrainingPlans(values.pack, limit), null, 2))
}
