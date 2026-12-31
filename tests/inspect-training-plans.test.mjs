import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {mkdirSync, mkdtempSync, rmSync, truncateSync, writeFileSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {inspectTrainingPlans} from '../scripts/inspect-training-plans.mjs'

// Reorder both operations and relation slots relative to the current menu.
const menu = {
  ops: [null, 'tool.reason-query', 'tool.reason-render', 'tool.reason-assert'],
  slots: [[], ['rel', 'op'], [], ['subject', 'rel']],
  public: [{id: 'rel.is_a'}, {id: 'rel.connected_to'}, {id: 'rel.has_prop'}]
}
const stop = [0, -1, -1]
const query = [1, 1, 0]
const render = [2, -1, -1]
const link = [3, 0, 1]
const kind = [3, 1, 0]
const propertyQuery = [1, 2, 1]

function fixture(t) {
  const pack = mkdtempSync(join(tmpdir(), 'packed-plans-'))
  t.after(() => rmSync(pack, {recursive: true, force: true}))
  writeFileSync(join(pack, 'menu.json'), JSON.stringify({menu}))
  return pack
}

function writeShard(pack, id, episodes) {
  const shard = 'shard-' + id
  const rows = episodes.flatMap((steps, ep) =>
    steps.map((step, i) => [ep, 31 + 3 * i, ...step])
  ).reverse()
  const data = rows.flat()
  const offset = 32
  const bytes = Buffer.alloc(offset + data.length * 4)
  bytes.write('unrelated data')
  data.forEach((value, i) => bytes.writeInt32LE(value, offset + 4 * i))
  writeFileSync(join(pack, shard + '.bin'), bytes)
  writeFileSync(join(pack, shard + '.meta.json'), JSON.stringify({
    shard, episodes: episodes.length, decisions: rows.length, decisionStride: 5, arity: 2,
    sections: {decisions: {dtype: 'int32', offset, length: data.length, byteLength: data.length * 4}}
  }))
}

test('CLI sorts positions within each shard-local episode and distinguishes exact graph plans', t => {
  const pack = fixture(t)
  writeShard(pack, '00', [[link, stop], [link, link, stop], [query, render, stop], [query, stop]])
  writeShard(pack, '01', [
    [link, link, query, render, stop], [link, query, stop],
    [link, kind, query, stop], [query, link, stop], [stop]
  ])
  mkdirSync(join(pack, 'holdout'))
  writeShard(join(pack, 'holdout'), '00', [[link, query, stop]])
  const raw = execFileSync(process.execPath, [
    join(import.meta.dirname, '../scripts/inspect-training-plans.mjs'), '--pack', pack
  ], {encoding: 'utf8'})
  assert.doesNotMatch(raw, /unrelated data/)
  const {totals, graph, operations, exactPlans} = JSON.parse(raw)
  assert.equal(totals.episodes, 9)
  assert.equal(totals.decisions, 26)
  assert.equal(totals.stopOnlyEpisodes, 1)
  assert.equal(totals.renderEpisodes, 2)
  assert.equal(operations.STOP, 9)
  assert.equal(graph.episodes, 8)
  assert.equal(graph.assertCalls, 8)
  assert.equal(graph.queryCalls, 6)
  assert.deepEqual(graph.assertStopByLength, {1: 1, 2: 1})
  assert.equal(graph.episodesWithAssertBeforeQuery, 3)
  assert.equal(graph.assertThenQueryEpisodes, 2)
  assert.deepEqual(graph.assertQueryRenderStopByLength, {2: 1})
  assert.deepEqual(graph.assertQueryStopByLength, {1: 1})
  assert.equal(graph.queryRenderStopEpisodes, 1)
  assert.equal(graph.queryStopEpisodes, 1)
  assert.equal(exactPlans['tool.reason-query(rel.connected_to) > tool.reason-assert(rel.connected_to) > STOP'], 1)
})

test('mixed assertions count by query relation, with STOP excluded at the eight-call boundary', t => {
  const pack = fixture(t)
  writeShard(pack, '00', [
    [link, ...Array(4).fill(kind), propertyQuery, render, stop],
    [...Array(6).fill(kind), propertyQuery, render, stop],
    [...Array(7).fill(kind), propertyQuery, render, stop]
  ])
  const result = inspectTrainingPlans(pack)
  assert.equal(result.totals.overLimitEpisodes, 1)
  assert.deepEqual(result.episodesByCallCount, {7: 1, 8: 1, 9: 1})
  assert.equal(result.graph.episodesWithAssertBeforeQuery, 0)
  assert.equal(result.assertThenQuery.multipleAsserts, 3)
  assert.equal(result.assertThenQuery.atLeastFive, 3)
  assert.deepEqual(result.assertThenQuery.atLeastFiveByQueryRelation, {'rel.has_prop': 3})
  assert.deepEqual(result.assertThenQuery.byQueryRelation, {'rel.has_prop': {5: 1, 6: 1, 7: 1}})
})

test('broken episodes remain in input counts and cannot contribute to plan coverage', t => {
  const pack = fixture(t)
  writeShard(pack, '00', [[], [link, query], [stop, link, stop], [[8, 1, 1], stop], [[1, 42, 0], stop]])
  const result = inspectTrainingPlans(pack)
  assert.equal(result.totals.brokenEpisodes, 5)
  assert.equal(result.totals.decisions, 9)
  assert.deepEqual(result.brokenByReason, {
    empty: 1, missingFinalStop: 1, earlyStop: 1, unknownOperation: 1, unresolvedRelation: 1
  })
  assert.equal(result.graph.episodes, 0)
  assert.deepEqual(result.exactPlans, {})
  truncateSync(join(pack, 'shard-00.bin'), 40)
  assert.throws(() => inspectTrainingPlans(pack), /truncated decisions/)
})
