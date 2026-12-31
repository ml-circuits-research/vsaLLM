#!/usr/bin/env node
// Offline migration diagnostic. No policy, no natural-language solver, no JavaScript export.
// Provide the checked-out exp/jsminibrain source as the first argument.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {pathToFileURL} from 'node:url'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'

const source = process.argv[2]
assert(source, 'Usage: node scripts/inspect-program-transfer.mjs PATH_TO_ARCHIVED_WORKTREE')
const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const batch = resolve(SOPWORLDS_ROOT, 'sop-llm-dataset/datasets/common/simulation/batches/jsminibrain-v2')
const manifest = JSON.parse(readFileSync(resolve(batch, 'manifest.json')))
const file = 'authored/train.jsonl.gz'
const gzip = readFileSync(resolve(batch, file))
assert.equal(sha(gzip), manifest.files[file].sha256)
const rows = gunzipSync(gzip).toString().trim().split('\n').map(line => JSON.parse(line))
assert.equal(rows.length, manifest.files[file].rows)
const builds = rows.filter(row => row.episodeKind === 'construction')
const distinct = project => new Set(builds.map(row => JSON.stringify(project(row)))).size
const calls = row => row.supervisedCalls
const operations = row => calls(row).filter(c => c.type === 'tool.js-node-add').map(c => c.args.op)
const byKind = Object.fromEntries(Object.entries(Object.groupBy(rows, row => row.episodeKind))
  .map(([kind, group]) => [kind, group.length]))
const transfer = {
  batch: manifest.batch, sha256: sha(gzip), rows: rows.length, byKind,
  construction: {
    uniquePrompts: distinct(row => row.prompt), uniqueCallLists: distinct(calls),
    distinctOrderedNodeOperations: distinct(operations),
    withExamples: builds.filter(row => row.visibleExamples?.length).length,
    withSetup: builds.filter(row => row.setupCalls?.length).length,
    moreThanEightCalls: builds.filter(row => calls(row).length > 8).length
  }
}

// A fixed operator-level fixture. Assemble once, serialize once, then change
// both the cardinality and values without editing or compiling the program.
const moduleUrl = name => pathToFileURL(resolve(source, 'src/jsminibrain', name + '.mjs'))
const {createEmptyProgramGraph, applyProgramEdit, serializeProgramToSop, parseProgramFromSop, JS_OPS} =
  await import(moduleUrl('ir'))
const {previewProgramOnInput} = await import(moduleUrl('preview'))
let graph = createEmptyProgramGraph()
let edits = 0
function emit(type, args) {
  const edit = applyProgramEdit(graph, {type: 'tool.js-' + type, args})
  assert(edit.ok, edit.reason)
  graph = edit.prog
  edits++
  return edit.createdId
}
const fn = kind => emit('fn-def', {kind: 'fnkind.' + kind, returnType: 'type.num'})
const param = (fn, type) => emit('param-add', {fn, ptype: 'type.' + type, hint: 'arg.none'})
const node = (fn, op, a, b = 'arg.none', c = 'arg.none') => emit('node-add', {fn, op: 'op.' + op, a, b, c})
const main = fn('entry')
const inputs = param(main, 'list')
const limit = param(main, 'num')
const helper = fn('helper')
const item = param(helper, 'num')
const above = node(helper, 'cmp_gt', item, limit)
const difference = node(helper, 'arith_sub', item, limit)
const excess = node(helper, 'branch_if', above, difference, 'const.0')
node(helper, 'return', excess)
const total = node(main, 'agg_sum', inputs, helper)
node(main, 'return', total)
const sop = serializeProgramToSop(graph)
const parsed = parseProgramFromSop(sop)
const runs = [
  [[], 10], [[8, 12, 15], 10], [[8, 12, 15], 12],
  [[8, 12, 15, 12], 10], [Array(1000).fill(13), 10], [[2, -1, -2], -1]
].map(([list, threshold]) => {
  const expected = list.reduce((sum, x) => sum + Math.max(x - threshold, 0), 0)
  const result = previewProgramOnInput(parsed, [list, threshold])
  assert.equal(result.status, 'ok')
  assert.equal(result.output, expected)
  return {length: list.length, threshold, output: result.output, steps: result.stepsUsed}
})
console.log(JSON.stringify({
  transfer,
  diagnostic: {origin: 'authored executor fixture', modelRan: false, edits, programHash: sha(sop),
    operatorCount: JS_OPS.length, runs}
}, null, 2))
