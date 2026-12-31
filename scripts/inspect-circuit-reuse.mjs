// Train-only calibration. Reads reference graphs, never infers from a user request.
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'
import {inspectGraph, discover, reconstruct} from './circuit-fragments.mjs'

const source = process.argv[2]
assert(source, 'Usage: node scripts/inspect-circuit-reuse.mjs PATH_TO_ARCHIVED_WORKTREE')
const git = (...args) => execFileSync('git', ['-C', source, ...args], {encoding: 'utf8'}).trim()
const revision = git('rev-parse', 'HEAD')
assert(revision.startsWith('a189800') && !git('status', '--porcelain', '--', 'src'))
const load = name => import(pathToFileURL(resolve(source, 'src/jsminibrain', name + '.mjs')))
const ir = await load('ir')
const {extractCodeAndLiteralSpans} = await load('reading')
const {previewProgramOnInput, deepEqualValues} = await load('preview')
const batch = resolve(SOPWORLDS_ROOT, 'sop-llm-dataset/datasets/common/simulation/batches/jsminibrain-v2')
const manifest = JSON.parse(readFileSync(resolve(batch, 'manifest.json')))
const file = 'authored/train.jsonl.gz'
const bytes = readFileSync(resolve(batch, file))
const sha256 = createHash('sha256').update(bytes).digest('hex')
assert.equal(sha256, manifest.files[file].sha256)
const rows = gunzipSync(bytes).toString().trim().split('\n').map(line => JSON.parse(line))
assert.equal(rows.length, manifest.files[file].rows)
const originals = rows.filter(r => r.episodeKind === 'construction' && /^(?:mbpp|apps)-\d+$/.test(r.id))
assert.equal(new Set(originals.map(r => r.id)).size, originals.length)

function restore(row) {
  assert.equal(row.split, 'jsminibrain-train')
  assert.equal(row.setupCalls.length, 0)
  assert(row.visibleExamples.length)
  // The archived compiler sometimes refers to an indexed data literal.
  // Recover those IDs only. No prompt or example flows to the fragment miner.
  let graph = ir.createEmptyProgramGraph()
  if (row.supervisedCalls.some(c => c.type === 'tool.js-literal-add')) {
    graph = ir.registerReadingLiterals(graph, {codeSpans: extractCodeAndLiteralSpans(row.prompt)})
  }
  for (const call of row.supervisedCalls) {
    if (call.type === 'tool.js-run-checks' || call.type === 'tool.js-submit') continue
    const edit = ir.applyProgramEdit(graph, call)
    assert(edit.ok, row.id + ' ' + edit.reason)
    graph = edit.prog
  }
  return graph
}

function replay(graph, row) {
  const observed = []
  for (const ex of row.visibleExamples) {
    const r = previewProgramOnInput(graph, ex.inputs)
    if (r.status !== 'ok') return {failure: r.status}
    if (!deepEqualValues(r.output, ex.output)) return {failure: 'wrongOutput'}
    for (const frame of r.callFrames) {
      observed.push(new Set(Object.keys(frame.nodeValues)))
    }
  }
  return {observed}
}

function collect(dataset) {
  const programs = []
  const failures = []
  let examples = 0
  for (const row of originals.filter(r => r.dataset === dataset)) {
    const graph = restore(row)
    const {observed, failure} = replay(graph, row)
    if (failure) {
      failures.push({id: row.id, failure})
      continue
    }
    const stats = inspectGraph(graph, ir.JS_CONST_BY_ID)
    programs.push({...stats, row, graph, observed})
    examples += row.visibleExamples.length
  }
  const sum = field => programs.reduce((n, p) => n + p[field], 0)
  const shapes = new Set(programs.map(p => p.shape))
  return {programs, shapes, summary: {dataset, programs: programs.length, failures, examples,
    shapes: shapes.size, nonReturnNodes: sum('nodes'), constantOnlyNodes: sum('staticNodes'),
    eligibleNodes: sum('eligibleNodes')}}
}

const discovery = collect('apps-intro')
const library = discover(discovery.programs)
const probe = collect('mbpp')
assert.equal(discovery.summary.programs + discovery.summary.failures.length +
  probe.summary.programs + probe.summary.failures.length, originals.length)
const novel = probe.programs.filter(p => !discovery.shapes.has(p.shape))
const wasExecuted = (p, match) => p.observed.some(frame => match.ids.every(id => frame.has(id)))
const witnessed = discover(discovery.programs.map(p => ({
  shape: p.shape, fragments: p.fragments.filter(f => wasExecuted(p, f))
})))
// Sensitivity control: an archived compiler inserts branches and logic for
// overloaded operators and loop control. Exclude those families from the library.
// This also removes genuine conditionals, and does not identify all scaffolding.
const straight = new Map([...witnessed].filter(([, {definition}]) =>
  definition.code.every(([op]) => op !== 'op.branch_if' && !op.startsWith('op.logic_'))))

function measure(dictionary) {
  const seen = new Map()
  const matches = []
  const bySize = {}
  let eligible = 0
  for (const p of novel) {
    eligible += p.eligibleNodes
    const attempt = reconstruct(p.graph, p.fragments, dictionary)
    if (!attempt.matches.length) continue
    const replayed = replay(attempt.expanded, p.row)
    assert(!replayed.failure, p.row.id)
    assert.deepEqual(replayed.observed, p.observed)
    const observed = attempt.matches.filter(m => wasExecuted(p, m))
    for (const m of observed) {
      seen.set(m.key, (seen.get(m.key) ?? 0) + 1)
      bySize[m.ids.length] = (bySize[m.ids.length] ?? 0) + 1
    }
    matches.push({id: p.row.id, structural: attempt.matches.length, observed: observed.length,
      observedNodes: observed.reduce((n, m) => n + m.ids.length, 0)})
  }
  return {
    librarySize: dictionary.size, novelPrograms: novel.length, eligible, structuralMatches: matches.length,
    programsWithObservedMatch: matches.filter(m => m.observed).length,
    programsWithMultipleObservedMatches: matches.filter(m => m.observed > 1).length,
    distinctObservedFragments: seen.size, observedOccurrencesByNodeCount: bySize,
    observedNodes: matches.reduce((n, m) => n + m.observedNodes, 0),
    observedDefinitions: [...seen].map(([k, count]) => ({count, ...dictionary.get(k).definition})),
    matches
  }
}
console.log(JSON.stringify({
  purpose: 'train-only structural discovery with visible reference solutions',
  modelRan: false, revision, batch: manifest.batch, sha256,
  discovery: discovery.summary, probe: probe.summary,
  structural: measure(library), witnessed: measure(witnessed), withoutBranchOrLogic: measure(straight)
}, null, 2))
