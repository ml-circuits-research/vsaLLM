#!/usr/bin/env node
// Full development benchmark. Only the scorer receives case metadata.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, readFileSync, realpathSync, writeFileSync} from 'node:fs'
import {basename, dirname, join, resolve, sep} from 'node:path'
import {pathToFileURL} from 'node:url'
import {parseArgs} from 'node:util'
import {REPO_ROOT, SOPWORLDS_ROOT} from './workspace-root.mjs'
import {bySegment} from './reading-units.mjs'

const suite = join(SOPWORLDS_ROOT, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev')
const scorer = join(suite, 'score-vsallm-dev.mjs')
const {assertNoBannedDatasets, evaluatePredictions} = await import(pathToFileURL(scorer))
const hash = bytes => createHash('sha256').update(bytes).digest('hex')

async function rollout({id, turns}, createSession) {
  const steps = []
  const started = performance.now()
  let stage = 'createSession'
  let sessionMs = null
  let turnMs = null
  try {
    const session = await createSession()
    sessionMs = performance.now() - started
    if (typeof session?.turn !== 'function') throw new TypeError()
    for (const text of turns) {
      stage = 'turn'
      const t = performance.now()
      let result
      try {
        result = await session.turn(text)
      } finally {
        turnMs = performance.now() - t
      }
      stage = 'invalidResult'
      if (typeof result?.reply !== 'string' || !result.trace || typeof result.trace !== 'object') {
        throw new TypeError()
      }
      // Freeze the trace for this decision before the session advances.
      steps.push({reply: result.reply, trace: JSON.parse(JSON.stringify(result.trace)), ms: turnMs})
    }
    return {id, reply: steps.at(-1).reply, ms: turnMs, sessionMs, steps,
      convTotalMs: steps.reduce((sum, step) => sum + step.ms, 0)}
  } catch (error) {
    // A failed session has no final answer. Never score an earlier reply as one.
    const failedTurn = stage === 'createSession' ? null : steps.length + 1
    return {id, reply: '', ms: null, sessionMs, steps, convTotalMs: null,
      firstErrorStage: stage, firstErrorTurn: failedTurn, elapsedMsUntilFailure: performance.now() - started,
      error: error instanceof Error ? error.name : 'RuntimeError'}
  }
}

export async function evaluateDialogue({cases, createSession}) {
  assert.equal(typeof createSession, 'function')
  assert.equal(new Set(cases.map(c => c.id)).size, cases.length, 'Duplicate case ID')
  const predictions = []
  let scheduledTurns = 0
  for (const c of cases) {
    assert(Array.isArray(c.turns) && c.turns.length && c.turns.every(t => typeof t === 'string'))
    scheduledTurns += c.turns.length
    predictions.push(await rollout(c, createSession))
  }
  const scores = evaluatePredictions(cases, predictions)
  assert.equal(scores.overall.total, cases.length)
  return {...scores, predictions, scheduledTurns,
    completedTurns: predictions.reduce((count, p) => count + p.steps.length, 0),
    failedSessions: predictions.filter(p => p.firstErrorStage).length}
}

async function main() {
  const path = {type: 'string'}
  const {values} = parseArgs({options: {runtime: path, syntax:path, 'procedure-run':path, run: path, out: path,
    'by-segment':{type:'boolean'},'without-links': {type:'boolean'}, 'without-deduction': {type:'boolean'}}})
  assert(values.runtime && values.run && values.out, 'Require --runtime PATH --run PATH --out runs/FILE.json')
  const runtime = realpathSync(join(REPO_ROOT,'scripts/circuit-runtime.mjs'))
  assert.equal(realpathSync(values.runtime),runtime,'Only the clean local runtime is permitted')
  const run = realpathSync(values.run)
  const out = join(realpathSync(dirname(values.out)), basename(values.out))
  assert(out.startsWith(realpathSync(join(REPO_ROOT, 'runs')) + sep), 'Output must be under runs/')
  assert(!existsSync(out), 'Output already exists')
  const manifest = JSON.parse(readFileSync(join(suite, 'manifest.json'), 'utf8'))
  const casesPath = join(suite, 'conversations.jsonl')
  const data = readFileSync(casesPath)
  const casesSha256 = hash(data)
  const scorerSha256 = hash(readFileSync(scorer))
  assert.equal(casesSha256, manifest.files['conversations.jsonl'].sha256)
  assert.equal(scorerSha256, manifest.scripts['score-vsallm-dev.mjs'].sha256)
  const cases = data.toString('utf8').trim().split('\n').map(line => JSON.parse(line))
  assert.equal(cases.length, 605)
  assertNoBannedDatasets(cases, casesPath)

  const started = performance.now()
  const {loadRuntime} = await import('./circuit-runtime.mjs')
  const procedureRun = values['procedure-run'] && realpathSync(values['procedure-run'])
  const enableLinks = !values['without-links']
  const enableDeduction = !values['without-deduction']
  const syntax = values.syntax ?? 'full'
  const loaded = await loadRuntime({syntax,root: REPO_ROOT, run, enableDeduction,enableLinks,procedureRun})
  const loadMs = performance.now() - started
  const segmented=!!values['by-segment']
  const createSession=segmented?async()=>bySegment(await loaded.createSession()):loaded.createSession.bind(loaded)
  const result = await evaluateDialogue({cases,createSession})
  const report = {benchmark: 'vsallm-dev', casesSha256, scorerSha256,
    syntax,segmented,evaluatorSha256:hash(readFileSync(new URL(import.meta.url))),
    ...(segmented && {adapterSha256:hash(readFileSync(new URL('./reading-units.mjs',import.meta.url)))}),
    enableDeduction, enableLinks, procedureRun, runtime, runtimeSha256: hash(readFileSync(runtime)), run, loadMs, ...result}
  writeFileSync(out, JSON.stringify(report) + '\n', {flag: 'wx'})
  console.log(JSON.stringify({out, overall: result.overall, byKind: result.byKind,
    failedSessions: result.failedSessions, scheduledTurns: result.scheduledTurns, completedTurns: result.completedTurns}))
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) await main()
