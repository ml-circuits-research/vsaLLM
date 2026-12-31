// Isolated typed-input diagnostic. No text, synthetic inverse pairs or
// policy-generated solutions are used as inputs or supervision.
import assert from 'node:assert/strict'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {runCollection} from '../../src/execution/collections.mjs'
import {collectionSteps, solveCollection} from '../../src/models/proceduralVSA/collection-choices.mjs'
import {induceCollections, matchesCollectionOutcome} from '../induction/collections.mjs'
import {graphShapes} from '../quality/inspect-graph-diversity.mjs'
import {source, saveFit} from '../specialist-run.mjs'

const argsOf = goal => goal.object === undefined ? [goal.subject] : [goal.subject, goal.object]
const family = row => JSON.stringify([row.goal.rel, argsOf(row.goal).length])
const named = row => JSON.stringify([row.group, row.goal.rel, ...argsOf(row.goal)])
const distinct = rows => [...new Map(rows.map(row => [named(row), row])).values()]

function* permutations(indices) {
  if (!indices.length) yield []
  for (const index of indices) {
    for (const rest of permutations(indices.filter(i => i !== index))) yield [index, ...rest]
  }
}

// A role order must work on the whole task, never just on one convenient
// answer. Keep ties as alternative targets at each branch of the prefix.
function bindings(programs, examples) {
  const plans = []
  for (const p of programs) {
    for (const refs of permutations(Array.from({length:p.arity}, (_, i) => i))) {
      if (examples.every(r => matchesCollectionOutcome(runCollection(p, r.edges.map(e => [e.subject, e.object]),
        refs.map(i => argsOf(r.goal)[i])), r.answer))) plans.push({id:p.id, refs})
    }
  }
  return plans
}

function* supervise(library, row, plans, prefix = []) {
  const steps = collectionSteps(library, row.edges, row.goal)
  let step = steps.next()
  for (const index of prefix) step = steps.next(index)
  if (step.done) {
    assert(plans.length ? matchesCollectionOutcome(step.value.result,row.answer) : step.value.result === null)
    return
  }
  const {decision, candidates, alternatives, slot} = step.value
  const branches = new Map()
  function add(index, plan) {
    assert(index >= 0, 'Unavailable collection target')
    if (!branches.has(index)) branches.set(index, [])
    if (plan) branches.get(index).push(plan)
  }
  if (decision === 'relation') {
    const target = candidates.findIndex(c => c && c.indices.length === row.edges.length)
    add(target)
    branches.set(target, plans)
  } else if (!plans.length) {
    add(0)
  } else {
    for (const plan of plans) {
      const target = decision === 'method' ? plan.id : decision === 'bind' ? plan.refs[slot] : 'stop'
      add(candidates.indexOf(target), plan)
    }
  }
  yield {alternatives, targets: [...branches.keys()]}
  for (const [index, matches] of branches) yield* supervise(library, row, matches, [...prefix, index])
}

export function collectionTraining(train, maxCost = 9) {
  assert(train.every(r => r.split === 'train' && !r.partial), 'Expected complete train examples')
  const search = []
  const library = induceCollections(train, {maxCost, onSearch:r => search.push(r)})
  const plans = new Map()
  const groups = Object.groupBy(train, family)
  for (const report of search) {
    const key = JSON.stringify([report.rel, report.arity])
    const methods = library.filter(p => report.ids.includes(p.id))
    plans.set(key, bindings(methods, groups[key]))
  }
  const coverage = {maxCost, search: search.map(({ids, ...info}) => info),
    inputRelations: new Set(train.flatMap(r => r.edges.map(e => e.rel))).size,
    rows: train.length, supervised: 0, unavailable: 0, equivalentPlans: 0}
  const decisions = []
  for (const row of train) {
    const options = plans.get(family(row)) ?? []
    if (options.length) coverage.supervised++
    else coverage.unavailable++
    if (options.length > 1) coverage.equivalentPlans++
    for (const step of supervise(library, row, options)) decisions.push(step)
  }
  // The per-family association stays offline. Only the anonymous circuits
  // and learned weights are available to the predictor.
  return {decisions, library, coverage, plans}
}

function modes(train) {
  const out = {}
  for (const [name, rows] of Object.entries(Object.groupBy(distinct(train), r => r.sourceTask))) {
    const counts = new Map()
    for (const row of rows) counts.set(row.answer, (counts.get(row.answer) ?? 0) + 1)
    const highest = Math.max(...counts.values())
    const tied = [...counts.keys()].filter(x => counts.get(x) === highest).sort()
    out[name] = {answer: tied[0], tied, count: highest, total: rows.length}
  }
  return out
}

export function measureCollections(head, train, held, plans) {
  const seen = train.map(graphShapes)
  const graphs = new Set(seen.map(s => s.graph)), queries = new Set(seen.map(s => s.query))
  const modal = modes(train)
  const total = {}, byTask = {}, byStatus = {}, unique = {}, uniqueByTask = {}
  const unseenGraph = {}, unseenQuery = {}, variants = new Set()
  for (const row of held) {
    const actual = solveCollection(head, row.edges, row.goal)
    const {result, relation, id, refs, status} = actual
    const options = plans.get(family(row)) ?? []
    const task = row.sourceTask
    const aligned = options.some(p => p.id === id && p.refs.length === refs.length &&
      p.refs.every((v,i) => v === refs[i]))
    const right = matchesCollectionOutcome(result,row.answer)
    const stats = {total:1, available:+!!options.length, relation:+(relation === row.edges[0].rel),
      method:+options.some(p => p.id === id), bindings:+aligned,
      right:+right, wrong:+(result !== null && !right),
      negativeObservation:+(result === false), abstained:+status.startsWith('abstain-'),
      unanswered:+(result === null), modalRight:+(modal[task]?.answer === row.answer)}
    byStatus[status] = (byStatus[status] ?? 0) + 1
    const counters = [total, byTask[task] ??= {}]
    const key = named(row)
    if (!variants.has(key)) {
      variants.add(key)
      const {graph, query} = graphShapes(row)
      counters.push(unique, uniqueByTask[task] ??= {})
      if (!graphs.has(graph)) counters.push(unseenGraph[task] ??= {})
      if (!queries.has(query)) counters.push(unseenQuery[task] ??= {})
    }
    for (const counter of counters) {
      for (const [field, n] of Object.entries(stats)) counter[field] = (counter[field] ?? 0) + n
    }
  }
  return {input: 'isolated typed facts and explicit goal only, no reading, dialogue policy or verdict',
    modalUnit: 'one training vote per named relation set and ordered goal per task',
    modal, total, byTask, byStatus, unique, uniqueByTask, unseenGraph, unseenQuery}
}

async function main([name, ...flags]) {
  assert(flags.every(f => f === '--trial' || f.startsWith('--max-cost=')))
  const maxCost = Number(flags.find(f => f.startsWith('--max-cost='))?.split('=')[1] ?? 9)
  const {train, held, provenance} = source('proceduralVSA', 'graphs-v1')
  const {decisions, library, coverage, plans} = collectionTraining(train, maxCost)
  provenance.mode = 'collections'
  provenance.trainingCoverage = coverage
  await saveFit({name, trial:flags.includes('--trial'), decisions, library, provenance,
    evaluate:head => measureCollections(head, train, held, plans)})
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) await main(process.argv.slice(2))
