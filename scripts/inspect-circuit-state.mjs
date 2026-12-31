#!/usr/bin/env node
// Offline aggregates only. No cases, expected answers, scorer or policies.
// node scripts/inspect-circuit-state.mjs R30=runs/r30-eval-1.json R31=runs/r31-eval-1.json
// For an archived result, supply R31=path/to/vsallm-r31.json#state instead.
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {basename, dirname, join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gunzipSync} from 'node:zlib'

const sha = b => createHash('sha256').update(b).digest('hex')
const check = (ok, message) => { if (!ok) throw new Error(message) }
const count = (counts, field, n=1) => { counts[field] = (counts[field] ?? 0) + n }
const actionNames = new Set(['assert','update','solve','solveHistory','solveRelation','query','lookup','recall','stop'])
const responseNames = new Set(['yes','no','unknown','answer','decline','stop'])
const solverStatuses = new Set(['invalid-goal','no-collection','abstain-relation','no-method','abstain-method',
  'wrong-arity','abstain-bind','duplicate-role','invalid-execution','abstain-finish','returned'])
const keys = [
  'sessions','failedSessions','turns','severalSelections','severalActions','visibleReplies',
  'writeTurns','writeTurnsWithReply','sessionsWithWrites','finalTurnWrites','factWrites','versions',
  'updateTurns','proposals','rejections','acceptedEmpty','sessionsWithVersions','replacements',
  'sessionsWithReplacements','activeAtEnd','versionsCited','versionsNeverCited','recallSpans',
  'activeOffers','supersededOffers','activeCitations','supersededCitations','partialSupersededCitations',
  'untrackedCitations','supportMismatches','collectionRequests','collectionCalls','collectionSessions',
  'collectionDecisions','collectionLearnedCalls','collectionLearnedSessions','collectionReturned',
  'collectionAnswers'
]

function counters() {
  return {...Object.fromEntries(keys.map(k => [k,0])),
    operations:{},visibleByAction:{},answersByAction:{},responses:{},collectionByArityAndStatus:{}}
}

// A previous pointer is a zero-based index in the append-only value store.
// Facts have their own index space. Rejected proposals do not change either.
function commit(state, trace, stats) {
  const {turn,update,appended} = trace
  const before = state.facts + state.versions.length
  if (appended) {
    const [first,end] = appended
    check(first === state.facts && Number.isSafeInteger(end) && first < end, 'Broken fact range')
    state.facts = end
    stats.factWrites += end - first
  }
  if (update) {
    stats.updateTurns++
    const {commit:c,proposals} = update
    const values = state.versions
    stats.proposals += proposals.length
    check(c.before === values.length && typeof c.accepted === 'boolean', 'Invalid version cursor')
    if (!c.accepted) stats.rejections++
    else {
      if (!proposals.length) stats.acceptedEmpty++
      for (const {first,last,service,slot,previous} of proposals) {
        check(Number.isSafeInteger(first) && first >= 0 && Number.isSafeInteger(last) && last >= first,
          'Invalid stored span')
        const prior = values.findIndex(v => v.active && v.service === service && v.slot === slot)
        check(previous === (prior < 0 ? null : prior), 'Invalid replacement link')
        if (prior >= 0) {
          check(values[prior].turn < turn, 'Same-turn replacement')
          values[prior].active = false
          stats.replacements++
        }
        values.push({turn,first,last,service,slot,previous,active:true,cited:false})
        stats.versions++
      }
    }
    check(c.after === values.length, 'Invalid commit length')
  }
  const written = state.facts + state.versions.length - before
  if (written) stats.writeTurns++
  return written
}

// Join only by the chosen span in its historical turn. Identical strings in
// other turns cannot establish a link. Active means active *when cited*.
function recall(state, trace, stats) {
  if (!trace.recall) return
  const {decisions,recall:r,response} = trace
  const from = decisions.find(d => d.slot === 'start')?.selected
  const to = decisions.find(d => d.slot === 'end')?.selected
  check(from && to && from.turn === to.turn && from.turn === r.turn && r.turn < trace.turn &&
    from.index >= 0 && to.index >= from.index, 'Invalid recall interval')
  const versions = state.versions
  const index = versions.findIndex(v => v.turn === r.turn && v.first === from.index && v.last === to.index)
  const v = versions[index]
  const cited = response === 'answer'
  stats.recallSpans++
  if ((r.versions != null && r.versions !== versions.length) ||
      (v ? r.support?.version !== index + 1 || r.support.active !== v.active ||
        r.support.slot !== v.slot || r.support.service !== v.service || r.support.previous !== v.previous :
        r.support != null)) stats.supportMismatches++
  if (v) {
    stats[v.active ? 'activeOffers' : 'supersededOffers']++
    if (cited) {
      v.cited = true
      stats[v.active ? 'activeCitations' : 'supersededCitations']++
    }
  } else if (cited) {
    stats.untrackedCitations++
    if (versions.some(old => !old.active && old.turn === r.turn && old.first <= to.index && from.index <= old.last)) {
      stats.partialSupersededCitations++
    }
  }
}

function collection(trace, stats) {
  if (trace.goal?.scope !== 'solveRelation') return
  stats.collectionRequests++
  const goal = trace.goal.relation
  const arity = goal?.subject == null ? 'unbound' : goal.object === undefined ? 'unary' : 'binary'
  const solver = trace.solution
  const status = !solver ? 'not-called' : solverStatuses.has(solver.status) ? solver.status : 'other'
  count(stats.collectionByArityAndStatus,arity + '/' + status)
  if (!solver) return
  check(solver.origin === 'proceduralVSA' && Array.isArray(solver.trace), 'Missing collection provenance')
  stats.collectionCalls++
  const decisions = solver.trace.filter(d => d.origin === 'proceduralVSA')
  stats.collectionDecisions += decisions.length
  if (decisions.length) stats.collectionLearnedCalls++
  if (status === 'returned') {
    stats.collectionReturned++
    if (trace.response === 'answer') stats.collectionAnswers++
  }
}

function session(prediction) {
  const state = {facts:0,versions:[]}, stats = counters()
  stats.sessions = 1
  stats.failedSessions = +!!prediction.firstErrorStage
  stats.turns = prediction.steps.length
  let finalAction = null
  for (const [i,{trace}] of prediction.steps.entries()) {
    check(trace.turn === i, 'Out-of-order steps')
    const choices = trace.decisions.filter(d => d.slot === 'action').map(d => d.selected)
    check(choices.length && choices.every(a => actionNames.has(a)) && responseNames.has(trace.response),
      'Unknown action or response code')
    finalAction = trace.finalAction ?? choices.at(-1)
    check(finalAction === choices.at(-1), 'Unmatched final action')
    if (choices.length > 1) stats.severalSelections++
    const operations = choices.filter(a => a !== 'stop')
    if (operations.length > 1) stats.severalActions++
    for (const action of operations) count(stats.operations,action)
    count(stats.responses,trace.response)
    const written = commit(state,trace,stats)
    if (trace.response !== 'stop') {
      stats.visibleReplies++
      count(stats.visibleByAction,finalAction)
      if (trace.response !== 'decline') count(stats.answersByAction,finalAction)
      if (written) stats.writeTurnsWithReply++
    }
    if (written && !stats.failedSessions && i === stats.turns - 1) stats.finalTurnWrites++
    recall(state,trace,stats)
    collection(trace,stats)
  }
  stats.sessionsWithWrites = +(stats.writeTurns > 0)
  stats.sessionsWithVersions = +(stats.versions > 0)
  stats.sessionsWithReplacements = +(stats.replacements > 0)
  stats.activeAtEnd = state.versions.filter(v => v.active).length
  stats.versionsCited = state.versions.filter(v => v.cited).length
  stats.versionsNeverCited = stats.versions - stats.versionsCited
  stats.collectionSessions = +(stats.collectionCalls > 0)
  stats.collectionLearnedSessions = +(stats.collectionLearnedCalls > 0)
  return {stats,finalAction}
}

function add(total, stats) {
  for (const [k,v] of Object.entries(stats)) {
    if (typeof v === 'number') count(total,k,v)
    else for (const [name,n] of Object.entries(v)) count(total[k],name,n)
  }
}

function inspect(report) {
  const overall = counters(), byKind = {}, sessions = new Map()
  const kinds = Object.keys(report.byKind)
  check(kinds.length && kinds.every(k => /^[a-z][a-z0-9_]*$/.test(k) && !(k in byKind)), 'Invalid kind')
  for (const kind of kinds) byKind[kind] = counters()
  for (const p of report.predictions) {
    // The saved benchmark ID contains exactly one of its published kinds.
    // Never infer the kind from selected operations, text or case order.
    const matches = kinds.filter(kind => p.id.includes(kind))
    check(matches.length === 1 && !sessions.has(p.id), 'Missing, ambiguous or duplicate session')
    const kind = matches[0]
    const result = session(p)
    sessions.set(p.id,{kind,...result})
    add(overall,result.stats)
    add(byKind[kind],result.stats)
  }
  check(kinds.every(k => byKind[k].sessions === report.byKind[k].total) &&
    overall.sessions === report.overall.total && overall.turns === report.completedTurns &&
    overall.failedSessions === report.failedSessions && report.scheduledTurns >= report.completedTurns &&
    (overall.failedSessions || report.scheduledTurns === report.completedTurns), 'Saved counts do not match traces')
  return {overall,byKind,sessions}
}

// Adjacent runs are paired by identity, not row order. These changes do not
// measure correctness. Uncited or out-of-domain writes are not labeled wrong.
export function inspectCircuitState(inputs) {
  const runs = {}, changes = []
  let prior
  for (const {name,report,sha256} of inputs) {
    check(/^[a-zA-Z0-9_-]+$/.test(name) && !(name in runs), 'Invalid or repeated run')
    const {sessions,overall,byKind} = inspect(report)
    runs[name] = {sha256,overall,byKind}
    if (prior) {
      check(report.casesSha256 && prior.hash === report.casesSha256 && sessions.size === prior.sessions.size,
        'Reports do not share the same benchmark')
      const delta = Object.fromEntries(keys.map(k => [k, overall[k] - prior.overall[k]]))
      const paired = {changedFinalAction:0,gainedVersions:0,lostVersions:0,newCollectionCalls:0,lostCollectionCalls:0}
      for (const [id,after] of sessions) {
        const before = prior.sessions.get(id)
        check(before?.kind === after.kind, 'Inconsistent saved session membership')
        if (after.finalAction !== before.finalAction) paired.changedFinalAction++
        if (!before.stats.versions && after.stats.versions) paired.gainedVersions++
        if (before.stats.versions && !after.stats.versions) paired.lostVersions++
        if (!before.stats.collectionCalls && after.stats.collectionCalls) paired.newCollectionCalls++
        if (before.stats.collectionCalls && !after.stats.collectionCalls) paired.lostCollectionCalls++
      }
      const changedByKind = {}
      for (const [kind,stats] of Object.entries(byKind)) {
        const differences = keys.filter(k => stats[k] !== prior.byKind[kind][k])
        if (differences.length) changedByKind[kind] =
          Object.fromEntries(differences.map(k => [k, stats[k] - prior.byKind[kind][k]]))
      }
      changes.push({from:prior.name,to:name,delta,paired,changedByKind})
    }
    prior = {name,hash:report.casesSha256,overall,byKind,sessions}
  }
  check(prior, 'Expected at least one named report')
  return {runs,changes}
}

function load(spec) {
  const [name,file,...extra] = spec.split('=')
  check(file && !extra.length, 'Expected NAME=report.json')
  const [path,key] = file.split('#')
  const bytes = readFileSync(path)
  const meta = JSON.parse(bytes)
  if (!key) return {name,report:meta,sha256:sha(bytes)}
  const summary = meta[key]
  check(summary.file === basename(summary.file), 'Invalid archive entry')
  const compressed = readFileSync(join(dirname(path),summary.file))
  check(sha(compressed) === summary.sha256, 'Archive checksum mismatch')
  const predictions = gunzipSync(compressed).toString().trim().split('\n').map(JSON.parse)
  check(predictions.length === summary.rows, 'Archive size mismatch')
  return {name,report:{...summary,predictions},sha256:summary.sha256}
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  try {
    const result = inspectCircuitState(process.argv.slice(2).map(load))
    console.log(JSON.stringify(result,null,2))
  } catch {
    console.error('Cannot reconcile saved results. Expected NAME=report.json or NAME=archive.json#variant.')
    process.exitCode = 1
  }
}
