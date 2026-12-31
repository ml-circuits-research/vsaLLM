#!/usr/bin/env node
// A controlled transfer diagnostic. Each dialogue sees only its own turns.
// The separate typed run never repairs a dialogue or supplies its response.
import assert from 'node:assert/strict'
import {realpathSync} from 'node:fs'
import {dirname, join, resolve, sep} from 'node:path'
import {pathToFileURL} from 'node:url'
import {parseArgs} from 'node:util'
import {solveCollection} from '../src/vsa/collection-choices.mjs'
import {matchesCollectionOutcome} from '../training/collection-circuits.mjs'
import {source} from '../training/specialist-run.mjs'
import {loadFit, loadRuntime} from './circuit-runtime.mjs'
import {REPO_ROOT} from './workspace-root.mjs'
import {bySegment} from './reading-units.mjs'

const layouts = ['combined', 'split', 'separate', 'split-reversed']
const group = (rows, field) => Object.groupBy(rows, row => row[field])
const mapGroups = (rows, field, fn) => Object.fromEntries(
  Object.entries(group(rows, field)).map(([key, values]) => [key, fn(values)]))

// Reproduce only committed spans of sessionState. A later query may have
// replaced the current grounding trace, leaving the write under assertion.
function observeWrite(facts, trace, turn) {
  if (!trace.appended) return
  const [first, end] = trace.appended
  const {grounding, references} = trace.assertion ?? trace
  assert(first === facts.length && end === first + grounding.facts.length)
  for (const fact of grounding.facts) facts.push({...fact, turn, inputTurn:trace.turn??turn})
  for (const {index, role, selected} of references ?? []) {
    assert(Number.isInteger(index) && index >= 0 && first + index < end)
    assert(role === 'subject' || role === 'object')
    if (selected != null) facts[first + index][role] = selected
  }
}

async function play(createSession, turns) {
  const facts = []
  try {
    const session = await createSession()
    let last
    for (const [turn, {say}] of turns.entries()) {
      last = await session.turn(say)
      if (typeof last?.reply !== 'string' || !last.trace || typeof last.trace !== 'object') return null
      if (last.trace.parts) {
        for (const part of last.trace.parts) observeWrite(facts,part.trace,turn)
        last={...last,trace:last.trace.parts.at(-1).trace}
      } else observeWrite(facts, last.trace, turn)
    }
    return {facts, trace:last.trace, reply:last.reply}
  } catch {
    // Never expose an exception containing prompt text or score a prior reply.
    return null
  }
}

// Multiset comparison retains multiplicity, source turn and ordered arguments.
const factKey = f => JSON.stringify([f.turn, f.rel, f.subject, f.object, f.prop, f.weight, f.polarity])
function matchingFacts(expected, facts) {
  const remaining = expected.map(factKey)
  for (const fact of facts) {
    const index = remaining.indexOf(factKey(fact))
    if (index !== -1) remaining.splice(index, 1)
  }
  return expected.length - remaining.length
}

function classify(row, played, typed) {
  const {sourceItemId, sourceTask, layout, contrast, kind, edges, goal, answer} = row
  const {trace = {}, reply = '', facts = []} = played ?? {}
  const action = trace.finalAction ?? trace.decisions?.findLast(d => d.slot === 'action')?.selected
  const delegated = action === 'solveRelation'
  const actual = delegated && trace.goal?.relation
  const entered = !!actual && trace.solution?.origin === 'proceduralVSA'
  const solution = entered ? trace.solution : null
  const returned = solution?.status === 'returned' && solution.result != null
  const correctResult = returned && matchesCollectionOutcome(solution.result,answer)
  const got = matchingFacts(edges, facts)
  const exactFacts = !!played && got === edges.length && got === facts.length
  const goalRelation = actual?.rel === goal.rel
  const goalRoles = actual?.subject === goal.subject && actual?.object === goal.object
  const exactGoal = goalRelation && goalRoles
  const support = solution?.support
  const exactSupport = exactFacts && support?.length === facts.length && support.every((s,i) =>
    s.index === i && s.scope === 'session' && s.version === i + 1 && s.turn === facts[i].inputTurn)
  const declined = trace.response === 'decline'
  const missing = !!played && !declined && !reply.trim()
  const right = !declined && reply === String(answer)
  const matchingReply = trace.response === (typeof answer === 'number' ? 'answer' : answer)
  const supportedRight = right && matchingReply && correctResult && exactGoal && exactSupport
  const typedReturned = typed?.status === 'returned' && typed.result != null
  const typedRight = typedReturned && matchesCollectionOutcome(typed.result,answer)
  return {sourceItemId, sourceTask, layout, contrast, kind, counts:{
    total:1, right, supportedRight, wrong:!!played && !right && !declined && !missing,
    declined, missing, broken:!played, expectedUnknown:answer === 'unknown',
    unknown:reply === 'unknown', unknownRight:right && answer === 'unknown',
    delegated, entered, exactFacts, goalRelation, goalRoles, exactGoal,
    exactInputs:exactFacts && exactGoal, returned, correctResult,
    expectedFacts:edges.length, matchingFacts:got, extraFacts:facts.length - got,
    typedRight, typedWrong:typedReturned && !typedRight, typedMissing:!!typed && !typedReturned,
    typedBroken:!typed, typedNegative:typed?.result === false
  }}
}

function sum(rows) {
  const total = {}
  for (const {counts} of rows) {
    for (const [k,v] of Object.entries(counts)) total[k] = (total[k] ?? 0) + Number(v)
  }
  return total
}

function summary(rows, perLayout = true) {
  return {overall:sum(rows), byTask:mapGroups(rows, 'sourceTask', sum), byKind:mapGroups(rows, 'kind', sum),
    ...(perLayout && {byLayout:mapGroups(rows, 'layout', sum),
      byTaskLayout:mapGroups(rows, 'sourceTask', group => mapGroups(group, 'layout', sum))})}
}

function together(rows) {
  const {sourceTask, layout, kind} = rows[0]
  const all = key => rows.every(r => r.counts[key])
  return {sourceTask, layout, kind, counts:{total:1, right:all('right'),
    supportedRight:all('supportedRight'), typedRight:all('typedRight')}}
}

function validate(held) {
  assert(held.length && held.every(r => r.split === 'held' && r.turns.length &&
    r.turns.every(t => typeof t.say === 'string') && r.sourceItemId && r.contrast))
  for (const rows of Object.values(group(held, 'sourceItemId'))) {
    assert(rows.length === layouts.length && layouts.every(l => rows.some(r => r.layout === l)))
    assert(rows.every(r => r.contrast === rows[0].contrast && r.answer === rows[0].answer))
  }
  for (const rows of Object.values(group(held, 'contrast'))) {
    assert(new Set(rows.map(r => r.sourceItemId)).size === 2 && new Set(rows.map(r => r.answer)).size === 2)
    assert(rows.every(r => r.sourceTask === rows[0].sourceTask && r.kind === rows[0].kind))
  }
}

export async function inspectTransfer({held, createSession, solveTyped}) {
  validate(held)
  const observations = []
  for (const row of held) {
    const played = await play(createSession, row.turns)
    let typed
    try {
      typed = await solveTyped(row.edges, row.goal)
    } catch {
      typed = null
    }
    observations.push(classify(row, played, typed))
  }
  const pairs = Object.values(group(observations, 'contrast')).flatMap(rows =>
    Object.values(group(rows, 'layout')).map(together))
  const problems = Object.values(group(observations, 'sourceItemId')).map(together)
  return {...summary(observations), pairs:summary(pairs), allLayouts:summary(problems, false)}
}

async function main() {
  const {values} = parseArgs({options:{run:{type:'string'},runtime:{type:'string'},'by-segment':{type:'boolean'}}})
  assert(values.run, 'Require --run runs/<conversation>')
  const run = realpathSync(values.run)
  const root = realpathSync(join(REPO_ROOT,'runs')) + sep
  assert(run.startsWith(root))
  const conversation = loadFit(run)
  const saved = conversation.provenance.collections
  assert(saved, 'A trained collection head is required')
  const path = realpathSync(join(dirname(run), saved.run))
  assert(path.startsWith(root))
  const head = loadFit(path)
  assert.equal(head.sha256, saved.sha256)
  assert.equal(head.provenance.model, 'proceduralVSA')
  assert.equal(head.provenance.mode, 'collections')
  const {held, provenance} = source('proceduralVSA', 'graph-contrasts-v1')
  const loader=values.runtime?(await import(pathToFileURL(realpathSync(values.runtime)))).loadRuntime:loadRuntime
  const loaded = await loader({run})
  const segmented=!!values['by-segment']
  const createSession=segmented?async()=>bySegment(await loaded.createSession()):loaded.createSession.bind(loaded)
  const result = await inspectTransfer({held, createSession,
    solveTyped:(facts, goal) => solveCollection(head, facts, goal)})
  console.log(JSON.stringify({diagnostic:'controlled structural transfer, seen language forms',
    split:'held', segmented,provenance, conversation:conversation.sha256, collections:head.sha256,
    right:'literal final response, excluding declines',
    supportedRight:'correct answer selected from the returned result with exact facts, support and goal',
    typedRight:'separate call with supplied typed facts and goal only, scores observations without issuing verdicts',
    pairsUnit:'both siblings in one layout', allLayoutsUnit:'one problem in all four layouts', ...result}))
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) await main()
