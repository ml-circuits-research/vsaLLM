import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync, readdirSync} from 'node:fs'
import {join, resolve} from 'node:path'

import {openSyntaxReader, readVisitorMessage, buildPartInputWires} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {
  createDeductionEngine,
  verifyCitedPremiseIds
} from '../src/cognitive/deduction-strategy.mjs'
import {datalogStrategy} from '../src/cognitive/datalog-strategy.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {extractComparativeMorph, comparativeOf} from '../src/kb/units.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {emptyReasonState, solveReasonQuery} from '../src/tools/reasoning.mjs'
import {executeReasonRender} from '../src/tools/render.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const KWORDS_SHARDS_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/k.words/shards')

let sharedEnvPromise = null
async function getEnv() {
  if (!sharedEnvPromise) {
    sharedEnvPromise = (async () => {
      const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
      const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBuf})
      const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
      const catalog = openNodeCatalog(CATALOG_DIR)
      const kb = createKnowledgeBase({commonsense: cs, catalog})
      return {reader, kb}
    })()
  }
  return sharedEnvPromise
}

test('Commit 2E-1 (1): One asserted atom per told clause & proof premise-ID integrity (`Opus §3.2`)', async () => {
  const {reader, kb} = await getEnv()

  // Live Opus §3.2 failure reproduction:
  // "Hesketh is older than Liv. Liv is older than Morwen. Morwen is older than Tobiah. Is Hesketh older than Tobiah?"
  // Policy previously issued Call 1 (Hesketh, Liv) + Call 2 (Liv, Tobiah), merging Clauses 1 & 2 into a fake premise!
  const msg =
    'Hesketh is older than Liv. Liv is older than Morwen. Morwen is older than Tobiah. Is Hesketh older than Tobiah?'
  const part = readVisitorMessage(msg, reader).parts[0]
  const inW = buildPartInputWires(part)

  let rs = emptyReasonState()
  const call1 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Hesketh', object: 'Liv', prop: 'older'}
    },
    {stepNumber: 1, reasonState: rs, inputWires: inW.wires, reading: part, kb}
  )
  rs = call1.reasonState
  assert.equal(rs.premises.length, 1)
  // Retain the bad hint to test correction within Liv's clause. Morwen's
  // independent statement still needs a separate assertion.
  const call2 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Liv', object: 'Tobiah', prop: 'older'}
    },
    {stepNumber: 2, reasonState: rs, inputWires: inW.wires, reading: part, kb}
  )
  rs = call2.reasonState
  assert.deepEqual(rs.premises.map(p => [p.subject, p.object]), [['hesketh', 'liv'], ['liv', 'morwen']])
  assert.ok(call2.outcome.resolutions.some(r => r.slot === 'object' && r.from === 'Tobiah' && r.to === 'Morwen'))
  const call3 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Morwen', object: 'Tobiah', prop: 'older'}
    },
    {stepNumber: 3, reasonState: rs, inputWires: inW.wires, reading: part, kb}
  )
  rs = call3.reasonState
  assert.deepEqual(call3.outcome.items.map(p => [p.subject, p.object]), [['morwen', 'tobiah']])

  const activePrems = rs.premises.filter(p => p && !p.retracted)
  assert.equal(activePrems.length, 3, 'Must emit exactly 1 asserted atom per told clause (3 premises total)')
  assert.equal(
    activePrems.some(p => p.subject === 'liv' && p.object === 'tobiah'),
    false,
    'MUST NEVER create a merged cross-clause premise "Liv is older than Tobiah"'
  )

  // Ungrounded cross-clause merge whose subject is not a unique declarative clause subject must be rejected
  const callBadMerge = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Tobiah', object: 'Liv', prop: 'older'}
    },
    {stepNumber: 4, reasonState: rs, inputWires: inW.wires, reading: part, kb}
  )
  assert.equal(callBadMerge.outcome.status, 'rejected')
  assert.equal(callBadMerge.outcome.reason, 'cross-clause-merged-assert-rejected')
  assert.deepEqual(callBadMerge.reasonState.premises, activePrems)

  const qStep = await executeSelectedTool(
    {
      type: 'tool.reason-query',
      args: {op: 'rop.check', rel: 'rel.more_than', subject: 'Hesketh', object: 'Tobiah', prop: 'older'}
    },
    {stepNumber: 5, reasonState: rs, inputWires: inW.wires, reading: part, kb}
  )
  const v = qStep.reasonState.verdicts['verdict.5']
  assert.equal(v.verdict, 'yes')
  assert.equal(v.steps.length, 3, 'Proof must cite all 3 told single-clause steps')
  assert.equal(v.steps.some(s => /Liv is older than Tobiah/i.test(s)), false)
  const validSaidIds = new Set(activePrems.map(p => p.id))
  assert.equal(v.premiseIds.length, 3)
  assert.deepEqual(new Set(v.premiseIds), validSaidIds)
  for (const pid of v.premiseIds) {
    assert.equal(validSaidIds.has(pid), true, `Cited premise ID ${pid} must match an actual said premise ID`)
  }

  // `verifyCitedPremiseIds` rejects missing or fabricated IDs
  const badCheck = verifyCitedPremiseIds(
    [
      {id: 'p1', status: 'said', text: 'Hesketh is older than Liv'},
      {id: 'synthetic_99', status: 'said', text: 'Liv is older than Tobiah'}
    ],
    validSaidIds
  )
  assert.equal(badCheck.ok, false)
  assert.deepEqual(badCheck.invalidStepIds, ['synthetic_99'])
})

test('Commit 2E-1 (2): Verb-phrase universal rules (`does_vp`) never map onto `has_part` (`Opus §3.2`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. Step-3 workingMemory Deduction & Step-5 tool execution on Opus §3.2 live example
  const msg = 'All glassblowers work at night. Iseult is a glassblower. Does Iseult work at night?'
  const part = readVisitorMessage(msg, reader).parts[0]
  const wm = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: part, kb, enableDeduction: true})
  assert.equal(wm.conclusions[0]?.verdict, 'yes')
  assert.equal(/has_part/i.test(wm.conclusions[0]?.explanation || ''), false)
  assert.match(wm.conclusions[0]?.explanation || '', /glassblowers work at night/i)

  // Step-5 policy simulation where V4 predicted `rel.has_part(glassblowers, night)`
  const inW = buildPartInputWires(part)
  let rs = emptyReasonState()
  const a1 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.has_part', polarity: 'mod.pos', weight: 'wt.all', subject: 'glassblowers', object: 'night', prop: 'arg.none'}
    },
    {stepNumber: 1, reasonState: rs, inputWires: inW.wires, reading: part, kb}
  )
  rs = a1.reasonState
  assert.equal(rs.premises.length, 1)
  assert.equal(rs.premises.some(p => p.rel === 'has_part'), false, 'MUST NOT store verb phrase as has_part')
  assert.equal(rs.premises.some(p => p.rel === 'does_vp' && p.object === 'work at night'), true)
  const a2 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'Iseult', object: 'glassblower', prop: 'arg.none'}
    },
    {stepNumber: 2, reasonState: rs, inputWires: inW.wires, reading: part, kb}
  )
  rs = a2.reasonState
  assert.deepEqual(a2.outcome.items.map(p => [p.subject, p.rel, p.object]), [['iseult', 'is_a', 'glassblower']])

  const q1 = await executeSelectedTool(
    {
      type: 'tool.reason-query',
      args: {op: 'rop.check', rel: 'rel.has_part', subject: 'Iseult', object: 'night', prop: 'arg.none'}
    },
    {stepNumber: 3, reasonState: rs, workingMemory: wm, inputWires: inW.wires, reading: part, kb}
  )
  const renderedAns = executeReasonRender(
    {args: {verdict: '@verdict.3', format: 'rout.answer', focus: 'arg.none'}},
    {reasonState: q1.reasonState, workingMemory: wm, resolveWireText: () => ''}
  )
  assert.equal(renderedAns.reply, 'Yes, Iseult works at night.')

  const rendered = executeReasonRender(
    {args: {verdict: '@verdict.3', format: 'rout.explain', focus: 'arg.none'}},
    {reasonState: q1.reasonState, workingMemory: wm, resolveWireText: () => ''}
  )
  assert.match(rendered.reply, /^Yes\b/i)
  assert.match(rendered.reply, /glassblowers work at night/i)
  assert.equal(/has_part/i.test(rendered.reply), false)

  // 2. Adverbial particle verb phrase ("All bakers get up early. Marthe is a baker. Does Marthe get up early?")
  const msg2 = 'All bakers get up early. Marthe is a baker. Does Marthe get up early?'
  const part2 = readVisitorMessage(msg2, reader).parts[0]
  const wm2 = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: part2, kb, enableDeduction: true})
  assert.equal(wm2.conclusions[0]?.verdict, 'yes')
  assert.match(wm2.conclusions[0]?.explanation || '', /bakers get up early/i)
})

test('Commit 2E-1 (3): Inverse comparatives & superlatives unified via `knowledge.language` across 20 unread pairs (`Opus §3.1`)', async () => {
  const {reader, kb} = await getEnv()

  // 1. Live Opus §3.1 reproduction (including stale `prop: "weaker"` on `tool.reason-query` + `"Who is the weakest?"`)
  const msgPolar = 'Brann is stronger than Ysaline. Cato is weaker than Ysaline. Is Brann stronger than Cato?'
  const partPolar = readVisitorMessage(msgPolar, reader).parts[0]
  const inWPolar = buildPartInputWires(partPolar)
  let rs = emptyReasonState()
  const s1 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Brann', object: 'Ysaline', prop: 'stronger'}
    },
    {stepNumber: 1, reasonState: rs, inputWires: inWPolar.wires, reading: partPolar, kb}
  )
  rs = s1.reasonState
  assert.equal(rs.premises.length, 1)
  const s2 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Cato', object: 'Ysaline', prop: 'weaker'}
    },
    {stepNumber: 2, reasonState: rs, inputWires: inWPolar.wires, reading: partPolar, kb}
  )
  rs = s2.reasonState
  assert.deepEqual(s2.outcome.items.map(p => [p.subject, p.object, p.prop]), [['cato', 'ysaline', 'weaker']])
  // Simulate V4's stale `prop: "weaker"` on `"Is Brann stronger than Cato?"`
  const qPolar = await executeSelectedTool(
    {
      type: 'tool.reason-query',
      args: {op: 'rop.check', rel: 'rel.more_than', subject: 'Brann', object: 'Cato', prop: 'weaker'}
    },
    {stepNumber: 3, reasonState: rs, inputWires: inWPolar.wires, reading: partPolar, kb}
  )
  assert.equal(qPolar.reasonState.verdicts['verdict.3'].verdict, 'yes')

  const qWeakestPart = readVisitorMessage('Who is the weakest?', reader).parts[0]
  const inWWeakest = buildPartInputWires(qWeakestPart)
  const qWeakest = await executeSelectedTool(
    {
      type: 'tool.reason-query',
      args: {op: 'rop.check', rel: 'rel.has_prop', subject: 'who', object: 'weakest', prop: 'arg.none'}
    },
    {stepNumber: 4, reasonState: rs, inputWires: inWWeakest.wires, reading: qWeakestPart, kb}
  )
  assert.equal(qWeakest.reasonState.verdicts['verdict.4'].verdict, 'yes')
  assert.deepEqual(qWeakest.reasonState.verdicts['verdict.4'].values, ['Cato'])

  // 2. Dynamically sample 20 adjective antonym pairs directly from `sop-llm-dataset/worlds/common/k.words/shards/*.sop` (`k.words.sense` `opposite`)
  const irregularForms = {
    good: {comp: 'better', sup: 'best'},
    bad: {comp: 'worse', sup: 'worst'},
    far: {comp: 'farther', sup: 'farthest'}
  }
  const makeCompForms = adj => {
    if (Object.hasOwn(irregularForms, adj)) return irregularForms[adj]
    if (!/^[a-z]{3,8}$/.test(adj)) return null
    if (/[aeiou][^aeiouwy]$/.test(adj) && adj.length <= 4 && !/[aeiou]{2}[^aeiouwy]$/.test(adj)) {
      const last = adj.at(-1)
      return {comp: `${adj}${last}er`, sup: `${adj}${last}est`}
    }
    if (adj.endsWith('e')) return {comp: `${adj}r`, sup: `${adj}st`}
    if (/[^aeiou]y$/.test(adj)) return {comp: `${adj.slice(0, -1)}ier`, sup: `${adj.slice(0, -1)}iest`}
    if (adj.length <= 5) return {comp: `${adj}er`, sup: `${adj}est`}
    return {comp: `more ${adj}`, sup: `most ${adj}`}
  }

  const sampledPairs = []
  const seenKey = new Set(['strong:weak'])
  const shardFiles = readdirSync(KWORDS_SHARDS_DIR).filter(f => f.endsWith('.sop')).sort()
  for (const sf of shardFiles) {
    if (sampledPairs.length >= 20) break
    const lines = readFileSync(join(KWORDS_SHARDS_DIR, sf), 'utf8').split('\n')
    for (const sop of lines) {
      if (sampledPairs.length >= 20) break
      if (!sop.includes('pos=adjective') || !sop.includes('opposite=')) continue
      const wM = sop.match(/\bword=([a-z]+)\b/)
      const oM = sop.match(/\bopposite=(?:\["([a-z]+)"|([a-z]+))\b/)
      const nM = sop.match(/\bn=1\b/)
      if (!wM || !oM || !nM) continue
      const a = wM[1]
      const b = oM[1] || oM[2]
      if (!a || !b || a === b || !/^[a-z]{3,7}$/.test(a) || !/^[a-z]{3,7}$/.test(b)) continue
      if (extractComparativeMorph(a) || extractComparativeMorph(b) || comparativeOf(a) || comparativeOf(b)) continue
      const pk = a < b ? `${a}:${b}` : `${b}:${a}`
      if (seenKey.has(pk)) continue
      const fA = makeCompForms(a)
      const fB = makeCompForms(b)
      if (!fA || !fB) continue
      seenKey.add(pk)
      sampledPairs.push({a, b, compA: fA.comp, compB: fB.comp, supB: fB.sup})
    }
  }
  assert.equal(sampledPairs.length, 20, 'Expected 20 distinct adjective antonym pairs from knowledge.language')

  for (const pair of sampledPairs) {
    const promptPolar = `Alden is ${pair.compA} than Beryl. Corin is ${pair.compB} than Beryl. Is Alden ${pair.compA} than Corin?`
    const m1 = readVisitorMessage(promptPolar, reader)
    const hist1 = m1.parts.slice(0, -1).map((r, idx) => ({turn: 0, partIndex: idx, sameTurnPrefix: true, reading: r}))
    const wm1 = await buildWorkingMemory({sessionState: createEmptySessionState(), history: hist1, partReading: m1.parts.at(-1), kb, enableDeduction: true})
    assert.equal(
      wm1.conclusions[0]?.verdict,
      'yes',
      `Failed polar mixed inverse comparative for ${pair.a}/${pair.b} ("${promptPolar}")`
    )

    const promptSup = `Alden is ${pair.compA} than Beryl. Corin is ${pair.compB} than Beryl. Who is the ${pair.supB}?`
    const m2 = readVisitorMessage(promptSup, reader)
    const hist2 = m2.parts.slice(0, -1).map((r, idx) => ({turn: 0, partIndex: idx, sameTurnPrefix: true, reading: r}))
    const wm2 = await buildWorkingMemory({sessionState: createEmptySessionState(), history: hist2, partReading: m2.parts.at(-1), kb, enableDeduction: true})
    assert.equal(
      wm2.conclusions[0]?.answer,
      'Corin',
      `Failed superlative inverse comparative for ${pair.a}/${pair.b} ("${promptSup}") -> got ${wm2.conclusions[0]?.answer}`
    )
  }
})

test('Commit 2E-1 (4): Graph negative-cycle termination, partial weights, directed negation, contradictions & `capped` guard (`Astra §1, §2`)', async () => {
  const engine = createDeductionEngine(datalogStrategy)

  // 1. Negative-weight cycle (`A-B = -1` both ways + `C` separate) terminates immediately (`Astra §1`)
  const negCycleFacts = [
    {id: 'e1', pred: 'connected_to', args: ['a', 'b'], displayArgs: ['A', 'B'], weight: -1, negated: false, origin: 'said'},
    {id: 'e2', pred: 'connected_to', args: ['b', 'a'], displayArgs: ['B', 'A'], weight: -1, negated: false, origin: 'said'}
  ]
  const negDirect = engine.deriveConclusions({
    facts: negCycleFacts,
    declaredEntities: ['a', 'b', 'c'],
    query: {pred: 'connected_to', args: ['a', 'c'], qualifiers: {direct: true}}
  })
  assert.equal(negDirect.unknown, true, 'Open-world direct_edge on negative-weight graph must not loop or guess false')

  const negCost = engine.deriveConclusions({
    facts: negCycleFacts,
    declaredEntities: ['a', 'b', 'c'],
    query: {pred: 'min_weight', args: ['a', 'c'], qualifiers: {objective: 'min_weight'}}
  })
  assert.equal(negCost.unknown, true)
  assert.equal(negCost.doubts[0]?.kind, 'invalid_negative_weight')

  // 2. Partial weights: `A-B` unweighted while unrelated `C-D = 9` -> `min_weight(A, B)` must return `missing_edge_weights`, NEVER cost 1!
  const partialWeightFacts = [
    {id: 'p1', pred: 'connected_to', args: ['a', 'b'], displayArgs: ['A', 'B'], negated: false, origin: 'said'},
    {id: 'p2', pred: 'connected_to', args: ['c', 'd'], displayArgs: ['C', 'D'], weight: 9, negated: false, origin: 'said'}
  ]
  const partialMinW = engine.deriveConclusions({
    facts: partialWeightFacts,
    query: {pred: 'min_weight', args: ['a', 'b'], qualifiers: {objective: 'min_weight'}}
  })
  assert.equal(partialMinW.unknown, true)
  assert.equal(partialMinW.doubts[0]?.kind, 'missing_edge_weights')

  const partialHops = engine.deriveConclusions({
    facts: partialWeightFacts,
    query: {pred: 'min_hops', args: ['a', 'b'], qualifiers: {objective: 'min_hops'}}
  })
  assert.equal(partialHops.unknown, false)
  assert.equal(partialHops.conclusions[0]?.value, 1)

  // 3. Disconnected components (`A-B`, `C-D`): open-world `reachable` is `unknown`; `closedWorld: true` is `'no'` (`Astra §2`)
  const discOpen = engine.deriveConclusions({
    facts: partialWeightFacts,
    query: {pred: 'reachable', args: ['a', 'c'], qualifiers: {path: true}}
  })
  assert.equal(discOpen.unknown, true)
  const discClosed = engine.deriveConclusions({
    facts: partialWeightFacts,
    query: {pred: 'reachable', args: ['a', 'c'], qualifiers: {path: true}},
    options: {closedWorld: true}
  })
  assert.equal(discClosed.conclusions[0]?.verdict, 'no')

  // 4. Directed negative edge `!connected_to(B, A)` (`meta.directed: true`) does NOT block `A -> B`,
  //    and negated direct edge `!connected_to(A, C)` does NOT block indirect path `A -> B -> C`!
  const dirFacts = [
    {id: 'd1', pred: 'connected_to', args: ['a', 'b'], displayArgs: ['A', 'B'], negated: false, origin: 'said', meta: {directed: true}},
    {id: 'd2', pred: 'connected_to', args: ['b', 'a'], displayArgs: ['B', 'A'], negated: true, origin: 'said', meta: {directed: true}},
    {id: 'd3', pred: 'connected_to', args: ['b', 'c'], displayArgs: ['B', 'C'], negated: false, origin: 'said', meta: {directed: true}},
    {id: 'd4', pred: 'connected_to', args: ['a', 'c'], displayArgs: ['A', 'C'], negated: true, origin: 'said', meta: {directed: true}}
  ]
  const abRes = engine.deriveConclusions({facts: dirFacts, query: {pred: 'connected_to', args: ['a', 'b'], qualifiers: {direct: true}}})
  assert.equal(abRes.conclusions[0]?.verdict, 'yes')
  const baRes = engine.deriveConclusions({facts: dirFacts, query: {pred: 'connected_to', args: ['b', 'a'], qualifiers: {direct: true}}})
  assert.equal(baRes.conclusions[0]?.verdict, 'no')
  const acPath = engine.deriveConclusions({facts: dirFacts, query: {pred: 'reachable', args: ['a', 'c'], qualifiers: {path: true}}})
  assert.equal(acPath.conclusions[0]?.verdict, 'yes', 'Negated direct edge A->C must not block indirect path A->B->C')

  // 5. Contradictions on graph edges, open WH queries, and existential witness vs explicit negation (`Astra §2`)
  const graphContra = engine.deriveConclusions({
    facts: [
      {id: 'gc1', pred: 'connected_to', args: ['a', 'b'], negated: false, origin: 'said'},
      {id: 'gc2', pred: 'connected_to', args: ['a', 'b'], negated: true, origin: 'said'}
    ],
    query: {pred: 'connected_to', args: ['a', 'b'], qualifiers: {direct: true}}
  })
  assert.equal(graphContra.conclusions[0]?.verdict, 'contradiction')

  const openContra = engine.deriveConclusions({
    facts: [
      {id: 'oc1', pred: 'at_loc', args: ['box', 'shed'], displayArgs: ['box', 'shed'], negated: false, origin: 'said'},
      {id: 'oc2', pred: 'at_loc', args: ['box', 'shed'], displayArgs: ['box', 'shed'], negated: true, origin: 'said'}
    ],
    query: {pred: 'at_loc', args: ['box', '?X'], openVarIndex: 1}
  })
  assert.equal(openContra.conclusions[0]?.verdict, 'contradiction')

  const exContra = engine.deriveConclusions({
    facts: [
      {id: 'ec1', pred: 'see', args: ['tom', 'rex'], negated: false, origin: 'said'},
      {id: 'ec2', pred: 'is_a', args: ['rex', 'dog'], negated: false, origin: 'said'},
      {id: 'ec3', pred: 'see', args: ['tom', 'rex'], negated: true, origin: 'said'}
    ],
    query: {pred: 'see', args: ['tom', 'dog'], qualifiers: {existentialObject: true}}
  })
  assert.equal(exContra.conclusions[0]?.verdict, 'contradiction')

  // 6. When `capped === true`, `closedWorld: true` MUST NOT conclude `'no'` by absence!
  const cappedCwa = engine.deriveConclusions({
    facts: [{id: 's0', pred: 'p0', args: ['a'], negated: false, origin: 'said'}],
    rules: [
      {id: 'cr1', kind: 'universal', body: [{pred: 'p0', args: ['?X'], negated: false}], head: {pred: 'p1', args: ['?X'], negated: false}},
      {id: 'cr2', kind: 'universal', body: [{pred: 'p1', args: ['?X'], negated: false}], head: {pred: 'p2', args: ['?X'], negated: false}}
    ],
    query: {pred: 'p2', args: ['a']},
    options: {maxIterations: 1, closedWorld: true}
  })
  assert.equal(cappedCwa.trace.capped, true)
  assert.equal(cappedCwa.unknown, true, 'Capped derivation must never apply closed-world negation by absence')
})
