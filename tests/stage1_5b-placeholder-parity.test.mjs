// Commit 1.5B Regression Suite: Size-Independent Lexical Audit, Zero Token-Window Re-Parsing,
// Placeholder-Token Parity (`Opus §2.1–§2.4`, `Astra §2, §3`), & WordNet 3.1 / VerbNet 3.4 Integration
// (`tests/stage1_5b-placeholder-parity.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {
  runAudit,
  loadCatalogLexicalAuditEnv,
  scanCodeForOpenClassLists,
  verifyGrammarModuleConstants
} from '../scripts/audit.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {
  openSyntaxReader,
  readVisitorMessage,
  buildPartInputWires,
  projectPartReading,
  extractFramingAndRelationalTarget
} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {encodePartForDecision} from '../src/cognitive/loop.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {applyReasonAssert, solveReasonQuery} from '../src/tools/reasoning.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {applyPartUpdatesToSessionState} from '../src/cognitive/loop.mjs'
import {get} from '../src/vsa/wires.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  sharedEnv = {config, reader, kb}
  return sharedEnv
}

function scrubReadingTokensBelowReading(readingParts) {
  for (const rows of Array.isArray(readingParts) ? readingParts : []) {
    if (Array.isArray(rows?.sourceOrder)) {
      for (let i = 0; i < rows.sourceOrder.length; i++) {
        rows.sourceOrder[i] = {
          ...rows.sourceOrder[i],
          value: `__PLACEHOLDER_${i}__`
        }
      }
    }
    if (Array.isArray(rows?.rawTokens)) {
      rows.rawTokens = rows.rawTokens.map((_, i) => `__PLACEHOLDER_TOK_${i}__`)
    }
    if (Array.isArray(rows?.contentLemmas)) {
      rows.contentLemmas = rows.contentLemmas.map((_, i) => `__PLACEHOLDER_LEM_${i}__`)
    }
    for (const c of Array.isArray(rows?.chunks) ? rows.chunks : []) {
      if (Array.isArray(c?.rawTokens)) c.rawTokens = c.rawTokens.map((_, i) => `__PLACEHOLDER_CTOK_${i}__`)
      if (Array.isArray(c?.contentLemmas)) c.contentLemmas = c.contentLemmas.map((_, i) => `__PLACEHOLDER_CLEM_${i}__`)
    }
  }
  return readingParts
}

function summarizeWmForParity(wm) {
  return {
    conclusions: (wm.conclusions ?? []).map(c => ({
      kind: c.kind,
      verdict: c.verdict,
      subject: c.subject,
      rel: c.rel,
      object: c.object,
      answer: c.answer,
      shortAnswer: c.shortAnswer,
      explanation: c.explanation,
      premises: c.premises
    })),
    preparedFacts: (wm.preparedFacts ?? []).map(f => ({
      owner: f.owner,
      role: f.role,
      field: f.field,
      value: f.value,
      unit: f.unit
    })),
    nothings: (wm.nothings ?? []).map(n => ({reason: n.reason, subjects: n.subjects})),
    doubts: (wm.doubts ?? []).map(d => ({kind: d.kind, candidates: d.candidates})),
    selectableWireTypes: (wm.selectableWires ?? []).map(w => `${w.id}:${w.type}:${get(w, 'semCat') || ''}:${get(w, 'qRole') || ''}`)
  }
}

test('Commit 1.5B (1): Size-independent catalog-backed lexical audit catches 3-item arrays, Sets, objects, regexes & un-allowlisted grammar constants', () => {
  const auditRes = runAudit()
  assert.equal(auditRes.ok, true)
  assert(auditRes.catalogOpenClassLemmas >= 50000, `Expected >= 50k catalog open-class lemmas, got ${auditRes.catalogOpenClassLemmas}`)

  const lexEnv = loadCatalogLexicalAuditEnv()

  // 1. 3-item open-class array (previously missed by `> 16` threshold!)
  const vArr = scanCodeForOpenClassLists(`const modes = ['train', 'flight', 'taxi']`, 'src/tools/fake.mjs', lexEnv)
  assert.equal(vArr.length, 1)
  assert.equal(vArr[0].kind, 'array-or-set')

  // 2. 3-item open-class Set
  const vSet = scanCodeForOpenClassLists(`const foods = new Set(['pizza', 'sushi', 'noodle'])`, 'src/tools/fake.mjs', lexEnv)
  assert.equal(vSet.length, 1)

  // 3. 3-item open-class object map
  const vObj = scanCodeForOpenClassLists(`const jobs = {baker: 1, plumber: 1, dentist: 1}`, 'src/tools/fake.mjs', lexEnv)
  assert.equal(vObj.length, 1)
  assert.equal(vObj[0].kind, 'object-map')

  // 4. 3-word open-class regex alternation (both grouped and ungrouped!)
  const vRe = scanCodeForOpenClassLists(`const r = /\\b(?:positioned|placed|located)\\b/`, 'src/tools/fake.mjs', lexEnv)
  assert.equal(vRe.length, 1)
  assert.equal(vRe[0].kind, 'regex-alternation')
  const vBareRe = scanCodeForOpenClassLists(`const r2 = /bicycle|cost|distance/i`, 'src/tools/fake.mjs', lexEnv)
  assert.equal(vBareRe.length, 1)
  assert.equal(vBareRe[0].kind, 'regex-alternation')

  // 4b. Sequential open-class `=== '...'` / `.includes('...')` string comparisons (`Astra §4`)
  const vSeq = scanCodeForOpenClassLists(
    `if (lemmas.includes('bicycle') || lemmas.includes('cost') || w === 'route') { mode = 1 }`,
    'src/tools/fake.mjs',
    lexEnv
  )
  assert.equal(vSeq.length, 1)
  assert.equal(vSeq[0].kind, 'sequential-string-comparison')

  // 5. Un-allowlisted constant in `src/kb/grammar.mjs` (`Astra §2`)
  const badGrammar = verifyGrammarModuleConstants(`export const LIGHT_VERBS = new Set(['make', 'take', 'give'])`)
  assert.deepEqual(badGrammar, ['LIGHT_VERBS'])
})

test('Commit 1.5B (2): reading.mjs emits zero graphQuery / graphObjective decision (`Opus §2.3`) & WordNet 3.1 + VerbNet 3.4 resolve generous/donate/borrow/paddle', async () => {
  const {reader, kb} = await getEnv()

  const gRead = readVisitorMessage('How many hops are in the shortest path from Node 1 to Node 5?', reader).parts[0]
  const proj = projectPartReading(gRead)
  const framing = extractFramingAndRelationalTarget(gRead)
  assert.equal(proj.graphQuery, undefined, 'reading.mjs must NOT choose graphQuery/graphObjective')
  assert.equal(framing.graphQuery, undefined, 'extractFramingAndRelationalTarget must NOT emit graphQuery')
  assert.equal(proj.sentences[0].howDegree, 'many', 'Closed-class "how many" bigram read once in Reading')

  // WordNet 3.1 `generous -> stingy` (`Opus §2.4`)
  const antGen = await kb.antonymsOf('generous')
  assert(antGen.antonyms.includes('stingy'), `Expected "stingy" in antonymsOf("generous"), got ${JSON.stringify(antGen)}`)
  const qGen = readVisitorMessage('What is the opposite of generous?', reader).parts[0]
  const wmGen = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: qGen, kb, enableDeduction: true})
  assert.equal(wmGen.conclusions[0]?.answer, 'stingy')

  // VerbNet 3.4 `k.verbnet.member` semantic profiles (`procedures-1.sqlite.gz`)
  assert.equal((await kb.verbSemanticProfile('donate')).polarityDelta, -1)
  assert.equal((await kb.verbSemanticProfile('lend')).polarityDelta, -1)
  assert.equal((await kb.verbSemanticProfile('borrow')).polarityDelta, 1)
  assert.equal((await kb.verbSemanticProfile('earn')).polarityDelta, 1)
  assert.equal((await kb.verbSemanticProfile('paddle')).takesExtentOrMeasure, true)
  assert.equal((await kb.verbSemanticProfile('paddle')).polarityDelta, 0)
})

test('Commit 1.5B (3): Mandatory Placeholder-Token Parity Test below Reading across 6 multi-turn dialogue families (`Opus §2.2`, `Astra §3`)', async () => {
  const {config, reader, kb} = await getEnv()

  async function executeStepSequenceOnPart({partReading, state, history, planFn}) {
    const wm = await buildWorkingMemory({
      sessionState: state,
      history,
      partReading,
      kb,
      enableDeduction: true
    })
    const encoded = encodePartForDecision(config, state, history, partReading, wm)
    const calls = planFn({wm, allVisibleWires: encoded.allVisibleWires})
    let curState = state
    let rs = curState.reasonState
    const replies = []
    for (let si = 0; si < calls.length; si++) {
      const call = calls[si]
      const execRes = await executeSelectedTool(call, {
        stepNumber: si + 1,
        turnIndex: history.length,
        sessionState: curState,
        reasonState: rs,
        workingMemory: wm,
        kb,
        inputWires: encoded.allVisibleWires,
        reading: partReading,
        batchStore: new Map()
      })
      encoded.allVisibleWires.push(...execRes.wires)
      rs = execRes.reasonState
      const upd = applyPartUpdatesToSessionState(curState, {
        partCalls: [call],
        partOutcomes: [execRes.outcome],
        reasonState: rs,
        turnIndex: history.length
      })
      curState = upd.nextState
      rs = curState.reasonState
      if (execRes.outcome.reply) replies.push(execRes.outcome.reply)
    }
    return {
      wmSummary: summarizeWmForParity(wm),
      reply: replies.join(' ').trim(),
      nextState: curState
    }
  }

  async function verifyPlaceholderParityOnDialogue(turns, planForTurn) {
    // Pass A: Unmodified `sourceOrder` across ALL parts of every turn (`0 .. readRes.parts.length - 1`)
    let stateA = createEmptySessionState()
    const histA = []
    const traceA = []
    for (let ti = 0; ti < turns.length; ti++) {
      const readRes = readVisitorMessage(turns[ti], reader)
      const turnReplies = []
      const turnWms = []
      for (let pi = 0; pi < readRes.parts.length; pi++) {
        const part = readRes.parts[pi]
        const partHist = pi > 0 ? [...histA, {turn: ti, reading: readRes.parts.slice(0, pi).flat(), calls: [], sameTurnPrefix: true}] : histA
        const res = await executeStepSequenceOnPart({
          partReading: part,
          state: stateA,
          history: partHist,
          planFn: ctx => planForTurn(ti, ctx, pi)
        })
        stateA = res.nextState
        turnWms.push(res.wmSummary)
        if (res.reply) turnReplies.push(res.reply)
      }
      stateA = {...stateA, turnIndex: ti + 1}
      histA.push({turn: ti, reading: readRes.fullReading, calls: []})
      traceA.push({wm: turnWms[0], allWms: turnWms, reply: turnReplies.join(' ').trim()})
    }

    // Pass B: Scrub EVERY `sourceOrder[i].value`, `rawTokens`, and `contentLemmas` on reading parts across ALL parts below Step 1 `Reading`!
    let stateB = createEmptySessionState()
    const histB = []
    const traceB = []
    for (let ti = 0; ti < turns.length; ti++) {
      const readRes = readVisitorMessage(turns[ti], reader)
      const turnReplies = []
      const turnWms = []
      for (let pi = 0; pi < readRes.parts.length; pi++) {
        const part = scrubReadingTokensBelowReading(readRes.parts[pi])
        assert(
          part[0].sourceOrder.every((o, idx) => o.value === `__PLACEHOLDER_${idx}__`),
          'Every token below Reading must be replaced with an opaque placeholder'
        )
        const partHist =
          pi > 0
            ? [...histB, {turn: ti, reading: readRes.parts.slice(0, pi).map(scrubReadingTokensBelowReading).flat(), calls: [], sameTurnPrefix: true}]
            : histB
        const res = await executeStepSequenceOnPart({
          partReading: part,
          state: stateB,
          history: partHist,
          planFn: ctx => planForTurn(ti, ctx, pi)
        })
        stateB = res.nextState
        turnWms.push(res.wmSummary)
        if (res.reply) turnReplies.push(res.reply)
      }
      const scrubbedFull = scrubReadingTokensBelowReading(readRes.fullReading)
      stateB = {...stateB, turnIndex: ti + 1}
      histB.push({turn: ti, reading: scrubbedFull, calls: []})
      traceB.push({wm: turnWms[0], allWms: turnWms, reply: turnReplies.join(' ').trim()})
    }

    assert.deepEqual(traceB, traceA, 'Placeholder-scrubbed reading below Reading must produce 100% identical proofs, WM wires, and replies across all parts!')
    return traceA
  }

  const findLit = (wires, sub) =>
    wires.find(w => w.type === 'vm.value' && String(get(w, 'text') ?? '').toLowerCase() === sub.toLowerCase())?.id ??
    wires.find(w => w.type === 'vm.value')?.id ??
    'arg.none'

  // Family 1: Personal facts + kin + ownerless remark guard
  const t1 = await verifyPlaceholderParityOnDialogue(
    [
      'My home is in Tartu.',
      'My grandfather Anton was a watchmaker.',
      'There is a smell of glue in the hallway.',
      'Which city is my home in?',
      "What was my grandfather's trade?"
    ],
    (ti, {wm, allVisibleWires}) => {
      if (ti <= 1) {
        return (wm.preparedFacts ?? []).map(pf => ({
          type: 'tool.session-remember',
          args: {subject: 'party.user', field: 'field.city', value: pf.id, role: 'arg.none', unit: 'arg.none'}
        }))
      }
      if (ti === 2) {
        return [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.city', value: findLit(allVisibleWires, 'glue'), role: 'arg.none', unit: 'arg.none'}}]
      }
      if (ti === 3) {
        return [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.city', role: 'arg.none'}}]
      }
      return [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: findLit(allVisibleWires, 'grandfather')}}]
    }
  )
  assert.match(t1[3].reply, /Tartu/)
  assert.match(t1[4].reply, /watchmaker/)

  // Family 2: Opus §3.7 Booking without legacy keywords ("Peruvian, ideally, close to the old mill" / "We will be five")
  const t2 = await verifyPlaceholderParityOnDialogue(
    [
      'Could you find me somewhere to eat? Peruvian, ideally, close to the old mill.',
      'We will be five.',
      'What cuisine did I choose for my booking?',
      'How many are in my party?'
    ],
    (ti, {wm}) => {
      if (ti <= 1) {
        return (wm.preparedFacts ?? []).map(pf => ({
          type: 'tool.session-remember',
          args: {subject: 'party.user', field: 'field.preference', value: pf.id, role: 'arg.none', unit: 'arg.none'}
        }))
      }
      if (ti === 2) {
        return [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.preference', role: 'arg.none'}}]
      }
      return [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.quantity', role: 'arg.none'}}]
    }
  )
  assert.match(t2[2].reply, /Peruvian/i)
  assert.match(t2[3].reply, /\b5\b/)

  // Family 3: Multi-sentence negated syllogism (`Opus §3.4`)
  const t3 = await verifyPlaceholderParityOnDialogue(
    ['No grelp is a vonn. Every tusk is a grelp.', 'Is a tusk a vonn?'],
    (ti, {wm, allVisibleWires}) => {
      if (ti === 0) {
        return [
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(allVisibleWires, 'grelp'), object: findLit(allVisibleWires, 'vonn'), prop: 'arg.none'}},
          {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(allVisibleWires, 'tusk'), object: findLit(allVisibleWires, 'grelp'), prop: 'arg.none'}}
        ]
      }
      const cId = wm.conclusions[0]?.id
      return cId ? [{type: 'tool.reason-render', args: {format: 'rout.explain', verdict: cId, focus: 'arg.none'}}] : []
    }
  )
  assert.equal(t3[1].wm.conclusions[0]?.verdict, 'no')
  assert.match(t3[1].reply, /^No\b/)

  // Family 4: Graph with `declaredEntities` & shortest-path hops
  const t4 = await verifyPlaceholderParityOnDialogue(
    [
      'Here is a network of the towns Kessel, Dorsk and Ostrow.',
      'Kessel is connected to Dorsk. Dorsk is connected to Ostrow.',
      'How many hops are in the shortest path from Kessel to Ostrow?'
    ],
    (ti, {wm, allVisibleWires}) => {
      if (ti <= 1) {
        const first = {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(allVisibleWires, 'Kessel'), object: findLit(allVisibleWires, 'Dorsk'), prop: 'arg.none'}}
        if (ti === 0) return [first] // Entity declaration only
        return [
          first,
          {type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(allVisibleWires, 'Dorsk'), object: findLit(allVisibleWires, 'Ostrow'), prop: 'arg.none'}}
        ]
      }
      const cId = wm.conclusions[0]?.id
      return cId ? [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: cId, focus: 'arg.none'}}] : []
    }
  )
  assert.equal(t4[2].wm.conclusions[0]?.answer, '2')

  // Family 5: 2D Spatial directional retraction (`Astra §4`)
  const t5 = await verifyPlaceholderParityOnDialogue(
    ['A is to the left of B.', 'A is above B.', 'A is not to the left of B.', 'Is A above B?'],
    (ti, {wm, allVisibleWires}) => {
      if (ti <= 2) {
        return [{type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(allVisibleWires, 'A'), object: findLit(allVisibleWires, 'B'), prop: 'arg.none'}}]
      }
      const cId = wm.conclusions[0]?.id
      return cId ? [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: cId, focus: 'arg.none'}}] : []
    }
  )
  assert.equal(t5[3].wm.conclusions[0]?.verdict, 'yes')

  // Family 6: Multi-turn unit-rate story arithmetic
  const t6 = await verifyPlaceholderParityOnDialogue(
    ['Soren charges $24 an hour for tutoring.', 'On Tuesday, he tutored for 45 minutes.', 'How much did he earn?'],
    (ti, {wm, allVisibleWires}) => {
      if (ti <= 1) {
        return [{type: 'tool.reason-assert', args: {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: findLit(allVisibleWires, 'Soren'), object: findLit(allVisibleWires, 'tutoring'), prop: 'arg.none'}}]
      }
      const cId = wm.conclusions[0]?.id
      return cId ? [{type: 'tool.reason-render', args: {format: 'rout.answer', verdict: cId, focus: 'arg.none'}}] : []
    }
  )
  assert.equal(t6[2].wm.conclusions[0]?.answer, '$18')
})

test('Commit 1.5B (4): Astra §3 Typed-Relation Label-Swap Proof Isomorphism with Zero Ordered Words', () => {
  const buildWorld = ([e1, e2, e3]) => {
    let rs = createEmptySessionState().reasonState
    rs = applyReasonAssert(rs, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: e1, object: e2}).reason
    rs = applyReasonAssert(rs, {rel: 'rel.is_a', polarity: 'mod.neg', weight: 'wt.never', subject: e2, object: e3}).reason
    return solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.is_a', subject: e1, object: e3})
  }

  const wA = buildWorld(['Zorla', 'stell', 'wump'])
  const wB = buildWorld(['EntityAlpha', 'KindBeta', 'KindGamma'])
  assert.equal(wA.verdict, 'no')
  assert.equal(wB.verdict, 'no')
  assert.equal(wA.steps.length, 2)
  assert.equal(wB.steps.length, 2)
  const normB = wB.steps.map(s =>
    s.replaceAll(/EntityAlpha/gi, 'Zorla').replaceAll(/KindBeta/gi, 'stell').replaceAll(/KindGamma/gi, 'wump')
  )
  assert.deepEqual(
    normB.map(s => s.toLowerCase()),
    wA.steps.map(s => s.toLowerCase())
  )
})

test('Commit 2D-2 / Astra §4: Renamed-entity multi-part live-policy isomorphism tracking policy decisions vs tool resolutions separately', async () => {
  const {config, reader, kb} = await getEnv()
  const {createVsaModel} = await import('../src/vsa/network.mjs')
  const {createCognitiveSession} = await import('../src/cognitive/loop.mjs')
  const archivePath = resolve(import.meta.dirname, '../weights/vsallm-runA.zip')
  if (!existsSync(archivePath)) return
  const buf = readFileSync(archivePath)
  const policy = await createVsaModel({
    archiveBytes: buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
    config
  })

  async function runMultiPartDialogue([n1, n2, n3, city]) {
    const sess = createCognitiveSession({policy, config, reader, kb, enableDeduction: true})
    const t1 = await sess.send(`${n1} is taller than ${n2}. ${n2} is taller than ${n3}.`)
    const t2 = await sess.send(`I live in ${city}. Is ${n3} taller than ${n1}?`)
    assert.ok(t2.exchange.partTraces.length >= 2, 'Expected >= 2 parts in multi-part turn')
    const idxMap = new Map([[n1.toLowerCase(), 'E1'], [n2.toLowerCase(), 'E2'], [n3.toLowerCase(), 'E3']])
    const premiseShape = sess
      .getState()
      .reasonState.premises.filter(p => p && !p.retracted && p.rel === 'more_than')
      .map(p => `${idxMap.get(p.subject) || p.subject}>${idxMap.get(p.object) || p.object}`)
      .sort()
    return {
      reply1: t1.replyText,
      reply2: t2.replyText,
      premiseShape,
      policyOps2: t2.exchange.partTraces.map(pt => pt.steps.map(st => st.action)),
      toolResolutions1: t1.exchange.outcomes.flatMap(o => (o.resolutions ?? []).map(r => `${r.slot}:${r.evidence}`)),
      toolResolutions2: t2.exchange.outcomes.flatMap(o => (o.resolutions ?? []).map(r => `${r.slot}:${r.evidence}`))
    }
  }

  const runA = await runMultiPartDialogue(['Zorvel', 'Brimak', 'Taldor', 'Krevon'])
  const runB = await runMultiPartDialogue(['Vaelin', 'Torveth', 'Kaelum', 'Passau'])
  const runC = await runMultiPartDialogue(['Mabli', 'Iorwerth', 'Gwilym', 'Bergen'])

  assert.deepEqual(runA.premiseShape, ['E1>E2', 'E2>E3'])
  assert.deepEqual(runB.premiseShape, ['E1>E2', 'E2>E3'])
  assert.deepEqual(runC.premiseShape, ['E1>E2', 'E2>E3'])
  assert.deepEqual(runB.policyOps2, runA.policyOps2, 'Live policy op sequence across multi-part turns must be invariant under entity renaming')
  const allowedTurn1Resolutions = new Set([
    'object:strong:align-same-clause-complement',
    'sibling_clause:fallback:rest-of-request-sibling-comparative'
  ])
  for (const r of [...runA.toolResolutions1, ...runB.toolResolutions1, ...runC.toolResolutions1]) {
    assert.equal(allowedTurn1Resolutions.has(r), true, `Unexpected Turn-1 resolution tag: ${r}`)
  }
  assert.deepEqual(runB.toolResolutions2, runA.toolResolutions2)
  assert.match(runA.reply2, /\bNo\b/i)
  assert.match(runB.reply2, /\bNo\b/i)
  assert.match(runC.reply2, /\bNo\b/i)
})
