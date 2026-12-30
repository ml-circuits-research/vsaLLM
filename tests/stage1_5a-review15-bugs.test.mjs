// Commit 1.5A Regression Suite (`tests/stage1_5a-review15-bugs.test.mjs`).
// Covers all Review #15 bypass, state, retraction, negation, relation-preservation,
// implicit-color, overtime-rate, and browser-shard-retry bugs (`Opus §2.5, §3.1, §3.3, §3.4`; `Astra §2, §4, §5`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {
  openSyntaxReader,
  readVisitorMessage,
  buildPartInputWires,
  extractReadingClauses,
  projectPartReading
} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import * as loopMod from '../src/cognitive/loop.mjs'
import {runCognitiveTurn} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {createBrowserCatalog} from '../src/kb/catalog-browser.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const V4_WEIGHTS_PATH = resolve(ROOT, 'weights/vsallm-runA.zip')

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  let v4Model = null
  if (existsSync(V4_WEIGHTS_PATH)) {
    const buf = readFileSync(V4_WEIGHTS_PATH)
    const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
    v4Model = await createVsaModel({archiveBytes: ab, wasmBytes, config})
  }
  sharedEnv = {config, reader, kb, v4Model}
  return sharedEnv
}

const scriptedPolicy = planFn => ({
  mode: 'test-scripted',
  begin(ctx) {
    const plan = planFn(ctx)
    let i = 0
    return () => (i < plan.length ? {call: plan[i++], stop: false} : {call: null, stop: true})
  }
})

test('Commit 1.5A (1): `commitPartReadingEntitiesAndStory` STOP bypass is deleted; `STOP` & `dialog-say` never mutate `sessionState`', async () => {
  assert.equal(loopMod.commitPartReadingEntitiesAndStory, undefined)
  const {config, reader, kb} = await getEnv()

  const stopPolicy = scriptedPolicy(() => [])
  let state = createEmptySessionState()
  let history = createEmptyHistory()

  const t1 = await runCognitiveTurn({
    message: 'Here is a network of the towns Kessel, Dorsk and Ostrow. Clara earns $20 an hour painting murals.',
    policy: stopPolicy,
    reader,
    kb,
    config,
    sessionState: state,
    history
  })
  assert.equal(t1.sessionState.toldFacts.length, 0, 'STOP must leave sessionState.toldFacts completely empty')

  const sayPolicy = scriptedPolicy(() => [{type: 'tool.dialog-say', args: {act: 'act.plain', about: 'arg.none'}}])
  const t2 = await runCognitiveTurn({
    message: 'Today she painted for 90 minutes.',
    policy: sayPolicy,
    reader,
    kb,
    config,
    sessionState: t1.sessionState,
    history: t1.history
  })
  assert.equal(t2.sessionState.toldFacts.length, 0, 'tool.dialog-say must not commit story or entity records')
})

test('Commit 1.5A (2): Ownerless remark never overwrites visitor personal fact & `"From now on your name is Marigold."` names assistant (`Opus §3.1`)', async () => {
  const {config, reader, kb, v4Model} = await getEnv()

  let state = createEmptySessionState()
  let history = createEmptyHistory()
  const policy =
    v4Model ??
    scriptedPolicy(({inputWires, workingMemory: wm}, ti) => {
      const firstVal = inputWires.find(w => w.type === 'vm.value')?.id ?? 'arg.none'
      const pf = wm.preparedFacts?.[0]
      return [
        {
          type: 'tool.session-remember',
          args: {subject: 'party.user', field: 'field.location', value: pf?.id ?? firstVal, role: 'arg.none', unit: 'arg.none'}
        }
      ]
    })

  const r1 = await runCognitiveTurn({
    message: 'My home is in Tartu.',
    policy,
    reader,
    kb,
    config,
    sessionState: state,
    history
  })
  state = r1.sessionState
  history = r1.history

  const r2 = await runCognitiveTurn({
    message: 'There is a smell of glue in the hallway.',
    policy,
    reader,
    kb,
    config,
    sessionState: state,
    history
  })
  state = r2.sessionState
  history = r2.history
  assert.doesNotMatch(r2.replyText, /glue/i, 'Ownerless remark must never be stored as home city glue')

  const r3 = await runCognitiveTurn({
    message: 'From now on your name is Marigold.',
    policy,
    reader,
    kb,
    config,
    sessionState: state,
    history
  })
  state = r3.sessionState
  history = r3.history
  assert.doesNotMatch(r3.replyText, /glue/i)
  assert.match(r3.replyText, /Marigold/)

  // Verify visitor home is still Tartu and assistant name is Marigold
  const activePersonal = state.toldFacts.filter(tf => tf.active !== false && tf.factRecord)
  assert.ok(activePersonal.some(tf => /Tartu/i.test(tf.object)), 'Home in Tartu must remain intact')
  assert.ok(
    activePersonal.some(tf => tf.subjectParty === 'assistant' && tf.rel === 'name' && tf.object === 'Marigold'),
    'Assistant name Marigold must be stored cleanly'
  )
})

test('Commit 1.5A (3): Directional spatial retraction without `B`/`BB` substring collision & projected `reasonState.premises` (`Astra §4`)', async () => {
  const {config, reader, kb} = await getEnv()

  let state = createEmptySessionState()
  let history = createEmptyHistory()

  const assertTurn = async msg => {
    const res = await runCognitiveTurn({
      message: msg,
      policy: scriptedPolicy(({inputWires}) => {
        const vals = inputWires.filter(w => w.type === 'vm.value')
        const sId = vals[0]?.id ?? 'arg.none'
        const oId = vals.at(-1)?.id ?? sId
        const isNeg = /\bnot\b/i.test(msg)
        return [
          {
            type: 'tool.reason-assert',
            args: {
              rel: 'rel.at_loc',
              polarity: isNeg ? 'mod.neg' : 'mod.pos',
              weight: 'wt.all',
              subject: sId,
              object: oId,
              prop: vals[1]?.id ?? oId
            }
          }
        ]
      }),
      reader,
      kb,
      config,
      sessionState: state,
      history
    })
    state = res.sessionState
    history = res.history
    return res
  }

  await assertTurn('A is to the left of B.')
  await assertTurn('A is above B.')
  await assertTurn('A is to the left of BB.')
  await assertTurn('A is not to the left of B.')

  // Verify every assertion has `{id, rel, args, direction, polarity, author, turn}` and `supersededBy` points to the retraction record
  const leftB = state.toldFacts.find(tf => tf.premiseRecord && tf.args?.[0] === 'A' && tf.args?.[1] === 'B' && tf.direction === 'left' && tf.polarity > 0)
  const aboveB = state.toldFacts.find(tf => tf.premiseRecord && tf.args?.[0] === 'A' && tf.args?.[1] === 'B' && tf.direction === 'above' && tf.polarity > 0)
  const leftBB = state.toldFacts.find(tf => tf.premiseRecord && tf.args?.[0] === 'A' && tf.args?.[1] === 'BB' && tf.direction === 'left' && tf.polarity > 0)
  const retractLeftB = state.toldFacts.find(tf => tf.premiseRecord && tf.args?.[0] === 'A' && tf.args?.[1] === 'B' && tf.direction === 'left' && tf.polarity < 0)

  assert.ok(leftB && retractLeftB, 'Both original assertion and retraction record must exist in toldFacts')
  assert.equal(leftB.active, false, 'A left of B must be deactivated')
  assert.equal(leftB.supersededBy, retractLeftB.id, 'supersededBy must point to the saved retraction toldFact ID')
  assert.equal(aboveB?.active, true, 'Orthogonal edge A above B must remain active!')
  assert.equal(leftBB?.active, true, 'A left of BB must NOT collide via substring matching with B!')
  assert.equal(aboveB.author, 'visitor')
  assert.equal(typeof aboveB.turn, 'number')

  // Verify `reasonState.premises` matches active `toldFacts` projection
  assert.ok(state.reasonState.premises.some(p => p.toldFactId === aboveB.id))
  assert.ok(state.reasonState.premises.some(p => p.toldFactId === leftBB.id))
  assert.ok(!state.reasonState.premises.some(p => p.toldFactId === leftB.id))

  // Verify `Is A above B?` -> `yes` and `Is A to the left of BB?` -> `yes` while `Is A to the left of B?` is not `yes`
  const qAbove = readVisitorMessage('Is A above B?', reader).parts[0]
  const wmAbove = await buildWorkingMemory({sessionState: state, history, partReading: qAbove, kb, enableDeduction: true})
  assert.equal(wmAbove.conclusions[0]?.verdict, 'yes')

  const qLeftBB = readVisitorMessage('Is A to the left of BB?', reader).parts[0]
  const wmLeftBB = await buildWorkingMemory({sessionState: state, history, partReading: qLeftBB, kb, enableDeduction: true})
  assert.equal(wmLeftBB.conclusions[0]?.verdict, 'yes')
})

test('Commit 1.5A (4): Multi-sentence universal negation preserves `"No"` in BOTH orders & shows BOTH proof steps (`Opus §3.4`)', async () => {
  const {config, reader, kb, v4Model} = await getEnv()

  for (const premiseTurn of [
    'No grelp is a vonn. Every tusk is a grelp.',
    'Every tusk is a grelp. No grelp is a vonn.'
  ]) {
    let state = createEmptySessionState()
    let history = createEmptyHistory()
    const policy =
      v4Model ??
      scriptedPolicy(({inputWires}) => {
        const vals = inputWires.filter(w => w.type === 'vm.value')
        return [
          {
            type: 'tool.reason-assert',
            args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: vals[0]?.id ?? 'arg.none', object: vals[1]?.id ?? 'arg.none', prop: 'arg.none'}
          }
        ]
      })

    const t1 = await runCognitiveTurn({
      message: premiseTurn,
      policy,
      reader,
      kb,
      config,
      sessionState: state,
      history
    })
    state = t1.sessionState
    history = t1.history

    const qPolicy =
      v4Model ??
      scriptedPolicy(({inputWires}) => [
        {
          type: 'tool.reason-query',
          args: {
            op: 'rop.check',
            rel: 'rel.is_a',
            subject: 'register.reason.subject',
            object: inputWires.find(w => /vonn/i.test(w.id))?.id ?? 'arg.none',
            prop: 'arg.none'
          }
        },
        {type: 'tool.reason-render', args: {verdict: 'verdict.1', format: 'rout.explain', focus: 'arg.none'}}
      ])

    const t2 = await runCognitiveTurn({
      message: 'Is a tusk a vonn?',
      policy: qPolicy,
      reader,
      kb,
      config,
      sessionState: state,
      history
    })
    assert.match(t2.replyText, /^No\b/i, `Expected "No" for order "${premiseTurn}", got: ${t2.replyText}`)
    assert.match(t2.replyText, /tusk.*grelp/i, `Expected tusk->grelp step in "${t2.replyText}"`)
    assert.match(t2.replyText, /grelp.*not.*vonn|vonn.*not.*grelp/i, `Expected grelp->not vonn step in "${t2.replyText}"`)
  }
})

test('Commit 1.5A (5): Negated action events (`"Ana did not pick up the key"`) never mutate object location or fall back to ConceptNet pocket (`Astra §2`)', async () => {
  const {config, reader, kb} = await getEnv()

  // Case A: Key starts in hall, Ana did not pick up the key, Ana moves to garden -> key stays in hall!
  const pReadA = readVisitorMessage(
    'The key is in the hall. Ana went to the hall. Ana did not pick up the key. Ana went to the garden. Where is the key?',
    reader
  ).parts[0]
  const wmA = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: createEmptyHistory(),
    partReading: pReadA,
    kb,
    enableDeduction: true
  })
  assert.equal(wmA.conclusions[0]?.answer?.toLowerCase(), 'hall')

  // Case B: Key never placed anywhere, Ana did not pick up the key -> unknown (NEVER ConceptNet "pocket"!)
  const pReadB = readVisitorMessage('Ana went to the kitchen. Ana did not pick up the key. Where is the key?', reader).parts[0]
  const wmB = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: createEmptyHistory(),
    partReading: pReadB,
    kb,
    enableDeduction: true
  })
  assert.equal(wmB.conclusions.length, 0, 'Unplaced story object must remain unknown, never falling back to ConceptNet pocket')
})

test('Commit 1.5A (6): `"Here is a network of the towns Kessel, ..."` strips `"towns"`, preserves `connected_to` & `binary_rel` (`Opus §3.3`, `Astra §5`)', async () => {
  const {config, reader, kb, v4Model} = await getEnv()

  const pDecl = readVisitorMessage('Here is a network of the towns Kessel, Dorsk and Ostrow.', reader).parts[0]
  const projDecl = projectPartReading(pDecl)
  assert.deepEqual([...projDecl.declaredEntities], ['Kessel', 'Dorsk', 'Ostrow'])
  const inWires = buildPartInputWires(pDecl)
  assert.ok(!inWires.wires.some(w => /towns_20Kessel/i.test(w.id)), 'Must not create merged literal.towns_20Kessel wire')

  // Sentence-straddling chunk guard ("weight 1. C is connected")
  const pWeight = readVisitorMessage('A is connected to C with weight 1. C is connected to B with weight 1.', reader).fullReading
  const wClauses = extractReadingClauses(pWeight)
  assert.equal(wClauses[1]?.subjectNP?.rawText, 'C')

  // Binary relation lemma & structure preservation ("Every cat that chases a mouse sees a dog.")
  const pBin = readVisitorMessage('Every cat that chases a mouse sees a dog.', reader).parts[0]
  const binCl = extractReadingClauses(pBin).find(c => c.verbLemma === 'see')
  assert.ok(binCl)
  assert.equal(binCl.predicate?.kind, 'binary_rel')
  assert.equal(binCl.predicate?.rel, 'see')
  assert.equal(binCl.relativeClauses?.[0]?.rel, 'chase')

  if (v4Model) {
    let state = createEmptySessionState()
    let history = createEmptyHistory()
    for (const msg of [
      'Here is a network of the towns Kessel, Dorsk and Ostrow.',
      'Kessel is connected to Dorsk. Dorsk is connected to Ostrow.'
    ]) {
      const r = await runCognitiveTurn({message: msg, policy: v4Model, reader, kb, config, sessionState: state, history})
      state = r.sessionState
      history = r.history
    }
    assert.ok(state.toldFacts.some(tf => tf.kind === 'entities' && tf.declaredEntities?.includes('Kessel')))
    assert.ok(!state.toldFacts.some(tf => /towns Kessel/i.test(tf.object || '') || /towns Kessel/i.test(tf.subject || '')))
    assert.ok(state.reasonState.premises.some(p => p.rel === 'connected_to' && /kessel/i.test(p.subject) && /dorsk/i.test(p.object)))
    assert.ok(state.reasonState.premises.some(p => p.rel === 'connected_to' && /dorsk/i.test(p.subject) && /ostrow/i.test(p.object)))
  }
})

test('Commit 1.5A (7): Possession query blocks antonym fallback (`Opus §2.5`) & no implicit color exclusion (`Astra §5`)', async () => {
  const {config, reader, kb, v4Model} = await getEnv()

  // Possession query: "I have a sister called Brindle." -> "Do I have a brother?" must NOT say "Yes — sister and brother are antonyms"
  let state = createEmptySessionState()
  let history = createEmptyHistory()
  if (v4Model) {
    const t1 = await runCognitiveTurn({
      message: 'I have a sister called Brindle.',
      policy: v4Model,
      reader,
      kb,
      config,
      sessionState: state,
      history
    })
    const t2 = await runCognitiveTurn({
      message: 'Do I have a brother?',
      policy: v4Model,
      reader,
      kb,
      config,
      sessionState: t1.sessionState,
      history: t1.history
    })
    assert.doesNotMatch(t2.replyText, /antonym|opposite/i)
    assert.doesNotMatch(t2.replyText, /^Yes\b/i)
  }

  // No implicit color mutual exclusion: "The marble is red. Is the marble blue?" -> unknown (not "No" unless an exclusion rule is stated!)
  const pColor1 = readVisitorMessage('The marble is red.', reader).parts[0]
  const pIn1 = buildPartInputWires(pColor1)
  const rAssert = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {
        rel: 'rel.has_prop',
        polarity: 'mod.pos',
        weight: 'wt.all',
        subject: pIn1.wires.find(w => /marble/i.test(w.id))?.id ?? 'arg.none',
        object: pIn1.wires.find(w => /red/i.test(w.id))?.id ?? 'arg.none',
        prop: 'arg.none'
      }
    },
    {sessionState: createEmptySessionState(), kb, inputWires: pIn1.wires, reading: pColor1}
  )
  const pColorQ = readVisitorMessage('Is the marble blue?', reader).parts[0]
  const pInQ = buildPartInputWires(pColorQ)
  const rQuery = await executeSelectedTool(
    {
      type: 'tool.reason-query',
      args: {
        op: 'rop.check',
        rel: 'rel.has_prop',
        subject: pInQ.wires.find(w => /marble/i.test(w.id))?.id ?? 'arg.none',
        object: pInQ.wires.find(w => /blue/i.test(w.id))?.id ?? 'arg.none',
        prop: 'arg.none'
      }
    },
    {sessionState: createEmptySessionState(), reasonState: rAssert.reasonState, kb, inputWires: pInQ.wires, reading: pColorQ}
  )
  assert.equal(rQuery.outcome.verdict, 'unknown', 'An object can have two colors unless an explicit exclusion rule is stated')
})

test('Commit 1.5A (8): Unstated overtime multiplier abstains instead of inventing `1.5` & failed browser shard retries cleanly (`Astra §2`)', async () => {
  const {reader, kb} = await getEnv()

  // Overtime without stated multiplier must return `verdict: 'unknown'`, never `1.5x`!
  const pOt = readVisitorMessage(
    'Maya earns $20 an hour. Any hours more than 8 hours get overtime pay. Today Maya worked 10 hours. How much did Maya earn?',
    reader
  ).parts[0]
  const wmOt = await buildWorkingMemory({
    sessionState: null,
    history: [],
    partReading: pOt,
    kb,
    enableDeduction: true
  })
  assert.equal(wmOt.conclusions[0]?.verdict, 'unknown')
  assert.notEqual(wmOt.conclusions[0]?.diff, 220, 'Must never invent 1.5x overtime ($220) when rate is unstated')

  // Browser shard transient failure returns `status: 'unavailable'` and succeeds on retry!
  let attempts = 0
  const browserCat = createBrowserCatalog({
    loadDomainShard: async domain => {
      attempts++
      if (attempts === 1) throw Error('network timeout')
      return {
        domain,
        terms: {tartu: [1, 1, [0]]},
        facts: [['k.places.tartu', 'k.places.city', {name: 'Tartu', country: 'Estonia'}, 'geonames']]
      }
    }
  })
  const firstTry = await browserCat.find('Tartu', 'knowledge.places')
  assert.equal(firstTry.status, 'unavailable')
  const secondTry = await browserCat.find('Tartu', 'knowledge.places')
  assert.equal(secondTry.status, 'found')
  assert.equal(secondTry.records[0]?.fields?.country, 'Estonia')
  assert.equal(attempts, 2)
})
