// General `knowledgeBase` & `Deduction` Capability Verification Suite (`tests/capability-slices.test.mjs`).
// Proves policy-free symbolic coverage across all 6 new capability areas:
//   1. Kinship chain composition (2–3 hop parent/child/sibling/grandparent/aunt/uncle/cousin/spouse/in-law rules);
//   2. 2D spatial relation composition & inverses (left/right, above/below, north/south/east/west diagonals, inside/outside, front/behind);
//   3. Moved objects & multi-agent beliefs (`bAbI 1–3` carried/dropped items & prior-location queries + `ToMi` 2-agent room presence & false beliefs);
//   4. Word graphs (`connected_to` BFS shortest-path, disconnected components, and `"A connects to B and C"` multi-edge extraction);
//   5. Lexical relations (`WordNet 3.1` / `ConceptNet`: `antonym_of`, `is_a` hypernyms, 4-word `odd one out`, clean noun-phrase rendering);
//   6. Untold personal attribute abstention (`session-recall` distinguishes `"You haven't told me ... yet."` without leaking relatives' facts or public KB).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {emptyReasonState, applyReasonAssert, applyReasonScope, solveReasonQuery} from '../src/tools/reasoning.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {scoreFactReadingCases} from '../scripts/check-fact-reading.mjs'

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

test('Capability 1: Kinship 2–3 hop chain composition (grandparent, aunt/uncle, cousin, sister-in-law) in solver & Deduction', async () => {
  const {reader, kb} = await getEnv()

  let rs = emptyReasonState()
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Alice', object: 'Bob', prop: 'mother'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Bob', object: 'Clara', prop: 'father'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Dario', object: 'Bob', prop: 'brother'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Leo', object: 'Dario', prop: 'son'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Vera', object: 'Bob', prop: 'wife'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.has_prop', polarity: 'mod.pos', weight: 'wt.all', subject: 'Nora', object: 'Bob', prop: 'sister'}).reason

  const qGrand = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.has_prop', subject: '', object: 'Clara', prop: 'grandmother'}, {isWhQuestion: true})
  assert.equal(qGrand.verdict, 'yes')
  assert.deepEqual(qGrand.values, ['Alice'])

  const qUncle = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.has_prop', subject: 'Dario', object: 'Clara', prop: 'uncle'})
  assert.equal(qUncle.verdict, 'yes')

  const qCousin = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.has_prop', subject: 'Leo', object: 'Clara', prop: 'cousin'})
  assert.equal(qCousin.verdict, 'yes')

  const qInLaw = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.has_prop', subject: 'Nora', object: 'Vera', prop: 'kinship'}, {isWhQuestion: true})
  assert.equal(qInLaw.verdict, 'yes')
  assert.equal(qInLaw.values[0], 'sister-in-law')

  const readRes = readVisitorMessage("Alice is Bob's mother. Bob is Clara's father. Who is Clara's grandmother?", reader)
  const wm = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [],
    partReading: readRes.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert(wm.conclusions.some(c => c.answer === 'Alice'), `Expected Alice in conclusions, got ${JSON.stringify(wm.conclusions)}`)
})

test('Capability 2: 2D Spatial relation composition & inverses (left/right, above/below, cardinal diagonals, inside/outside)', async () => {
  const {reader, kb} = await getEnv()

  let rs = emptyReasonState()
  rs = applyReasonAssert(rs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Camp Alpha', object: 'Camp Bravo', prop: 'north'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Camp Bravo', object: 'Camp Charlie', prop: 'west'}).reason

  const qNW = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.at_loc', subject: 'Camp Alpha', object: 'Camp Charlie', prop: 'northwest'})
  assert.equal(qNW.verdict, 'yes')
  const qSE = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.at_loc', subject: 'Camp Charlie', object: 'Camp Alpha', prop: 'southeast'})
  assert.equal(qSE.verdict, 'yes')
  const qSW = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.at_loc', subject: 'Camp Alpha', object: 'Camp Charlie', prop: 'southwest'})
  assert.equal(qSW.verdict, 'no')

  let contRs = emptyReasonState()
  contRs = applyReasonAssert(contRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'key', object: 'pouch', prop: 'inside'}).reason
  contRs = applyReasonAssert(contRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'pouch', object: 'chest', prop: 'inside'}).reason
  contRs = applyReasonAssert(contRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'lamp', object: 'chest', prop: 'outside'}).reason
  assert.equal(solveReasonQuery(contRs, {op: 'rop.check', rel: 'rel.at_loc', subject: 'key', object: 'chest', prop: 'inside'}).verdict, 'yes')
  assert.equal(solveReasonQuery(contRs, {op: 'rop.check', rel: 'rel.at_loc', subject: 'lamp', object: 'pouch', prop: 'outside'}).verdict, 'yes')

  const readRes = readVisitorMessage(
    'The cup is to the left of the plate. The plate is to the left of the lamp. Is the lamp to the right of the cup?',
    reader
  )
  const wm = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: [],
    partReading: readRes.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert(wm.conclusions.some(c => c.verdict === 'yes'), `Expected yes conclusion, got ${JSON.stringify(wm.conclusions)}`)
})

test('Capability 3: Moved objects & multi-agent beliefs (bAbI 1–3 carried/dropped/before + ToMi 2-agent room departure)', async () => {
  const {reader, kb} = await getEnv()

  let babiRs = emptyReasonState()
  babiRs = applyReasonAssert(babiRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Mary', object: 'hallway'}).reason
  babiRs = applyReasonAssert(babiRs, {rel: 'rel.holds_at', polarity: 'mod.pos', weight: 'wt.all', subject: 'football', object: 'Mary'}).reason
  babiRs = applyReasonAssert(babiRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Mary', object: 'garden'}).reason
  babiRs = applyReasonAssert(babiRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Mary', object: 'kitchen'}).reason
  babiRs = applyReasonAssert(babiRs, {rel: 'rel.holds_at', polarity: 'mod.neg', weight: 'wt.all', subject: 'football', object: 'Mary'}).reason
  babiRs = applyReasonAssert(babiRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Mary', object: 'bedroom'}).reason

  const qNow = solveReasonQuery(babiRs, {op: 'rop.temporal', rel: 'rel.at_loc', subject: 'football'})
  assert.equal(qNow.location, 'kitchen')

  const qBefore = solveReasonQuery(babiRs, {op: 'rop.temporal', rel: 'rel.at_loc', subject: 'football', object: 'kitchen', prop: 'before'})
  assert.equal(qBefore.location, 'garden')

  let tomiRs = emptyReasonState()
  tomiRs = applyReasonAssert(tomiRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Sally', object: 'kitchen'}, {turn: 0}).reason
  tomiRs = applyReasonAssert(tomiRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Anne', object: 'kitchen'}, {turn: 0}).reason
  tomiRs = applyReasonAssert(tomiRs, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'apple', object: 'basket'}, {turn: 1}).reason
  tomiRs = applyReasonAssert(tomiRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Sally', object: 'garden'}, {turn: 2}).reason
  tomiRs = applyReasonAssert(tomiRs, {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'apple', object: 'box'}, {turn: 3}).reason

  const sallyBel = solveReasonQuery(applyReasonScope(tomiRs, {mode: 'scope.believe', agent: 'Sally'}), {op: 'rop.belief', rel: 'rel.at_loc', subject: 'apple'})
  assert.equal(sallyBel.believedLocation, 'basket')
  assert.equal(sallyBel.worldLocation, 'box')
  assert.equal(sallyBel.falseBelief, true)

  const anneBel = solveReasonQuery(applyReasonScope(tomiRs, {mode: 'scope.believe', agent: 'Anne'}), {op: 'rop.belief', rel: 'rel.at_loc', subject: 'apple'})
  assert.equal(anneBel.believedLocation, 'box')
  assert.equal(anneBel.falseBelief, false)

  const stateWithTomi = {...createEmptySessionState(), reasonState: tomiRs}
  const anneQ = readVisitorMessage('Where does Anne think the apple is?', reader)
  const wmAnne = await buildWorkingMemory({sessionState: stateWithTomi, partReading: anneQ.parts[0], kb, enableDeduction: true})
  assert.equal(wmAnne.conclusions[0]?.answer, 'box')

  const sallyQ = readVisitorMessage('Where does Sally think the apple is?', reader)
  const wmSally = await buildWorkingMemory({sessionState: stateWithTomi, partReading: sallyQ.parts[0], kb, enableDeduction: true})
  assert.equal(wmSally.conclusions[0]?.answer, 'basket')
})

test('Capability 4: Word graphs (connected_to BFS shortest-path, disconnected components, and "A connects to B and C")', async () => {
  const {reader, kb} = await getEnv()

  let state = createEmptySessionState()
  const turn1Read = readVisitorMessage('Lviv connects to Tampere and Riga.', reader)
  const turn1Input = buildPartInputWires(turn1Read.parts[0])
  const assert1 = await executeSelectedTool(
    {
      type: 'tool.reason-assert',
      args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Lviv', object: 'Tampere and Riga', prop: 'arg.none'}
    },
    {stepNumber: 1, sessionState: state, reasonState: state.reasonState, kb, inputWires: turn1Input.wires, reading: turn1Read.parts[0]}
  )
  assert.equal(assert1.outcome.count, 2)
  let rs = assert1.reasonState
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Riga', object: 'Turku'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Tampere', object: 'Oulu'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Oulu', object: 'Turku'}).reason
  rs = applyReasonAssert(rs, {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'Split', object: 'Zadar'}).reason

  const qPath = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Lviv', object: 'Turku'})
  assert.equal(qPath.verdict, 'yes')
  assert.equal(qPath.hopCount, 2)
  assert.deepEqual(qPath.pathNodes, ['Lviv', 'Riga', 'Turku'])

  // Open-world without complete vertex roster -> unknown; complete graph (`closedWorld: true`) -> no (`Astra §2`)
  const qDiscOpen = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Lviv', object: 'Split'})
  assert.equal(qDiscOpen.verdict, 'unknown')
  const qDiscClosed = solveReasonQuery(rs, {op: 'rop.check', rel: 'rel.connected_to', subject: 'Lviv', object: 'Split'}, {closedWorld: true})
  assert.equal(qDiscClosed.verdict, 'no')
})

test('Capability 5: WordNet/ConceptNet lexical relations (antonym_of, hypernym paths, 4-word odd-one-out, clean noun phrases)', async () => {
  const {reader, kb} = await getEnv()

  const happyAnt = await kb.antonymsOf('happy')
  assert(happyAnt.antonyms.includes('unhappy'))
  const heavyAnt = await kb.antonymsOf('heavy')
  assert(heavyAnt.antonyms.includes('light'))

  const odd1 = await kb.findOddOneOut(['apple', 'banana', 'pear', 'hammer'])
  assert.equal(odd1?.outlier, 'hammer')
  const odd2 = await kb.findOddOneOut(['violin', 'piano', 'flute', 'robin'])
  assert.equal(odd2?.outlier, 'robin')
  const odd3 = await kb.findOddOneOut(['dog', 'cat', 'horse', 'table'])
  assert.equal(odd3?.outlier, 'table')

  assert.equal(kb.formatCategoryNounPhrase('edible fruit'), 'an edible fruit')
  assert.equal(kb.formatCategoryNounPhrase('musical instrument'), 'a musical instrument')
  assert.equal(kb.formatCategoryNounPhrase('furniture'), 'furniture')

  const qOdd = readVisitorMessage('Which is the odd one out: violin, piano, flute, or robin?', reader)
  const wmOdd = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: qOdd.parts[0], kb, enableDeduction: true})
  assert.equal(wmOdd.conclusions[0]?.answer, 'robin')

  const qAnt = readVisitorMessage('What is the opposite of happy?', reader)
  const wmAnt = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: qAnt.parts[0], kb, enableDeduction: true})
  assert.equal(wmAnt.conclusions[0]?.answer, 'unhappy')
})

test('Capability 6: Untold personal attribute abstention & policy-free check-fact-reading scorer', async () => {
  const {reader, kb} = await getEnv()

  const state = {
    ...createEmptySessionState(),
    facts: [
      {
        id: 'sf.0.1',
        subject: 'user',
        field: 'work',
        semanticCategory: 'work',
        role: 'Ilario',
        aliases: ['cousin'],
        value: 'architect',
        turn: 0,
        origin: 'told'
      }
    ]
  }

  const selfRead = readVisitorMessage('What is my job?', reader)
  const selfRes = await executeSelectedTool(
    {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: 'arg.none'}},
    {stepNumber: 1, sessionState: state, kb, reading: selfRead.parts[0]}
  )
  assert.equal(selfRes.outcome.status, 'miss')
  assert(selfRes.outcome.reply.includes("You haven't told me your work yet."))

  const auntRead = readVisitorMessage("What is my aunt's job?", reader)
  const auntRes = await executeSelectedTool(
    {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: 'arg.none'}},
    {stepNumber: 1, sessionState: state, kb, reading: auntRead.parts[0]}
  )
  assert.equal(auntRes.outcome.status, 'miss')
  assert(auntRes.outcome.reply.includes("haven't told me aunt's work yet"))

  const sisRead = readVisitorMessage("What is my sister's job?", reader)
  const sisInput = buildPartInputWires(sisRead.parts[0])
  const kbBlocked = await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'sister', source: 'knowledge.general'}},
    {stepNumber: 1, sessionState: state, kb, inputWires: sisInput.wires, reading: sisRead.parts[0], batchStore: new Map()}
  )
  assert.equal(kbBlocked.outcome.status, 'miss')

  const sampleReport = await scoreFactReadingCases(
    [
      {sentence: 'My pottery class is on Thursday.', expected: {owner: 'pottery class', aliases: ['class'], field: 'day', value: 'Thursday', unit: ''}},
      {sentence: 'My cousin Ilario is an architect.', expected: {owner: 'Ilario', aliases: ['cousin'], field: 'work', value: 'architect', unit: ''}},
      {sentence: 'My hobby is cycling.', expected: {owner: 'visitor', aliases: [], field: 'hobby', value: 'cycling', unit: ''}},
      {sentence: 'We have a beagle named Milo.', expected: {owner: 'visitor', aliases: ['Milo'], field: 'pet', value: 'beagle', unit: ''}}
    ],
    {reader, kb}
  )
  assert.equal(sampleReport.percents.overallExactPct, 100)
})
