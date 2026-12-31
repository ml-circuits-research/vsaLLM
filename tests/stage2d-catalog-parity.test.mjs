// Stage 2D (Commit 2D-1) Verification Suite (`tests/stage2d-catalog-parity.test.mjs`):
//   1. Exact Node-vs-Browser accessible record ID list equality (`(p ASC, id ASC)`, 64-cap) across polysemous cross-shard terms (`Astra §2`).
//   2. Automated WordNet 3.1 gloss & supersense audit on EVERY configured wire ID in `CANONICAL_KIND_ROOT_IDS`,
//      `SCALE_POSITIVE_POLE_IDS`, and `PRICE_POLE_IDS` across BOTH Node and Browser catalogs.
//   3. Sense-ID hypernym preservation (`factory != plant`, `canoe != container`, `bowl != food_or_beverage`, `affair != substance`),
//      transient `'unavailable'` non-caching across all KB levels, and `lemmatiseWord` array handling.
//   4. Elliptical follow-up focus inheritance (`"And of Mongolia?"`, `"What about a lobster?"`), `kb.guardStats()` telemetry,
//      free-wording population + sovereign country preference (`"people live in Luxembourg"`), `"opposite of generous"`,
//      and Datalog 3-arg comparative transitivity, strict asymmetry, & open WH extremum (`Opus §2.1, §2.2, §2.3, §3, §4`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, mkdtempSync, readFileSync, rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, buildPartInputWires, projectPartReading} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {executeSelectedTool} from '../src/tools/executor.mjs'
import {
  CANONICAL_KIND_ROOT_IDS,
  SCALE_POSITIVE_POLE_IDS,
  PRICE_POLE_IDS,
  GRAPH_OBJECTIVE_SENSE_IDS,
  RELATION_CONCEPT_SENSE_IDS,
  ARITHMETIC_QUERY_SENSE_IDS,
  BOOKING_SUBSLOT_SENSE_IDS,
  createKnowledgeBase,
  createBrowserCatalog,
  loadCommonsense
} from '../src/kb/index.mjs'
import {emptyReasonState, applyReasonAssert, solveReasonQuery} from '../src/tools/reasoning.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {exportKbShards} from '../scripts/export-kb-shards.mjs'

const SOPWORLDS = resolve(import.meta.dirname, '../..')
const ROOT = resolve(import.meta.dirname, '..')
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
// Local scratch archives must never select the policy exercised by npm test.
const CURRENT_ARCHIVE = resolve(ROOT, 'weights/vsallm-runA.zip')

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const config = await compileVsaLlmMenu()
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBuf})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const nodeCatalog = openNodeCatalog(CATALOG_DIR)

  const tmpShardDir = mkdtempSync(join(tmpdir(), 'vsallm-2d-shards-'))
  const shardManifest = exportKbShards({catalogDir: CATALOG_DIR, outDir: tmpShardDir})
  const readGzJson = p => {
    if (!existsSync(p)) return null
    const gz = readFileSync(p)
    return {payload: JSON.parse(gunzipSync(gz).toString('utf8')), bytes: gz.length}
  }
  const browserCatalog = createBrowserCatalog({
    commonsense: cs,
    manifest: shardManifest,
    loadDomainIndex: async domain => readGzJson(join(tmpShardDir, `${domain}.index.json.gz`)),
    loadDomainBucket: async (domain, bucket) =>
      readGzJson(join(tmpShardDir, `${domain}-b${String(bucket).padStart(2, '0')}.json.gz`)),
    loadDomainShard: async domain => readGzJson(join(tmpShardDir, `${domain}.json.gz`))
  })

  const kb = createKnowledgeBase({commonsense: cs, catalog: nodeCatalog})
  const browserKb = createKnowledgeBase({commonsense: cs, catalog: browserCatalog})
  const currentPolicy = await createVsaModel({
    archiveBytes: readFileSync(CURRENT_ARCHIVE),
    wasmBytes: wasmBuf,
    config,
    requireFitted: true
  })
  sharedEnv = {config, reader, cs, nodeCatalog, browserCatalog, kb, browserKb, currentPolicy, tmpShardDir}
  return sharedEnv
}

test.after(() => {
  if (sharedEnv?.nodeCatalog) sharedEnv.nodeCatalog.close()
  if (sharedEnv?.browserCatalog) sharedEnv.browserCatalog.close()
  if (sharedEnv?.tmpShardDir) rmSync(sharedEnv.tmpShardDir, {recursive: true, force: true})
})

test('Commit 2D-1 (1): Exact Node-vs-Browser accessible record ID list & order parity on polysemous cross-shard terms (`Astra §2`)', async () => {
  const {nodeCatalog, browserCatalog} = await getEnv()

  const probes = [
    ['right', 'knowledge.language'],
    ['light', 'knowledge.language'],
    ['generous', 'knowledge.language'],
    ['plant', 'knowledge.language'],
    ['craft', 'knowledge.language'],
    ['vessel', 'knowledge.language'],
    ['dish', 'knowledge.language'],
    ['matter', 'knowledge.language'],
    ['give', 'knowledge.language'],
    ['give', 'knowledge.procedures'],
    ['luxembourg', 'knowledge.places']
  ]

  for (const [term, domain] of probes) {
    const nodeRes = await nodeCatalog.find(term, domain)
    const browserRes = await browserCatalog.find(term, domain)
    assert.equal(nodeRes.status, 'found', `Node catalog should find ${term} in ${domain}`)
    assert.equal(browserRes.status, 'found', `Browser catalog should find ${term} in ${domain}`)
    assert.equal(nodeRes.matched, browserRes.matched, `Matched form parity for ${term} in ${domain}`)
    assert.equal(nodeRes.total, browserRes.total, `Accessible total parity for ${term} in ${domain}`)
    assert.equal(nodeRes.matchedTotal, browserRes.matchedTotal, `Raw matchedTotal parity for ${term} in ${domain}`)

    const nodeIds = nodeRes.records.map(r => r.id)
    const browserIds = browserRes.records.map(r => r.id)
    assert.deepEqual(browserIds, nodeIds, `Exact ID list & order parity failed on ${term} (${domain})`)
    assert.equal(new Set(nodeIds).size, nodeIds.length, `Zero duplicate IDs for ${term} (${domain})`)
    assert.ok(nodeIds.length <= 64, `Capped at 64 for ${term} (${domain})`)
  }

  // Specifically verify `right` (50 records across language-0/1) and `light` (46 records across language-0/1) are NOT truncated at 32!
  const rightBrowser = await browserCatalog.find('right', 'knowledge.language')
  const lightBrowser = await browserCatalog.find('light', 'knowledge.language')
  assert.ok(rightBrowser.records.length >= 45, `Expected >32 accessible records for 'right', got ${rightBrowser.records.length}`)
  assert.ok(lightBrowser.records.length >= 40, `Expected >32 accessible records for 'light', got ${lightBrowser.records.length}`)

  // Commit 2E-2 / Astra §5: Verify terms that strictly EXCEED the 64-record cap (`matchedTotal > 64`)
  // preserve exact 64-ID order, `(p ASC, id ASC)` boundary tie-breaking, and pre-cut `matchedTotal` parity!
  const over64Probes = [
    ['noun', 'knowledge.language'],
    ['verb', 'knowledge.language'],
    ['adjective', 'knowledge.language'],
    ['adverb', 'knowledge.language'],
    ['run', 'knowledge.language'],
    ['make', 'knowledge.language'],
    ['break', 'knowledge.language']
  ]
  let sawOver64 = 0
  for (const [term, domain] of over64Probes) {
    const nRes = await nodeCatalog.find(term, domain)
    const bRes = await browserCatalog.find(term, domain)
    assert.equal(nRes.status, 'found')
    assert.equal(bRes.status, 'found')
    assert.equal(bRes.matchedTotal, nRes.matchedTotal, `Pre-cut matchedTotal mismatch on >64 probe '${term}'`)
    assert.equal(bRes.total, nRes.total, `Post-cut total mismatch on >64 probe '${term}'`)
    if (nRes.matchedTotal > 64) {
      sawOver64++
      assert.equal(nRes.records.length, 64)
      assert.equal(bRes.records.length, 64)
    }
    assert.deepEqual(
      bRes.records.map(r => r.id),
      nRes.records.map(r => r.id),
      `Exact 64-ID boundary order mismatch on '${term}'`
    )
  }
  assert.ok(sawOver64 >= 3, `Expected at least 3 probes to exceed 64 matched records, got ${sawOver64}`)
})

test('Commit 2D-1 (2): Automated WordNet 3.1 gloss & supersense audit on EVERY configured wire ID across Node & Browser catalogs', async () => {
  const {nodeCatalog, browserCatalog} = await getEnv()

  const allConfiguredIds = new Set([
    ...Object.values(CANONICAL_KIND_ROOT_IDS).flat(),
    ...Object.values(SCALE_POSITIVE_POLE_IDS).flat(),
    ...Object.values(PRICE_POLE_IDS),
    ...Object.values(GRAPH_OBJECTIVE_SENSE_IDS).flat(),
    ...Object.values(RELATION_CONCEPT_SENSE_IDS).flatMap(x => x.ids),
    ...Object.values(ARITHMETIC_QUERY_SENSE_IDS).flat(),
    ...Object.values(BOOKING_SUBSLOT_SENSE_IDS).flat()
  ])
  assert.equal(allConfiguredIds.size, 148, 'Exact count of all distinct configured k.words sense IDs across the 7 tables (incl. Review 19 livelihood & distress roots)')

  const recordById = new Map()
  for (const wireId of allConfiguredIds) {
    const m = /^k\.words\.([a-z0-9_-]+)\.(noun|verb|adjective|adverb)\.(\d+)$/.exec(wireId)
    assert.ok(m, `Malformed SOPLang wire ID: ${wireId}`)
    const lemma = m[1].replace(/_/g, ' ')
    const wantPos = m[2]
    const wantN = Number(m[3])

    const nRes = await nodeCatalog.find(lemma, 'knowledge.language')
    const bRes = await browserCatalog.find(lemma, 'knowledge.language')
    const nHit = (nRes.records ?? []).find(r => r.id === wireId)
    const bHit = (bRes.records ?? []).find(r => r.id === wireId)
    assert.ok(nHit, `Configured wire ID ${wireId} missing in Node catalog`)
    assert.ok(bHit, `Configured wire ID ${wireId} missing in Browser catalog`)
    assert.equal(nHit.fields.pos, wantPos)
    assert.equal(Number(nHit.fields.n), wantN)
    assert.equal(bHit.fields.supersense, nHit.fields.supersense)
    recordById.set(wireId, nHit)
  }

  // Mandatory domain sense assertions (`Astra §2` + Gloss Audit Gate):
  // 1. `plant`: botanical organism (`plant.noun.2`), NOT industrial factory (`plant.noun.1`)
  const plantRec = recordById.get('k.words.plant.noun.2')
  assert.match(String(plantRec.fields.gloss), /botany|living organism/i)
  assert.doesNotMatch(String(plantRec.fields.gloss), /industrial|labor|factory/i)

  // 2. `vehicle`: `craft.noun.2` (`noun.artifact` vehicle), NOT skill/occupation (`craft.noun.1`)
  const craftRec = recordById.get('k.words.craft.noun.2')
  assert.equal(craftRec.fields.supersense, 'noun.artifact')
  assert.match(String(craftRec.fields.gloss), /vehicle/i)

  // 3. `container`: `vessel.noun.3` (`noun.artifact` container), NOT blood vessel (`vessel.noun.1`)
  const vesselRec = recordById.get('k.words.vessel.noun.3')
  assert.equal(vesselRec.fields.supersense, 'noun.artifact')
  assert.match(String(vesselRec.fields.gloss), /container/i)

  // 4. `food_or_beverage`: `dish.noun.2` (`noun.food`), NOT crockery (`dish.noun.1`)
  const dishRec = recordById.get('k.words.dish.noun.2')
  assert.equal(dishRec.fields.supersense, 'noun.food')
  assert.match(String(dishRec.fields.gloss), /food/i)

  // 5. `substance`: `matter.noun.3` (physical mass/space) & `gas.noun.2` (`noun.substance`), NOT cognitive concern/topic
  const matterRec = recordById.get('k.words.matter.noun.3')
  assert.match(String(matterRec.fields.gloss), /mass|occupies space/i)
  assert.notEqual(matterRec.fields.supersense, 'noun.cognition')
  const gasRec = recordById.get('k.words.gas.noun.2')
  assert.equal(gasRec.fields.supersense, 'noun.substance')

  // 6. Additional sense fixes verified by gloss audit (`2D-1` + `2D-3` Blocker 3):
  const creatorRec = recordById.get('k.words.creator.noun.2')
  assert.match(String(creatorRec.fields.gloss), /person who grows or makes or invents/i)
  const facRec = recordById.get('k.words.facility.noun.1')
  assert.equal(facRec.fields.supersense, 'noun.artifact')
  const mercRec = recordById.get('k.words.mercantile_establishment.noun.1')
  assert.equal(mercRec.fields.supersense, 'noun.artifact')
  const remDiffRec = recordById.get('k.words.remainder.noun.3')
  assert.equal(remDiffRec.fields.supersense, 'noun.quantity')
  assert.match(String(remDiffRec.fields.gloss), /remains after subtraction|subtrahend/i)
  const munRec = recordById.get('k.words.municipality.noun.2')
  assert.notEqual(munRec.fields.supersense, 'noun.act')
})

test('Commit 2D-1 (3): Sense-ID hypernym disambiguation, transient `unavailable` non-caching, and `lemmatiseWord` array fix', async () => {
  const {kb, reader, cs} = await getEnv()

  // Sense-ID preservation across polysemous hypernyms (`Astra §2`):
  assert.equal(await kb.isKindOf('oak', 'plant'), true)
  assert.equal(await kb.isKindOf('k.words.plant.noun.2', 'plant'), true)
  assert.equal(await kb.isKindOf('k.words.plant.noun.1', 'plant'), false, 'Industrial factory sense must never match flora')
  assert.equal(await kb.isKindOf('factory', 'plant'), false, 'Factory (`is_a: plant.noun.1`) must never match flora')

  assert.equal(await kb.isKindOf('canoe', 'vehicle'), true)
  assert.equal(await kb.isKindOf('canoe', 'container'), false, 'Watercraft (`vessel.noun.2`) must never match container (`vessel.noun.3`)')
  assert.equal(await kb.isKindOf('bowl', 'container'), true)
  assert.equal(await kb.isKindOf('bowl', 'food_or_beverage'), false, 'Tableware (`dish.noun.1`) must never match food (`dish.noun.2`)')
  assert.equal(await kb.isKindOf('stew', 'food_or_beverage'), true)
  assert.equal(await kb.isKindOf('affair', 'substance'), false, 'Cognitive concern (`matter.noun.1`) must never match physical substance (`matter.noun.3`)')
  assert.equal(await kb.isKindOf('water', 'substance'), true)
  assert.equal(await kb.isKindOf('architect', 'occupation'), true)

  // Transient `'unavailable'` failure MUST NOT poison `findCache`, `sensesCache`, or `kindOfCache`!
  let shouldFail = true
  const flakyBrowserCatalog = createBrowserCatalog({
    commonsense: cs,
    loadDomainIndex: async domain => {
      if (shouldFail) throw new Error('Simulated transient network failure')
      const p = join(sharedEnv.tmpShardDir, `${domain}.index.json.gz`)
      return existsSync(p) ? JSON.parse(gunzipSync(readFileSync(p)).toString('utf8')) : null
    },
    loadDomainBucket: async (domain, bucket) => {
      if (shouldFail) throw new Error('Simulated transient network failure')
      const p = join(sharedEnv.tmpShardDir, `${domain}-b${String(bucket).padStart(2, '0')}.json.gz`)
      return existsSync(p) ? JSON.parse(gunzipSync(readFileSync(p)).toString('utf8')) : null
    },
    loadDomainShard: async domain => {
      if (shouldFail) throw new Error('Simulated transient network failure')
      const p = join(sharedEnv.tmpShardDir, `${domain}.json.gz`)
      return existsSync(p) ? JSON.parse(gunzipSync(readFileSync(p)).toString('utf8')) : null
    }
  })
  const flakyKb = createKnowledgeBase({commonsense: null, catalog: flakyBrowserCatalog})

  const unavailableRes = await flakyKb.find('generous', 'knowledge.language')
  assert.equal(unavailableRes.status, 'unavailable')
  assert.equal(await flakyKb.isKindOf('stew', 'food_or_beverage'), false)

  // Flip network back online: previously unavailable queries must succeed immediately (zero stale empty cache!)
  shouldFail = false
  const recoveredRes = await flakyKb.find('generous', 'knowledge.language')
  assert.equal(recoveredRes.status, 'found')
  assert.equal(await flakyKb.isKindOf('stew', 'food_or_beverage'), true)
  const antAfterRecovery = await flakyKb.antonymsOf('generous')
  assert.ok(antAfterRecovery.antonyms.includes('stingy'))

  // `questionMatchesKbField` (`lemmatiseWord` array iteration)
  const popProj = projectPartReading(readVisitorMessage('Roughly how many people live in Luxembourg, any idea?', reader).parts[0])
  assert.equal(await kb.questionMatchesKbField('kb.population', popProj), true)
  const popInProj = projectPartReading(readVisitorMessage('How many inhabitants are in Luxembourg?', reader).parts[0])
  assert.equal(await kb.questionMatchesKbField('kb.population', popInProj), true)
})

test('Commit 2D-1 (4): Elliptical follow-ups, `guardStats()`, sovereign country preference, `"opposite of generous"`, and Datalog comparative chains', async () => {
  const {config, reader, kb, currentPolicy} = await getEnv()
  kb.guardStats().reset()

  // 1. Sovereign country preference on `"Luxembourg"` (`Opus §2.3`)
  const luxBatch = await kb.find('Luxembourg', 'knowledge.places')
  const luxPop = kb.get({...luxBatch, query: 'Luxembourg'}, 'kb.population', 'direction.value')
  assert.equal(luxPop.status, 'found')
  assert.equal(luxPop.values.length, 1, `Expected single sovereign country population for Luxembourg, got: ${JSON.stringify(luxPop.values)}`)
  assert.match(luxPop.body, /The population of Luxembourg is 619,896\./)

  // 2. Direct `kb.antonym` extraction on `"generous"` (`Opus §3`)
  const genBatch = await kb.find('generous', 'knowledge.language')
  const genAnt = kb.get({...genBatch, query: 'generous'}, 'kb.antonym')
  assert.equal(genAnt.status, 'found')
  assert.equal(genAnt.values[0], 'stingy')
  assert.ok(!genAnt.values.includes('generous'))

  if (currentPolicy) {
    // 3. Elliptical follow-up #1: "What is the capital of Chile?" -> "And of Mongolia?" (`Opus §2.2`)
    const sCap = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const tChile = await sCap.send('What is the capital of Chile?')
    assert.match(tChile.replyText, /Santiago/i)
    const tMongolia = await sCap.send('And of Mongolia?')
    assert.match(tMongolia.replyText, /Ulaanbaatar/i)

    // 4. Elliptical follow-up #2: "How many legs does a spider have?" -> "What about a lobster?" (`Opus §2.2`)
    const sLegs = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const tSpider = await sLegs.send('How many legs does a spider have?')
    assert.match(tSpider.replyText, /\b8\b/)
    const tLobster = await sLegs.send('What about a lobster?')
    assert.match(tLobster.replyText, /\b10\b/)

    const stats = kb.guardStats()
    assert.ok(stats.checked >= 4)
    assert.ok(stats.focusInherited >= 2)
    assert.equal(stats.checked, stats.passed + stats.blocked)

    // 5. Free-wording population on Luxembourg (`Opus §2.3`)
    const sLux = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const tLux = await sLux.send('Roughly how many people live in Luxembourg, any idea?')
    assert.match(tLux.replyText, /619,896/)
    assert.doesNotMatch(tLux.replyText, /Multiple records match/i)

    // 6. `"What is the opposite of generous?"` (`Opus §3`)
    const sGen = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const tGen = await sGen.send('What is the opposite of generous?')
    assert.match(tGen.replyText, /stingy/i)

    // 7. Comparative chain transitivity, strict asymmetry, & open WH extremum (`Opus §2.1`) — multi-turn & single-turn
    const sComp = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    await sComp.send('Mabli is taller than Iorwerth. Iorwerth is taller than Gwilym.')
    const tFwd = await sComp.send('Is Mabli taller than Gwilym?')
    assert.match(tFwd.replyText, /^Yes\b/i)
    const tRev = await sComp.send('Is Gwilym taller than Mabli?')
    assert.match(tRev.replyText, /^No\b/i)
    const tInv = await sComp.send('Is Gwilym shorter than Mabli?')
    assert.match(tInv.replyText, /^Yes\b/i)
    const tWh = await sComp.send('Who is shorter?')
    assert.match(tWh.replyText, /Gwilym/i)

    const sComp1 = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const tSingleFwd = await sComp1.send('Mabli is taller than Iorwerth. Iorwerth is taller than Gwilym. Is Mabli taller than Gwilym?')
    assert.match(tSingleFwd.replyText, /^Yes\b/i)
    const sComp2 = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const tSingleRev = await sComp2.send('Mabli is taller than Iorwerth. Iorwerth is taller than Gwilym. Is Gwilym taller than Mabli?')
    assert.match(tSingleRev.replyText, /^No\b/i)
  }

  // Also verify field-inheritance fallback when a verbless elliptical follow-up passes `kb.other`
  const qEllip = readVisitorMessage('And of Mongolia?', reader).parts[0]
  const inEllip = buildPartInputWires(qEllip)
  const bsEllip = new Map()
  const stWithFocus = {
    ...createEmptySessionState(),
    knowledgeFocus: {field: 'kb.capital', term: 'Santiago', queriedTerm: 'Chile', source: 'knowledge.places'}
  }
  await executeSelectedTool(
    {type: 'tool.knowledge-find', args: {query: 'Mongolia', source: 'knowledge.places'}},
    {stepNumber: 1, sessionState: stWithFocus, inputWires: inEllip.wires, reading: qEllip, batchStore: bsEllip, kb}
  )
  const gEllip = await executeSelectedTool(
    {type: 'tool.knowledge-get', args: {batch: '@b1', field: 'kb.other', direction: 'direction.out'}},
    {stepNumber: 2, sessionState: stWithFocus, inputWires: inEllip.wires, reading: qEllip, batchStore: bsEllip, kb}
  )
  assert.equal(gEllip.outcome.status, 'found')
  assert.equal(gEllip.outcome.field, 'kb.capital')
  assert.match(gEllip.outcome.reply, /Ulaanbaatar/i)
  assert.equal(gEllip.outcome.resolutions?.[0]?.evidence, 'strong:elliptical-followup-history-focus-field')

  // Verify workingMemory retrieval also surfaces inherited-field knowledge lookup on elliptical follow-up turns
  const wmEllip = await buildWorkingMemory({
    sessionState: stWithFocus,
    history: [],
    partReading: qEllip,
    kb,
    enableDeduction: true
  })
  assert.ok(wmEllip.facts.some(f => /mongolia/i.test(f.subject) && f.relation === 'capital' && /ulaanbaatar/i.test(f.value)))
})

test('Commit 2D-2 (5): Per-owner arithmetic ledgers, per-clause `N containers of M`, fractions, spoken clocks, minimal proof DAG & `"Goodbye!"` guard', async () => {
  const {config, reader, kb, currentPolicy} = await getEnv()

  // 1. Per-(owner, item, unit) ledgers: "Ana has 4 apples. Dan has 7 apples. How many apples does Ana have?" -> 4 apples (zero unused_quantity!)
  const pAna = readVisitorMessage('Ana has 4 apples. Dan has 7 apples. How many apples does Ana have?', reader).parts[0]
  const wmAna = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pAna, kb, enableDeduction: true})
  assert.equal(wmAna.doubts.some(d => d.kind === 'unused_quantity'), false)
  assert.equal(wmAna.conclusions[0]?.diff, 4)
  assert.match(wmAna.conclusions[0]?.answer ?? '', /^4\b/)

  // 2. Per-clause `N containers of M` + change-of-state spoilage: "Ambrus packed 5 crates of 12 lemons and 7 lemons went bad. How many good lemons are there?" -> 53
  const pAmbrus = readVisitorMessage('Ambrus packed 5 crates of 12 lemons and 7 lemons went bad. How many good lemons are there?', reader).parts[0]
  const wmAmbrus = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pAmbrus, kb, enableDeduction: true})
  assert.equal(wmAmbrus.doubts.some(d => d.kind === 'unused_quantity'), false)
  assert.equal(wmAmbrus.conclusions[0]?.diff, 53)

  // 3. Anaphoric `"a quarter of them"` across split parts: "Hanne had 40 marbles and gave a quarter of them away. How many are left?" -> 30
  const rrHanne = readVisitorMessage('Hanne had 40 marbles and gave a quarter of them away. How many are left?', reader)
  const histHanne = rrHanne.parts.length > 1
    ? [{turn: 0, reading: rrHanne.parts.slice(0, -1).flat(), calls: [], sameTurnPrefix: true}]
    : []
  const wmHanne = await buildWorkingMemory({
    sessionState: createEmptySessionState(),
    history: histHanne,
    partReading: rrHanne.parts.at(-1),
    kb,
    enableDeduction: true
  })
  assert.equal(wmHanne.conclusions[0]?.diff, 30)

  // 4. Multi-adjective `sToks.slice(1, -1)` + `sToks.at(-1)` (`Astra §4`)
  const pPizza = readVisitorMessage(
    'Nadia ordered 2 large thin pizzas and 3 small thick pizzas. A large thin pizza has 12 slices. A small thick pizza has 6 slices. How many slices are there?',
    reader
  ).parts[0]
  const wmPizza = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pPizza, kb, enableDeduction: true})
  assert.equal(wmPizza.conclusions[0]?.diff, 42)

  // 5. Spoken clock times (`"twenty past five"` -> 5:20, `"quarter to six"` -> 5:45, `"half past four"` -> 4:30) + 100 minutes -> 7:00 (`Opus §3`)
  assert.equal(kb.parseClockTime('twenty past five')?.formatted, '5:20')
  assert.equal(kb.parseClockTime('quarter to six')?.formatted, '5:45')
  assert.equal(kb.parseClockTime('half past four')?.formatted, '4:30')
  const pMatch = readVisitorMessage('The match begins at twenty past five and runs for 100 minutes. When does it finish?', reader).parts[0]
  const wmMatch = await buildWorkingMemory({sessionState: createEmptySessionState(), partReading: pMatch, kb, enableDeduction: true})
  assert.equal(wmMatch.conclusions[0]?.answer, '7:00')
  if (currentPolicy) {
    const sMatch = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const rMatch = await sMatch.send('The match begins at twenty past five and runs for 100 minutes. When does it finish?')
    assert.match(rMatch.replyText, /\b7:00\b/)
  }

  // 6. Minimal proof-path premises: unrelated `"Rain is in shed"` must NEVER leak into `"Where is my office?" -> "Leuven"` (`Opus §3.1`)
  let rsLoc = emptyReasonState()
  rsLoc = applyReasonAssert(rsLoc, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'Rain', object: 'shed'}, {turn: 1}).reason
  rsLoc = applyReasonAssert(rsLoc, {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'office', object: 'Leuven'}, {turn: 2}).reason
  const qOffice = solveReasonQuery(rsLoc, {op: 'rop.temporal', rel: 'rel.at_loc', subject: 'office', object: ''}, {isWhQuestion: true})
  assert.deepEqual(qOffice.values, ['Leuven'])
  assert.equal(qOffice.steps.some(s => /rain|shed/i.test(s)), false, `Unrelated premise leaked into proof steps: ${JSON.stringify(qOffice.steps)}`)
  assert.equal(qOffice.steps.length, 1)

  // Exercise the public interaction and the tool's response to a bad hint separately.
  const request = 'Somewhere Ethiopian for dinner, please, near the cathedral.'
  const sEth = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
  const rEth = await sEth.send(request)
  assert.doesNotMatch(rEth.replyText, /goodbye/i)
  const reading = readVisitorMessage(request, reader).parts[0]
  const {outcome} = await executeSelectedTool({
    type: 'tool.dialog-say', args: {act: 'act.farewell', move: 'move.close', about: 'arg.none'}
  }, {
    sessionState: createEmptySessionState(), kb, reading, inputWires: buildPartInputWires(reading).wires,
    stepNumber: 1, turnIndex: 0
  })
  assert.equal(outcome.farewellGuardActed, true)
  assert.ok(outcome.resolutions.some(r => r.evidence === 'strong:non-farewell-request-clause'))
  assert.doesNotMatch(outcome.reply, /goodbye/i)
})

test('Commit 2D-3 (6): Polysemous comparative axis coverage, non-elliptical copular `"What is X?"` & intervening-turn focus expiry, `bakery`/`charity` & arithmetic `difference`, `kb.country` sovereign preference, and base-only syllogism proof steps', async () => {
  const {config, reader, kb, currentPolicy} = await getEnv()

  // 1. Blocker 1 — Polysemous `shorter` (`long:short` vs `short:tall`) selects axis by max `canonicalPremiseId` coverage:
  //    (a) Incomparable branch: "Iorwerth is taller than Mabli. Gwilym is shorter than Iorwerth. Who is shorter?" -> MUST be `unknown`!
  await kb.warmComparativeTerm('taller')
  await kb.warmComparativeTerm('shorter')
  let rsIncomp = emptyReasonState()
  rsIncomp = applyReasonAssert(rsIncomp, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Iorwerth', object: 'Mabli', prop: 'taller'}).reason
  rsIncomp = applyReasonAssert(rsIncomp, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Gwilym', object: 'Iorwerth', prop: 'shorter'}).reason
  const qIncomp = solveReasonQuery(rsIncomp, {op: 'rop.check', rel: 'rel.more_than', subject: '', object: '', prop: 'shorter'}, {isWhQuestion: true})
  assert.equal(qIncomp.verdict, 'unknown', `Incomparable "Who is shorter?" must be unknown, got ${JSON.stringify(qIncomp)}`)

  //    (b) Mixed `taller` + `shorter` transitive chain: "Mabli is taller than Iorwerth. Gwilym is shorter than Iorwerth. Is Gwilym shorter than Mabli?" -> `yes`!
  let rsMixed = emptyReasonState()
  rsMixed = applyReasonAssert(rsMixed, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Mabli', object: 'Iorwerth', prop: 'taller'}).reason
  rsMixed = applyReasonAssert(rsMixed, {rel: 'rel.more_than', polarity: 'mod.pos', weight: 'wt.all', subject: 'Gwilym', object: 'Iorwerth', prop: 'shorter'}).reason
  const qMixedYes = solveReasonQuery(rsMixed, {op: 'rop.check', rel: 'rel.more_than', subject: 'Gwilym', object: 'Mabli', prop: 'shorter'}, {isWhQuestion: false})
  assert.equal(qMixedYes.verdict, 'yes')
  const qMixedNo = solveReasonQuery(rsMixed, {op: 'rop.check', rel: 'rel.more_than', subject: 'Mabli', object: 'Gwilym', prop: 'shorter'}, {isWhQuestion: false})
  assert.equal(qMixedNo.verdict, 'no')

  if (currentPolicy) {
    const sInc = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    await sInc.send('Iorwerth is taller than Mabli. Gwilym is shorter than Iorwerth.')
    const rInc = await sInc.send('Who is shorter?')
    assert.doesNotMatch(rInc.replyText, /^Gwilym\.?$/i)
    assert.match(rInc.replyText, /don't know|enough evidence/i)

    const sMix = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    await sMix.send('Mabli is taller than Iorwerth. Gwilym is shorter than Iorwerth.')
    const rMix = await sMix.send('Is Gwilym shorter than Mabli?')
    assert.match(rMix.replyText, /^Yes\b/i)
  }

  // 2. Blocker 2 — Non-elliptical finite copular `"What is X?"` & intervening non-knowledge turn MUST NOT inherit stale `knowledgeFocus`:
  if (currentPolicy) {
    const sLob = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const rSp = await sLob.send('How many legs does a spider have?')
    assert.match(rSp.replyText, /\b8\b/)
    const rWhatLob = await sLob.send('What is a lobster?')
    assert.doesNotMatch(rWhatLob.replyText, /\b10 legs\b/i, `"What is a lobster?" must never inherit kb.legs: ${rWhatLob.replyText}`)

    const sTea = createCognitiveSession({policy: currentPolicy, reader, kb, config, enableDeduction: true})
    const rCh = await sTea.send('What is the capital of Chile?')
    assert.match(rCh.replyText, /Santiago/i)
    await sTea.send('I like tea.')
    const rMon = await sTea.send('What is Mongolia?')
    assert.doesNotMatch(rMon.replyText, /capital of Mongolia is Ulaanbaatar/i, `"What is Mongolia?" after "I like tea." must never inherit kb.capital: ${rMon.replyText}`)
    const rEllipAfterTea = await sTea.send('And of Mongolia?')
    assert.doesNotMatch(rEllipAfterTea.replyText, /capital of Mongolia is Ulaanbaatar/i, `Stale focus must expire after non-knowledge turn`)
  }

  // 3. Blocker 3 — `establishment_or_transport` (`bakery === true`, `charity === false`) & `ARITHMETIC_QUERY_SENSE_IDS.difference`:
  assert.equal(await kb.isKindOf('bakery', 'establishment_or_transport'), true)
  assert.equal(await kb.isKindOf('restaurant', 'establishment_or_transport'), true)
  assert.equal(await kb.isKindOf('airport', 'establishment_or_transport'), true)
  assert.equal(await kb.isKindOf('charity', 'establishment_or_transport'), false)
  assert.equal(await kb.isKindOf('committee', 'establishment_or_transport'), false)

  assert.equal((await kb.arithmeticQueryConceptsOf(['difference'])).has('difference'), true)
  assert.equal((await kb.arithmeticQueryConceptsOf(['minus'])).has('difference'), true)
  // Astra §5: Polysemous `remainder` distinguishes division modulo ("remainder when 17 is divided by 5")
  // from subtraction `difference` and leftover `remainder`!
  const modConcepts = await kb.arithmeticQueryConceptsOf(['what', 'remainder', 'when', 'divide'])
  assert.equal(modConcepts.has('modulo'), true)
  assert.equal(modConcepts.has('difference'), false)
  const leftConcepts = await kb.arithmeticQueryConceptsOf(['how', 'much', 'remainder'])
  assert.equal(leftConcepts.has('remainder'), true)
  assert.equal(leftConcepts.has('difference'), false)
  assert.equal(leftConcepts.has('modulo'), false)
  assert.equal((await kb.arithmeticQueryConceptsOf(['departure'])).has('difference'), false)
  assert.equal((await kb.arithmeticQueryConceptsOf(['variation'])).has('difference'), false)

  // 4. Minor 1 — `kb.country` sovereign preference (`Luxembourg` vs `Mexico City` / `Panama City`):
  const luxBatch = await kb.find('Luxembourg', 'knowledge.places')
  const luxCountry = kb.get({...luxBatch, query: 'Luxembourg'}, 'kb.country')
  assert.equal(luxCountry.status, 'found')
  assert.doesNotMatch(luxCountry.body, /Luxembourg is in Luxembourg\./i)
  assert.match(luxCountry.body, /sovereign country/i)

  const mexBatch = await kb.find('Mexico City', 'knowledge.places')
  const mexCountry = kb.get({...mexBatch, query: 'Mexico City'}, 'kb.country')
  assert.equal(mexCountry.status, 'found')
  assert.equal(mexCountry.body, 'Mexico City is in Mexico.')

  const panBatch = await kb.find('Panama City', 'knowledge.places')
  const panCountry = kb.get({...panBatch, query: 'Panama City'}, 'kb.country')
  assert.equal(panCountry.status, 'found')
  assert.match(panCountry.body, /Panama/)

  // 5. Minor 2 — Datalog multi-hop syllogism renders ONLY base premises (`st.status !== 'derived'`):
  let rsSyl = emptyReasonState()
  rsSyl = applyReasonAssert(rsSyl, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'drell', object: 'plonk', ruleQuantifier: 'all'}).reason
  rsSyl = applyReasonAssert(rsSyl, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'plonk', object: 'yarrick', ruleQuantifier: 'all'}).reason
  rsSyl = applyReasonAssert(rsSyl, {rel: 'rel.is_a', polarity: 'mod.neg', weight: 'wt.never', subject: 'yarrick', object: 'mirsh', ruleQuantifier: 'no'}).reason
  rsSyl = applyReasonAssert(rsSyl, {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'Ysolde', object: 'drell'}).reason
  const qSyl = solveReasonQuery(rsSyl, {op: 'rop.check', rel: 'rel.is_a', subject: 'Ysolde', object: 'mirsh'})
  assert.equal(qSyl.verdict, 'no')
  assert.equal(qSyl.steps.some(st => /drell is yarrick|Ysolde is yarrick|Ysolde is not mirsh/i.test(st)), false, `Intermediate derived steps leaked: ${JSON.stringify(qSyl.steps)}`)
  assert.equal(qSyl.steps.length, 4)

  // 6. Minor 3 — `executeDialogSay` forwards `resolutions` on `aboutRef` early returns when `act.farewell` was rewritten:
  const qNonFarewell = readVisitorMessage('Where does my sister work?', reader).parts[0]
  const sayAboutNothing = await executeSelectedTool(
    {type: 'tool.dialog-say', args: {act: 'act.farewell', topic: 'topic.other', tone: 'tone.neutral', move: 'move.close', field: 'arg.none', kind: 'kind.none', about: '@wm.n1'}},
    {
      stepNumber: 1,
      sessionState: createEmptySessionState(),
      workingMemory: {doubts: [], offers: [], nothings: [{id: 'wm.n1', detail: "I don't know — you haven't told me that yet."}]},
      inputWires: buildPartInputWires(qNonFarewell).wires,
      reading: qNonFarewell,
      kb
    }
  )
  assert.equal(sayAboutNothing.outcome.status, 'miss')
  assert.ok(sayAboutNothing.outcome.resolutions?.some(r => r.evidence === 'strong:non-farewell-request-clause'))
})
