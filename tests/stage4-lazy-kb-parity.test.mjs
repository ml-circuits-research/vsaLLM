// Track 4 Verification Suite (`tests/stage4-lazy-kb-parity.test.mjs`):
//   1. Exact 100% Node SQLite (`openNodeCatalog`) vs Browser v2 Bucket-Indexed `.json.gz` (`createBrowserCatalog`)
//      parity across 220+ queries (exact hits, lemmatized hits, `labels` aliases, >64-hit polysemous terms,
//      PubChem chemical elements, YAGO encyclopedic entities, curated priority dominance, and misses).
//   2. Lazy-load efficiency guarantees:
//      - 0 bytes fetched at cold start
//      - 0 bucket fetches on misses (FNV-1a 32-bit per-bucket presence filter)
//      - Minimal single-query bucket fetch (typically 1 bucket)
//      - Manifest version 1 (small domains) + version 2 (large domains) both work seamlessly.
//   3. Transient bucket-load failure retry (never memoizes a degraded miss on fetch error!).
//   4. Unified cross-domain encyclopedic priority routing (owner queued task #63):
//      - Miss in policy-selected domain falls back across `biography, places, general, basics, taxonomy`
//      - General lookup prefers best `(MIN(priority) ASC, exact form match)` across domains
//      - Transparent provenance (`requestedSource`, `source`, `resolvedDomain`, `crossDomainFallback`, `resolutions`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, mkdtempSync, readFileSync, rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {
  KB_BUCKET_COUNT,
  createBrowserCatalog,
  fnv1a32,
  bucketForKey,
  createKnowledgeBase,
  loadCommonsense
} from '../src/kb/index.mjs'
import {executeKnowledgeFind, executeKnowledgeGet} from '../src/tools/knowledge.mjs'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {exportKbShards, BROWSER_KB_DOMAINS} from '../scripts/export-kb-shards.mjs'

const WORKSPACE_DIR = resolve(import.meta.dirname, '../..')
const SOPWORLDS = existsSync(resolve(WORKSPACE_DIR, 'wireVM-webmeet'))
  ? WORKSPACE_DIR
  : resolve(WORKSPACE_DIR, '..')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const ENCYC_CATALOG_DIR = resolve(SOPWORLDS, '.worktrees/sop-kb-encyclopedia/worlds/common/catalog')
const BASE_CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
const CATALOG_DIR = existsSync(join(ENCYC_CATALOG_DIR, 'places-3.sqlite.gz'))
  ? ENCYC_CATALOG_DIR
  : BASE_CATALOG_DIR

let sharedEnv = null
async function getEnv() {
  if (sharedEnv) return sharedEnv
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const tmpDir = mkdtempSync(join(tmpdir(), 'vsallm-stage4-v2-'))
  const manifest = exportKbShards({
    catalogDir: CATALOG_DIR,
    outDir: tmpDir,
    domains: BROWSER_KB_DOMAINS,
    bucketThresholdBytes: 2 * 1024 * 1024
  })
  const nodeCatalog = openNodeCatalog(CATALOG_DIR)

  const readGz = async p => {
    if (!existsSync(p)) return null
    const gz = readFileSync(p)
    const payload = JSON.parse(gunzipSync(gz).toString('utf8'))
    return {payload, bytes: gz.length}
  }
  const makeBrowserCat = (opts = {}) =>
    createBrowserCatalog({
      commonsense: cs,
      manifest,
      loadDomainIndex: opts.loadDomainIndex ?? (async dom => readGz(join(tmpDir, `${dom}.index.json.gz`))),
      loadDomainBucket:
        opts.loadDomainBucket ??
        (async (dom, b) => readGz(join(tmpDir, `${dom}-b${String(b).padStart(2, '0')}.json.gz`))),
      loadDomainShard: opts.loadDomainShard ?? (async dom => readGz(join(tmpDir, `${dom}.json.gz`)))
    })

  sharedEnv = {cs, tmpDir, manifest, nodeCatalog, makeBrowserCat, readGz, catalogDir: CATALOG_DIR}
  return sharedEnv
}

test.after(() => {
  if (sharedEnv?.nodeCatalog) sharedEnv.nodeCatalog.close()
  if (sharedEnv?.tmpDir) rmSync(sharedEnv.tmpDir, {recursive: true, force: true})
})

function buildQuerySuite() {
  const probes = []
  const add = (dom, terms) => {
    for (const t of terms) probes.push([t, `knowledge.${dom}`])
  }

  // Exact + polysemous + >64-hit terms in language
  add('language', [
    'right', 'light', 'run', 'set', 'go', 'take', 'make', 'break', 'play', 'fall',
    'turn', 'cut', 'draw', 'hold', 'stand', 'line', 'point', 'head', 'hand', 'side',
    'back', 'open', 'close', 'hot', 'cold', 'fast', 'slow', 'big', 'small', 'tall',
    'short', 'high', 'low', 'good', 'bad', 'true', 'false', 'generous', 'stingy', 'ancient',
    'modern', 'heavy', 'deep', 'wide', 'sharp', 'bright', 'dark', 'strong', 'weak', 'rich',
    'poor', 'happy', 'sad', 'early', 'late', 'clean', 'dirty', 'soft', 'hard', 'sweet',
    'bitter', 'loud', 'quiet', 'buy', 'sell', 'borrow', 'lend', 'give', 'take', 'receive',
    'cats', 'dogs', 'running', 'played', 'cities', 'children', 'mice', 'geese', 'wolves', 'leaves'
  ])

  // Places (exact, label aliases, cities, countries, rivers, mountains, encyclopedic)
  add('places', [
    'paris', 'london', 'tokyo', 'berlin', 'madrid', 'rome', 'vienna', 'prague', 'lisbon', 'dublin',
    'oslo', 'stockholm', 'helsinki', 'warsaw', 'budapest', 'athens', 'cairo', 'nairobi', 'lagos', 'lima',
    'bogota', 'santiago', 'ottawa', 'canberra', 'wellington', 'beijing', 'seoul', 'bangkok', 'jakarta', 'delhi',
    'france', 'germany', 'japan', 'brazil', 'canada', 'australia', 'egypt', 'kenya', 'india', 'china',
    'luxembourg', 'belgium', 'copenhagen', 'københavn', 'danube', 'nile', 'amazon', 'mississippi', 'everest', 'alps',
    'andes', 'sahara', 'mongolia', 'iceland', 'norway', 'sweden', 'finland', 'spain', 'italy', 'portugal'
  ])

  // Biography (curated Pantheon + encyclopedic YAGO)
  add('biography', [
    'albert einstein', 'isaac newton', 'marie curie', 'charles darwin', 'nikola tesla', 'galileo galilei',
    'aristotle', 'plato', 'socrates', 'william shakespeare', 'leonardo da vinci', 'wolfgang amadeus mozart',
    'ludwig van beethoven', 'johann sebastian bach', 'abraham lincoln', 'george washington', 'napoleon bonaparte',
    'ada lovelace', 'alan turing', 'rosalind franklin', 'niels bohr', 'max planck', 'johannes kepler',
    'miguel de cervantes', 'leo tolstoy', 'fyodor dostoevsky', 'jane austen', 'mark twain', 'frida kahlo', 'vincent van gogh'
  ])

  // General (animals, food, everyday things, PubChem chemical elements, encyclopedic works/orgs)
  add('general', [
    'cat', 'dog', 'horse', 'elephant', 'penguin', 'eagle', 'owl', 'duck', 'hen', 'chickens',
    'geese', 'roosters', 'apple', 'banana', 'bread', 'cheese', 'coffee', 'tea', 'milk', 'rice',
    'hydrogen', 'helium', 'lithium', 'carbon', 'nitrogen', 'oxygen', 'sodium', 'iron', 'copper', 'silver',
    'gold', 'mercury', 'lead', 'uranium', 'platinum', 'silicon', 'neon', 'argon', 'zinc', 'calcium',
    'harvard university', 'microsoft', 'star wars', 'the godfather', 'hamlet', 'iliad', 'odyssey', 'french language'
  ])

  // Basics, Taxonomy, Procedures (mix of v1 and v2 domains)
  add('basics', ['monday', 'mondays', 'mon', 'tuesday', 'january', 'red', 'blue', 'green', 'meter', 'kilogram', 'dollar', 'euro', 'circle', 'square', 'triangle'])
  add('taxonomy', ['dog', 'cat', 'rose', 'car', 'bicycle', 'apple', 'piano', 'chair', 'table', 'doctor', 'teacher', 'bird', 'fish', 'mammal', 'insect'])
  add('procedures', ['buy', 'sell', 'borrow', 'lend', 'give', 'receive', 'eat', 'drink', 'leave', 'arrive', 'believe', 'know'])

  // Guaranteed misses (must return miss and trigger 0 bucket fetches!)
  for (const dom of ['places', 'biography', 'general', 'language', 'taxonomy']) {
    probes.push(['zzqxvnonexistententity991', `knowledge.${dom}`])
    probes.push(['flurbnoggin_missing_404', `knowledge.${dom}`])
    probes.push(['xqz_unindexed_probe_777', `knowledge.${dom}`])
  }

  return probes
}

test('Track 4 (1): v2 export manifest uses v2 for >2MB domains and v1 for small domains', async () => {
  const {manifest} = await getEnv()
  assert.equal(manifest.version, 2)
  assert.equal(manifest.bucketCount, KB_BUCKET_COUNT)

  // Large encyclopedic domains must be v2 bucket-indexed with 64 buckets each
  for (const dom of ['places', 'biography', 'general']) {
    const info = manifest.domains[dom]
    assert.equal(info.version, 2, `${dom} should be v2 bucket-indexed (bytes=${info.bytes})`)
    assert.equal(info.bucketFiles.length, KB_BUCKET_COUNT)
    assert.ok(info.indexBytes > 0)
    assert.ok(info.maxBucketBytes < info.bytes, `${dom} max bucket should be far smaller than whole domain`)
  }
  // Review 18 Astra §6: `language` is intentionally exported as a single lazy v1 shard (1 fetch instead of 45)
  assert.equal(manifest.domains.language.version, 1)
  // Small domain `basics` stays v1 monolithic
  assert.equal(manifest.domains.basics.version, 1)
  assert.ok(manifest.domains.basics.file.endsWith('.json.gz'))
})

test('Track 4 (2): 100% Node SQLite vs Browser v2 bucket-indexed parity across 220+ queries', async () => {
  const {nodeCatalog, makeBrowserCat} = await getEnv()
  const browserCat = makeBrowserCat()
  const probes = buildQuerySuite()
  assert.ok(probes.length >= 220, `expected >=220 probes, got ${probes.length}`)

  // Cold start MUST fetch 0 bytes!
  const cold = browserCat.stats()
  assert.equal(cold.indexFetches, 0)
  assert.equal(cold.bucketFetches, 0)
  assert.equal(cold.v1ShardFetches, 0)
  assert.equal(cold.indexBytesFetched, 0)
  assert.equal(cold.bucketBytesFetched, 0)

  let foundCount = 0
  let missCount = 0
  const mismatches = []

  for (const [query, source] of probes) {
    const nRes = await nodeCatalog.find(query, source)
    const bRes = await browserCat.find(query, source)

    // Note: on genuine shard misses, browserCatalog may fall back to `commonsense` (cs.*) which SQLite doesn't hold.
    const bNoCsMiss =
      nRes.status === 'miss' &&
      bRes.status === 'found' &&
      bRes.records.every(r => String(r.id).startsWith('cs.'))
    if (bNoCsMiss) {
      missCount++
      continue
    }

    const nIds = (nRes.records ?? []).map(r => r.id)
    const bIds = (bRes.records ?? []).map(r => r.id)
    if (
      nRes.status !== bRes.status ||
      nRes.matched !== bRes.matched ||
      nRes.total !== bRes.total ||
      nRes.matchedTotal !== bRes.matchedTotal ||
      JSON.stringify(nIds) !== JSON.stringify(bIds)
    ) {
      mismatches.push({
        query,
        source,
        node: {status: nRes.status, matched: nRes.matched, total: nRes.total, matchedTotal: nRes.matchedTotal, top3: nIds.slice(0, 3)},
        browser: {status: bRes.status, matched: bRes.matched, total: bRes.total, matchedTotal: bRes.matchedTotal, top3: bIds.slice(0, 3)}
      })
    } else if (nRes.status === 'found') {
      foundCount++
      assert.equal(nRes.minPriority, bRes.minPriority, `minPriority mismatch for ${query} in ${source}`)
    } else {
      missCount++
    }
  }

  assert.equal(mismatches.length, 0, `Node-vs-Browser parity mismatches: ${JSON.stringify(mismatches.slice(0, 5), null, 2)}`)
  assert.ok(foundCount >= 160, `expected >=160 hits, got ${foundCount}`)
  assert.ok(missCount >= 10, `expected >=10 misses, got ${missCount}`)
  browserCat.close()
})

test('Track 4 (3): Misses trigger 0 bucket fetches and single-query loads only 1 bucket', async () => {
  const {makeBrowserCat} = await getEnv()
  const cat = makeBrowserCat()

  // Warm ONLY the places index via a guaranteed miss
  const missRes = await cat.find('definitelynotarealcity_zzzz999', 'knowledge.places')
  assert.equal(missRes.status, 'miss')
  const s1 = cat.stats()
  assert.equal(s1.indexFetches, 1, 'miss should fetch only the compact index')
  assert.equal(s1.bucketFetches, 0, 'miss MUST trigger 0 bucket fetches via FNV-1a presence filter')
  assert.equal(s1.bucketBytesFetched, 0)

  // Now query one exact city (`paris`) -> MUST fetch exactly 1 bucket!
  const hitRes = await cat.find('paris', 'knowledge.places')
  assert.equal(hitRes.status, 'found')
  const s2 = cat.stats()
  assert.equal(s2.indexFetches, 1, 'index stays cached')
  assert.equal(s2.bucketFetches, 1, `single exact query should fetch exactly 1 bucket, got ${s2.bucketFetches}`)
  assert.ok(s2.bucketBytesFetched > 0 && s2.bucketBytesFetched < 2 * 1024 * 1024)
  assert.equal(bucketForKey('paris'), fnv1a32('paris') % KB_BUCKET_COUNT)

  cat.close()
})

test('Track 4 (4): Transient bucket-load failure never memoizes a degraded miss and retries cleanly', async () => {
  const {tmpDir, readGz, manifest} = await getEnv()
  let failOnce = true
  let bucketCalls = 0
  const cat = createBrowserCatalog({
    manifest,
    loadDomainIndex: async dom => readGz(join(tmpDir, `${dom}.index.json.gz`)),
    loadDomainBucket: async (dom, b) => {
      bucketCalls++
      if (failOnce) {
        failOnce = false
        throw Error('Simulated transient 503 network error')
      }
      return readGz(join(tmpDir, `${dom}-b${String(b).padStart(2, '0')}.json.gz`))
    }
  })

  const first = await cat.find('paris', 'knowledge.places')
  assert.equal(first.status, 'unavailable', 'first call on transient bucket error must return unavailable, not cached miss')
  const callsAfterFail = bucketCalls

  const second = await cat.find('paris', 'knowledge.places')
  assert.equal(second.status, 'found', 'second call must retry failed bucket and succeed')
  assert.ok(bucketCalls > callsAfterFail, 'retry must actually re-invoke bucket loader')
  assert.ok(second.records.length > 0)

  cat.close()
})

test('Track 4 (5): Cross-domain encyclopedic priority routing (queued task #63) with transparent provenance', async () => {
  const {cs, makeBrowserCat} = await getEnv()
  const browserCat = makeBrowserCat()
  const kb = createKnowledgeBase({commonsense: cs, catalog: browserCat})

  // 1. Policy picks wrong domain `knowledge.places` for a biography (`albert einstein`) -> falls back cleanly to `knowledge.biography`
  const bs1 = new Map()
  const einsteinOut = await executeKnowledgeFind(
    {type: 'tool.knowledge-find', args: {query: 'albert einstein', source: 'knowledge.places'}},
    {kb, resolveWireText: x => String(x ?? ''), stepNumber: 1, batchStore: bs1}
  )
  assert.equal(einsteinOut.status, 'found')
  assert.equal(einsteinOut.requestedSource, 'knowledge.places')
  assert.equal(einsteinOut.source, 'knowledge.biography')
  assert.equal(einsteinOut.resolvedDomain, 'biography')
  assert.equal(einsteinOut.crossDomainFallback, true)
  assert.ok(einsteinOut.resolutions?.some(r => r.slot === 'source' && r.to === 'knowledge.biography'))

  // 2. Policy picks `knowledge.general` for a curated city (`paris`) -> checks other encyclopedic domains and resolves to `knowledge.places` or best priority
  const bs2 = new Map()
  const parisOut = await executeKnowledgeFind(
    {type: 'tool.knowledge-find', args: {query: 'paris', source: 'knowledge.general'}},
    {kb, resolveWireText: x => String(x ?? ''), stepNumber: 2, batchStore: bs2}
  )
  assert.equal(parisOut.status, 'found')
  assert.equal(parisOut.requestedSource, 'knowledge.general')
  assert.ok(parisOut.resolvedDomain, 'must report actual resolvedDomain')
  assert.ok(Number.isFinite(parisOut.minPriority))

  // 3. Verify `places-3` / `biography-1` / `general-1` PubChem elements when expanded catalog is mounted
  if (existsSync(join(ENCYC_CATALOG_DIR, 'general-1.sqlite.gz'))) {
    const bs3 = new Map()
    const elemOut = await executeKnowledgeFind(
      {type: 'tool.knowledge-find', args: {query: 'hydrogen', source: 'knowledge.places'}},
      {kb, resolveWireText: x => String(x ?? ''), stepNumber: 3, batchStore: bs3}
    )
    assert.equal(elemOut.status, 'found')
    assert.equal(elemOut.source, 'knowledge.general')
    assert.equal(elemOut.crossDomainFallback, true)
    assert.equal(elemOut.items[0].fields.symbol, 'H')
    assert.equal(elemOut.items[0].fields.atomic_number, 1)
  }

  browserCat.close()
})

test('Track 4 (6): Schema-driven kb.other slot matching resolves exact encyclopedia slots and abstains cleanly on unmatched relations', async () => {
  const {cs, makeBrowserCat} = await getEnv()
  const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
  const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null})
  const browserCat = makeBrowserCat()
  const kb = createKnowledgeBase({commonsense: cs, catalog: browserCat})

  async function askKbOther(question, query, source) {
    const {parts} = readVisitorMessage(question, reader)
    const reading = parts[0] ?? []
    const batchStore = new Map()
    const findOut = await executeKnowledgeFind(
      {type: 'tool.knowledge-find', args: {query, source}},
      {kb, resolveWireText: x => String(x ?? ''), stepNumber: 1, batchStore, reading}
    )
    assert.equal(findOut.status, 'found', `expected find hit for ${query} (${source})`)
    const getOut = await executeKnowledgeGet(
      {type: 'tool.knowledge-get', args: {batch: `@${findOut.batchId}`, field: 'kb.other', direction: 'direction.out'}},
      {kb, batchStore, reading}
    )
    return {findOut, getOut}
  }

  // 1. official_language on Belgium (YAGO places-3)
  const bel = await askKbOther('What is the official language of Belgium?', 'belgium', 'knowledge.places')
  assert.equal(bel.getOut.status, 'found')
  assert.deepEqual(bel.getOut.matchedSchemaSlots, ['official_language'])
  assert.match(bel.getOut.reply, /official language/i)
  assert.match(bel.getOut.reply, /Dutch/i)
  assert.ok(!/Sovereign state|African Union/i.test(bel.getOut.reply))

  // 2. atomic_number on Hydrogen (PubChem general-1)
  const hNum = await askKbOther('What is the atomic number of hydrogen?', 'hydrogen', 'knowledge.general')
  assert.equal(hNum.getOut.status, 'found')
  assert.deepEqual(hNum.getOut.matchedSchemaSlots, ['atomic_number'])
  assert.equal(hNum.getOut.items[0], '1')
  assert.match(hNum.getOut.reply, /atomic number.*1/i)

  // 3. symbol on Gold (PubChem general-1)
  const goldSym = await askKbOther('What is the symbol of gold?', 'gold', 'knowledge.general')
  assert.equal(goldSym.getOut.status, 'found')
  assert.deepEqual(goldSym.getOut.matchedSchemaSlots, ['symbol'])
  assert.equal(goldSym.getOut.items[0], 'Au')

  // 4. director on The Godfather (YAGO general-1)
  const gf = await askKbOther('Who is the director of The Godfather?', 'the godfather', 'knowledge.general')
  assert.equal(gf.getOut.status, 'found')
  assert.deepEqual(gf.getOut.matchedSchemaSlots, ['director'])
  assert.match(gf.getOut.reply, /Coppola/i)

  // 5. area on France (YAGO places-3 / curated)
  const frArea = await askKbOther('What is the area of France?', 'france', 'knowledge.places')
  assert.equal(frArea.getOut.status, 'found')
  assert.deepEqual(frArea.getOut.matchedSchemaSlots, ['area'])
  assert.ok(Number(frArea.getOut.items[0]) > 500000)

  // 6. birth_place / birthplace on Albert Einstein (curated biography-0 + YAGO biography-1)
  const ae = await askKbOther('What is the birth place of Albert Einstein?', 'albert einstein', 'knowledge.biography')
  assert.equal(ae.getOut.status, 'found')
  assert.ok(ae.getOut.matchedSchemaSlots.some(s => s === 'birth_place' || s === 'birthplace'))
  assert.match(ae.getOut.reply, /Ulm/i)

  // 7. Strict abstention on unmatched kb.other queries — NEVER dump unrelated Poland/Ethiopia fields!
  const polAbst = await askKbOther('What is the favorite song of Poland?', 'poland', 'knowledge.places')
  assert.equal(polAbst.getOut.status, 'miss')
  assert.equal(polAbst.getOut.guardrailBlocked, true)
  assert.match(polAbst.getOut.reply, /I don't know/i)
  assert.ok(!/Central Europe|Polish language|Commonwealth/i.test(polAbst.getOut.reply))

  const ethAbst = await askKbOther('What is the mascot of Ethiopia?', 'ethiopia', 'knowledge.places')
  assert.equal(ethAbst.getOut.status, 'miss')
  assert.equal(ethAbst.getOut.guardrailBlocked, true)
  assert.match(ethAbst.getOut.reply, /I don't know/i)
  assert.ok(!/Amharic|East Africa|African Union/i.test(ethAbst.getOut.reply))

  browserCat.close()
})

test('Track 4 (7): BLOCKER 2 — transient index failure with commonsense loaded never caches degraded cs.* in kb.findCache', async () => {
  const {cs, tmpDir, readGz, manifest} = await getEnv()
  let failIndexOnce = true
  const cat = createBrowserCatalog({
    commonsense: cs,
    manifest,
    loadDomainIndex: async dom => {
      if (dom === 'general' && failIndexOnce) {
        failIndexOnce = false
        throw Error('Simulated transient 503 on general.index.json.gz')
      }
      return readGz(join(tmpDir, `${dom}.index.json.gz`))
    },
    loadDomainBucket: async (dom, b) => readGz(join(tmpDir, `${dom}-b${String(b).padStart(2, '0')}.json.gz`)),
    loadDomainShard: async dom => readGz(join(tmpDir, `${dom}.json.gz`))
  })
  const kb = createKnowledgeBase({commonsense: cs, catalog: cat})

  // First call fails transiently even though `commonsense` is loaded — MUST return unavailable/degraded, NOT cs.general.gold.0!
  const first = await kb.find('gold', 'knowledge.general')
  assert.equal(first.status, 'unavailable')
  assert.equal(first.degraded, true)

  // Second call after network recovery MUST retry and return real PubChem record `k.encyclopedia.element.gold`!
  const second = await kb.find('gold', 'knowledge.general')
  assert.equal(second.status, 'found')
  assert.ok(
    second.records.some(r => r.id === 'k.encyclopedia.element.gold'),
    `expected k.encyclopedia.element.gold after recovery, got ${second.records.map(r => r.id).join(', ')}`
  )
  assert.ok(!second.records.every(r => String(r.id).startsWith('cs.')))

  cat.close()
})

test('Track 4 (8): LOW 1 — elliptical follow-up inherits schemaSlot from knowledgeFocus (atomic number of gold -> And of silver? -> 47)', async () => {
  const {cs, makeBrowserCat} = await getEnv()
  const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
  const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null})
  const browserCat = makeBrowserCat()
  const kb = createKnowledgeBase({commonsense: cs, catalog: browserCat})

  // Turn 1: "What is the atomic number of gold?"
  const r1 = readVisitorMessage('What is the atomic number of gold?', reader).parts[0] ?? []
  const bs1 = new Map()
  const f1 = await executeKnowledgeFind(
    {type: 'tool.knowledge-find', args: {query: 'gold', source: 'knowledge.general'}},
    {kb, resolveWireText: x => String(x ?? ''), stepNumber: 1, batchStore: bs1, reading: r1}
  )
  const g1 = await executeKnowledgeGet(
    {type: 'tool.knowledge-get', args: {batch: `@${f1.batchId}`, field: 'kb.other', direction: 'direction.out'}},
    {kb, batchStore: bs1, reading: r1}
  )
  assert.equal(g1.status, 'found')
  assert.equal(g1.items[0], '79')
  assert.equal(g1.knowledgeFocus?.schemaSlot, 'atomic_number')

  // Turn 2: elliptical follow-up "And of silver?" inheriting `schemaSlot: 'atomic_number'` (crossing over color `silver` in `basics`)
  const r2 = readVisitorMessage('And of silver?', reader).parts[0] ?? []
  const bs2 = new Map()
  const f2 = await executeKnowledgeFind(
    {type: 'tool.knowledge-find', args: {query: 'silver', source: 'knowledge.general'}},
    {kb, resolveWireText: x => String(x ?? ''), stepNumber: 2, batchStore: bs2, reading: r2}
  )
  const history = [{turn: 0, calls: [{type: 'tool.knowledge-get', args: {field: 'kb.other'}}], outcomes: [g1]}]
  const sessionState = {turnIndex: 1, knowledgeFocus: {...g1.knowledgeFocus, turn: 0}}
  const g2 = await executeKnowledgeGet(
    {type: 'tool.knowledge-get', args: {batch: `@${f2.batchId}`, field: 'kb.other', direction: 'direction.out'}},
    {kb, batchStore: bs2, reading: r2, sessionState, history}
  )
  assert.equal(g2.status, 'found')
  assert.deepEqual(g2.matchedSchemaSlots, ['atomic_number'])
  assert.equal(g2.items[0], '47')
  assert.equal(g2.knowledgeFocus?.schemaSlot, 'atomic_number')
  assert.match(g2.reply, /atomic number.*47/i)

  browserCat.close()
})
