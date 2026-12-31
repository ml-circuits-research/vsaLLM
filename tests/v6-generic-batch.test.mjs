// Track 1 (`vsallm-generic-v6`) Verification Suite (`tests/v6-generic-batch.test.mjs`):
//   1. Full WordNet 3.1 (`>= 50,000` lemmas) lexical gate (`scanCodeForOpenClassLists`) on
//      `training/v6-catalog-and-oracles.mjs`, `training/gen-vsallm-generic-v6.mjs`, and this test file (`0` violations).
//   2. Independent non-circular 2D spatial multi-realization coordinate oracle (`Astra Review 15 §1`):
//      catches unit-vector cancellation (`+1 + (-1) = 0`) as `'unknown'`, verifies inverse transitive chains
//      (`X below Y, Y below Z -> Z above X = yes, X above Z = no`), and abstains on branching/disconnected pairs.
//   3. Independent graph matrix, strict poset comparative, lineage-tree kinship, `2^N` truth-model deductive,
//      and exact `BigInt` / `mod 720` arithmetic & clock oracles.
//   4. End-to-end small-scale (`--scale 0.01`) execution, oracle verification, metamorphic swap verification,
//      and `0` train-vs-val 5-gram overlap check across all 53 sub-buckets.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {DatabaseSync} from 'node:sqlite'
import {loadCatalogLexicalAuditEnv, scanCodeForOpenClassLists} from '../scripts/audit.mjs'
import {
  verifySpatial2DByCoordinateRealizations,
  verifyGraphByIndependentMatrix,
  verifyComparativeByPoset,
  verifyKinshipByIndependentTree,
  verifyDeductiveByTruthModels,
  verifyArithmeticAndClockIndependent
} from '../training/v6-catalog-and-oracles.mjs'
import {generateVsallmGenericV6} from '../training/gen-vsallm-generic-v6.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../sop-llm-dataset')) ? resolve(ROOT, '..') : resolve(ROOT, '../..')
const CATALOG_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

function loadWorktreeSafeLexicalEnv() {
  const env = loadCatalogLexicalAuditEnv()
  if (env.catalogOpenClassWords.size >= 30000) return env
  const tmp = mkdtempSync(join(tmpdir(), 'vsallm-v6-lex-'))
  try {
    for (let idx = 0; idx <= 1; idx++) {
      const shardFile = `language-${idx}.sqlite.gz`
      const sqPath = join(tmp, `lang-${idx}.sqlite`)
      writeFileSync(sqPath, gunzipSync(readFileSync(join(CATALOG_DIR, shardFile))))
      const db = new DatabaseSync(sqPath, {readOnly: true})
      try {
        for (const r of db.prepare('SELECT sop FROM fact').all()) {
          const sop = String(r.sop ?? '')
          if (!sop.includes('k.words.sense')) continue
          if (!/\bpos="?(noun|verb|adjective|adj)"?(?:\s|$)/i.test(sop)) continue
          const wm = /\bword=(?:"([^"]+)"|([a-zA-Z0-9_-]+))/.exec(sop)
          const w = (wm?.[1] || wm?.[2] || '').trim().toLowerCase()
          if (/^[a-z]{3,}$/.test(w)) env.catalogOpenClassWords.add(w)
        }
      } finally {
        db.close()
      }
    }
  } finally {
    rmSync(tmp, {recursive: true, force: true})
  }
  return env
}

test('Track 1 v6 (1): Zero hardcoded open-class word lists across v6 generator, oracles & test suite', () => {
  const env = loadWorktreeSafeLexicalEnv()
  assert(env.catalogOpenClassWords.size >= 50000, `Expected >= 50,000 WordNet lemmas, got ${env.catalogOpenClassWords.size}`)
  for (const relPath of [
    'training/v6-catalog-and-oracles.mjs',
    'training/gen-vsallm-generic-v6.mjs',
    'tests/v6-generic-batch.test.mjs'
  ]) {
    const raw = readFileSync(resolve(ROOT, relPath), 'utf8')
    const violations = scanCodeForOpenClassLists(raw, relPath, env)
    assert.deepEqual(violations, [], `Open-class word list violation in ${relPath}: ${JSON.stringify(violations)}`)
  }
})

test('Track 1 v6 (2): Independent 2D multi-realization coordinate oracle catches unit-vector cancellation (`Astra Review 15 §1`)', () => {
  // 1. Astra Review 15 §1 counterexample: A is upper-left of B (`dx < 0, dy > 0`), C is 6 o'clock (below) of A (`dy < 0`).
  // With unequal step magnitudes, `y(C) - y(B) = d1_y - d2_y` can be positive OR negative, so C relative to B is NOT 'left'!
  const cancelCheck = verifySpatial2DByCoordinateRealizations(
    [
      {from: 'A', to: 'B', dir: 'upper-left'},
      {from: 'C', to: 'A', dir: "6 o'clock"}
    ],
    {subject: 'C', object: 'B'}
  )
  assert.equal(cancelCheck.verdict, 'unknown')
  assert.equal(cancelCheck.canonicalRel, null)

  // 2. Inverse vertical chain: X is below Y, Y is below Z -> Is Z above X? = yes; Is X above Z? = no
  const edgesBelow = [
    {from: 'X', to: 'Y', dir: 'below'},
    {from: 'Y', to: 'Z', dir: 'below'}
  ]
  assert.equal(
    verifySpatial2DByCoordinateRealizations(edgesBelow, {subject: 'Z', object: 'X', askedDir: 'above'}).verdict,
    'yes'
  )
  assert.equal(
    verifySpatial2DByCoordinateRealizations(edgesBelow, {subject: 'X', object: 'Z', askedDir: 'above'}).verdict,
    'no'
  )

  // 3. Branching opposing-step & disconnected incomparable pairs -> 'unknown'
  const branchCheck = verifySpatial2DByCoordinateRealizations(
    [
      {from: 'A', to: 'B', dir: 'below'},
      {from: 'C', to: 'B', dir: 'below'}
    ],
    {subject: 'A', object: 'C', askedDir: 'above'}
  )
  assert.equal(branchCheck.verdict, 'unknown')

  const disconnectedCheck = verifySpatial2DByCoordinateRealizations(
    [
      {from: 'A', to: 'B', dir: 'north'},
      {from: 'C', to: 'D', dir: 'east'}
    ],
    {subject: 'A', object: 'C', askedDir: 'north'}
  )
  assert.equal(disconnectedCheck.verdict, 'unknown')
})

test('Track 1 v6 (3): Independent graph, poset comparative, kinship, truth-model deductive & BigInt/clock oracles', () => {
  // Graph modes: open-world direct unknown vs explicit neg direct no vs unqualified two_readings vs weighted vs missing weights
  const gEdges = [{u: 'N1', v: 'N2'}, {u: 'N2', v: 'N3'}]
  assert.equal(
    verifyGraphByIndependentMatrix({edges: gEdges, query: {mode: 'direct_edge', subject: 'N1', object: 'N3'}}).verdict,
    'unknown'
  )
  assert.equal(
    verifyGraphByIndependentMatrix({
      edges: gEdges,
      negEdges: [{u: 'N1', v: 'N3'}],
      query: {mode: 'direct_edge', subject: 'N1', object: 'N3'}
    }).verdict,
    'no'
  )
  assert.equal(
    verifyGraphByIndependentMatrix({edges: gEdges, query: {mode: 'unqualified', subject: 'N1', object: 'N3'}}).verdict,
    'two_readings'
  )
  assert.equal(
    verifyGraphByIndependentMatrix({edges: gEdges, query: {mode: 'min_weight', subject: 'N1', object: 'N3'}}).verdict,
    'unknown'
  )
  const wEdges = [
    {u: 'N1', v: 'N3', weight: 15},
    {u: 'N1', v: 'N2', weight: 3},
    {u: 'N2', v: 'N3', weight: 4}
  ]
  assert.equal(
    verifyGraphByIndependentMatrix({edges: wEdges, query: {mode: 'min_hops', subject: 'N1', object: 'N3'}}).value,
    1
  )
  assert.equal(
    verifyGraphByIndependentMatrix({edges: wEdges, query: {mode: 'min_weight', subject: 'N1', object: 'N3'}}).value,
    7
  )
  assert.equal(
    verifyGraphByIndependentMatrix({
      declaredNodes: ['N1', 'N2', 'N3', 'N4'],
      edges: gEdges,
      query: {mode: 'neighbor_degree', subject: 'N4'}
    }).value,
    0
  )

  // Poset comparative: 3-edge chain vs branching incomparable
  const chainPoset = [{high: 'A', low: 'B'}, {high: 'B', low: 'C'}, {high: 'C', low: 'D'}]
  assert.equal(verifyComparativeByPoset(chainPoset, {kind: 'polar', high: 'A', low: 'D'}).verdict, 'yes')
  assert.equal(verifyComparativeByPoset(chainPoset, {kind: 'polar', high: 'D', low: 'A'}).verdict, 'no')
  assert.equal(verifyComparativeByPoset(chainPoset, {kind: 'wh_min'}).value, 'D')
  const branchPoset = [{high: 'B', low: 'A'}, {high: 'B', low: 'C'}]
  assert.equal(verifyComparativeByPoset(branchPoset, {kind: 'wh_min'}).verdict, 'unknown')

  // Kinship lineage tree: cousin & inverse aunt/nephew
  const kinEdges = [
    {from: 'P1', to: 'P2', role: 'daughter'},
    {from: 'P2', to: 'P3', role: 'brother'},
    {from: 'P3', to: 'P4', role: 'mother'}
  ]
  const genders = {P1: 'F', P2: 'M', P3: 'F', P4: 'M'}
  assert.equal(verifyKinshipByIndependentTree(kinEdges, genders, {kind: 'relation_wh', a: 'P1', b: 'P4'}).value, 'cousin')
  assert.equal(verifyKinshipByIndependentTree(kinEdges, genders, {kind: 'relation_wh', a: 'P3', b: 'P1'}).value, 'aunt')

  // Deductive 2^N truth-model oracle
  const syl = verifyDeductiveByTruthModels({
    atoms: ['p', 'q', 'r', 's'],
    constraints: [
      m => !(m & 1) || Boolean(m & 2),
      m => !(m & 2) || Boolean(m & 4),
      m => !(m & 4) || !(m & 8),
      m => Boolean(m & 1)
    ],
    queryAtomIndex: 3
  })
  assert.equal(syl.verdict, 'no')

  // Arithmetic & spoken clock oracle (`5:20 + 100 minutes = 7:00`)
  const clk = verifyArithmeticAndClockIndependent({
    kind: 'spoken_clock_add',
    hour: 5,
    minute: 20,
    durationMinutes: 100
  })
  assert.equal(clk.formatted, '7:00')
})

test('Track 1 v6 (4): End-to-end all-57-subbucket execution, oracle & metamorphic swap verification (`scale=0.01`)', async () => {
  const report = await generateVsallmGenericV6({
    seed: 202612306,
    scale: 0.01,
    writeBatch: false,
    runCheckBatch: false
  })
  assert.equal(report.trainVal5WordOverlaps, 0)
  assert.equal(Object.keys(report.stats.trainBySubBucket).length, 57)
  assert.equal(Object.keys(report.stats.valBySubBucket).length, 57)
  assert(report.stats.metamorphic.passed > 50, `Expected > 50 metamorphic swaps passed, got ${report.stats.metamorphic.passed}`)
})
