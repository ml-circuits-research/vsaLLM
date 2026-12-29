// Automated Independence & Boundary Test (`tests/independence.test.mjs`) — vsaLLM-proposal.md §1 & §7.
// Verifies ZERO WebMeet policy archives (`starts162.zip`, `smalltalk.zip`, `reasoning.zip`, `rvss.zip`,
// `brainvss.zip`, `toolVSS`, `wireVSS`) or diagram/story-sketch/profiling/proof-graph dependencies exist.

import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {runAudit} from '../scripts/audit.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {mapLegacyBatchCall} from '../training/batch-contract.mjs'
import {packArchive, unpack} from '../src/vsa/archive.mjs'
import {stageWebBundle, ensureNluDemoInventoryCoexistence} from '../scripts/stage-web.mjs'

const ROOT = resolve(import.meta.dirname, '..')

test('static & repository audit enforces zero WebMeet archives, zero node: leaks in browser code, and zero binaries', () => {
  const report = runAudit()
  assert.equal(report.ok, true)
  assert(report.checkedMjsModules >= 20, 'Expected all ES modules to be syntax-checked')
})

test('vsaLLM menu excludes 100% of diagram, story-sketch, personality profiling, and proof_graph contracts', async () => {
  const config = await compileVsaLlmMenu()
  for (const op of config.ops) {
    if (!op) continue
    assert(!op.startsWith('tool.draw-'), `Forbidden diagram/sketch op in menu: ${op}`)
    assert(!op.startsWith('tool.profile-'), `Forbidden profiling op in menu: ${op}`)
  }
  for (const cls of config.classes) {
    if (!cls) continue
    assert(!cls.startsWith('draw.'), `Forbidden draw class in menu: ${cls}`)
    assert(!cls.startsWith('profile.'), `Forbidden profile class in menu: ${cls}`)
  }
  const pubIds = new Set(config.public.map(w => w.id))
  assert(!pubIds.has('rout.proof_graph'), 'proof_graph output must be disabled in vsaLLM')
  assert(!pubIds.has('topic.drawing'), 'drawing topic must be absent from vsaLLM constants')

  assert.equal(mapLegacyBatchCall({type: 'tool.draw-node', args: {}}).supported, false)
  assert.equal(mapLegacyBatchCall({type: 'tool.draw-sketch', args: {}}).supported, false)
  assert.equal(mapLegacyBatchCall({type: 'tool.profile-infer', args: {}}).supported, false)
  assert.equal(
    mapLegacyBatchCall({type: 'tool.reason-render', args: {format: 'rout.proof_graph'}}).supported,
    false
  )
})

test('vsaLLM archive loader actively rejects shared starts162.zip or missing standalone word table', async () => {
  const badSharedZip = await packArchive({
    'manifest.json': {
      mode: 'vsaLLM',
      dataset: 'dummy',
      tensors: {},
      said: {pieces: 10, width: 192, shared: true, from: 'starts162.zip'}
    },
    weights: new Uint8Array(16)
  })
  await assert.rejects(() => unpack(badSharedZip), /independence violation/i)

  const missingVocabZip = await packArchive({
    'manifest.json': {
      mode: 'vsaLLM',
      dataset: 'dummy',
      tensors: {},
      said: {pieces: 4, width: 192, shared: false}
    },
    weights: new Uint8Array(16),
    said: new Uint8Array(4 * 196)
  })
  await assert.rejects(() => unpack(missingVocabZip), /standalone said word table and vocab\.json/i)
})

test('browser UI HTML and staged web bundle contain zero diagram, profile, example buttons, or WebMeet archives', async () => {
  const html = readFileSync(join(ROOT, 'web/index.html'), 'utf8')
  assert(html.includes('vsaLLM'))
  assert(html.includes('New chat'))
  assert(html.includes('Send'))
  assert(!/<canvas/i.test(html), 'Chat UI must not contain a drawing canvas')
  assert(!/<svg/i.test(html), 'Chat UI must not contain a diagram SVG')
  assert(!/model-select|profile-tab|example-btn/i.test(html), 'Chat UI must omit model selectors, profile tabs, and example buttons')

  const tmpStage = mkdtempSync(join(tmpdir(), 'vsallm-stage-test-'))
  try {
    const {manifest} = await stageWebBundle({
      targetDir: tmpStage,
      chunkerPath: '/nonexistent-optional-in-unit-test',
      commonsensePath: '/nonexistent-optional-in-unit-test',
      wasmPath: '/nonexistent-optional-in-unit-test'
    })
    assert(manifest.files['index.html'])
    assert(manifest.files['worker.mjs'])
    assert(manifest.files['assets/vsallm.zip'])
    assert(!manifest.files['src/kb/catalog-node.mjs'], 'Node SQLite module must not enter browser bundle')
  } finally {
    rmSync(tmpStage, {recursive: true, force: true})
  }
})

test('nlu-demo/docs/vsaLLM/ coexistence patch keeps WebMeet inventory(docs) digest 100% invariant', async () => {
  const mockNlu = mkdtempSync(join(tmpdir(), 'vsallm-nludemo-coexist-'))
  try {
    mkdirSync(join(mockNlu, 'scripts/staging99'), {recursive: true})
    mkdirSync(join(mockNlu, 'docs/model-comparison'), {recursive: true})
    writeFileSync(join(mockNlu, 'docs/index.html'), '<h1>WebMeet</h1>\n')
    writeFileSync(join(mockNlu, 'docs/model-comparison/app.mjs'), 'export const ok = true\n')

    // Copy the exact inventory() structure from nlu-demo/scripts/staging99/release.mjs & verify.mjs
    writeFileSync(
      join(mockNlu, 'scripts/staging99/release.mjs'),
      "import {createHash} from 'node:crypto'\nimport {readdir,readFile} from 'node:fs/promises'\nimport {join} from 'node:path'\nconst sha=d=>createHash('sha256').update(d).digest('hex')\nexport async function inventory(root){\n  const entries={}\n  async function visit(dir){\n    for(const item of await readdir(join(root,dir),{withFileTypes:true})){\n      const key=join(dir,item.name)\n      if(item.isDirectory())await visit(key)\n      else entries[key]=sha(await readFile(join(root,key)))\n    }\n  }\n  await visit('')\n  return Object.fromEntries(Object.keys(entries).sort().map(key=>[key,entries[key]]))\n}\n"
    )
    writeFileSync(
      join(mockNlu, 'scripts/staging99/verify.mjs'),
      "import {createHash} from 'node:crypto'\nimport {readdir,readFile} from 'node:fs/promises'\nimport {join} from 'node:path'\nconst hash=d=>createHash('sha256').update(d).digest('hex')\nexport async function inventory(root){\n  const files={}\n  async function visit(prefix){\n    const entries=await readdir(join(root,prefix),{withFileTypes:true})\n    for(const entry of entries){\n      const path=join(prefix,entry.name)\n      if(entry.isDirectory())await visit(path)\n      else files[path]=hash(await readFile(join(root,path)))\n    }\n  }\n  await visit('')\n  return Object.fromEntries(Object.keys(files).sort().map(file=>[file,files[file]]))\n}\n"
    )

    const {inventory: invBefore} = await import(pathToFileURL(join(mockNlu, 'scripts/staging99/release.mjs')).href + '?before')
    const baselineMap = await invBefore(join(mockNlu, 'docs'))

    ensureNluDemoInventoryCoexistence(mockNlu)
    mkdirSync(join(mockNlu, 'docs/vsaLLM'), {recursive: true})
    writeFileSync(join(mockNlu, 'docs/vsaLLM/index.html'), '<h1>vsaLLM</h1>\n')

    const {inventory: invRelAfter} = await import(pathToFileURL(join(mockNlu, 'scripts/staging99/release.mjs')).href + '?after')
    const {inventory: invVerAfter} = await import(pathToFileURL(join(mockNlu, 'scripts/staging99/verify.mjs')).href + '?after')

    assert.deepEqual(await invRelAfter(join(mockNlu, 'docs')), baselineMap)
    assert.deepEqual(await invVerAfter(join(mockNlu, 'docs')), baselineMap)
  } finally {
    rmSync(mockNlu, {recursive: true, force: true})
  }
})
