// Static Web Bundle Stager for standalone `jsMiniBrain` (`scripts/stage-web-jsminibrain.mjs`) — jsMiniBrain.md §9.
// Stages strictly into `runs/staged-web/jsMiniBrain` (git-ignored; never touches `nlu-demo`!).
// Verifies ZERO `vsaLLM` dialogue archives (`vsallm.zip`) and ZERO WebMeet archives (`starts162.zip`, `smalltalk.zip`, etc.).

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {resolveSopworldsRoot} from './workspace-root.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {buildBootstrapArchive, unpack} from '../src/vsa/index.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const sha256 = buf => createHash('sha256').update(buf).digest('hex')

function inventoryDir(dir) {
  const out = {}
  function walk(prefix) {
    for (const entry of readdirSync(join(dir, prefix), {withFileTypes: true})) {
      const rel = prefix ? `${prefix}/${entry.name}` : entry.name
      const full = join(dir, rel)
      if (entry.isDirectory()) walk(rel)
      else if (entry.isFile()) {
        const bytes = readFileSync(full)
        out[rel] = {bytes: bytes.length, sha256: sha256(bytes)}
      }
    }
  }
  walk('')
  return Object.fromEntries(Object.keys(out).sort().map(k => [k, out[k]]))
}

export async function stageJsMiniBrainWebBundle({
  targetDir = resolve(ROOT, 'runs/staged-web/jsMiniBrain'),
  policyArchivePath = null,
  chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'),
  wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
} = {}) {
  rmSync(targetDir, {recursive: true, force: true})
  mkdirSync(join(targetDir, 'assets'), {recursive: true})

  for (const file of ['index.html', 'styles.css', 'app.mjs', 'worker.mjs']) {
    cpSync(join(ROOT, 'web-jsminibrain', file), join(targetDir, file))
  }

  // Copy only browser-safe `src/vsa`, `src/vendor`, `src/kb` (excluding `catalog-node.mjs`), `src/cognitive/reading.mjs`, and `src/jsminibrain`
  cpSync(join(ROOT, 'src'), join(targetDir, 'src'), {
    recursive: true,
    filter: srcPath => !srcPath.endsWith('catalog-node.mjs')
  })

  const config = await compileJsMiniBrainMenu()
  let policyUntrained = false
  if (policyArchivePath && existsSync(policyArchivePath)) {
    cpSync(policyArchivePath, join(targetDir, 'assets/jsminibrain.zip'))
  } else {
    policyUntrained = true
    const bootstrapBuf = await buildBootstrapArchive(config)
    writeFileSync(join(targetDir, 'assets/jsminibrain.zip'), new Uint8Array(bootstrapBuf))
  }

  if (existsSync(chunkerPath)) cpSync(chunkerPath, join(targetDir, 'assets/chunker-i8.sc.gz'))
  if (existsSync(wasmPath)) cpSync(wasmPath, join(targetDir, 'assets/kernels.wasm'))

  const files = inventoryDir(targetDir)
  for (const relPath of Object.keys(files)) {
    for (const forbidden of [
      'vsallm.zip',
      'starts162',
      'smalltalk',
      'reasoning.zip',
      'rvss',
      'brainvss',
      'toolVSS',
      'wireVSS'
    ]) {
      assert(!relPath.includes(forbidden), `Forbidden external policy archive in jsMiniBrain bundle: ${relPath}`)
    }
  }

  const stagedArchiveBytes = readFileSync(join(targetDir, 'assets/jsminibrain.zip'))
  const unpacked = await unpack(stagedArchiveBytes)
  const archiveManifest = unpacked.get('manifest.json') ?? {}
  assert.equal(archiveManifest.mode, 'jsMiniBrain')

  const manifest = {
    application: 'jsMiniBrain',
    contractVersion: config.contractVersion,
    datasetHash: config.dataset,
    archiveSha256: files['assets/jsminibrain.zip']?.sha256 ?? null,
    policyUntrained,
    totalFiles: Object.keys(files).length,
    totalBytes: Object.values(files).reduce((s, f) => s + f.bytes, 0),
    files
  }
  writeFileSync(join(targetDir, 'stage-manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
  return {targetDir, manifest}
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const {targetDir, manifest} = await stageJsMiniBrainWebBundle({
    targetDir: resolve(opt('--target', resolve(ROOT, 'runs/staged-web/jsMiniBrain'))),
    policyArchivePath: opt('--archive', null)
  })
  console.log(
    JSON.stringify(
      {
        stagedTo: targetDir,
        policyUntrained: manifest.policyUntrained,
        totalFiles: manifest.totalFiles,
        totalBytes: manifest.totalBytes,
        policyBytes: manifest.files['assets/jsminibrain.zip']?.bytes ?? 0
      },
      null,
      2
    )
  )
}
