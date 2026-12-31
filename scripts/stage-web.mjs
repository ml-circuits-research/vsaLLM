// Static Web Bundle Stager for `/nlu-demo/vsaLLM/` (`scripts/stage-web.mjs`) — vsaLLM-proposal.md §7.
// Stages a self-contained static directory containing:
//   - `index.html`, `styles.css`, `app.mjs`, `worker.mjs`
//   - Browser-safe `src/**` ES modules (excluding Node-only `catalog-node.mjs`)
//   - `assets/` (`vsallm.zip` — fitted archive, `chunker-i8.sc.gz`,
//     `commonsense.json.gz`, `kernels.wasm`)
//   - `stage-manifest.json` with SHA-256 and byte sizes of every staged asset (verifying ZERO WebMeet policy archives!).
//
// Default target: `runs/staged-web/vsaLLM` (safe, git-ignored).
// --verify only reads the existing bundle, checks its file hashes and compares the expected archive.
// Only --into-nlu-demo can replace docs/vsaLLM,
// with WebMeet verification before and after.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {cpSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync} from 'node:fs'
import {dirname, join, resolve, sep} from 'node:path'
import {isDeepStrictEqual, parseArgs} from 'node:util'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'
import {REPO_ROOT as ROOT, SOPWORLDS_ROOT as SOPWORLDS} from './workspace-root.mjs'

const nluDemoDir = join(SOPWORLDS, 'nlu-demo')
const demoTarget = join(nluDemoDir, 'docs/vsaLLM')
const webMeetRelease194 = '7adb06e9b189e1448af3fb38296f8d424d2016a9'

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
      } else throw Error(`Unexpected link or special file in staging directory: ${rel}`)
    }
  }
  walk('')
  return Object.fromEntries(Object.keys(out).sort().map(k => [k, out[k]]))
}

function checkTarget(targetDir, intoNluDemo) {
  if (intoNluDemo) assert.equal(targetDir, demoTarget, 'Only docs/vsaLLM is a valid demo target')
  if (targetDir === nluDemoDir || targetDir.startsWith(nluDemoDir + sep)) {
    assert(intoNluDemo && targetDir === demoTarget, 'Refusing to overwrite WebMeet. Use --into-nlu-demo for docs/vsaLLM')
  }
  for (let path = targetDir; path !== dirname(path); path = dirname(path)) {
    assert(!lstatSync(path, {throwIfNoEntry: false})?.isSymbolicLink(), `Refusing symlink in staging path: ${path}`)
  }
  if (!existsSync(targetDir) || !readdirSync(targetDir).length) return
  const marker = join(targetDir, 'stage-manifest.json')
  const message = `Unrelated or modified directory: ${targetDir}`
  assert(lstatSync(marker, {throwIfNoEntry: false})?.isFile(), message)
  const previous = JSON.parse(readFileSync(marker, 'utf8'))
  assert(previous.application === 'vsaLLM' && previous.urlPath === '/nlu-demo/vsaLLM/', message)
  const files = inventoryDir(targetDir)
  delete files['stage-manifest.json']
  assert(isDeepStrictEqual(files, previous.files), message)
  for (const file of ['index.html', 'app.mjs', 'worker.mjs', 'styles.css', 'assets/vsallm.zip']) {
    assert(files[file], `Missing staged file ${file}`)
  }
  assert.equal(previous.archiveSha256, files['assets/vsallm.zip'].sha256, 'Incorrect staged archive hash')
  assert.equal(previous.totalFiles, Object.keys(files).length, 'Incorrect staged file count')
  assert.equal(previous.totalBytes, Object.values(files).reduce((sum, f) => sum + f.bytes, 0), 'Incorrect staged byte count')
  return previous
}

function verifyWebMeet() {
  execFileSync(process.execPath, [join(nluDemoDir, 'scripts/build.mjs'), '--verify'], {stdio: 'inherit'})
}

export async function stageWebBundle({
  intoNluDemo = false,
  verify = false,
  targetDir = intoNluDemo ? demoTarget : resolve(ROOT, 'runs/staged-web/vsaLLM'),
  policyArchivePath = join(ROOT, 'weights/vsallm-runA.zip'),
  chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'),
  commonsensePath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz'),
  wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm'),
  catalogDir = resolveDefaultCatalogDir(),
  includeKnowledgeShards = null
} = {}) {
  // Load the same bytes we will write, using the browser's policy loader and menu contract.
  const archiveBytes = readFileSync(policyArchivePath)
  const config = await compileVsaLlmMenu()
  const {manifest: archiveManifest} = await createVsaModel({archiveBytes, config, requireFitted: true})

  targetDir = resolve(targetDir)
  const previous = checkTarget(targetDir, intoNluDemo)
  if (verify) {
    assert(previous, `No staged bundle at ${targetDir}`)
    assert.equal(previous.archiveSha256, sha256(archiveBytes), 'Staged policy differs from expected archive')
    assert.equal(previous.policyUntrained, false, 'Staged policy must be fitted')
    assert.equal(previous.contractVersion, config.contractVersion, 'Incompatible staged contract')
    assert.equal(previous.datasetHash, archiveManifest.dataset, 'Incompatible staged dataset')
    return {targetDir, manifest: previous}
  }
  if (intoNluDemo) {
    assert(existsSync(chunkerPath), 'Missing required syntacticChunker asset')
    const relWorktree = join(SOPWORLDS, 'nlu-demo-rel194')
    assert(!existsSync(relWorktree), 'Refusing to touch nlu-demo while nlu-demo-rel194 worktree exists')
    execFileSync('git', ['-C', nluDemoDir, 'merge-base', '--is-ancestor', webMeetRelease194, 'HEAD'])
    verifyWebMeet()
  }

  // Keep both the new bundle and rollback copy outside WebMeet's docs inventory.
  const parent = intoNluDemo ? nluDemoDir : dirname(targetDir)
  mkdirSync(parent, {recursive: true})
  const scratch = mkdtempSync(join(parent, '.vsallm-stage-'))
  const bundle = join(scratch, 'bundle')
  const backup = join(scratch, 'previous')
  let committed = false
  try {
    const navigation = intoNluDemo ? await import(join(nluDemoDir, 'scripts/demo-nav.mjs')) : null
    const manifest = buildBundle({
      navigation,
      targetDir: bundle, archiveBytes, archiveManifest, config,
      chunkerPath, commonsensePath, wasmPath, catalogDir, includeKnowledgeShards
    })
    if (existsSync(targetDir)) renameSync(targetDir, backup)
    try {
      renameSync(bundle, targetDir)
      if (intoNluDemo) verifyWebMeet()
      committed = true
    } catch (error) {
      if (!existsSync(bundle)) renameSync(targetDir, bundle)
      if (existsSync(backup)) renameSync(backup, targetDir)
      throw error
    }
    return {targetDir, manifest}
  } finally {
    // Preserve the previous directory for recovery if rollback itself failed.
    if (committed || !existsSync(backup)) rmSync(scratch, {recursive: true, force: true})
  }
}

function buildBundle({
  navigation,
  targetDir, archiveBytes, archiveManifest, config,
  chunkerPath, commonsensePath, wasmPath, catalogDir, includeKnowledgeShards
}) {
  mkdirSync(join(targetDir, 'assets'), {recursive: true})

  // 1. Copy clean UI & Worker entry points
  for (const file of ['index.html', 'styles.css', 'app.mjs', 'worker.mjs']) {
    cpSync(join(ROOT, 'web', file), join(targetDir, file))
  }

  // 2. Copy browser-bundleable `src/` modules (excluding Node-only `catalog-node.mjs`)
  cpSync(join(ROOT, 'src'), join(targetDir, 'src'), {
    recursive: true,
    filter: srcPath => !srcPath.endsWith('catalog-node.mjs')
  })

  // 3. Stage standalone vsaLLM archive (`vsallm.zip`) + syntax reader + commonsense + optional WASM kernel
  writeFileSync(join(targetDir, 'assets/vsallm.zip'), archiveBytes)

  if (existsSync(chunkerPath)) {
    cpSync(chunkerPath, join(targetDir, 'assets/chunker-i8.sc.gz'))
  }
  if (existsSync(commonsensePath)) {
    cpSync(commonsensePath, join(targetDir, 'assets/commonsense.json.gz'))
  }
  if (existsSync(wasmPath)) {
    cpSync(wasmPath, join(targetDir, 'assets/kernels.wasm'))
  }

  const shouldExportKb =
    includeKnowledgeShards ??
    Boolean(existsSync(chunkerPath) && catalogDir && existsSync(join(catalogDir, 'catalog.json')))
  let knowledgeShards = null
  if (shouldExportKb) {
    knowledgeShards = exportKbShards({
      catalogDir,
      outDir: join(targetDir, 'assets/knowledge')
    })
  }

  navigation?.installDemoNav(targetDir, 'vsaLLM')
  const files = inventoryDir(targetDir)

  // Verify ZERO forbidden WebMeet archives exist in the staged directory!
  for (const relPath of Object.keys(files)) {
    for (const forbidden of ['starts162', 'smalltalk', 'reasoning.zip', 'rvss', 'brainvss', 'toolVSS', 'wireVSS']) {
      assert(!relPath.includes(forbidden), `Forbidden WebMeet asset in staged bundle: ${relPath}`)
    }
  }

  let codeCommit = 'unknown'
  try {
    codeCommit = execFileSync('git', ['-C', ROOT, 'rev-parse', 'HEAD'], {encoding: 'utf8'}).trim()
  } catch {}

  const archiveVersion =
    archiveManifest.version ??
    archiveManifest.archiveVersion ??
    archiveManifest.contractVersion ??
    config.contractVersion
  const archiveSha256 = files['assets/vsallm.zip']?.sha256 ?? null

  const manifest = {
    application: 'vsaLLM',
    urlPath: '/nlu-demo/vsaLLM/',
    codeCommit,
    contractVersion: config.contractVersion,
    archiveVersion,
    archiveSha256,
    datasetHash: archiveManifest.dataset,
    policyUntrained: archiveManifest.untrained,
    totalFiles: Object.keys(files).length,
    totalBytes: Object.values(files).reduce((s, f) => s + f.bytes, 0),
    ...(knowledgeShards
      ? {
          knowledgeShardsBytes: knowledgeShards.totalCompressedBytes,
          knowledgeDomains: Object.keys(knowledgeShards.domains),
          knowledgeDomainProvenance: knowledgeShards.domains
        }
      : {}),
    files
  }
  writeFileSync(join(targetDir, 'stage-manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
  return manifest
}

export function ensureNluDemoInventoryCoexistence(nluDemoDir) {
  // Ensure nlu-demo's WebMeet static site inventory() ignores the independent top-level `docs/vsaLLM/`
  // subfolder so `node scripts/build.mjs --verify` and future WebMeet `starts162` activations preserve
  // their exact frozen WebMeet `site` digest without interference.
  const relReleasePath = join(nluDemoDir, 'scripts/staging99/release.mjs')
  const relVerifyPath = join(nluDemoDir, 'scripts/staging99/verify.mjs')

  if (existsSync(relReleasePath)) {
    const src = readFileSync(relReleasePath, 'utf8')
    if (!src.includes("item.name==='vsaLLM'")) {
      const target = '    for(const item of await readdir(join(root,dir),{withFileTypes:true})){\n'
      assert(src.includes(target), 'Unexpected inventory() signature in staging99/release.mjs')
      writeFileSync(
        relReleasePath,
        src.replace(target, target + "      if(!dir&&item.name==='vsaLLM')continue\n")
      )
    }
  }

  if (existsSync(relVerifyPath)) {
    const src = readFileSync(relVerifyPath, 'utf8')
    if (!src.includes("entry.name==='jsMiniBrain'")) {
      const oldSingle = "if(!prefix&&entry.name==='vsaLLM')continue\n"
      const bothLine = "if(!prefix&&(entry.name==='vsaLLM'||entry.name==='jsMiniBrain'))continue\n"
      if (src.includes(oldSingle)) {
        writeFileSync(relVerifyPath, src.replace(oldSingle, bothLine))
      } else {
        const target = '    for(const entry of entries){\n'
        assert(src.includes(target), 'Unexpected inventory() signature in staging99/verify.mjs')
        writeFileSync(relVerifyPath, src.replace(target, target + '      ' + bothLine))
      }
    }
  }
}

if (process.argv[1] && resolve(process.argv[1]) === import.meta.filename) {
  const {values} = parseArgs({options: {
    target: {type: 'string'}, archive: {type: 'string'}, 'into-nlu-demo': {type: 'boolean'}, verify: {type: 'boolean'}
  }})
  const {manifest, targetDir} = await stageWebBundle({
    intoNluDemo: values['into-nlu-demo'],
    verify: values.verify,
    targetDir: values.target,
    policyArchivePath: values.archive
  })
  console.log(
    JSON.stringify(
      {
        [values.verify ? 'verified' : 'stagedTo']: targetDir,
        policyUntrained: manifest.policyUntrained,
        totalFiles: manifest.totalFiles,
        totalBytes: manifest.totalBytes,
        policyBytes: manifest.files['assets/vsallm.zip']?.bytes ?? 0,
        readerBytes: manifest.files['assets/chunker-i8.sc.gz']?.bytes ?? 0,
        commonsenseBytes: manifest.files['assets/commonsense.json.gz']?.bytes ?? 0
      },
      null,
      2
    )
  )
}
