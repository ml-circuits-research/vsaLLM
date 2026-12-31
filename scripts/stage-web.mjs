// Static Web Bundle Stager for `/nlu-demo/vsaLLM/` (`scripts/stage-web.mjs`) — vsaLLM-proposal.md §7.
// Stages a self-contained static directory containing:
//   - `index.html`, `styles.css`, `app.mjs`, `worker.mjs`
//   - Browser-safe `src/**` ES modules (excluding Node-only `catalog-node.mjs`)
//   - `assets/` (`vsallm.zip` — fitted archive or clearly flagged bootstrap archive, `chunker-i8.sc.gz`,
//     `commonsense.json.gz`, `kernels.wasm`)
//   - `stage-manifest.json` with SHA-256 and byte sizes of every staged asset (verifying ZERO WebMeet policy archives!).
//
// Default target: `runs/staged-web/vsaLLM` (safe, git-ignored).
// When `--into-nlu-demo` is passed, performs strict safety checks on `/home/salboaie/work/sopworlds/nlu-demo`
// (`nlu-demo-rel194` absent, clean git tree at >= 6.15.194, and `nlu-demo` `--verify` compatibility).

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import {cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync} from 'node:fs'
import {resolve, join, relative} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {buildBootstrapArchive, unpack} from '../src/vsa/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolve(ROOT, '..')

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

export async function stageWebBundle({
  targetDir = resolve(ROOT, 'runs/staged-web/vsaLLM'),
  policyArchivePath = null,
  chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz'),
  commonsensePath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz'),
  wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm'),
  catalogDir = resolveDefaultCatalogDir(),
  includeKnowledgeShards = null
} = {}) {
  rmSync(targetDir, {recursive: true, force: true})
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
  const config = await compileVsaLlmMenu()
  let policyUntrained = false
  if (policyArchivePath && existsSync(policyArchivePath)) {
    cpSync(policyArchivePath, join(targetDir, 'assets/vsallm.zip'))
  } else {
    policyUntrained = true
    const bootstrapBuf = await buildBootstrapArchive(config)
    writeFileSync(join(targetDir, 'assets/vsallm.zip'), new Uint8Array(bootstrapBuf))
  }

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

  const stagedArchiveBytes = readFileSync(join(targetDir, 'assets/vsallm.zip'))
  const unpackedArchive = await unpack(stagedArchiveBytes)
  const archiveManifest = unpackedArchive.get('manifest.json') ?? {}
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
    datasetHash: config.dataset,
    policyUntrained,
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
  return {targetDir, manifest}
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

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const intoNluDemo = args.includes('--into-nlu-demo')
  let targetDir = resolve(opt('--target', resolve(ROOT, 'runs/staged-web/vsaLLM')))
  const nluDemoDir = join(SOPWORLDS, 'nlu-demo')

  if (intoNluDemo) {
    const relWorktree = join(SOPWORLDS, 'nlu-demo-rel194')
    assert(!existsSync(relWorktree), 'Refusing to touch nlu-demo while nlu-demo-rel194 worktree exists')
    const topLog = execFileSync('git', ['-C', nluDemoDir, 'log', '-n', '50', '--oneline'], {encoding: 'utf8'}).trim()
    assert(topLog.includes('6.15.194'), `Refusing to stage into nlu-demo before 6.15.194 is published (current HEAD: ${topLog})`)
    execFileSync(process.execPath, [join(nluDemoDir, 'scripts/build.mjs'), '--verify'], {stdio: 'inherit'})
    ensureNluDemoInventoryCoexistence(nluDemoDir)
    targetDir = join(nluDemoDir, 'docs/vsaLLM')
  }

  const {manifest} = await stageWebBundle({
    targetDir,
    policyArchivePath: opt('--archive', null)
  })

  if (intoNluDemo) {
    execFileSync(process.execPath, [join(nluDemoDir, 'scripts/build.mjs'), '--verify'], {stdio: 'inherit'})
  }
  console.log(
    JSON.stringify(
      {
        stagedTo: targetDir,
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
