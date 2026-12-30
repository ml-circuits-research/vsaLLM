// Repository & Architecture Boundary Audit (`scripts/audit.mjs`) — `npm run audit`.
// Verifies:
//   1. Required top-level documentation & contracts exist.
//   2. Zero imports, fetches, or dependencies on WebMeet policy archives (`starts162.zip`,
//      `smalltalk.zip`, `reasoning.zip`, `rvss.zip`, `brainvss.zip`, `toolVSS`, `wireVSS`)
//      or diagram/story-sketch/profiling modules anywhere in `src/`, `web/`, or `eval/`.
//   3. Zero browser-incompatible `node:` imports inside browser-bundleable modules (`src/` except `catalog-node.mjs`, and `web/`).
//   4. Zero heavy binaries (`> 250 KB` or `.pt`, `.onnx`, `.npz`, `.zip`, `.sqlite`) tracked or untracked outside `runs/`.
//   5. Every `.mjs` module passes `node --check` syntax validation.

import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync, readdirSync, readFileSync, statSync} from 'node:fs'
import {resolve, join, relative, extname} from 'node:path'

const ROOT = resolve(import.meta.dirname, '..')

const REQUIRED_DOCS = [
  '.gitignore',
  'LICENSE',
  'PROPOSAL.md',
  'COGNITIVE-ARCHITECTURE.md',
  'AGENTS.md',
  'README.md',
  'package.json'
]

const FORBIDDEN_RUNTIME_TOKENS = [
  'starts162.zip',
  'smalltalk.zip',
  'reasoning.zip',
  'rvss.zip',
  'brainvss.zip',
  'toolVSS',
  'wireVSS',
  'wireVM-webmeet',
  'tool.draw-node',
  'tool.draw-arrow',
  'tool.draw-sketch',
  'tool.profile-infer',
  'rout.proof_graph',
  'profile-terms-rvss',
  'profile-links-interview'
]

const FORBIDDEN_BINARY_EXTS = new Set(['.pt', '.pth', '.onnx', '.npz', '.npy', '.zip', '.sqlite', '.gz', '.wasm'])
const MAX_SOURCE_FILE_BYTES = 250 * 1024
const ALLOWED_SINGLE_POLICY_ARCHIVES = new Set([
  'weights/vsallm-runA.zip',
  'weights/vsallm-runB.zip',
  'weights/vsallm-runC.zip',
  'weights/vsallm-r2-v1.zip',
  'weights/vsallm-r2-v2.zip',
  'weights/vsallm-r3-v3.zip',
  'weights/vsallm-r4-v4.zip'
])
const MAX_POLICY_ARCHIVE_BYTES = 16 * 1024 * 1024

function walkFiles(dir, ignoreDirs = new Set(['.git', 'node_modules', 'runs', 'dist', 'stage', '__pycache__'])) {
  const out = []
  if (!existsSync(dir)) return out
  for (const entry of readdirSync(dir, {withFileTypes: true})) {
    if (ignoreDirs.has(entry.name)) continue
    const full = join(dir, entry.name)
    if (entry.isDirectory()) out.push(...walkFiles(full, ignoreDirs))
    else if (entry.isFile()) out.push(full)
  }
  return out
}

function stripComments(source) {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/^\s*\/\/.*$/gm, '')
}

export function runAudit() {
  for (const doc of REQUIRED_DOCS) {
    assert(existsSync(join(ROOT, doc)), `Missing required repository file: ${doc}`)
  }

  const allFiles = walkFiles(ROOT)
  let checkedMjs = 0
  let maxBytesSeen = 0

  for (const file of allFiles) {
    const rel = relative(ROOT, file)
    const ext = extname(file).toLowerCase()
    const size = statSync(file).size
    if (size > maxBytesSeen) maxBytesSeen = size

    const isAllowedPolicyArchive = ALLOWED_SINGLE_POLICY_ARCHIVES.has(rel)
    if (isAllowedPolicyArchive) {
      assert(
        size <= MAX_POLICY_ARCHIVE_BYTES,
        `Active standalone policy archive exceeds ${MAX_POLICY_ARCHIVE_BYTES} bytes (${size} bytes): ${rel}`
      )
      continue
    }

    assert(!FORBIDDEN_BINARY_EXTS.has(ext), `Forbidden binary artifact in repository tree: ${rel}`)
    assert(
      size <= MAX_SOURCE_FILE_BYTES,
      `File exceeds ${MAX_SOURCE_FILE_BYTES} byte limit (${size} bytes): ${rel}`
    )

    if (ext === '.mjs') {
      execFileSync(process.execPath, ['--check', file], {stdio: 'pipe'})
      checkedMjs++
    }

    // Check browser-bundleable modules for `node:` imports and forbidden WebMeet tokens
    const isRuntimeModule =
      (rel.startsWith('src/') || rel.startsWith('web/') || rel.startsWith('eval/')) &&
      (ext === '.mjs' || ext === '.html' || ext === '.css')

    if (isRuntimeModule) {
      const raw = readFileSync(file, 'utf8')
      const codeOnly = ext === '.mjs' ? stripComments(raw) : raw

      // `src/vsa/archive.mjs` contains an explicit DENY-LIST of forbidden archive names to reject them;
      // everywhere else in `src/`, `web/`, and `eval/`, those tokens must not appear in code at all!
      if (rel !== 'src/vsa/archive.mjs') {
        for (const tok of FORBIDDEN_RUNTIME_TOKENS) {
          assert(
            !codeOnly.includes(tok),
            `Independence violation: forbidden token "${tok}" found in runtime code ${rel}`
          )
        }
      }

      const isBrowserModule =
        (rel.startsWith('src/') && rel !== 'src/kb/catalog-node.mjs') || rel.startsWith('web/')
      if (isBrowserModule && ext === '.mjs') {
        assert(!/from\s+['"]node:/.test(codeOnly), `Browser-incompatible node: import in ${rel}`)
      }
    }
  }

  return {
    ok: true,
    totalRepoFiles: allFiles.length,
    checkedMjsModules: checkedMjs,
    maxFileBytes: maxBytesSeen
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const res = runAudit()
  console.log('vsaLLM audit passed:', JSON.stringify(res))
}
