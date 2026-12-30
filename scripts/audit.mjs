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
  'weights/vsallm-runB.zip'
])
const MAX_POLICY_ARCHIVE_BYTES = 16 * 1024 * 1024
const MAX_LEXICAL_ARRAY_LITERAL_ITEMS = 16
const CLOSED_CLASS_ARRAY_ALLOWLIST = new Set([
  'src/kb/grammar.mjs',
  'src/tools/menu.mjs',
  'src/tools/converse-book.mjs'
])
const FORBIDDEN_RAW_TEXT_RE = /\.(?:visitorText|sourceText|joinedLow)\b|\bsplitRawSentences\b/
const FORBIDDEN_READING_SOURCETEXT_RE = /\.(?:visitorText|sourceText|joinedLow)\b|\bsplitRawSentences\b|['"]sourceText['"]/

// Scan comment-stripped JS source for 1D string-literal arrays (`['a', 'b', ...]`, `new Set([...])`, `freezeSet([...])`)
// and return any array whose top-level elements are > `maxItems` string literals.
function findOversizedStringArrays(codeOnly, maxItems = MAX_LEXICAL_ARRAY_LITERAL_ITEMS) {
  const violations = []
  const n = codeOnly.length
  let i = 0

  const skipString = quote => {
    i++
    while (i < n) {
      const ch = codeOnly[i]
      if (ch === '\\') {
        i += 2
        continue
      }
      if (ch === quote) {
        i++
        return
      }
      i++
    }
  }

  while (i < n) {
    const ch = codeOnly[i]
    if (ch === "'" || ch === '"' || ch === '`') {
      skipString(ch)
      continue
    }
    if (ch === '[') {
      const startOffset = i
      let depth = 1
      let j = i + 1
      let topLevelStrings = 0
      let topLevelNonStrings = 0
      let elemHasString = false
      let elemHasOther = false

      const flushElem = () => {
        if (elemHasString && !elemHasOther) topLevelStrings++
        else if (elemHasString || elemHasOther) topLevelNonStrings++
        elemHasString = false
        elemHasOther = false
      }

      while (j < n && depth > 0) {
        const cj = codeOnly[j]
        if (cj === "'" || cj === '"' || cj === '`') {
          if (depth === 1 && cj !== '`') elemHasString = true
          else if (depth === 1) elemHasOther = true
          const q = cj
          j++
          while (j < n) {
            if (codeOnly[j] === '\\') {
              j += 2
              continue
            }
            if (codeOnly[j] === q) {
              j++
              break
            }
            j++
          }
          continue
        }
        if (cj === '[' || cj === '(' || cj === '{') {
          if (depth === 1) elemHasOther = true
          depth++
          j++
          continue
        }
        if (cj === ']' || cj === ')' || cj === '}') {
          depth--
          if (depth === 0) {
            flushElem()
            break
          }
          j++
          continue
        }
        if (depth === 1) {
          if (cj === ',') {
            flushElem()
          } else if (!/\s/.test(cj)) {
            elemHasOther = true
          }
        }
        j++
      }

      if (topLevelStrings > maxItems && topLevelNonStrings === 0) {
        const line = codeOnly.slice(0, startOffset).split('\n').length
        const preview = codeOnly.slice(startOffset, Math.min(n, startOffset + 100)).replace(/\s+/g, ' ')
        violations.push({line, count: topLevelStrings, preview})
      }
    }
    i++
  }
  return violations
}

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

      // Ban raw-text re-parsing tokens (`.visitorText`, `.sourceText`, `.joinedLow`, `splitRawSentences`)
      // in Deduction, WorkingMemory, Datalog, and Tools, and forbid `sourceText` attachment in Reading!
      const isNoRawTextModule =
        rel === 'src/cognitive/working-memory.mjs' ||
        rel === 'src/cognitive/story-deduction.mjs' ||
        rel === 'src/cognitive/datalog.mjs' ||
        rel.startsWith('src/tools/')
      if (isNoRawTextModule && ext === '.mjs') {
        const m = codeOnly.match(FORBIDDEN_RAW_TEXT_RE)
        assert(!m, `Second raw-text parser violation in ${rel}: forbidden token "${m?.[0]}"`)
      }
      if (rel === 'src/cognitive/reading.mjs') {
        const m = codeOnly.match(FORBIDDEN_READING_SOURCETEXT_RE)
        assert(!m, `Raw sourceText/visitorText leak violation in ${rel}: forbidden token "${m?.[0]}"`)
      }

      // Ban open-class string array / Set literals (`> 16` string items) in `src/` outside allowlisted closed-class/protocol modules
      if (
        rel.startsWith('src/') &&
        !rel.startsWith('src/vendor/') &&
        !CLOSED_CLASS_ARRAY_ALLOWLIST.has(rel) &&
        ext === '.mjs'
      ) {
        const oversized = findOversizedStringArrays(codeOnly, MAX_LEXICAL_ARRAY_LITERAL_ITEMS)
        assert(
          oversized.length === 0,
          `Open-class word list violation in ${rel} (>${MAX_LEXICAL_ARRAY_LITERAL_ITEMS} string items): ` +
            oversized.map(v => `line ${v.line} (${v.count} items: ${v.preview})`).join('; ')
        )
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
