// Unit & Gate 1 Tests for MBPP Train/Dev Pre-Split and `src/jsminibrain/reading.mjs` (`tests/jsminibrain-reading.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'
import {ensureMbppSplitManifest, DEFAULT_SPLIT_JSON} from '../training/jsminibrain-mbpp-split.mjs'
import {openSyntaxReader, readProgrammingRequest} from '../src/jsminibrain/reading.mjs'
import {runReading50Measurement} from '../scripts/check-jsminibrain-reading-50.mjs'

const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')

test('MBPP pre-split strictly uses official train IDs 601..974 (300 train / 74 dev, 0 sealed test IDs, check-batch ok)', () => {
  const {record} = ensureMbppSplitManifest()
  assert.equal(record.trainCount, 300)
  assert.equal(record.devCount, 74)
  assert.equal(record.sealedTestTasksUntouched, 500)
  assert.equal(record.multiPlEUsed, false)
  assert.equal(record.trainDevProblemBody5GramOverlaps, 0)
  assert.equal(record.trainDevFnNameOverlaps, 0)
  assert.equal(record.checkBatch.checkBatchTrainVsDevStatus, 'ok')
  assert.equal(record.checkBatch.checkBatchTrainVsWebmeetStatus, 'ok')
  for (const id of [...record.trainIds, ...record.devIds]) {
    assert(id >= 601 && id <= 974, `Task ID ${id} outside permitted MBPP train range 601..974`)
  }
  assert(existsSync(DEFAULT_SPLIT_JSON))
})

test('readProgrammingRequest preserves exact offsets, case/prefix identifiers, empty literals, fences, I/O pairs, and exclusions', async () => {
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })

  const reqText =
    'Rename `getUser` to `loadUser` in src/api/caller.mjs, leave `getUserById` alone and keep `[4, 9, 2]` -> 7 and [] -> null unchanged.\n```js\nfunction getUser(id) {\n  // TODO\n}\n```'
  const res = readProgrammingRequest(reqText, reader, {
    examples: [{inputs: [[6, 6]], output: null}]
  })

  // Exact UTF-16 offset round-trip on every span
  for (const sp of res.codeSpans) {
    assert.equal(reqText.slice(sp.start, sp.end), sp.raw)
  }

  // Case and prefix distinction (`getUser` vs `getUserById` vs `loadUser`)
  const inlineNames = res.codeSpans.filter(s => s.kind === 'inline').map(s => s.content)
  assert(inlineNames.includes('getUser'))
  assert(inlineNames.includes('loadUser'))
  assert(inlineNames.includes('getUserById'))

  // Exclusion polarity on `getUserById` ("leave `getUserById` alone")
  const byIdSpan = res.codeSpans.find(s => s.content === 'getUserById')
  assert(byIdSpan?.excludedOrPreserved, 'Expected `getUserById` to be marked excludedOrPreserved')

  // File path, empty array `[]`, null, fenced incomplete snippet diagnostic, and both inline + editor examples
  assert(res.codeSpans.some(s => s.kind === 'path' && s.raw === 'src/api/caller.mjs'))
  assert(res.codeSpans.some(s => s.kind === 'array' && s.raw === '[]' && Array.isArray(s.parsedValue) && s.parsedValue.length === 0))
  const fenced = res.codeSpans.find(s => s.kind === 'fenced')
  assert.equal(fenced?.diagnostic, 'incomplete_snippet')
  assert.equal(res.examples.length, 3)

  // Emits typed `code.span`, `spec.in`, `spec.out`, and `spec.ex` wires
  assert(res.wires.some(w => w.type === 'code.span'))
  assert(res.wires.some(w => w.type === 'spec.in'))
  assert(res.wires.some(w => w.type === 'spec.out'))
  assert.equal(res.wires.filter(w => w.type === 'spec.ex').length, 3)
})

test('Gate 1 — 50 real programming requests Reading preservation report achieves >= 96% and logs raw chunker losses', async () => {
  const report = await runReading50Measurement()
  assert.equal(report.sampleSize, 50)
  assert.equal(report.sealedMbppTestTouched, 0)
  assert(report.unassistedSyntacticChunkerBaseline.lossCount > 0)
  assert(report.jsMiniBrainReadingPreservation.exactSpanPreservationPct >= 98)
  assert(report.jsMiniBrainReadingPreservation.identifierCaseAndPrefixPreservationPct >= 98)
  assert(report.jsMiniBrainReadingPreservation.literalPreservationPct >= 98)
  assert(report.jsMiniBrainReadingPreservation.requestsAllEvidenceIntactPct >= 96)
})
