// Standalone VSA Network, Own Word Table & 5 Research Metrics Test (`tests/vsa-metrics.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel, buildBootstrapArchive} from '../src/vsa/index.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const WASM_PATH = resolve(resolveSopworldsRoot(import.meta.dirname), 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CHUNKER_PATH = resolve(resolveSopworldsRoot(import.meta.dirname), 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')

test('standalone VSA policy loads its own word table and exposes all 5 research metrics on every step', async () => {
  const config = await compileVsaLlmMenu()
  const archive = await buildBootstrapArchive(config)
  const modelJs = await createVsaModel({archiveBytes: archive, wasmBytes: null, config})

  assert.equal(modelJs.mode, 'vsaLLM')
  assert.equal(modelJs.untrained, true)
  assert(modelJs.vocabSize >= 10)
  assert(modelJs.parameterCount > 100000)

  const reader = existsSync(CHUNKER_PATH)
    ? await openSyntaxReader(readFileSync(CHUNKER_PATH), {
        wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
      })
    : await openSyntaxReader(null, {allowTestChunker: true})
  const kb = createKnowledgeBase()
  const session = createCognitiveSession({policy: modelJs, reader, kb, config})

  const res = await session.send('I spent two nights in Riga and five in Oslo.')
  const ex = res.exchange
  assert.equal(ex.provenance.policyOrigin, 'vsaLLM:untrained')
  assert(ex.partTraces.length >= 1)

  const firstStep = ex.partTraces[0].steps[0]
  assert(firstStep.metrics, 'Expected step metrics on prediction trace')
  const m = firstStep.metrics

  // 1. Geometric VSA Perplexity
  assert(Number.isFinite(m.vsaPerplexity) && m.vsaPerplexity >= 1, `Invalid vsaPerplexity: ${m.vsaPerplexity}`)
  // 2. Cosine Resonance Margin
  assert(Number.isFinite(m.resonanceMargin.opMargin) && m.resonanceMargin.opMargin >= 0)
  // 3. Cleanup Entropy
  assert(Number.isFinite(m.cleanupEntropy) && m.cleanupEntropy >= 0 && m.cleanupEntropy <= 1.0001)
  // 4. Explanatory Coverage
  assert(Number.isFinite(m.explanatoryCoverage) && m.explanatoryCoverage >= 0 && m.explanatoryCoverage <= 1)
  // 5. Step MDL
  assert(Number.isFinite(m.stepMdl.totalBits) && m.stepMdl.totalBits >= 0)
  assert(Number.isFinite(m.stepMdl.uniformBits) && m.stepMdl.uniformBits > 0)

  // Verify WASM kernel parity when kernels.wasm is available locally
  if (existsSync(WASM_PATH)) {
    const wasmBytes = readFileSync(WASM_PATH)
    const modelWasm = await createVsaModel({archiveBytes: archive, wasmBytes, config})
    const sessionWasm = createCognitiveSession({policy: modelWasm, reader, kb, config})
    const resWasm = await sessionWasm.send('I spent two nights in Riga and five in Oslo.')
    const wasmStep = resWasm.exchange.partTraces[0].steps[0]
    assert.equal(wasmStep.action, firstStep.action, 'WASM and pure-JS Float32 kernels must predict identical actions')
    assert(Math.abs(wasmStep.metrics.vsaPerplexity - m.vsaPerplexity) < 1e-2)
  }
})
