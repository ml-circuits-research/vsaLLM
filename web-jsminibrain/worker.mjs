// Dedicated Browser Web Worker for `/nlu-demo/jsMiniBrain/` (`jsMiniBrain.md §2 & §9`).
// Strictly loads ONLY jsMiniBrain's own standalone archive (`./assets/jsminibrain.zip`),
// `syntacticChunker` (`./assets/chunker-i8.sc.gz`), optional `./assets/kernels.wasm`,
// and `k-js` SOPLang programming catalogue (`./src/jsminibrain/schemas/k-js/catalog.sop`).
// NEVER loads `vsaLLM`, WebMeet, or external LLM weights!

import {compileJsMiniBrainMenu} from './src/jsminibrain/menu.mjs'
import {createVsaModel, buildBootstrapArchive} from './src/vsa/index.mjs'
import {openSyntaxReader} from './src/jsminibrain/reading.mjs'
import {createJsMiniBrainSession} from './src/jsminibrain/loop.mjs'
import {createCodeKnowledgeBase} from './src/jsminibrain/kb-code.mjs'

let session = null

async function tryFetchBytes(relUrl) {
  try {
    const res = await fetch(new URL(relUrl, import.meta.url))
    if (!res.ok) return null
    return await res.arrayBuffer()
  } catch {
    return null
  }
}

async function tryFetchText(relUrl) {
  try {
    const res = await fetch(new URL(relUrl, import.meta.url))
    if (!res.ok) return ''
    return await res.text()
  } catch {
    return ''
  }
}

async function initializeWorker() {
  const config = await compileJsMiniBrainMenu()
  const [archiveBytes, wasmBytes, chunkerBytes, sopCatalogText] = await Promise.all([
    tryFetchBytes('./assets/jsminibrain.zip'),
    tryFetchBytes('./assets/kernels.wasm'),
    tryFetchBytes('./assets/chunker-i8.sc.gz'),
    tryFetchText('./src/jsminibrain/schemas/k-js/catalog.sop')
  ])

  if (!chunkerBytes) {
    throw Error('Missing required syntacticChunker asset (./assets/chunker-i8.sc.gz)')
  }

  const effectiveArchive = archiveBytes ?? (await buildBootstrapArchive(config))
  const policy = await createVsaModel({
    archiveBytes: effectiveArchive,
    wasmBytes,
    config
  })
  const reader = await openSyntaxReader(chunkerBytes, {wasm: wasmBytes})
  const codeKb = createCodeKnowledgeBase({sopText: sopCatalogText})

  session = createJsMiniBrainSession({
    policy,
    reader,
    codeKb,
    config,
    enableDeduction: true
  })
  return session.getAssetReport()
}

self.addEventListener('message', async event => {
  const msg = event.data ?? {}
  try {
    if (msg.type === 'init') {
      const assets = await initializeWorker()
      self.postMessage({type: 'ready', assets})
    } else if (msg.type === 'send') {
      if (!session) await initializeWorker()
      const res = await session.send(msg.text, {examples: msg.examples ?? []})
      self.postMessage({
        type: 'turn-result',
        replyText: res.replyText,
        exchange: res.exchange
      })
    } else if (msg.type === 'recheck') {
      if (!session) await initializeWorker()
      const chk = session.setExamples(msg.examples ?? [])
      self.postMessage({type: 'recheck-result', lastCheck: chk})
    } else if (msg.type === 'reset') {
      if (session) session.reset()
      self.postMessage({type: 'reset-done'})
    }
  } catch (err) {
    self.postMessage({type: 'error', error: err?.message ?? String(err)})
  }
})
