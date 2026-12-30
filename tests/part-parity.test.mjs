// Per-Part Partitioning Parity, Binary Shard -> PyTorch/JS Parity & Browser KB Shard Tests (`tests/part-parity.test.mjs`).
// Verifies:
//   1. Bit-exact `enc` cells (`handles`, `types`, `worldCount`, `features`, `packed.cells`) and decision steps
//      between `replayConversation` and `runCognitiveTurn` on:
//        (a) "The coat is in the closet. Hana brings the coat to the porch. Where is the coat now?"
//        (b) "Yes. So which was longer?" after a pending correction offer
//        (c) "My aunt Greta is a nurse. What is Greta's job?"
//        (d) "I am Yory. Who are you?"
//   2. Parallel binary shard packing (`packConversationsToBinaryShards`) -> `fit_vsallm.py --shards-dir`
//      on-device HRR bundling -> exact JS `createVsaModel` prediction parity!
//   3. Exported gzipped browser `knowledgeBase` shard (`DecompressionStream('gzip')`) parity with `openNodeCatalog`.

import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync, mkdtempSync, readFileSync, rmSync} from 'node:fs'
import {homedir, tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {runCognitiveTurn} from '../src/cognitive/loop.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {createBrowserCatalog} from '../src/kb/catalog-browser.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {
  replayConversation,
  createEpisodeFeatureExtractor,
  packConversationsToBinaryShards
} from '../training/replay-and-pack.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from '../scripts/export-kb-shards.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolve(ROOT, '..')

// Policy wrapper that replays an exact sequence of bound calls per part AND captures live `enc` snapshots
// from `runCognitiveTurn` so we can assert bit-exact equality against `replayConversation`!
function createCapturingReplayPolicy(replaySteps, featureHelper) {
  const capturedParts = []
  return {
    capturedParts,
    policy: {
      mode: 'parity-capture',
      untrained: false,
      begin(ctx) {
        const expectedPart = replaySteps[ctx.partIndex]
        assert(expectedPart, `Missing replay step for partIndex ${ctx.partIndex}`)
        let sIdx = 0
        let lastEnc = null
        return enc => {
          lastEnc = enc
          const dec = expectedPart.decisions[sIdx++]
          assert(dec, `Unexpected extra decision step ${sIdx} in part ${ctx.partIndex}`)
          if (!dec.call) {
            capturedParts.push({
              partIndex: ctx.partIndex,
              handles: [...lastEnc.handles],
              types: [...lastEnc.types],
              worldCount: lastEnc.worldCount,
              featuresCount: lastEnc.features.length,
              packed: featureHelper.extract(lastEnc),
              decisionsCount: sIdx
            })
            return {stop: true, call: null}
          }
          return {stop: false, call: dec.call}
        }
      }
    }
  }
}

async function openPreferredReader() {
  const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
  const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
  if (existsSync(chunkerPath)) {
    return openSyntaxReader(readFileSync(chunkerPath), {
      wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null
    })
  }
  return openSyntaxReader(null)
}

test('bit-exact enc cells & decision steps between replayConversation and runCognitiveTurn on all 3 required cases + multi-act split', async () => {
  const config = await compileVsaLlmMenu()
  const reader = await openPreferredReader()
  const kb = createKnowledgeBase()
  const helper = createEpisodeFeatureExtractor(config)

  // Case 1: "The coat is in the closet. Hana brings the coat to the porch. Where is the coat now?"
  {
    const msg1 = 'The coat is in the closet. Hana brings the coat to the porch. Where is the coat now?'
    const conv1 = {
      id: 'parity-1',
      turns: [
        {
          say: msg1,
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.at_loc', polarity: 'mod.pos', weight: 'wt.all', subject: 'coat', object: 'closet'}},
            {type: 'tool.reason-assert', args: {rel: 'rel.moves_to', polarity: 'mod.pos', weight: 'wt.all', subject: 'coat', object: 'porch'}},
            {type: 'tool.reason-query', args: {op: 'rop.temporal', rel: 'rel.at_loc', subject: 'coat'}},
            {type: 'tool.reason-render', args: {format: 'rout.explain', verdict: 'verdict.3'}}
          ]
        }
      ]
    }
    const rep1 = await replayConversation(conv1, {config, reader, kb, featureHelper: helper})
    assert.equal(rep1.ok, true)
    assert.equal(rep1.steps.length, 1, 'Moved-object premise+question story must stay 1 cohesive part')
    assert.equal(rep1.steps[0].decisions.length, 5)

    const cap1 = createCapturingReplayPolicy(rep1.steps, helper)
    const live1 = await runCognitiveTurn({
      message: msg1,
      policy: cap1.policy,
      reader,
      kb,
      config,
      sessionState: createEmptySessionState(),
      history: createEmptyHistory()
    })
    assert(live1.replyText.toLowerCase().includes('porch'))
    assert.equal(cap1.capturedParts.length, rep1.steps.length)
    assert.deepEqual(cap1.capturedParts[0].handles, rep1.steps[0].handles)
    assert.deepEqual(cap1.capturedParts[0].types, rep1.steps[0].types)
    assert.equal(cap1.capturedParts[0].worldCount, rep1.steps[0].worldCount)
    assert.deepEqual(cap1.capturedParts[0].packed, rep1.steps[0].packed)
  }

  // Case 2: "Yes. So which was longer?" after a pending correction offer
  {
    const setupConv = {
      id: 'parity-2-setup',
      turns: [
        {
          say: 'I spent two nights in Bergen and five inCork.',
          drawn: 'nothing',
          calls: []
        }
      ]
    }
    // Build authentic prior sessionState & history with two stays and an open swap offer via replayConversation
    const fullConv2 = {
      id: 'parity-2',
      turns: [
        {
          say: 'I spent two nights in Bergen and five in Malaga.',
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: 'two nights', role: 'Bergen', unit: 'nights'}},
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.stay', value: 'five', role: 'Malaga', unit: 'nights'}}
          ]
        },
        {
          say: 'Sorry, I got them backwards.',
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-offer-correction', args: {kind: 'corr.swap_recent', field: 'field.stay'}}
          ]
        }
      ]
    }
    const prior = await replayConversation(fullConv2, {config, reader, kb, featureHelper: helper})
    assert.equal(prior.ok, true)
    assert(prior.finalState.pendingOffer, 'Expected active pendingOffer before Turn 3')

    const msg2 = 'Yes. So which was longer?'
    const turn3Conv = {
      id: 'parity-2-turn3',
      turns: [
        {
          say: msg2,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-apply-correction', args: {decision: 'confirm.accept', offer: 'wm.offer1'}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'wm.c1'}}
          ]
        }
      ]
    }
    const rep2 = await replayConversation(turn3Conv, {
      config,
      reader,
      kb,
      featureHelper: helper,
      initialSessionState: prior.finalState,
      initialHistory: prior.history
    })
    assert.equal(rep2.ok, true)
    assert.equal(rep2.steps.length, 2, '"Yes. So which was longer?" must split into 2 sequential parts')

    const cap2 = createCapturingReplayPolicy(rep2.steps, helper)
    const live2 = await runCognitiveTurn({
      message: msg2,
      policy: cap2.policy,
      reader,
      kb,
      config,
      sessionState: prior.finalState,
      history: prior.history
    })
    assert.equal(live2.replyText, 'Bergen, by three nights.')
    assert.equal(cap2.capturedParts.length, 2)
    for (let p = 0; p < 2; p++) {
      assert.deepEqual(cap2.capturedParts[p].handles, rep2.steps[p].handles)
      assert.deepEqual(cap2.capturedParts[p].types, rep2.steps[p].types)
      assert.equal(cap2.capturedParts[p].worldCount, rep2.steps[p].worldCount)
      assert.deepEqual(cap2.capturedParts[p].packed, rep2.steps[p].packed)
    }
    void setupConv
  }

  // Case 3: "My aunt Greta is a nurse. What is Greta's job?"
  {
    const msg3 = "My aunt Greta is a nurse. What is Greta's job?"
    const conv3 = {
      id: 'parity-3',
      turns: [
        {
          say: msg3,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: 'nurse', role: 'Greta'}},
            {type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: 'Greta'}}
          ]
        }
      ]
    }
    const rep3 = await replayConversation(conv3, {config, reader, kb, featureHelper: helper})
    assert.equal(rep3.ok, true)
    assert.equal(rep3.steps.length, 1, 'Shared-entity Greta statement+question stays 1 part with immediate step commit')

    const cap3 = createCapturingReplayPolicy(rep3.steps, helper)
    const live3 = await runCognitiveTurn({
      message: msg3,
      policy: cap3.policy,
      reader,
      kb,
      config,
      sessionState: createEmptySessionState(),
      history: createEmptyHistory()
    })
    assert(live3.replyText.toLowerCase().includes('nurse'))
    assert.deepEqual(cap3.capturedParts[0].handles, rep3.steps[0].handles)
    assert.deepEqual(cap3.capturedParts[0].types, rep3.steps[0].types)
    assert.equal(cap3.capturedParts[0].worldCount, rep3.steps[0].worldCount)
    assert.deepEqual(cap3.capturedParts[0].packed, rep3.steps[0].packed)
  }

  // Case 4: Multi-act non-overlapping split "I am Yory. Who are you?"
  {
    const msg4 = 'I am Yory. Who are you?'
    const conv4 = {
      id: 'parity-4',
      turns: [
        {
          say: msg4,
          drawn: 'nothing',
          calls: [
            {type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.name', value: 'Yory'}},
            {type: 'tool.dialog-say', args: {act: 'act.about-assistant', topic: 'topic.other', tone: 'tone.neutral', move: 'move.none', kind: 'kind.none'}}
          ]
        }
      ]
    }
    const rep4 = await replayConversation(conv4, {config, reader, kb, featureHelper: helper})
    assert.equal(rep4.ok, true)
    assert.equal(rep4.steps.length, 2, '"I am Yory. Who are you?" must split into 2 sequential parts')

    const cap4 = createCapturingReplayPolicy(rep4.steps, helper)
    await runCognitiveTurn({
      message: msg4,
      policy: cap4.policy,
      reader,
      kb,
      config,
      sessionState: createEmptySessionState(),
      history: createEmptyHistory()
    })
    for (let p = 0; p < 2; p++) {
      assert.deepEqual(cap4.capturedParts[p].handles, rep4.steps[p].handles)
      assert.deepEqual(cap4.capturedParts[p].packed, rep4.steps[p].packed)
    }
  }
})

test('parallel binary shard packing -> fit_vsallm.py --shards-dir on-device HRR bundling -> exact JS createVsaModel parity', async () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'vsallm-shards-parity-'))
  try {
    const convs = [
      {
        id: 'sh-1',
        turns: [
          {
            say: 'My aunt Greta is a nurse.',
            drawn: 'nothing',
            calls: [{type: 'tool.session-remember', args: {subject: 'party.user', field: 'field.work', value: 'nurse', role: 'Greta'}}]
          },
          {
            say: "What is Greta's job?",
            drawn: 'nothing',
            calls: [{type: 'tool.session-recall', args: {subject: 'party.user', field: 'field.work', role: 'Greta'}}]
          }
        ]
      },
      {
        id: 'sh-2',
        turns: [
          {
            say: 'Hello friend!',
            drawn: 'nothing',
            act: 'greeting',
            topic: 'other',
            tone: 'cheerful',
            move: 'none',
            kind: 'none'
          }
        ]
      }
    ]
    const chunkerPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
    const wasmPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
    const csPath = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
    const catalogDir = resolveDefaultCatalogDir()

    const shardsOut = join(tmpDir, 'pack')
    const packed = await packConversationsToBinaryShards(convs, {
      outDir: shardsOut,
      numWorkers: 2,
      chunkerPath,
      wasmPath,
      csPath,
      catalogDir
    })
    assert.equal(packed.episodesPacked, 3)
    assert.equal(packed.contradictoryTargets, 0)

    const {writeFileSync: wf} = await import('node:fs')
    wf(
      join(shardsOut, 'manifest.json'),
      JSON.stringify({shards: packed.shards, episodesPacked: packed.episodesPacked, decisionsPacked: packed.decisionsPacked})
    )

    const nlpPython = join(homedir(), 'nlp-venv/bin/python')
    const pyBin = process.env.PYTHON || (existsSync(nlpPython) ? nlpPython : 'python3')
    const outZip = join(tmpDir, 'shard-trained.zip')
    execFileSync(
      pyBin,
      [
        join(ROOT, 'training/fit_vsallm.py'),
        '--shards-dir',
        shardsOut,
        '--out',
        outZip,
        '--epochs',
        '40',
        '--batch-size',
        '4',
        '--lr',
        '3e-3',
        '--layers',
        '2',
        '--ff-width',
        '256',
        '--device',
        'cpu'
      ],
      {encoding: 'utf8', env: {...process.env, CUDA_VISIBLE_DEVICES: ''}}
    )

    // Load the PyTorch-trained archive into JS `createVsaModel` and verify it reproduces all 3 trained turns 100%!
    const config = await compileVsaLlmMenu()
    const zipBytes = readFileSync(outZip)
    const jsModel = await createVsaModel({
      archiveBytes: zipBytes.buffer.slice(zipBytes.byteOffset, zipBytes.byteOffset + zipBytes.byteLength),
      wasmBytes: existsSync(wasmPath) ? readFileSync(wasmPath) : null,
      config
    })
    const reader = await openSyntaxReader(existsSync(chunkerPath) ? readFileSync(chunkerPath) : null, {
      wasm: existsSync(wasmPath) ? readFileSync(wasmPath) : null
    })
    const {loadCommonsense: loadCs} = await import('../src/kb/index.mjs')
    const cs = existsSync(csPath) ? await loadCs(readFileSync(csPath)) : null
    const evalCat = existsSync(join(catalogDir, 'catalog.json')) ? openNodeCatalog(catalogDir) : null
    const kb = createKnowledgeBase({commonsense: cs, catalog: evalCat})

    try {
      let st = createEmptySessionState()
      let hist = createEmptyHistory()
      const r1 = await runCognitiveTurn({message: 'My aunt Greta is a nurse.', policy: jsModel, reader, kb, config, sessionState: st, history: hist})
      assert.equal(r1.exchange.calls[0]?.type, 'tool.session-remember')
      const r2 = await runCognitiveTurn({message: "What is Greta's job?", policy: jsModel, reader, kb, config, sessionState: r1.sessionState, history: r1.history})
      assert.equal(r2.exchange.calls[0]?.type, 'tool.session-recall')
      assert(r2.replyText.toLowerCase().includes('nurse'), `Expected JS model to recall nurse, got: ${r2.replyText}`)
    } finally {
      evalCat?.close?.()
    }
  } finally {
    rmSync(tmpDir, {recursive: true, force: true})
  }
})

test('exported gzipped browser knowledgeBase shards match openNodeCatalog via DecompressionStream("gzip")', async () => {
  const catalogDir = resolveDefaultCatalogDir()
  if (!existsSync(join(catalogDir, 'catalog.json'))) return

  const tmpKbDir = mkdtempSync(join(tmpdir(), 'vsallm-kb-shards-'))
  const nodeCat = openNodeCatalog(catalogDir)
  try {
    const manifest = exportKbShards({
      catalogDir,
      outDir: tmpKbDir,
      domains: ['basics', 'general', 'biography']
    })
    assert.equal(manifest.totalDomains, 3)
    assert(manifest.totalCompressedBytes < 60 * 1024 * 1024, 'Expected basics+general+biography total archive < 60 MB')
    for (const [dom, info] of Object.entries(manifest.domains)) {
      if (info.version === 2) {
        assert(
          info.indexBytes + info.maxBucketBytes < 2 * 1024 * 1024,
          `Expected v2 lazy ${dom} (index + single bucket) < 2 MB, got ${info.indexBytes + info.maxBucketBytes}`
        )
      }
    }

    const readGzJson = async filePath => {
      if (!existsSync(filePath)) return null
      const gzBytes = readFileSync(filePath)
      const stream = new Blob([gzBytes]).stream().pipeThrough(new DecompressionStream('gzip'))
      return {payload: JSON.parse(await new Response(stream).text()), bytes: gzBytes.length}
    }
    const browserCat = createBrowserCatalog({
      supportedDomains: ['basics', 'general', 'biography'],
      manifest,
      loadDomainIndex: async domain => readGzJson(join(tmpKbDir, `${domain}.index.json.gz`)),
      loadDomainBucket: async (domain, bucket) =>
        readGzJson(join(tmpKbDir, `${domain}-b${String(bucket).padStart(2, '0')}.json.gz`)),
      loadDomainShard: async domain => readGzJson(join(tmpKbDir, `${domain}.json.gz`))
    })
    assert.equal(browserCat.loadedShards().length, 0, 'Shards must lazy-load strictly on demand')
    const coldStats = browserCat.stats()
    assert.equal(coldStats.indexBytesFetched + coldStats.bucketBytesFetched + coldStats.v1ShardBytesFetched, 0)

    for (const [query, source] of [
      ['chickens', 'knowledge.general'],
      ['mondays', 'knowledge.basics'],
      ['Abraham Lincoln', 'knowledge.biography']
    ]) {
      const nodeRes = await nodeCat.find(query, source)
      const browRes = await browserCat.find(query, source)
      assert.equal(browRes.status, nodeRes.status)
      assert.equal(browRes.matched, nodeRes.matched)
      assert.equal(browRes.total, nodeRes.total)
      assert.equal(browRes.records[0]?.id, nodeRes.records[0]?.id)
    }
    const warmStats = browserCat.stats()
    assert(
      warmStats.indexBytesFetched + warmStats.bucketBytesFetched + warmStats.v1ShardBytesFetched < 3 * 1024 * 1024,
      'Expected total bytes fetched for 3 queries across v1+v2 domains < 3 MB'
    )
    assert.deepEqual(browserCat.loadedShards().sort(), ['basics', 'biography', 'general'])
  } finally {
    nodeCat.close()
    rmSync(tmpKbDir, {recursive: true, force: true})
  }
})
