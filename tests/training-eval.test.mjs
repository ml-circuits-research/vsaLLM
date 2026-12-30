// Training Replay, PyTorch -> Browser Archive Round-Trip & Evaluation Harness Tests (`tests/training-eval.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {homedir, tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {buildWireKeyList, createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {classifyConversation} from '../training/inventory-batches.mjs'
import {replayConversationsAndAudit} from '../training/replay-and-pack.mjs'
import {evaluateConversationSuite, createVsaLlmEvalAdapter} from '../eval/harness.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const CHUNKER_PATH = resolve(resolveSopworldsRoot(import.meta.dirname), 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(resolveSopworldsRoot(import.meta.dirname), 'wireVM-webmeet/models/common/assets/kernels.wasm')

test('classifyConversation filters out diagram, story-sketch, proof_graph, and profiling-only turns', () => {
  assert.equal(
    classifyConversation(
      {id: '1', turns: [{say: 'Hi', drawn: 'changed', act: 'plain'}]},
      {batchName: 'smalltalk181', relFile: 'fit/train.jsonl.gz'}
    ).usable,
    false
  )
  assert.equal(
    classifyConversation(
      {id: '2', turns: [{say: 'Story', drawn: 'nothing', sketch: 'A cabin', act: 'interest'}]},
      {batchName: 'smalltalk-plausible187', relFile: 'authored/sketch-stories.jsonl'}
    ).usable,
    false
  )
  const clean = classifyConversation(
    {
      id: '3',
      turns: [
        {
          say: 'All terriers are dogs. Rex is a terrier. Is Rex a dog?',
          drawn: 'nothing',
          sketch: null,
          traits: [['curious', 4]],
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'terriers', object: 'dogs'}},
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'Rex', object: 'terrier'}},
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: 'Rex', object: 'dog'}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.3'}}
          ]
        }
      ]
    },
    {batchName: 'reasoning185', relFile: 'authored/syllogism-deductive.jsonl'}
  )
  assert.equal(clean.usable, true)
  assert.equal(clean.inRunA, true)
  assert.equal(clean.strippedTraitAnnotations, 1)
})

test('6-step episode replayer packs valid multi-step reasoning & memory conversations with STOP and zero contradictions', async () => {
  const sampleConversations = [
    {
      id: 'rep-1',
      turns: [
        {
          say: 'You can call me Clara.',
          drawn: 'nothing',
          facts: [['name', 'Clara']],
          act: 'interest',
          topic: 'day',
          tone: 'cheerful',
          move: 'comment',
          kind: 'none'
        },
        {
          say: 'All poodles are dogs. Bruno is a poodle. Is Bruno a dog?',
          drawn: 'nothing',
          calls: [
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'poodles', object: 'dogs'}},
            {type: 'tool.reason-assert', args: {rel: 'rel.is_a', polarity: 'mod.pos', weight: 'wt.all', subject: 'Bruno', object: 'poodle'}},
            {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.is_a', subject: 'Bruno', object: 'dog'}},
            {type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.3'}}
          ]
        }
      ]
    }
  ]

  const res = await replayConversationsAndAudit(sampleConversations)
  assert.equal(res.episodesPacked, 2)
  assert.equal(res.contradictoryTargets, 0)
  assert.equal(res.episodes[1].decisions.at(-1).call, null, 'Final decision step must supervise STOP')
  assert(res.episodes[1].outcomes.at(-1).reply.includes('Yes'))
})

test('PyTorch trainer (fit_vsallm.py --smoke-cpu) exports a standalone archive loadable by JS createVsaModel & eval harness', async () => {
  const tmpDir = mkdtempSync(join(tmpdir(), 'vsallm-pyfit-'))
  try {
    const config = await compileVsaLlmMenu()
    const wires = buildWireKeyList(config)
    const menuJsonPath = join(tmpDir, 'menu.json')
    const archivePath = join(tmpDir, 'vsallm-smoke.zip')
    writeFileSync(
      menuJsonPath,
      JSON.stringify(
        {
          menu: {
            dataset: config.dataset,
            dim: config.dim,
            constants: config.constants,
            ops: config.ops,
            slots: config.slots,
            classes: config.classes,
            public: config.public,
            domain: config.domain
          },
          wires
        },
        null,
        2
      )
    )

    const nlpPython = join(homedir(), 'nlp-venv/bin/python')
    const pyBin = process.env.PYTHON || (existsSync(nlpPython) ? nlpPython : 'python3')
    const out = execFileSync(
      pyBin,
      [join(ROOT, 'training/fit_vsallm.py'), '--menu-json', menuJsonPath, '--out', archivePath, '--smoke-cpu'],
      {encoding: 'utf8', env: {...process.env, CUDA_VISIBLE_DEVICES: ''}}
    )
    const parsed = JSON.parse(out)
    assert.equal(parsed.steps.length, 3)
    assert(parsed.steps[0].vsa_ppl >= 1)

    // Load Python-exported archive directly into JS VSA network & run evaluation harness!
    const zipBytes = readFileSync(archivePath)
    const model = await createVsaModel({
      archiveBytes: zipBytes.buffer.slice(zipBytes.byteOffset, zipBytes.byteOffset + zipBytes.byteLength),
      config
    })
    assert.equal(model.mode, 'vsaLLM')
    assert.equal(model.vocabSize, 12)

    const chunkerBytes = existsSync(CHUNKER_PATH) ? readFileSync(CHUNKER_PATH) : null
    const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
    const adapterOn = await createVsaLlmEvalAdapter({
      policy: model,
      chunkerBytes,
      wasmBytes,
      allowTestChunker: !chunkerBytes,
      config,
      enableDeduction: true
    })
    const adapterOff = await createVsaLlmEvalAdapter({
      policy: model,
      chunkerBytes,
      wasmBytes,
      allowTestChunker: !chunkerBytes,
      config,
      enableDeduction: false
    })
    const suite = [{id: 'smoke-1', turns: [{visitor: 'Hello'}]}]

    const repOn = await evaluateConversationSuite({suite, systemName: 'vsaLLM (deduction=on)', createAdapter: adapterOn})
    const repOff = await evaluateConversationSuite({suite, systemName: 'vsaLLM (deduction=off)', createAdapter: adapterOff})
    assert.equal(repOn.assets.deductionEnabled, true)
    assert.equal(repOff.assets.deductionEnabled, false)
    assert(repOn.vsaDiagnostics.meanVsaPerplexity >= 1)

    // Also test full end-to-end training on real replayed `episodes.jsonl` (`fit_episodes` path)!
    const replayed = await replayConversationsAndAudit([
      {
        id: 'fit-ep-1',
        turns: [{say: 'Hello there!', drawn: 'nothing', act: 'greeting', topic: 'other', tone: 'cheerful', move: 'none', kind: 'none'}]
      }
    ])
    const episodesPath = join(tmpDir, 'episodes.jsonl')
    const epArchivePath = join(tmpDir, 'vsallm-ep.zip')
    writeFileSync(episodesPath, replayed.episodes.map(e => JSON.stringify(e)).join('\n') + '\n')
    execFileSync(
      pyBin,
      [
        join(ROOT, 'training/fit_vsallm.py'),
        '--menu-json',
        menuJsonPath,
        '--episodes',
        episodesPath,
        '--out',
        epArchivePath,
        '--epochs',
        '2',
        '--layers',
        '1',
        '--ff-width',
        '256',
        '--device',
        'cpu'
      ],
      {encoding: 'utf8', env: {...process.env, CUDA_VISIBLE_DEVICES: ''}}
    )
    const epZipBytes = readFileSync(epArchivePath)
    const epModel = await createVsaModel({
      archiveBytes: epZipBytes.buffer.slice(epZipBytes.byteOffset, epZipBytes.byteOffset + epZipBytes.byteLength),
      config
    })
    assert.equal(epModel.untrained, false)
    assert(epModel.vocabSize > 60)
  } finally {
    rmSync(tmpDir, {recursive: true, force: true})
  }
})
