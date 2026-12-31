import test from 'node:test'
import assert from 'node:assert/strict'
import {mkdtempSync, readFileSync, rmSync} from 'node:fs'
import {join} from 'node:path'
import {tmpdir} from 'node:os'
import {SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {TARGET_BATCHES, GRAPH_COMPOSITION_BATCH, classifyConversation} from '../training/inventory-batches.mjs'
import {
  auditCompositionEpisodes, filterCorpusForRun, keepCompositionAtEnd, loadGraphComposition,
  packConversationsToBinaryShards, parseGraphComposition, replayConversation, trainingSources
} from '../training/replay-and-pack.mjs'

const assets = join(SOPWORLDS_ROOT, 'wireVM-webmeet/models')
const chunkerPath = join(assets, 'textVSA/weights/chunker-i8.sc.gz')
const wasmPath = join(assets, 'common/assets/kernels.wasm')

// Synthetic training labels for the same two edges under all three turn boundaries.
function trio(group = 'g9-00001') {
  const edge = (subject, object) => ({
    type: 'tool.reason-assert', args: {rel: 'rel.connected_to', polarity: 'mod.pos', weight: 'wt.all', subject, object}
  })
  const query = {type: 'tool.reason-query', args: {op: 'rop.check', rel: 'rel.connected_to', subject: 'Nara', object: 'Calo', prop: 'arg.none'}}
  const render = n => ({type: 'tool.reason-render', args: {format: 'rout.answer', verdict: 'verdict.' + n, focus: 'arg.none'}})
  const a = 'Nara is connected to Viri.'
  const b = 'Viri is connected to Calo.'
  const q = 'Is there a path from Nara to Calo?'
  const first = edge('Nara', 'Viri')
  const second = edge('Viri', 'Calo')
  const turn = (say, ...calls) => ({say, partCalls: [calls]})
  return [
    {id: group + '-combined', turns: [turn([a, b, q].join(' '), first, second, query, render(3))]},
    {id: group + '-split', turns: [turn([a, b].join(' '), first, second), turn(q, query, render(1))]},
    {id: group + '-separate', turns: [turn(a, first), turn(b, second), turn(q, query, render(1))]}
  ]
}
const parse = rows => parseGraphComposition(rows.map(row => JSON.stringify(row)).join('\n'))

test('Runs A and B append only the opt-in training file and preserve default batches and validation', () => {
  assert.ok(!TARGET_BATCHES.includes(GRAPH_COMPOSITION_BATCH))
  for (const run of ['A', 'B']) {
    assert.equal(trainingSources(run), TARGET_BATCHES)
    const batches = trainingSources(run, true)
    assert.deepEqual(batches.slice(0, -1), TARGET_BATCHES)
    assert.equal(batches.at(-1), GRAPH_COMPOSITION_BATCH)
    assert.deepEqual(batches.at(-1).trainFiles, ['authored/train.jsonl'])
    assert.deepEqual(batches.at(-1).holdoutFiles, [])
    for (const conv of trio()) {
      const cls = classifyConversation(conv, {batchName: batches.at(-1).name, relFile: 'authored/train.jsonl'})
      assert.ok(cls.usable && cls['inRun' + run])
    }
  }
  assert.throws(() => trainingSources('invalid', true), /requires --run/)
})

test('Missing, empty, duplicate, non-training or incomplete graph sources fail closed', () => {
  assert.throws(() => loadGraphComposition(join(import.meta.dirname, 'nonexistent-fixture')), /Missing --graph-composition/)
  assert.throws(() => parseGraphComposition(' \n'), /Empty --graph-composition/)
  const rows = trio()
  assert.throws(() => parse(rows.slice(0, 2)), /Incomplete.*g9-00001/)
  assert.throws(() => parse([...rows, rows[0]]), /Duplicate/)
  assert.throws(() => parse([{...rows[0], split: 'val'}, ...rows.slice(1)]), /Non-training/)
  assert.throws(() => parse([{...rows[0], id: 'unrecognized'}, ...rows.slice(1)]), /Invalid/)
})

test('Ordinary opening collisions, partial trios and fully missing trios cannot pass as retained', () => {
  const source = parse(trio())
  const candidate = conv => ({conv, batchName: GRAPH_COMPOSITION_BATCH.name})
  const other = {conv: structuredClone(source.rows[0]), batchName: 'other'}
  const filtered = filterCorpusForRun([other, ...source.rows.map(candidate)])
  assert.equal(filtered.dietDrops.turn0CollisionDuplicate, 1)
  assert.throws(() => keepCompositionAtEnd(filtered.kept, source), /2\/3.*g9-00001-combined/)
  const two = parse([...trio(), ...trio('g9-00002')])
  assert.throws(() => keepCompositionAtEnd(two.rows.slice(0, 3), two), /3\/6.*g9-00002/)
  assert.deepEqual(keepCompositionAtEnd([...source.rows, other.conv], source), [other.conv, ...source.rows])
})

test('A lost worker record or a single conflicting episode invalidates the opt-in pack', () => {
  const source = parse(trio())
  const summary = source.rows.map(({id}, i) => ({compositionEpisodes: [{id, start: 1, episodes: i + 1, decisions: i + 5}]}))
  const workers = summary.map(() => ({signatures: [['base', 'b'], ['first', 'x'], ['second', 'y'], ['last', 'z']]}))
  const targets = new Map(workers[0].signatures)
  assert.equal(auditCompositionEpisodes(source, summary, workers, targets).episodesPacked, 6)
  assert.throws(() => auditCompositionEpisodes(source, summary.slice(1), workers, targets), /Missing.*combined/)
  targets.set('last', 'conflicting')
  assert.throws(() => auditCompositionEpisodes(source, summary, workers, targets), /separate.*contradictory/)
})

test('Replay drops the whole conversation if Reading cannot allocate an explicit target part', async () => {
  const config = await compileVsaLlmMenu()
  const reader = await openSyntaxReader(readFileSync(chunkerPath), {wasm: readFileSync(wasmPath)})
  const conv = trio()[2]
  conv.turns[1].partCalls.push(conv.turns[2].partCalls[0])
  const result = await replayConversation(conv, {config, reader, kb: createKnowledgeBase()})
  assert.equal(result.ok, false)
  assert.deepEqual(result.steps, [])
  assert.deepEqual(result.droppedReasons, {'unallocated-explicit-part-calls': 1})
  assert.equal(result.bindingDetail.turnIndex, 1)
  assert.equal(result.bindingDetail.readingParts, 1)
  assert.equal(result.bindingDetail.targetParts, 2)
})

test('Three synthetic conversations retain all six episodes and eighteen Decisions after worker packing', async t => {
  const source = parse(trio())
  const tmp = mkdtempSync(join(tmpdir(), 'vsallm-composition-test-'))
  t.after(() => rmSync(tmp, {recursive: true, force: true}))
  const options = {
    numWorkers: 1, outDir: join(tmp, 'pack'), chunkerPath, wasmPath,
    csPath: join(tmp, 'no-commonsense'), catalogDir: join(tmp, 'no-catalog'),
    graphComposition: source
  }
  const packed = await packConversationsToBinaryShards(source.rows, options)
  assert.equal(packed.conversationsPacked, 3)
  assert.equal(packed.episodesPacked, 6)
  assert.equal(packed.decisionsPacked, 18)
  assert.deepEqual(packed.graphComposition, {
    batch: GRAPH_COMPOSITION_BATCH.name, file: 'authored/train.jsonl', sha256: source.sha256,
    groups: 1, conversationsInput: 3, conversationsPacked: 3, episodesPacked: 6, decisionsPacked: 18
  })
  const defaultPacked = await packConversationsToBinaryShards(source.rows, {...options, graphComposition: null})
  assert.equal(defaultPacked.packDataSha256, packed.packDataSha256)
  assert.ok(!('graphComposition' in defaultPacked))
  const bad = trio()
  bad[0].turns[0].partCalls.push(bad[2].turns[2].partCalls[0])
  const broken = parse(bad)
  await assert.rejects(packConversationsToBinaryShards(broken.rows, {...options, graphComposition: broken}),
    /g9-00001-combined.*unallocated-explicit-part-calls/)
})
