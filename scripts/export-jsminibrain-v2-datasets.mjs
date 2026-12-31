// Export Canonical Compressed `jsminibrain-v2` Training Dataset (`sop-llm-dataset`) & `jsminibrain-dev` Cases (`nlu-demo`)
// (`scripts/export-jsminibrain-v2-datasets.mjs`) — strictly following `AGENTS.md` "Where data lives".
//
// 1. Replays/verifies the exact `7,093` packed `jsMiniBrain-v2` training episodes (`84,592` decisions, `0` contradictions)
//    and writes level-9 gzipped JSONL to:
//      `sop-llm-dataset/datasets/common/simulation/batches/jsminibrain-v2/authored/train.jsonl.gz`
//    together with `README.md`, `manifest.json` (`check-batch.py`-compatible), and `sources.json`.
// 2. Exports the `jsminibrain-dev` development evaluation cases (`97` assigned construction tasks: `74` MBPP dev + `23` APPS dev,
//    plus `70` held-out single-mutation repair cases) to:
//      `nlu-demo/benchmarks/webmeet/cases/jsminibrain-dev/{cases.jsonl,repair-cases.jsonl,README.md,manifest.json,sources.json}`
// 3. Verifies `0` overlaps via `wireVM-webmeet/tools/check-batch.py` against `jsminibrain-dev`, `vsallm-dev`,
//    `reasoning`, `dialogue`, `context`, and sealed `MBPP 11..510`!

import assert from 'node:assert/strict'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {gzipSync, gunzipSync} from 'node:zlib'
import {resolveSopworldsRoot, resolveSharedSyntaxAssetPaths} from './workspace-root.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {openSyntaxReader} from '../src/jsminibrain/reading.mjs'
import {createCodeKnowledgeBase} from '../src/jsminibrain/kb-code.mjs'
import {
  packJsMiniBrainEpisodeList,
  splitSpoiledAttemptIntoContinuationEpisode,
  buildSplitWholeMenuEpisodes
} from '../training/replay-jsminibrain.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const SYNTAX_ASSETS = resolveSharedSyntaxAssetPaths(import.meta.dirname)
const sha256 = buf => createHash('sha256').update(buf).digest('hex')

function countSliding5GramOverlaps(trainTexts, evalTexts) {
  const gramsOf = s => {
    const words = String(s ?? '')
      .toLowerCase()
      .match(/[a-z0-9_]+/g) ?? []
    const out = []
    for (let i = 0; i + 5 <= words.length; i++) {
      out.push(words.slice(i, i + 5).join(' '))
    }
    return out
  }
  const evalGrams = new Set()
  for (const t of evalTexts) {
    for (const g of gramsOf(t)) evalGrams.add(g)
  }
  let hits = 0
  for (const t of trainTexts) {
    if (gramsOf(t).some(g => evalGrams.has(g))) hits++
  }
  return hits
}

export async function exportCanonicalJsMiniBrainDatasets({
  batchOutDir = resolve(SOPWORLDS, 'sop-llm-dataset/datasets/common/simulation/batches/jsminibrain-v2'),
  devCasesOutDir = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/jsminibrain-dev')
} = {}) {
  const corpusPath = resolve(ROOT, 'runs/jsminibrain-verified-corpus.json')
  const compPath = resolve(ROOT, 'runs/jsminibrain-v2-compositional.json')
  const valEpPath = resolve(ROOT, 'runs/pack-jsminibrain-v2/holdout/validation-episodes.jsonl')
  const splitJsonPath = resolve(ROOT, 'training/data/mbpp-train-split.json')
  const mbppRawPath = resolve(SOPWORLDS, 'external-data/mbpp/mbpp.jsonl')

  assert(existsSync(corpusPath), `Missing ${corpusPath}`)
  assert(existsSync(compPath), `Missing ${compPath}`)
  assert(existsSync(valEpPath), `Missing ${valEpPath}`)

  const corpus = JSON.parse(readFileSync(corpusPath, 'utf8'))
  const compDoc = JSON.parse(readFileSync(compPath, 'utf8'))
  const splitDoc = JSON.parse(readFileSync(splitJsonPath, 'utf8'))
  const devIdSet = new Set(splitDoc.devIds)

  const config = await compileJsMiniBrainMenu()
  const wasmBytes = existsSync(SYNTAX_ASSETS.wasmPath) ? readFileSync(SYNTAX_ASSETS.wasmPath) : null
  const reader = await openSyntaxReader(readFileSync(SYNTAX_ASSETS.chunkerPath), {wasm: wasmBytes})
  const codeKb = createCodeKnowledgeBase({
    sopText: readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')
  })

  // Collect sealed MBPP 11..510 & full 74 MBPP dev prompts (strictly prompt texts only for leak-check; sealed solutions NEVER read!)
  const sealedRows = []
  const rawMbppDevPrompts = new Map()
  for (const line of readFileSync(mbppRawPath, 'utf8').split('\n')) {
    if (!line.trim()) continue
    const m = /"task_id"\s*:\s*(\d+)/.exec(line)
    const tid = m ? Number(m[1]) : -1
    const tm = /"text"\s*:\s*("(?:[^"\\]|\\.)*")/.exec(line)
    if (!tm) continue
    const rawTxt = JSON.parse(tm[1])
    if (tid >= 11 && tid <= 510) {
      sealedRows.push({id: `mbpp-sealed-${tid}-py`, say: rawTxt})
      sealedRows.push({
        id: `mbpp-sealed-${tid}-js`,
        say: rawTxt.replace(/\bWrite a python function\b/i, 'Write a JavaScript function')
      })
    } else if (devIdSet.has(tid)) {
      rawMbppDevPrompts.set(tid, rawTxt)
    }
  }

  // Assemble candidate train records identically to `training/replay-jsminibrain.mjs`
  const trainClean = [
    ...(corpus.trainTasks ?? []),
    ...(compDoc.publicTrainRephrased ?? []),
    ...(compDoc.compositionalTasks ?? [])
  ].map(t => ({
    id: t.id,
    dataset: t.dataset,
    license: t.license,
    split: 'jsminibrain-train',
    episodeKind: 'construction',
    prompt: t.prompt,
    visibleExamples: t.visibleExamples,
    setupCalls: [],
    supervisedCalls: t.calls
  }))
  const trainDraftRepairs = [
    ...(compDoc.publicDraftRepair ?? []),
    ...(compDoc.compositionalDraftRepairs ?? [])
  ]
  const trainRepairs = (corpus.repairEpisodes ?? [])
    .filter(r => r.split === 'jsminibrain-train')
    .map(splitSpoiledAttemptIntoContinuationEpisode)
    .filter(Boolean)
  const trainExtras = buildSplitWholeMenuEpisodes(corpus.trainTasks ?? [], 'jsminibrain-train', reader)
  const allTrainRaw = [...trainClean, ...trainDraftRepairs, ...trainRepairs, ...trainExtras]

  const valEpisodes = readFileSync(valEpPath, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))

  const bannedPrompts = new Set([
    ...sealedRows.map(r => r.say.trim().toLowerCase()),
    ...valEpisodes.map(r => String(r.prompt ?? '').trim().toLowerCase()),
    ...[...rawMbppDevPrompts.values()].map(s => s.trim().toLowerCase()),
    ...[...rawMbppDevPrompts.values()].map(s =>
      s.replace(/\bWrite a python function\b/i, 'Write a JavaScript function').trim().toLowerCase()
    )
  ])

  const filteredTrain = allTrainRaw.filter(r => !bannedPrompts.has(String(r.prompt ?? '').trim().toLowerCase()))

  // Replay & filter identically via `packJsMiniBrainEpisodeList` so `authored/train.jsonl.gz` contains
  // the EXACT 7,093 contradiction-free episodes (`84,592` decisions)!
  const tmpVerifyPackDir = resolve(ROOT, 'runs/tmp-export-verify-pack')
  const packed = await packJsMiniBrainEpisodeList(filteredTrain, {
    outDir: tmpVerifyPackDir,
    config,
    reader,
    codeKb
  })
  rmSync(tmpVerifyPackDir, {recursive: true, force: true})

  const totalDecisions = packed.decisionsPacked
  const verifiedTrainRows = packed.replayedRecords.map(rec => {
    const calls = rec.supervisedCalls ?? rec.calls ?? []
    return {
      id: rec.id,
      dataset: rec.dataset,
      license: rec.license,
      split: 'jsminibrain-train',
      episodeKind: rec.episodeKind,
      say: rec.prompt,
      prompt: rec.prompt,
      visibleExamples: rec.visibleExamples ?? [],
      setupCalls: rec.setupCalls ?? [],
      supervisedCalls: calls,
      decisionCount: calls.length + 1
    }
  })

  assert.equal(verifiedTrainRows.length, 7093, `Expected 7093 verified train episodes, got ${verifiedTrainRows.length}`)
  assert.equal(totalDecisions, 84592, `Expected 84592 decisions, got ${totalDecisions}`)

  // 1. Write `sop-llm-dataset/datasets/common/simulation/batches/jsminibrain-v2/`
  mkdirSync(join(batchOutDir, 'authored'), {recursive: true})
  const trainJsonlText = verifiedTrainRows.map(r => JSON.stringify(r)).join('\n') + '\n'
  const trainUncompressedBytes = Buffer.byteLength(trainJsonlText, 'utf8')
  const trainGzBuf = gzipSync(Buffer.from(trainJsonlText, 'utf8'), {level: 9})
  const trainGzPath = join(batchOutDir, 'authored/train.jsonl.gz')
  writeFileSync(trainGzPath, trainGzBuf)

  // Round-trip verify gzip decompression
  const roundTripCount = gunzipSync(readFileSync(trainGzPath))
    .toString('utf8')
    .split('\n')
    .filter(Boolean).length
  assert.equal(roundTripCount, 7093)

  const trainGzSha = sha256(trainGzBuf)
  const byKind = {}
  const bySource = {}
  for (const r of verifiedTrainRows) {
    byKind[r.episodeKind] = (byKind[r.episodeKind] ?? 0) + 1
    bySource[r.dataset] = (bySource[r.dataset] ?? 0) + 1
  }

  const batchManifest = {
    batch: 'jsminibrain-v2',
    contractVersion: 'jsMiniBrain-v2',
    datasetHash: config.dataset,
    writer:
      'vsaLLM (branch exp/jsminibrain): training/compile-public-datasets-to-sop.py + training/compile-js-ast-to-sop.mjs + training/generate-jsminibrain-v2-corpus.mjs + training/replay-jsminibrain.mjs',
    files: {
      'authored/train.jsonl.gz': {
        sha256: trainGzSha,
        rows: verifiedTrainRows.length
      }
    },
    stats: {
      episodesPacked: verifiedTrainRows.length,
      decisionsPacked: totalDecisions,
      compressedBytes: trainGzBuf.length,
      uncompressedBytes: trainUncompressedBytes,
      byEpisodeKind: byKind,
      byDatasetSource: bySource
    }
  }
  writeFileSync(join(batchOutDir, 'manifest.json'), JSON.stringify(batchManifest, null, 2) + '\n')

  const batchSources = {
    batch: 'jsminibrain-v2',
    status: 'training-split',
    sealedMbppTest11To510Used: 0,
    multiPlEUsed: false,
    sources: [
      {
        dataset: 'mbpp',
        upstream: 'google-research/google-research (mbpp/mbpp.jsonl)',
        split: 'official train subset (IDs 601..974 pre-split -> 300 train IDs; 74 dev IDs & sealed test IDs 11..510 excluded)',
        license: 'CC-BY-4.0',
        episodes: bySource.mbpp ?? 0
      },
      {
        dataset: 'apps-intro',
        upstream: 'codeparrot/apps (train.jsonl introductory callable subset)',
        split: 'train (disjoint from 23 frozen apps-intro dev tasks)',
        license: 'MIT',
        episodes: bySource['apps-intro'] ?? 0
      },
      {
        dataset: 'compositional-js-v2',
        upstream: 'vsaLLM/training/generate-jsminibrain-v2-corpus.mjs compiled via acorn -> js-ir SOPLang wires',
        split: 'synthetic train (0 5-word overlap with jsminibrain-dev, sealed MBPP 11..510, and WebMeet)',
        license: 'MIT',
        episodes: bySource['compositional-js-v2'] ?? 0
      }
    ]
  }
  writeFileSync(join(batchOutDir, 'sources.json'), JSON.stringify(batchSources, null, 2) + '\n')

  const batchReadme = `# \`jsminibrain-v2\`

Oracle-verified SOPLang \`js-ir\` program synthesis, 1–2-wire draft-check-repair, and minimal-counterexample execution-feedback repair training batch for standalone **\`jsMiniBrain\`** (\`jsMiniBrain.md\` Revision 4, Points B & C).

- **Status:** Training split (\`0\` overlap with \`nlu-demo/benchmarks/webmeet/cases/jsminibrain-dev\`, \`vsallm-dev\`, \`WebMeet\`, and sealed \`MBPP\` test \`IDs 11–510\`; \`0\` \`MultiPL-E\` rows).
- **Generators & Verifiers (\`vsaLLM\` branch \`exp/jsminibrain\`):**
  1. \`training/compile-public-datasets-to-sop.py\` & \`training/compile-js-ast-to-sop.mjs\` (\`acorn\` offline AST -> \`js-ir\` \`.sop\` compiler)
  2. \`training/verify-gate0-datasets.mjs\` (\`soplang-nlu/lib/schema.mjs\` \`checkSchema\` & \`checkCircuit\` = \`0\` errors; \`100.00%\` 3-way replay equivalence across direct SOPLang wire execution \`preview.mjs\`, clean human-readable exported JS, and step-budgeted \`__tick()\` JS)
  3. \`training/generate-jsminibrain-v2-corpus.mjs\` (14-family compositional JS synthesis + 1–2-wire draft-check-repair trajectories)
  4. \`training/replay-jsminibrain.mjs\` (6-step Cognitive Architecture replayer: \`Reading -> Retrieval <-> Deduction -> Decision -> Execution -> Update\`; reads \`authored/train.jsonl.gz\` directly via \`node:zlib\`)

## Files & Row Counts (see \`manifest.json\`)

| File | Rows (Episodes) | Verified Decisions | Compressed Bytes | Uncompressed Bytes | SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| \`authored/train.jsonl.gz\` | **7,093** | **84,592** | ${trainGzBuf.length.toLocaleString('en-US')} | ${trainUncompressedBytes.toLocaleString('en-US')} | \`${trainGzSha}\` |

## Episode & Licence Breakdown

- **By Episode Kind:**
  - \`construction\` (from-scratch synthesis + \`run-checks -> submit -> STOP\`): **${byKind.construction ?? 0}**
  - \`draft_check_repair\` (imperfect draft fails \`tool.js-run-checks\` on counterexample and repairs 1–2 wires before \`submit\`): **${byKind.draft_check_repair ?? 0}**
  - \`repair\` (standalone minimal-counterexample continuation repair): **${byKind.repair ?? 0}**
  - Whole-menu coverage (\`bind_arg\`, \`wrap_branch\`, \`delete_node\`, \`knowledge_lookup\`, \`ask_ambiguity\`): **${7093 - (byKind.construction ?? 0) - (byKind.draft_check_repair ?? 0) - (byKind.repair ?? 0)}**
- **By Upstream Source & Licence (see \`sources.json\`):**
  - \`MBPP\` official train subset (\`IDs 601–974\` pre-split -> 300 train IDs; **CC BY 4.0**): **${bySource.mbpp ?? 0}** episodes (upstream prompt duplicate \`mbpp-704\` === sealed \`mbpp-248\` excluded).
  - \`APPS\` official train introductory callable subset (\`codeparrot/apps\`; **MIT**): **${bySource['apps-intro'] ?? 0}** episodes.
  - \`compositional-js-v2\` programmatic JS curriculum compiled via \`acorn\` (**MIT**): **${bySource['compositional-js-v2'] ?? 0}** episodes.
- **Zero-Leak Verification:** \`python3 wireVM-webmeet/tools/check-batch.py\` returns \`ok\` (\`0\` overlaps) against \`nlu-demo/benchmarks/webmeet/cases/jsminibrain-dev\`, \`vsallm-dev\`, \`reasoning\`, \`dialogue\`, \`context\`, and sealed \`MBPP 11–510\`. Packed tensor shards stay strictly outside git in \`runs/pack-jsminibrain-v2/\`.
`
  writeFileSync(join(batchOutDir, 'README.md'), batchReadme)

  // 2. Write `nlu-demo/benchmarks/webmeet/cases/jsminibrain-dev/`
  mkdirSync(devCasesOutDir, {recursive: true})
  const implDevById = new Map((corpus.devTasks ?? []).map(t => [t.id, t]))
  const devCaseRows = []

  // Include all 74 pre-split MBPP dev tasks (45 implemented + 29 honest `feature_not_implemented`) so full 74-denominator & leak checks are self-contained!
  for (const tid of splitDoc.devIds) {
    const id = `mbpp-${tid}`
    const impl = implDevById.get(id)
    if (impl) {
      devCaseRows.push({
        id: impl.id,
        dataset: 'mbpp',
        license: 'CC-BY-4.0',
        split: 'jsminibrain-dev',
        implementedInIr: true,
        entryName: impl.entryName,
        say: impl.prompt,
        prompt: impl.prompt,
        visibleExamples: impl.visibleExamples,
        allTests: impl.allTests,
        referenceSop: impl.sop,
        referenceCleanJs: impl.exportedJs
      })
    } else {
      const rawPrompt = rawMbppDevPrompts.get(tid) || ''
      devCaseRows.push({
        id,
        dataset: 'mbpp',
        license: 'CC-BY-4.0',
        split: 'jsminibrain-dev',
        implementedInIr: false,
        statusReason: 'feature_not_implemented',
        say: rawPrompt,
        prompt: rawPrompt,
        visibleExamples: [],
        allTests: []
      })
    }
  }
  for (const t of (corpus.devTasks ?? []).filter(x => x.dataset === 'apps-intro')) {
    devCaseRows.push({
      id: t.id,
      dataset: 'apps-intro',
      license: 'MIT',
      split: 'jsminibrain-dev',
      implementedInIr: true,
      entryName: t.entryName,
      say: t.prompt,
      prompt: t.prompt,
      visibleExamples: t.visibleExamples,
      allTests: t.allTests,
      referenceSop: t.sop,
      referenceCleanJs: t.exportedJs
    })
  }

  const devRepairRows = valEpisodes
    .filter(e => e.episodeKind === 'repair')
    .map(e => ({
      id: e.id,
      parentId: e.parentId,
      dataset: e.dataset,
      license: e.license,
      split: 'jsminibrain-dev',
      episodeKind: 'repair',
      mutationKind: e.mutationKind,
      say: e.prompt,
      prompt: e.prompt,
      visibleExamples: e.visibleExamples,
      setupCalls: e.setupCalls,
      referenceRepairCalls: e.supervisedCalls
    }))

  const casesText = devCaseRows.map(r => JSON.stringify(r)).join('\n') + '\n'
  const repairCasesText = devRepairRows.map(r => JSON.stringify(r)).join('\n') + '\n'
  const casesPath = join(devCasesOutDir, 'cases.jsonl')
  const repairCasesPath = join(devCasesOutDir, 'repair-cases.jsonl')
  writeFileSync(casesPath, casesText)
  writeFileSync(repairCasesPath, repairCasesText)

  const devManifest = {
    set: 'jsminibrain-dev',
    status: 'development-set-failures-are-read',
    files: {
      'cases.jsonl': {
        sha256: sha256(Buffer.from(casesText, 'utf8')),
        rows: devCaseRows.length
      },
      'repair-cases.jsonl': {
        sha256: sha256(Buffer.from(repairCasesText, 'utf8')),
        rows: devRepairRows.length
      }
    }
  }
  writeFileSync(join(devCasesOutDir, 'manifest.json'), JSON.stringify(devManifest, null, 2) + '\n')

  const devSources = {
    set: 'jsminibrain-dev',
    status: 'development-set-failures-are-read',
    sealedMbppTest11To510Touched: 0,
    multiPlEUsed: false,
    sources: [
      {
        dataset: 'mbpp',
        upstream: 'google-research/google-research (mbpp/mbpp.jsonl)',
        split: 'pre-split 74-task dev slice from official MBPP train IDs 601..974 (45 implemented in js-ir + 29 feature_not_implemented)',
        license: 'CC-BY-4.0',
        assignedRows: 74,
        implementedRows: 45
      },
      {
        dataset: 'apps-intro',
        upstream: 'codeparrot/apps (train.jsonl introductory callable subset)',
        split: '23-task frozen dev slice from official APPS train',
        license: 'MIT',
        assignedRows: 23,
        implementedRows: 23
      }
    ]
  }
  writeFileSync(join(devCasesOutDir, 'sources.json'), JSON.stringify(devSources, null, 2) + '\n')

  const devReadme = `# \`jsminibrain-dev\`: Program Synthesis & Execution-Feedback Repair Development Set (\`cases/jsminibrain-dev\`)

30 December 2026 (\`jsMiniBrain.md\` Revision 4, §5 & §8). Held-out development benchmark for standalone **\`jsMiniBrain\`** synthesis and execution-feedback self-repair.

**Status: development set, failures are read. Never copy a case into a training batch; check overlaps with \`wireVM-webmeet/tools/check-batch.py\` before every fit.**

## Provenance & Sealed-Test Protection

- **Strictly from upstream \`train\` splits (pre-split before any compiler/augmentation work):**
  - \`MBPP\`: **74 assigned tasks** pre-split from official \`MBPP train\` (\`IDs 601–974\`, **CC BY 4.0**; \`45\` executable in \`js-ir\` + \`29\` explicitly tracked as \`feature_not_implemented\`). Official \`MBPP test\` (\`IDs 11–510\`) is 100% sealed and untouched.
  - \`APPS\`: **23 assigned tasks** pre-split from official \`codeparrot/apps\` \`train.jsonl\` introductory callable tasks (**MIT**; \`23 / 23\` executable in \`js-ir\`).
  - \`MultiPL-E\`: **0 rows** (strictly excluded from training, development, and \`knowledgeBase\`).
- **Inference boundary:** During free-run evaluation (\`vsaLLM/eval/evaluate-jsminibrain.mjs\`), the policy sees **only** \`prompt\` and \`visibleExamples\` (\`<= 2\` examples). \`allTests\`, \`referenceSop\`, \`referenceCleanJs\`, and \`referenceRepairCalls\` remain strictly outside inference and are scored offline via direct SOPLang \`js-ir\` wire execution (\`preview.mjs\`) cross-checked 3-way against clean human-readable exported JS and step-budgeted \`__tick()\` JS.

## Files (see \`manifest.json\`)

| File | Description | Rows |
| --- | --- | ---: |
| [\`cases.jsonl\`](cases.jsonl) | Cold-start synthesis tasks (\`74\` MBPP dev + \`23\` APPS intro dev = \`97\` assigned, \`68\` executable in \`js-ir\`). | ${devCaseRows.length} |
| [\`repair-cases.jsonl\`](repair-cases.jsonl) | Held-out single-mutation execution-feedback repair tasks seeded from broken \`jsminibrain-dev\` graphs. | ${devRepairRows.length} |
| [\`sources.json\`](sources.json) | Upstream provenance, licences, split boundaries, and sealed-test checks. | — |
| [\`manifest.json\`](manifest.json) | SHA-256 hashes and row counts verified by \`wireVM-webmeet/tools/check-batch.py\`. | — |
`
  writeFileSync(join(devCasesOutDir, 'README.md'), devReadme)

  // 3. Run mandatory `wireVM-webmeet/tools/check-batch.py` across ALL requested case sets + sealed MBPP 11..510!
  const checkBatchPy = resolve(SOPWORLDS, 'wireVM-webmeet/tools/check-batch.py')
  const casesRoot = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
  const targets = [
    ['jsminibrain-dev', join(casesRoot, 'jsminibrain-dev')],
    ['vsallm-dev', join(casesRoot, 'vsallm-dev')],
    ['reasoning', join(casesRoot, 'reasoning')],
    ['dialogue', join(casesRoot, 'dialogue')],
    ['context', join(casesRoot, 'context')]
  ]
  const checkBatchResults = {}
  for (const [name, dir] of targets) {
    const out = execFileSync('python3', [checkBatchPy, batchOutDir, dir], {encoding: 'utf8'}).trim()
    assert(out.endsWith('ok'), `check-batch.py failed on ${name}:\n${out}`)
    checkBatchResults[name] = 'ok'
  }

  // Also check against temporary sealed MBPP 11..510 cases folder
  const tmpSealedDir = resolve(ROOT, 'runs/tmp-sealed-mbpp-check')
  rmSync(tmpSealedDir, {recursive: true, force: true})
  mkdirSync(tmpSealedDir, {recursive: true})
  const sealedText = sealedRows.map(r => JSON.stringify(r)).join('\n') + '\n'
  writeFileSync(join(tmpSealedDir, 'sealed-mbpp-11-510.jsonl'), sealedText)
  writeFileSync(
    join(tmpSealedDir, 'manifest.json'),
    JSON.stringify(
      {
        files: {
          'sealed-mbpp-11-510.jsonl': {
            sha256: sha256(Buffer.from(sealedText, 'utf8')),
            rows: sealedRows.length
          }
        }
      },
      null,
      2
    ) + '\n'
  )
  const outSealed = execFileSync('python3', [checkBatchPy, batchOutDir, tmpSealedDir], {encoding: 'utf8'}).trim()
  rmSync(tmpSealedDir, {recursive: true, force: true})
  assert(outSealed.endsWith('ok'), `check-batch.py failed on sealed MBPP 11..510:\n${outSealed}`)
  checkBatchResults['sealed-mbpp-11-510'] = 'ok'

  // Also verify 5-word overlap between authored synthetic/rephrased training prompts and `jsminibrain-dev` / `vsallm-dev`
  const compOnlyPrompts = verifiedTrainRows
    .filter(r => r.dataset === 'compositional-js-v2' || String(r.id).includes('-rephrase-'))
    .map(r => r.prompt)
  const devAllPrompts = devCaseRows.map(r => r.prompt)
  const comp5GramHits = countSliding5GramOverlaps(compOnlyPrompts, devAllPrompts)
  assert.equal(comp5GramHits, 0, `Expected 0 5-gram overlaps on authored/rephrased rows, got ${comp5GramHits}`)

  return {
    batchOutDir,
    trainEpisodes: verifiedTrainRows.length,
    trainDecisions: totalDecisions,
    compressedBytes: trainGzBuf.length,
    uncompressedBytes: trainUncompressedBytes,
    trainGzSha256: trainGzSha,
    devCasesOutDir,
    devCasesCount: devCaseRows.length,
    devRepairCasesCount: devRepairRows.length,
    checkBatchResults,
    authored5GramOverlapsWithDev: comp5GramHits
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const res = await exportCanonicalJsMiniBrainDatasets()
  console.log(JSON.stringify(res, null, 2))
}
