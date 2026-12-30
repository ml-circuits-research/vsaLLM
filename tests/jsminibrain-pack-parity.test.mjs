// Automated Tests for Packed `jsminibrain-v1` Shards, Gate 0 Dataset Invariants, and Python-vs-JS Parity
// (`tests/jsminibrain-pack-parity.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {verifyJsMiniBrainParity} from '../scripts/verify-jsminibrain-parity.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {unpack} from '../src/vsa/index.mjs'

const ROOT = resolve(import.meta.dirname, '..')

test('Gate 0 report & packed jsminibrain-v2 shards verify 0 checkCircuit errors, 100% replay equivalence, >=50k decisions, and 0 check-batch leaks', () => {
  const gate0Path = resolve(ROOT, 'runs/jsminibrain-gate0-report.json')
  const packAuditPath = resolve(ROOT, 'runs/pack-jsminibrain-v2/pack-audit.json')
  assert(existsSync(gate0Path), 'Expected runs/jsminibrain-gate0-report.json to exist')
  assert(existsSync(packAuditPath), 'Expected runs/pack-jsminibrain-v2/pack-audit.json to exist')

  const gate0 = JSON.parse(readFileSync(gate0Path, 'utf8'))
  assert.equal(gate0.schemas.jsIrCheckSchemaErrors, 0)
  assert.equal(gate0.schemas.kJsCheckSchemaErrors, 0)
  assert.equal(gate0.schemas.kJsCatalogCheckCircuitErrors, 0)
  assert.equal(gate0.schemas.sopCandidatesCheckCircuitErrors, 0)
  assert.equal(gate0.equivalenceAndParity.decompositionReplayEquivalenceRatePct, 100)
  assert(gate0.equivalenceAndParity.totalVerifiedTasks >= 900)
  assert(gate0.equivalenceAndParity.repairEpisodesGeneratedOnTrain >= 1000)

  const pack = JSON.parse(readFileSync(packAuditPath, 'utf8'))
  assert.equal(pack.mode, 'jsMiniBrain')
  assert.equal(pack.contractVersion, 'jsMiniBrain-v2')
  assert.equal(pack.checkBatchTrainVsDev, 'ok')
  assert.equal(pack.checkBatchTrainVsSealedMbppTest, 'ok')
  assert.equal(pack.checkBatchTrainVsWebmeet, 'ok')
  assert.equal(pack.incompleteWordpieceSums, 0)
  assert(pack.decisionsPacked >= 50000 && pack.decisionsPacked <= 150000, `Expected 50k..150k decisions, got ${pack.decisionsPacked}`)
  assert(pack.constructionEpisodesPacked >= 1500)
  assert(pack.draftCheckRepairEpisodesPacked >= 1000)
  assert(pack.repairEpisodesPacked >= 1000)
  assert(pack.holdout.episodesPacked >= 100)
  assert(pack.opCounts['tool.js-node-add'] > 0)
  assert(pack.opCounts['tool.js-run-checks'] > 0)
  assert(pack.opCounts['tool.js-replace-op'] > 0)
  assert(pack.opCounts['tool.js-replace-arg'] > 0)
  assert(pack.opCounts['tool.js-submit'] > 0)
  assert(pack.opCounts.STOP > 0)
})

test('Python-vs-JS Float32 parity on jsminibrain-v2-trial30 achieves 100% full-decision agreement', async t => {
  const archivePath = resolve(ROOT, 'runs/fits/jsminibrain-v2-trial30.zip')
  const pyPredsPath = resolve(ROOT, 'runs/fits/jsminibrain-v2-trial30-val-preds.json')
  const fullReportPath = resolve(ROOT, 'runs/jsminibrain-v2-trial30-parity.json')
  if (!existsSync(archivePath) || !existsSync(pyPredsPath)) {
    t.skip('Trial v2 archive not built yet in this checkout')
    return
  }
  if (existsSync(fullReportPath)) {
    const fullRep = JSON.parse(readFileSync(fullReportPath, 'utf8'))
    assert.equal(fullRep.float32OpAgreement, 1.0)
    assert.equal(fullRep.float32FullDecisionAgreement, 1.0)
    assert.equal(fullRep.jsFloat32VsWasmAgreement, 1.0)
  }
  const config = await compileJsMiniBrainMenu()
  const unpackedTrial = await unpack(readFileSync(archivePath))
  const trialManifest = unpackedTrial.get('manifest.json') ?? {}
  if (trialManifest.dataset !== config.dataset) {
    t.skip('Stale runs/ trial archive from prior contract version; new trial runs in packing step')
    return
  }
  const rep = await verifyJsMiniBrainParity({
    shardsDir: resolve(ROOT, 'runs/pack-jsminibrain-v2'),
    archivePath,
    pyPredsPath,
    minFloat32Agreement: 1.0,
    maxEpisodes: 10
  })
  assert.equal(rep.float32OpAgreement, 1.0)
  assert.equal(rep.float32FullDecisionAgreement, 1.0)
  assert.equal(rep.jsFloat32VsWasmAgreement, 1.0)
})
