#!/usr/bin/env node
// Offline only. No runtime, trainer or scorer is imported or executed.
// node scripts/record-circuit-results.mjs [--inspect|--write] r29 main=runs/r29-eval-1.json ...
// Uses local pilot archives and the committed code and dataset histories.
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {existsSync, readFileSync, realpathSync, writeFileSync} from 'node:fs'
import {basename, join, resolve, sep} from 'node:path'
import {isDeepStrictEqual, parseArgs} from 'node:util'
import {gzipSync, gunzipSync} from 'node:zlib'
import {REPO_ROOT, SOPWORLDS_ROOT} from './workspace-root.mjs'

const demo = join(SOPWORLDS_ROOT, 'nlu-demo')
const dataset = join(SOPWORLDS_ROOT, 'sop-llm-dataset')
const cases = 'benchmarks/webmeet/cases/vsallm-dev'
const destination = join(demo, 'benchmarks/webmeet/results/vsallm-dev')
const runtime = 'scripts/circuit-runtime.mjs'
const evaluator = 'scripts/eval-circuit-dialogue.mjs'
const sha = bytes => createHash('sha256').update(bytes).digest('hex')
const label = s => typeof s === 'string' && /^[a-zA-Z0-9][a-zA-Z0-9_-]*$/.test(s)
const commit = s => typeof s === 'string' && /^[a-f0-9]{40}$/.test(s)
const git = (dir,...args) => execFileSync('git',['-C',dir,...args], {stdio:['ignore','pipe','pipe']})
const show = (dir,rev,file) => git(dir,'show',rev + ':' + file)
class AuditError extends Error {}
function check(ok, message) {
  if (!ok) throw new AuditError(message)
}

function schedule() {
  const manifest = readFileSync(join(demo,cases,'manifest.json'))
  check(manifest.equals(show(demo,'HEAD',cases + '/manifest.json')), 'Case manifest differs from HEAD')
  const {files,scripts} = JSON.parse(manifest)
  const input = readFileSync(join(demo,cases,'conversations.jsonl'))
  const casesSha256 = sha(input)
  const scorerSha256 = sha(readFileSync(join(demo,cases,'score-vsallm-dev.mjs')))
  check(casesSha256 === files['conversations.jsonl'].sha256 &&
    scorerSha256 === scripts['score-vsallm-dev.mjs'].sha256, 'Frozen benchmark hash mismatch')
  const kinds = new Map()
  let scheduledTurns = 0
  const rows = input.toString().trim().split('\n').map(line => {
    const {id,kind,turns} = JSON.parse(line)
    check(id && kind && Array.isArray(turns) && turns.length, 'Malformed case schedule')
    scheduledTurns += turns.length
    kinds.set(kind,(kinds.get(kind) ?? 0) + 1)
    return {id, count:turns.length}
  })
  check(rows.length === files['conversations.jsonl'].rows &&
    new Set(rows.map(c => c.id)).size === rows.length, 'Case count or uniqueness mismatch')
  return {rows,kinds,scheduledTurns,casesSha256,scorerSha256,manifestSha256:sha(manifest)}
}

// The saved reports hash the runtime entry point, not the whole working tree.
// A matching historical revision identifies the file, not the checkout that ran.
const revisions = new Map()
function runtimeRevision(hash) {
  if (!revisions.has(hash)) {
    const commits = git(REPO_ROOT,'log','--format=%H','--',runtime).toString().trim().split('\n')
    const revision = commits.find(rev => sha(show(REPO_ROOT, rev, runtime)) === hash)
    check(revision, 'Saved runtime hash not found in local Git history')
    revisions.set(hash, {runtimeFileCommit:revision,
      evaluatorAtRuntimeFileCommitSha256:sha(show(REPO_ROOT,revision,evaluator))})
  }
  return revisions.get(hash)
}

function local(path) {
  const dir = realpathSync(join(REPO_ROOT,'runs'))
  const file = realpathSync(resolve(REPO_ROOT,path))
  check(file.startsWith(dir + sep), 'Expected a local run file')
  return readFileSync(file)
}

function source(p) {
  check(label(p.model) && label(p.batch) && commit(p.datasetCommit) && commit(p.codeCommit),
    'Invalid training source metadata')
  const file = ['datasets/common/simulation/batches/vsaLLM',p.model,p.batch,'manifest.json'].join('/')
  const bytes = show(dataset,p.datasetCommit,file)
  const manifest = JSON.parse(bytes)
  const spec = manifest.files['fit/train.jsonl.gz']
  check(manifest.model === p.model && manifest.batch === p.batch && p.checks.ok &&
    spec.sha256 === p.checks.sha256 && spec.rows === p.checks.rows &&
    manifest.train === p.train && manifest.held === p.held, 'Training source manifest mismatch')
  return {codeCommit:p.codeCommit, datasetCommit:p.datasetCommit, batch:p.batch,
    source:spec.sha256, manifestSha256:sha(bytes), train:p.train, held:p.held}
}

const profiles = new Map()
function profile(model, name, expectedSha) {
  check(label(name), 'Invalid local profile name')
  if (!profiles.has(name)) {
    const archive = local('runs/' + name + '/pilot.json.gz')
    const info = local('runs/' + name + '/results.json')
    const fit = JSON.parse(info)
    const p = fit.provenance
    check(fit.trial === false && fit.profile.bytes === archive.length && fit.profile.sha256 === sha(archive),
      'Archive size or hash mismatch')
    check(isDeepStrictEqual(p,JSON.parse(gunzipSync(archive)).provenance), 'Archive provenance mismatch')
    const trainer = {vsaLLM:'dialogue', deductionVSA:'deduction',
      proceduralVSA:p.mode === 'collections' ? 'collections' : p.mode === 'composition' ? 'composition' : 'procedural'}[model]
    const trainerSha256 = sha(show(REPO_ROOT,p.codeCommit,'training/' + model + '/fit-' + trainer + '.mjs'))
    const record = {name,model,bytes:archive.length,sha256:fit.profile.sha256,fitReportSha256:sha(info),
      steps:fit.steps,settings:fit.settings,decisions:fit.decisions,...source(p),trainerSha256,
      mode:p.mode,linkReferences:p.linkReferences,chunker:p.chunker,wasm:p.wasm,catalog:p.catalog,
      ...(p.specialists && {trainingSpecialists:Object.fromEntries(Object.entries(p.specialists)
        .map(([kind,s]) => [kind,{name:s.run,sha256:s.sha256,...source(s.source)}]))}),
      ...(p.knowledge && {knowledge:source(p.knowledge)}),
      ...(p.extension && {extension:source(p.extension),useExtension:p.useExtension})}
    if (p.updates) {
      const {run,sha256,alignment,counts,source:batch} = p.updates
      check(label(run),'Invalid update head name')
      const raw = local('runs/'+run+'/pilot.json.gz')
      const result = JSON.parse(local('runs/'+run+'/results.json'))
      check(sha(raw)===sha256 && result.profile.sha256===sha256,'Update weights mismatch')
      const learned = JSON.parse(gunzipSync(raw))
      const packed = JSON.parse(gunzipSync(archive)).updateHead
      check(isDeepStrictEqual(learned.model,packed.model) && isDeepStrictEqual(learned.library,packed.library) &&
        learned.provenance.head==='updates' && learned.provenance.checks.sha256===batch.checks.sha256,
        'The embedded update head differs from the isolated fit')
      record.updates = {run,sha256,alignment,counts,source:source(batch),
        trainedFrom:source(learned.provenance),givenTurns:result.metrics,actorRollout:fit.metrics.changes}
    }
    if (p.mode==='collections') {
      record.search=p.trainingCoverage
      record.typedOnly=fit.metrics
    }
    profiles.set(name,{record, p})
  }
  const entry = profiles.get(name)
  check(entry.p.model === model && (!expectedSha || entry.record.sha256 === expectedSha),
    'Profile model or specialist hash mismatch')
  return entry
}

function runtimeProfiles(report) {
  // Ignore the original host directory. Only verified local runs are accepted.
  const actor = profile('vsaLLM',basename(report.run))
  const {p} = actor
  // The earliest reports predate the ablation switches. Keep a missing
  // option distinct from false and verify its observed state on every turn.
  const deduction = report.enableDeduction ?? report.predictions.some(r => r.steps[0]?.trace?.identity?.deductionVSA)
  const active = {vsaLLM:actor.record.name}
  const identity = {codeCommit:p.codeCommit,vsaLLM:actor.record.sha256,chunker:p.chunker,wasm:p.wasm}
  if (report.syntax && report.syntax!=='full') {
    check(['boundaries','tokens'].includes(report.syntax),'Invalid syntax view')
    identity.syntax=report.syntax
  }
  for (const model of ['proceduralVSA','deductionVSA']) {
    const saved = p.specialists[model]
    check(label(saved.run) && saved.sha256, 'Missing specialist metadata')
    if (model === 'deductionVSA' && !deduction) continue
    const override = model === 'proceduralVSA' && report.procedureRun
    const fit = override ? profile(model,basename(override)) : profile(model,saved.run,saved.sha256)
    active[model] = fit.record.name
    identity[model] = fit.record.sha256
    if (model === 'proceduralVSA') {
      check(fit.p.chunker === p.chunker && fit.p.wasm === p.wasm, 'Specialist reading mismatch')
      // Earlier runtimes did not include procedureMode in their trace.
      if (override || report.predictions.some(r => r.steps[0]?.trace?.identity?.procedureMode)) {
        identity.procedureMode = fit.p.mode ?? 'atomic'
      }
    }
  }
  if (p.catalog) identity.catalog = p.catalog
  if (p.collections) {
    const head=profile('proceduralVSA',p.collections.run,p.collections.sha256)
    check(head.p.mode==='collections' && head.record.source===p.collections.source.checks.sha256,
      'Unexpected collection head')
    identity.collections=head.record.sha256
    active.collections=head.record.name
  }
  return {active,identity,deduction,links:Boolean(report.enableLinks && p.linkReferences)}
}

const outcomes = ['right','wrong','no_answer','empty']
function bucket(stats, count) {
  check(stats?.total === count && outcomes.every(k => Number.isSafeInteger(stats[k]) && stats[k] >= 0) &&
    outcomes.reduce((s,k) => s + stats[k],0) === count, 'Invalid outcome counts')
  for (const k of outcomes) {
    const pct = k === 'no_answer' ? 'noAnswerPct' : k + 'Pct'
    check(stats[pct] === Number((100 * stats[k] / count).toFixed(1)), 'Invalid outcome percentages')
  }
}

function verify(report, suite, {identity,links,deduction}) {
  check(report.benchmark === 'vsallm-dev' && report.casesSha256 === suite.casesSha256 &&
    report.scorerSha256 === suite.scorerSha256 && basename(report.runtime) === basename(runtime),
  'Wrong benchmark or evaluation hashes')
  const {predictions,overall,byKind} = report
  check((report.enableDeduction === undefined || typeof report.enableDeduction === 'boolean') &&
    (report.enableLinks === undefined || typeof report.enableLinks === 'boolean'), 'Missing runtime settings')
  check(predictions.length === suite.rows.length &&
    new Set(predictions.map(r => r.id)).size === predictions.length, 'Duplicate or missing prediction')
  let completed = 0, failures = 0
  for (const [i,pred] of predictions.entries()) {
    const row = suite.rows[i]
    check(pred.id === row.id && Array.isArray(pred.steps), 'Schedule differs from frozen case order')
    const count = pred.steps.length
    if (pred.firstErrorStage) {
      failures++
      check(count < row.count && pred.reply === '' &&
        (pred.firstErrorStage === 'createSession' ? !count && pred.firstErrorTurn === null :
          ['turn','invalidResult'].includes(pred.firstErrorStage) && pred.firstErrorTurn === count + 1),
      'Invalid failure trace')
    } else {
      check(count === row.count && pred.reply === pred.steps.at(-1).reply, 'Partial or mismatched prediction')
    }
    let position=0
    for (const [index,{reply,trace}] of pred.steps.entries()) {
      check(typeof reply === 'string' && trace.turn === index && isDeepStrictEqual(trace.identity,identity),
        'Turn counter or runtime identity mismatch')
      if (report.segmented) {
        check(trace.parts?.length && trace.unit==='soplang-nlu/segment' &&
          reply===trace.parts.map(p=>p.reply).filter(Boolean).join('\n'),'Incorrect aggregate reply')
      }
      for (const part of report.segmented?trace.parts:[{trace}]) {
        const t=part.trace
        check(t.turn===position++ && isDeepStrictEqual(t.identity,identity),'Unit identity mismatch')
        check(Boolean(t.references) === Boolean(links && t.grounding) && (deduction || !t.derivation),
          'Trace differs from enabled steps')
      }
    }
    completed += count
  }
  check(report.scheduledTurns === suite.scheduledTurns && report.completedTurns === completed &&
    report.failedSessions === failures, 'Turn accounting mismatch')
  bucket(overall,suite.rows.length)
  check(Object.keys(byKind).length === suite.kinds.size, 'Missing category')
  for (const [kind,count] of suite.kinds) bucket(byKind[kind],count)
  for (const k of outcomes) {
    check(Object.values(byKind).reduce((n,b) => n + b[k],0) === overall[k], 'Category totals mismatch')
  }
}

function main() {
  const {values,positionals:[run,...inputs]} = parseArgs({allowPositionals:true,
    options:{inspect:{type:'boolean'},write:{type:'boolean'}}})
  check(label(run) && inputs.length && !(values.write && values.inspect), 'Expected a run label and key=inputs')
  const suite = schedule()
  const summary = {benchmark:'vsallm-dev',run,status:'seen-development',profiles:{},
    inputPolicy:'turns only, fresh session, one final answer',runtime,
    casesManifestSha256:suite.manifestSha256,exporterSha256:sha(readFileSync(new URL(import.meta.url))),
    provenanceNote:'Saved scores, no rescoring. Runtime entry hash verified in Git. The companion evaluator at that revision is historical context, not a recorded evaluation checkout.'}
  const outputs = new Map(), runs = []
  for (const input of inputs.sort()) {
    const [key,path,...extra] = input.split('=')
    check(label(key) && !(key in summary) && !extra.length && /^runs\/[a-zA-Z0-9_.-]+\.json$/.test(path),
      'Expected unique labels and relative run JSON files')
    const bytes = local(path)
    const report = JSON.parse(bytes)
    const bound = runtimeProfiles(report)
    verify(report,suite,bound)
    const {casesSha256,scorerSha256,runtimeSha256,enableDeduction,enableLinks,loadMs,
      scheduledTurns,completedTurns,failedSessions,overall,byKind,predictions} = report
    const file = 'vsallm-' + run + '-' + key + '.predictions.jsonl.gz'
    const raw = Buffer.from(predictions.map(p => JSON.stringify(p) + '\n').join(''))
    const compressed = gzipSync(raw,{level:9})
    outputs.set(file,compressed)
    if(report.segmented) check(report.adapterSha256===sha(readFileSync(join(REPO_ROOT,'scripts/reading-units.mjs'))),
      'Segment adapter differs from the recorded version')
    summary[key] = {casesSha256,scorerSha256,runtimeSha256,...runtimeRevision(runtimeSha256),
      syntax:report.syntax,segmented:report.segmented,adapterSha256:report.adapterSha256,evaluatorSha256:report.evaluatorSha256,
      savedReportSha256:sha(bytes),enableDeduction,enableLinks,linkReferences:bound.links,deduction:bound.deduction,
      activeProfiles:bound.active,runtimeIdentity:bound.identity,loadMs,
      scheduledTurns,completedTurns,failedSessions,overall,byKind,file,sha256:sha(compressed),
      jsonlSha256:sha(raw),bytes:compressed.length,rows:predictions.length}
    runs.push({key,rows:predictions.length,scheduledTurns,completedTurns,failedSessions,
      right:overall.right,sha256:summary[key].sha256})
  }
  // Keep the default specialists under the historical model keys. Separate
  // overrides have named entries even when their labels sort before the base.
  const defaults = new Set([...profiles.values()].flatMap(({p}) =>
    Object.values(p.specialists ?? {}).map(s => s.run)))
  const ordered = [...profiles.values()].sort((a,b) => +defaults.has(b.record.name) - +defaults.has(a.record.name))
  for (const {record} of ordered) {
    const key = record.model in summary.profiles ? record.name : record.model
    check(!(key in summary.profiles),'Profile label collision')
    summary.profiles[key] = record
  }
  const bytes = Buffer.from(JSON.stringify(summary,null,2) + '\n')
  outputs.set('vsallm-' + run + '.json',bytes)
  if (values.write) {
    for (const [file,data] of outputs) {
      const path = join(destination,file)
      check(!existsSync(path) || data.equals(readFileSync(path)), 'Refusing to replace a different result')
    }
    for (const [file,data] of outputs) {
      const path = join(destination,file)
      if (!existsSync(path)) writeFileSync(path,data,{flag:'wx'})
    }
  }
  console.log(JSON.stringify({mode:values.write ? 'write' : 'inspect',run,summarySha256:sha(bytes),runs}))
}

try { main() }
catch (error) {
  // Avoid leaking paths, case IDs or malformed input fragments to the console.
  console.error(error instanceof AuditError ? error.message : 'Unable to verify local reports, archived fits or Git history')
  process.exitCode = 1
}
