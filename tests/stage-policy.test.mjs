import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {spawnSync} from 'node:child_process'
import {existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import test from 'node:test'
import {pathToFileURL} from 'node:url'
import {stageWebBundle} from '../scripts/stage-web.mjs'
import {REPO_ROOT} from '../scripts/workspace-root.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {buildBootstrapArchive, packArchive, unpack} from '../src/vsa/index.mjs'

const selected = join(REPO_ROOT, 'weights/vsallm-runA.zip')
const smallBootstrap = async () => buildBootstrapArchive(await compileVsaLlmMenu(), {
  width: 64, ffWidth: 64, layers: 1
})

function sandbox(t) {
  const root = mkdtempSync(join(tmpdir(), 'stage-policy-'))
  t.after(() => rmSync(root, {recursive: true, force: true}))
  const absent = join(root, 'absent')
  return {
    root,
    options: {
      targetDir: join(root, 'bundle'), chunkerPath: absent, commonsensePath: absent,
      wasmPath: absent, catalogDir: absent, includeKnowledgeShards: false
    }
  }
}

test('default staging installs the tracked fitted policy and preserves a previous bundle on failure', async t => {
  const {root, options} = sandbox(t)
  const {targetDir, manifest} = await stageWebBundle(options)
  const expected = createHash('sha256').update(readFileSync(selected)).digest('hex')
  assert.equal(manifest.policyUntrained, false)
  assert.equal(manifest.archiveSha256, expected)
  assert.deepEqual(readFileSync(join(targetDir, 'assets/vsallm.zip')), readFileSync(selected))
  const marker = join(targetDir, 'stage-manifest.json')
  const before = readFileSync(marker)
  await assert.rejects(stageWebBundle({...options, includeKnowledgeShards: true}), /catalog.json/)
  assert.deepEqual(readFileSync(marker), before)
  assert.deepEqual(readdirSync(root), ['bundle'])
  const replacement = await stageWebBundle({...options, policyArchivePath: selected})
  assert.equal(replacement.manifest.archiveSha256, expected)
  writeFileSync(join(targetDir, 'notes'), 'keep')
  await assert.rejects(stageWebBundle(options), /modified directory/)
  assert.equal(readFileSync(join(targetDir, 'notes'), 'utf8'), 'keep')
})

test('--verify is read-only for absent, correct, mismatched and damaged bundles', async t => {
  const {root, options} = sandbox(t)
  const cli = (...args) => spawnSync(process.execPath, [
    join(REPO_ROOT, 'scripts/stage-web.mjs'), '--target', options.targetDir, '--verify', ...args
  ], {encoding: 'utf8', env: {...process.env, SOPWORLDS_ROOT: root}})
  assert.match(cli().stderr, /No staged bundle/)
  assert.equal(existsSync(options.targetDir), false)
  await stageWebBundle(options)
  const marker = join(options.targetDir, 'stage-manifest.json')
  const before = statSync(marker)
  const result = cli()
  assert.equal(result.status, 0, result.stderr)
  assert.equal(JSON.parse(result.stdout).verified, options.targetDir)
  assert.match(cli('--archive', join(REPO_ROOT, 'weights/vsallm-runB.zip')).stderr, /differs from expected archive/)
  const app = join(options.targetDir, 'app.mjs')
  writeFileSync(app, 'changed')
  assert.match(cli().stderr, /modified directory/)
  assert.equal(readFileSync(app, 'utf8'), 'changed')
  assert.equal(statSync(marker).ino, before.ino)
  assert.equal(statSync(marker).mtimeMs, before.mtimeMs)
})

test('invalid, missing, untrained and incompatible archives fail before output creation', async t => {
  const {root, options} = sandbox(t)
  const policyArchivePath = join(root, 'policy.zip')
  const targetDir = join(root, 'new', 'bundle')
  const run = () => stageWebBundle({...options, targetDir, policyArchivePath})
  await assert.rejects(run(), /ENOENT/)
  writeFileSync(policyArchivePath, 'broken')
  await assert.rejects(run(), /archive/i)
  const bootstrap = await smallBootstrap()
  writeFileSync(policyArchivePath, new Uint8Array(bootstrap))
  await assert.rejects(run(), /fitted/i)
  const data = Object.fromEntries(await unpack(bootstrap))
  data['manifest.json'].dataset = 'incompatible'
  writeFileSync(policyArchivePath, new Uint8Array(await packArchive(data)))
  await assert.rejects(run(), /dataset contract mismatch/)
  const incomplete = Object.fromEntries(await unpack(readFileSync(selected)))
  const {weights, ...withoutWeights} = incomplete
  writeFileSync(policyArchivePath, new Uint8Array(await packArchive(withoutWeights)))
  await assert.rejects(run(), /weights/i)
  incomplete['manifest.json'].tensors['blocks.0.attn.weight'].shape[1]++
  writeFileSync(policyArchivePath, new Uint8Array(await packArchive(incomplete)))
  await assert.rejects(run(), /incompatible policy tensor blocks.0.attn.weight/)
  assert.equal(existsSync(join(root, 'new')), false)
})

test('unrelated directories, symlinks and the WebMeet root are never staging destinations', async t => {
  const {root, options} = sandbox(t)
  mkdirSync(options.targetDir)
  writeFileSync(join(options.targetDir, 'notes'), 'keep')
  await assert.rejects(stageWebBundle(options), /unrelated/i)
  const alias = join(root, 'alias')
  symlinkSync(options.targetDir, alias)
  await assert.rejects(stageWebBundle({...options, targetDir: join(alias, 'child')}), /symlink/)
  assert.deepEqual(readdirSync(options.targetDir), ['notes'])

  // Even an empty mock WebMeet directory must be protected. Redirect the whole workspace.
  const docs = join(root, 'nlu-demo/docs')
  mkdirSync(docs, {recursive: true})
  const call = (...args) => spawnSync(process.execPath, [join(REPO_ROOT, 'scripts/stage-web.mjs'), ...args], {
    encoding: 'utf8', env: {...process.env, SOPWORLDS_ROOT: root}
  })
  assert.match(call('--target', docs).stderr, /Refusing to overwrite WebMeet/)
  assert.match(call('--into-nlu-demo', '--archive', join(root, 'missing.zip')).stderr, /missing.zip/)
  assert.deepEqual(readdirSync(docs), [])
})

test('the staged worker refuses failed downloads and bootstrap archives before opening a session', async t => {
  const {options} = sandbox(t)
  const {targetDir} = await stageWebBundle(options)
  const messages = []
  let receive
  let archive
  globalThis.self = {
    addEventListener: (_, listener) => { receive = listener },
    postMessage: msg => messages.push(msg)
  }
  t.after(() => { delete globalThis.self })
  t.mock.method(globalThis, 'fetch', async url => {
    if (url.pathname.endsWith('/vsallm.zip') && archive) return new Response(archive)
    if (url.pathname.endsWith('/chunker-i8.sc.gz')) return new Response(new Uint8Array([1]))
    return new Response(null, {status: 404})
  })
  await import(pathToFileURL(join(targetDir, 'worker.mjs')))
  await receive({data: {type: 'init'}})
  archive = await smallBootstrap()
  await receive({data: {type: 'init'}})
  assert.equal(messages.length, 2)
  for (const msg of messages) {
    assert.equal(msg.type, 'error')
    assert.equal(msg.fatal, true)
    assert.match(msg.error, /fitted local model/)
  }
})

test('the page displays a startup failure and leaves sending and reset disabled', async t => {
  const elements = new Map()
  const element = id => {
    if (!elements.has(id)) elements.set(id, Object.assign(new EventTarget(), {value: '', classList: {add() {}}}))
    return elements.get(id)
  }
  element('empty-state').parentNode = element('transcript')
  globalThis.document = {getElementById: element}
  globalThis.Worker = class extends EventTarget {
    postMessage() {
      this.dispatchEvent(new MessageEvent('message', {data: {type: 'error', fatal: true, error: 'Download failed'}}))
    }
    terminate() {}
  }
  t.after(() => {
    delete globalThis.document
    delete globalThis.Worker
  })
  await import('../web/app.mjs')
  assert.match(element('status-badge').textContent, /unavailable/)
  assert.equal(element('empty-state').textContent, 'Download failed')
  for (const id of ['message-input', 'send-btn', 'new-chat-btn']) assert.equal(element(id).disabled, true)
})
