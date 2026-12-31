import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import fs from 'node:fs'
import {join} from 'node:path'
import test from 'node:test'
import {gzipSync} from 'node:zlib'
import {REPO_ROOT} from '../scripts/workspace-root.mjs'

// Also serves as the dynamic import fixture.
const {fitKey, reusableFit} = await import('../training/cache.mjs')
const hash = x => createHash('sha256').update(x).digest('hex')
const inputs = {train:hash('train'), reader:hash('reader')}
const options = {seed:5, other:{a:true,b:[1,2]}}
const config = {entries:['training/cache.mjs'],inputs,options}
const key = fitKey(config)

test('key includes the static dependency graph, input identities and settings', () => {
  const dep = 'scripts/workspace-root.mjs'
  assert.equal(key.files[dep],hash(fs.readFileSync(join(REPO_ROOT,dep))))
  assert.deepEqual(fitKey({entries:config.entries.map(p=>join(REPO_ROOT,p)),
    inputs:{reader:inputs.reader,train:inputs.train},options:{other:{b:[1,2],a:true},seed:5}}),key)
  for (const change of [{inputs:{...inputs,reader:hash('changed')}},
    {options:{...options,seed:6}}, {entries:[...config.entries,dep]}]) {
    assert.notEqual(fitKey({...config,...change}).sha256,key.sha256)
  }
})

test('unknown dependencies and incomplete keys fail closed', () => {
  for (const entries of [[],['../escape.mjs'],['tests/cache.test.mjs'],['missing.mjs']]) {
    assert.throws(()=>fitKey({...config,entries}))
  }
  assert.throws(()=>fitKey({...config,inputs:{}}))
  assert.throws(()=>fitKey({...config,options:{seed:NaN}}))
})

test('reuse requires a matching complete fit in runs and ignores the run label', t => {
  // Synthetic archive and report only. No on-disk artifacts or model calls.
  const folder = join(REPO_ROOT,'runs','fixture')
  const fit = {provenance:{fitKey:key},model:{width:2,blocks:1,weights:[1,0]},library:[]}
  const archive = gzipSync(JSON.stringify(fit))
  const metadata = bytes => ({trial:false,provenance:fit.provenance,
    profile:{bytes:bytes.length,sha256:hash(bytes)}})
  const report = metadata(archive)
  let real = true, saved = archive, info = report
  t.mock.method(fs,'realpathSync',path=>real ? path : join(REPO_ROOT,'other'))
  t.mock.method(fs,'statSync',()=>({isFile:()=>true}))
  t.mock.method(fs,'readFileSync',path=>{
    if (path.endsWith('results.json')) return JSON.stringify(info)
    if (path.endsWith('pilot.json.gz')) return saved
    throw Error('Unexpected read')
  })
  assert(reusableFit(folder,key))
  assert(reusableFit(folder+'-other',key))
  assert(!reusableFit(join(REPO_ROOT,'runs-old','fixture'),key))
  real = false
  assert(!reusableFit(folder,key))
  real = true
  assert(!reusableFit(folder,{...key,options:{}}))
  for (info of [undefined,{...report,trial:true},{...report,provenance:{}},
    {...report,profile:{...report.profile,sha256:hash('bad')}},
    {...report,provenance:{fitKey:{...key,sha256:hash('changed')}}}]) {
    assert(!reusableFit(folder,key))
  }
  for (saved of [Buffer.from('bad'),gzipSync(JSON.stringify({...fit,provenance:{}})),
    gzipSync(JSON.stringify({...fit,provenance:{fitKey:{...key,sha256:hash('changed')}}})),
    gzipSync(JSON.stringify({...fit,model:{...fit.model,weights:[1]}}))]) {
    info = metadata(saved)
    assert(!reusableFit(folder,key))
  }
})
