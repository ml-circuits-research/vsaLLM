import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join,sep} from 'node:path'
import {realpathSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {gunzipSync} from 'node:zlib'
import {REPO_ROOT, SOPWORLDS_ROOT} from './workspace-root.mjs'
import {openSyntaxReader} from '../src/reading/reader.mjs'
export const digest = bytes => createHash('sha256').update(bytes).digest('hex')
export async function openReader() {
  const path = join(SOPWORLDS_ROOT,'wireVM-webmeet/models')
  const raw = readFileSync(join(path,'textVSA/weights/chunker-i8.sc.gz'))
  const wasm = readFileSync(join(path,'common/assets/kernels.wasm'))
  return {reader:await openSyntaxReader(raw,{wasm}),chunker:digest(raw),wasm:digest(wasm)}
}

export function loadFit(folder) {
  const dir=realpathSync(folder)
  assert(dir.startsWith(realpathSync(join(REPO_ROOT,'runs'))+sep),'Artifacts must belong to this repository')
  for (const file of ['pilot.json.gz','results.json']) assert.equal(realpathSync(join(dir,file)),join(dir,file))
  const bytes = readFileSync(join(folder,'pilot.json.gz'))
  const info = JSON.parse(readFileSync(join(folder,'results.json')))
  const sha256 = digest(bytes)
  assert.equal(info.profile.sha256,sha256)
  const fit = JSON.parse(gunzipSync(bytes))
  assert.equal(fit.provenance.format,'learned-only/1','Incompatible archive')
  assert.deepEqual(fit.provenance,info.provenance)
  const {files,sha256:key}=fit.provenance.fitKey
  assert(dir.endsWith('-'+key),'Wrong fit directory')
  for (const [file,hash] of Object.entries(files)) {
    if (!file.startsWith('src/')) continue
    assert(!file.split('/').includes('..'))
    assert.equal(digest(readFileSync(join(REPO_ROOT,file))),hash,'Incompatible runtime dependency '+file)
  }
  fit.model.weights = Float32Array.from(fit.model.weights)
  assert.equal(fit.model.weights.length,fit.model.width*fit.model.blocks)
  return {...fit,sha256}
}
