import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {createHash} from 'node:crypto'
import {gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'
import {openSyntaxReader} from '../src/reading/reader.mjs'
export const digest = bytes => createHash('sha256').update(bytes).digest('hex')
export async function openReader() {
  const path = join(SOPWORLDS_ROOT,'wireVM-webmeet/models')
  const raw = readFileSync(join(path,'textVSA/weights/chunker-i8.sc.gz'))
  const wasm = readFileSync(join(path,'common/assets/kernels.wasm'))
  return {reader:await openSyntaxReader(raw,{wasm}),chunker:digest(raw),wasm:digest(wasm)}
}

export function loadFit(folder) {
  const bytes = readFileSync(join(folder,'pilot.json.gz'))
  const info = JSON.parse(readFileSync(join(folder,'results.json')))
  const sha256 = digest(bytes)
  assert.equal(info.profile.sha256,sha256)
  const fit = JSON.parse(gunzipSync(bytes))
  fit.model.weights = Float32Array.from(fit.model.weights)
  assert.equal(fit.model.weights.length,fit.model.width*fit.model.blocks)
  return {...fit,sha256}
}
