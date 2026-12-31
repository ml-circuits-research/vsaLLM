import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join,dirname} from 'node:path'
import {createHash} from 'node:crypto'
import {gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {dialogueSession} from '../src/vsa/dialogue-session.mjs'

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

export async function loadRuntime({run,enableDeduction=true,enableLinks=true,procedureRun}) {
  const conversation = loadFit(run)
  const p = conversation.provenance
  assert.equal(p.model,'vsaLLM')
  const {reader,chunker,wasm} = await openReader()
  assert.equal(p.chunker,chunker)
  assert.equal(p.wasm,wasm)
  const identity = {codeCommit:p.codeCommit,vsaLLM:conversation.sha256,chunker,wasm}
  function specialist(model) {
    const saved = p.specialists[model]
    const fit = loadFit(join(dirname(run),saved.run))
    assert.equal(fit.provenance.model,model)
    assert.equal(fit.sha256,saved.sha256)
    identity[model] = fit.sha256
    return fit
  }
  const procedural = procedureRun ? loadFit(procedureRun) : specialist('proceduralVSA')
  assert.equal(procedural.provenance.model,'proceduralVSA')
  assert.equal(procedural.provenance.chunker,chunker)
  assert.equal(procedural.provenance.wasm,wasm)
  identity.proceduralVSA = procedural.sha256
  identity.procedureMode = procedural.provenance.mode ?? 'atomic'
  const deduction = enableDeduction ? specialist('deductionVSA') : null
  const linkReferences = enableLinks && Boolean(p.linkReferences)
  return {createSession:()=>dialogueSession({reader,conversation,deduction,procedural,identity,linkReferences})}
}
