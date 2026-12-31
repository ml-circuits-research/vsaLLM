import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {join,dirname} from 'node:path'
import {createHash} from 'node:crypto'
import {gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createBrowserCatalog,createKnowledgeBase,loadCommonsense} from '../src/kb/index.mjs'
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

// Follow the same v2 index and bucket protocol as the page. The model
// records the exact catalog and commonsense hashes used in the fit.
async function openCatalog(assets) {
  const root = join(SOPWORLDS_ROOT,'nlu-demo/docs/vsaLLM/assets')
  function read(file,sha) {
    const b = readFileSync(join(root,file))
    assert.equal(digest(b),sha,file)
    return b
  }
  const manifest = JSON.parse(read('knowledge/index.json',assets['knowledge/index.json']))
  const commonsense = await loadCommonsense(read('commonsense.json.gz',assets['commonsense.json.gz']))
  const unpack = ({file,sha256})=>JSON.parse(gunzipSync(read('knowledge/'+file,sha256)))
  const catalog = createBrowserCatalog({manifest,commonsense,
    loadDomainShard:domain=>unpack(manifest.domains[domain]),
    loadDomainIndex:domain=>{
      const {indexFile:file,indexSha256:sha256} = manifest.domains[domain]
      return unpack({file,sha256})
    },
    loadDomainBucket:(domain,bucket)=>unpack(manifest.domains[domain].bucketFiles.find(b=>b.bucket===bucket))
  })
  return createKnowledgeBase({catalog,commonsense})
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
  if (p.collections) {
    const head = loadFit(join(dirname(run),p.collections.run))
    assert.equal(head.provenance.model,'proceduralVSA')
    assert.equal(head.provenance.mode,'collections')
    assert.equal(head.sha256,p.collections.sha256)
    procedural.collectionHead=head
    identity.collections=head.sha256
  }
  const deduction = enableDeduction ? specialist('deductionVSA') : null
  const linkReferences = enableLinks && Boolean(p.linkReferences)
  const kb = p.catalog ? await openCatalog(p.catalog) : null
  if (p.catalog) identity.catalog = p.catalog
  return {createSession:()=>dialogueSession({reader,conversation,deduction,procedural,identity,linkReferences,kb})}
}
