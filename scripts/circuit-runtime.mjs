import assert from 'node:assert/strict'
import {join,dirname} from 'node:path'
import {loadHostedKnowledge} from './load-catalog.mjs'
import {dialogueSession} from '../src/models/vsaLLM/session.mjs'
import {loadFit, openReader} from './fit-assets.mjs'

// Offline ablation. The identical pinned reader still runs. Discard
// selected channels before any policy observes the message. No inferred
// label, corrected input, alternative parser or answer can be supplied.
export function syntaxView(reader,view) {
  if (view==='full') return reader
  assert(['boundaries','tokens'].includes(view),'Unknown syntax view')
  return {read(text) {
    const {words,gaps,chunks}=reader.read(text)
    return {words,gaps,chunks:view==='tokens'?[]:chunks.map(({first,last})=>({first,last}))}
  }}
}

export async function loadRuntime({run,enableDeduction=true,enableLinks=true,procedureRun,syntax='full'}) {
  const conversation = loadFit(run)
  const p = conversation.provenance
  assert.equal(p.model,'vsaLLM')
  const {reader,chunker,wasm} = await openReader()
  assert.equal(p.chunker,chunker)
  assert.equal(p.wasm,wasm)
  const identity = {codeCommit:p.codeCommit,vsaLLM:conversation.sha256,chunker,wasm}
  if (syntax!=='full') identity.syntax=syntax
  const observed=syntaxView(reader,syntax)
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
  const kb = p.catalog ? await loadHostedKnowledge({},p.catalog) : null
  if (p.catalog) identity.catalog = p.catalog
  return {createSession:()=>dialogueSession({reader:observed,conversation,deduction,procedural,identity,linkReferences,kb})}
}
