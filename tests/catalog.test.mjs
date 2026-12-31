import assert from 'node:assert/strict'
import test from 'node:test'
import {createBrowserCatalog} from '../src/kb/index.mjs'

const manifest = {domains:{first:{version:1}, second:{version:2, bucketCount:64}}}
const row = (id, value) => [id, 'k.type', {name:'Café', value}, 'source-' + id]
const facts = [row('k.a', 'one'), row('k.b', 'two')]
const shard = {version:1, domain:'first', facts, terms:{'café':[2, 2, [1, 0]]},
  labels:[['alias', 'café', 'k.a']]}

test('exact keys return every source, without expansion or a second source', async () => {
  const catalog = createBrowserCatalog({manifest, loadDomainShard:() => shard})
  const hit = await catalog.find('CAFÉ', 'knowledge.first')
  assert.equal(hit.status, 'found')
  assert.deepEqual(hit.records.map(r => [r.id, r.fields.value, r.source]),
    [['k.b','two','source-k.b'], ['k.a','one','source-k.a']])
  for (const term of ['alias', 'cafés', 'constructor', '__proto__']) {
    assert.equal((await catalog.find(term, 'knowledge.first')).status, 'miss')
  }
  assert.equal((await catalog.find('Café', 'knowledge.constructor')).status, 'unknown-source')
})

test('a UTF-8 key fetches a single matching bucket even during concurrent reads', async () => {
  const loads = []
  const catalog = createBrowserCatalog({manifest, loadDomainBucket(domain, bucket) {
    loads.push([domain, bucket])
    return {...shard, version:2, domain, bucket}
  }})
  const results = await Promise.all(['Café','CAFÉ'].map(key => catalog.find(key, 'knowledge.second')))
  assert.deepEqual(loads, [['second', 9]])
  assert(results.every(r => r.records.length === 2))
})

test('truncation, integrity errors and misdirected loads never masquerade as a complete hit or a miss', async () => {
  let attempts = 0
  const catalog = createBrowserCatalog({manifest, loadDomainShard() {
    attempts++
    if (attempts === 1) throw Error('digest mismatch')
    if (attempts === 2) return {...shard, domain:'second'}
    return {...shard, terms:{'café':[0, 2, [0]]}}
  }})
  const find = () => catalog.find('Café', 'knowledge.first')
  await assert.rejects(find(), /digest mismatch/)
  await assert.rejects(find(), /Invalid SOP catalog/)
  assert.deepEqual(await find(), {status:'incomplete', degraded:true, records:[],
    indexedCount:2, truncated:true})
})
