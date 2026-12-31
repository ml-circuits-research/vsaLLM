// Local adapter for the same browser assets in training and replay.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {join} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {createBrowserCatalog} from '../src/kb/index.mjs'
import {SOPWORLDS_ROOT} from './workspace-root.mjs'

export async function loadHostedKnowledge(sources = {}, expected = null) {
  const root = join(SOPWORLDS_ROOT, 'nlu-demo/docs/vsaLLM/assets/knowledge')
  const key = 'knowledge/index.json'
  // During replay use only the fit's pinned index. During a new fit pin
  // to the catalog used to verify the immutable knowledge-v1 annotations.
  const pins = expected ?? JSON.parse(readFileSync(join(SOPWORLDS_ROOT,
    'sop-llm-dataset/datasets/common/simulation/batches/vsaLLM/vsaLLM/knowledge-v1/manifest.json'))).sources
  function read(file, sha256) {
    const bytes = readFileSync(join(root, file))
    assert.equal(createHash('sha256').update(bytes).digest('hex'), sha256, file)
    return bytes
  }
  const manifest = JSON.parse(read('index.json', pins[key]))
  sources[key] = pins[key]
  const unpack = ({file, sha256}) => JSON.parse(gunzipSync(read(file, sha256)))
  return createBrowserCatalog({manifest,
    loadDomainShard:domain => unpack(manifest.domains[domain]),
    loadDomainBucket:(domain, bucket) => unpack(manifest.domains[domain].bucketFiles.find(b => b.bucket === bucket))
  })
}
