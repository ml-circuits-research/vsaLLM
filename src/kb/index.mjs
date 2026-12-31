// Read the browser mirror of the SOP catalog by a policy-selected domain
// and exact key. Field selection and conflict checks belong to the caller.
const encoder = new TextEncoder()

// The published v2 shards use unsigned FNV-1a over the UTF-8 term key.
function bucketFor(term, count) {
  let hash = 0x811c9dc5
  for (const byte of encoder.encode(term)) hash = Math.imul(hash ^ byte, 0x01000193)
  return (hash >>> 0) % count
}

export function createBrowserCatalog({manifest, loadDomainShard, loadDomainBucket}) {
  const pending = new Map()

  async function load(domain, bucket) {
    const part = bucket === undefined ? await loadDomainShard(domain) : await loadDomainBucket(domain, bucket)
    if (part?.domain !== domain || part.version !== manifest.domains[domain].version ||
        part.bucket !== bucket || !part.terms || !Array.isArray(part.facts)) {
      throw Error('Invalid SOP catalog shard')
    }
    return part
  }

  async function find(query, source) {
    const domain = source?.startsWith('knowledge.') && source.slice('knowledge.'.length)
    if (!domain || !Object.hasOwn(manifest.domains, domain)) return {status:'unknown-source', records:[]}
    const term = query.normalize('NFKC').trim().toLowerCase()
    const {version, bucketCount} = manifest.domains[domain]
    if (version !== 1 && !(version === 2 && Number.isSafeInteger(bucketCount) && bucketCount > 0)) {
      throw Error('Unsupported SOP catalog layout')
    }
    const bucket = version === 2 ? bucketFor(term, bucketCount) : undefined
    const key = JSON.stringify([domain, bucket])
    if (!pending.has(key)) {
      pending.set(key, load(domain, bucket).catch(error => {
        pending.delete(key)
        throw error
      }))
    }
    const {terms, facts} = await pending.get(key)
    if (!Object.hasOwn(terms, term)) return {status:'miss', records:[]}
    const [, count, indices] = terms[term]
    // Some exported keys are capped. An omitted record could disagree
    // with the visible values, so never present a truncated result as unique.
    if (!indices.length || !Number.isSafeInteger(count) || count < indices.length) {
      throw Error('Invalid SOP term references')
    }
    if (count > indices.length) return {status:'incomplete', degraded:true, records:[],
      indexedCount:count, truncated:true}
    const records = indices.map(index => {
      const [id, type, fields, source] = facts[index]
      return {id, type, fields, source}
    })
    return {status:'found', records}
  }

  return {find}
}
