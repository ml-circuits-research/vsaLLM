// Export compact gzipped JSON domain shards for browser Chat (`vsaLLM-proposal.md` §3 & §7).
// Reads the sourced SQLite catalog read-only (`sop-llm-dataset/worlds/common/catalog` or fallback path),
// strips unused multi-script/telemetry `*_source` columns and diagram flags, and emits:
//   - v1 monolithic `<domain>.json.gz` when compressed size <= `--bucket-threshold-bytes` (default 2 MB)
//   - v2 bucket-indexed shard set (`<domain>.index.json.gz` + `<domain>-b00..b63.json.gz`) when > threshold,
//     with per-bucket sorted FNV-1a 32-bit hash presence filters so misses trigger 0 bucket fetches.
// Guarantees 100% identical query ranking with `openNodeCatalog`.

import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {gunzipSync, gzipSync} from 'node:zlib'
import {DatabaseSync} from 'node:sqlite'
import {parseSopRecord} from '../src/kb/catalog-node.mjs'
import {KB_BUCKET_COUNT, fnv1a32} from '../src/kb/catalog-browser.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = existsSync(resolve(ROOT, '../wireVM-webmeet'))
  ? resolve(ROOT, '..')
  : resolve(ROOT, '../..')

export const DEFAULT_BUCKET_THRESHOLD_BYTES = 2 * 1024 * 1024

export const BROWSER_KB_DOMAINS = Object.freeze([
  'places',
  'biography',
  'general',
  'basics',
  'language',
  'taxonomy',
  'procedures'
])

const DROP_RECORD_FIELDS = new Set(['core.source', 'drawing', 'named'])

const sha256 = buf => createHash('sha256').update(buf).digest('hex')

function padBucket(b) {
  return String(b).padStart(2, '0')
}

function encodeSortedUint32Base64(hashes) {
  const sorted = Uint32Array.from(hashes)
  sorted.sort()
  const buf = Buffer.allocUnsafe(sorted.length * 4)
  for (let i = 0; i < sorted.length; i++) {
    buf.writeUInt32LE(sorted[i], i * 4)
  }
  return buf.toString('base64')
}

function cleanupStaleDomainFiles(outDir, domain, keepV2) {
  if (!existsSync(outDir)) return
  const v1File = `${domain}.json.gz`
  const v2Index = `${domain}.index.json.gz`
  const bucketRe = new RegExp(`^${domain}-b\\d{2}\\.json\\.gz$`)
  for (const name of readdirSync(outDir)) {
    if (keepV2 && name === v1File) {
      rmSync(join(outDir, name), {force: true})
    } else if (!keepV2 && (name === v2Index || bucketRe.test(name))) {
      rmSync(join(outDir, name), {force: true})
    }
  }
}

export function resolveDefaultCatalogDir() {
  const primary = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')
  if (existsSync(join(primary, 'catalog.json'))) return primary
  const fallback = resolve(SOPWORLDS, 'wireVM-webmeet/dist/build/knowledge')
  if (existsSync(join(fallback, 'catalog.json'))) return fallback
  return primary
}

function cleanRecordFields(rawFields) {
  const clean = {}
  for (const [k, v] of Object.entries(rawFields ?? {})) {
    if (DROP_RECORD_FIELDS.has(k)) continue
    if (k.endsWith('_source') && k !== 'population_source') continue
    if (k === 'population_source' && rawFields.population !== undefined) continue
    if (v === '' || v === null || v === undefined) continue
    clean[k] = v
  }
  return clean
}

export const MONOLITHIC_V1_DOMAINS = Object.freeze(new Set(['language']))

function collectSchemaTypeSlots(schemasRoot) {
  const typeSlots = {}
  if (!existsSync(schemasRoot)) return typeSlots
  const walk = dir => {
    for (const ent of readdirSync(dir, {withFileTypes: true})) {
      const full = join(dir, ent.name)
      if (ent.isDirectory()) walk(full)
      else if (ent.name === 'schema.sop') {
        const text = readFileSync(full, 'utf8')
        for (const line of text.split('\n')) {
          if (!line.includes('core.slot')) continue
          const ofM = /\bof=([A-Za-z0-9_.-]+)/.exec(line)
          const keyM = /\bkey=([A-Za-z0-9_.-]+)/.exec(line)
          if (!ofM || !keyM) continue
          const tName = ofM[1]
          const kName = keyM[1]
          if (!typeSlots[tName]) typeSlots[tName] = []
          if (!typeSlots[tName].includes(kName)) typeSlots[tName].push(kName)
        }
      }
    }
  }
  walk(schemasRoot)
  for (const list of Object.values(typeSlots)) list.sort()
  return typeSlots
}

export function exportKbShards({
  catalogDir = resolveDefaultCatalogDir(),
  outDir = resolve(ROOT, 'runs/staged-web/vsaLLM/assets/knowledge'),
  domains = BROWSER_KB_DOMAINS,
  bucketThresholdBytes = DEFAULT_BUCKET_THRESHOLD_BYTES,
  bucketCount = KB_BUCKET_COUNT,
  monolithicDomains = MONOLITHIC_V1_DOMAINS
} = {}) {
  const catPath = join(catalogDir, 'catalog.json')
  if (!existsSync(catPath)) {
    throw Error(`Knowledge catalog.json not found at ${catPath}`)
  }
  const catalog = JSON.parse(readFileSync(catPath, 'utf8'))
  mkdirSync(outDir, {recursive: true})
  const tmp = mkdtempSync(join(tmpdir(), 'vsallm-export-kb-'))

  const shardSummary = {}
  let totalCompressedBytes = 0
  let totalUncompressedBytes = 0

  try {
    for (const domain of domains) {
      const shardFiles = catalog.domains?.[domain] ?? []
      const factsById = new Map()
      const facts = []
      const termHits = new Map()

      for (const item of shardFiles) {
        const sqliteSrc = join(catalogDir, item.file)
        if (!existsSync(sqliteSrc)) continue
        const sqliteTmp = join(tmp, `${domain}_${item.file.replaceAll('/', '_').replace(/\.gz$/, '')}`)
        const rawSqlite = item.file.endsWith('.gz')
          ? gunzipSync(readFileSync(sqliteSrc))
          : readFileSync(sqliteSrc)
        writeFileSync(sqliteTmp, rawSqlite)

        const db = new DatabaseSync(sqliteTmp, {readOnly: true})
        try {
          const factRows = db.prepare('SELECT id, sop FROM fact').all()
          for (const r of factRows) {
            if (factsById.has(r.id)) continue
            const parsed = parseSopRecord(r.sop)
            if (!parsed) continue
            const idx = facts.length
            factsById.set(r.id, idx)
            facts.push([parsed.id, parsed.type, cleanRecordFields(parsed.fields), parsed.source])
          }

          const termRows = db
            .prepare('SELECT t.key AS k, t.priority AS p, f.id AS fid FROM term t JOIN fact f ON t.hit = f.rowid')
            .all()
          for (const r of termRows) {
            const fIdx = factsById.get(r.fid)
            if (fIdx === undefined) continue
            let list = termHits.get(r.k)
            if (!list) {
              list = []
              termHits.set(r.k, list)
            }
            list.push([fIdx, Number(r.p)])
          }
        } finally {
          db.close()
        }
      }

      const maxFacts = Math.max(Number(catalog.maxFacts) || 0, 64)
      const terms = {}
      const termKeys = [...termHits.keys()].sort()
      for (const key of termKeys) {
        const list = termHits.get(key)
        const minPByFi = new Map()
        for (const [fi, p] of list) {
          const prev = minPByFi.get(fi)
          if (prev === undefined || p < prev) minPByFi.set(fi, p)
        }
        const deduped = [...minPByFi.entries()]
        deduped.sort((a, b) => {
          if (a[1] !== b[1]) return a[1] - b[1]
          const idA = facts[a[0]][0]
          const idB = facts[b[0]][0]
          return idA < idB ? -1 : idA > idB ? 1 : 0
        })
        const topIndices = deduped.slice(0, maxFacts).map(([fi]) => fi)
        terms[key] = [deduped[0][1], deduped.length, topIndices]
      }

      const labels = (catalog.labels ?? [])
        .filter(entry => entry[0] === domain)
        .map(entry => [entry[1], entry[2], entry[3]])

      // Compute monolithic v1 payload first to check against threshold
      const v1PayloadJson = JSON.stringify({
        version: 1,
        domain,
        maxFacts,
        labels,
        facts,
        terms
      })
      const v1RawBuf = Buffer.from(v1PayloadJson, 'utf8')
      const v1GzBuf = gzipSync(v1RawBuf, {level: 9})

      const forceMonolithic = monolithicDomains instanceof Set
        ? monolithicDomains.has(domain)
        : Array.isArray(monolithicDomains) && monolithicDomains.includes(domain)
      if (forceMonolithic || v1GzBuf.length <= bucketThresholdBytes) {
        cleanupStaleDomainFiles(outDir, domain, false)
        const fileName = `${domain}.json.gz`
        writeFileSync(join(outDir, fileName), v1GzBuf)
        totalUncompressedBytes += v1RawBuf.length
        totalCompressedBytes += v1GzBuf.length
        shardSummary[domain] = {
          version: 1,
          file: fileName,
          facts: facts.length,
          terms: termKeys.length,
          labels: labels.length,
          uncompressedBytes: v1RawBuf.length,
          bytes: v1GzBuf.length,
          sha256: sha256(v1GzBuf)
        }
      } else {
        // Emit v2 bucket-indexed shard set (`<domain>.index.json.gz` + `<domain>-b00..bXX.json.gz`)
        cleanupStaleDomainFiles(outDir, domain, true)
        const buckets = Array.from({length: bucketCount}, () => ({
          terms: {},
          localFacts: [],
          globalToLocal: new Map(),
          hashes: []
        }))

        for (const key of termKeys) {
          const h = fnv1a32(key)
          const b = buckets[h % bucketCount]
          const [minP, rawTotal, topIndices] = terms[key]
          const localIndices = []
          for (const gIdx of topIndices) {
            let lIdx = b.globalToLocal.get(gIdx)
            if (lIdx === undefined) {
              lIdx = b.localFacts.length
              b.globalToLocal.set(gIdx, lIdx)
              b.localFacts.push(facts[gIdx])
            }
            localIndices.push(lIdx)
          }
          b.terms[key] = [minP, rawTotal, localIndices]
          b.hashes.push(h)
        }

        const bucketFiles = []
        const bucketPresence = []
        let totalBucketBytes = 0
        let domUncompressed = 0

        for (let bi = 0; bi < bucketCount; bi++) {
          const b = buckets[bi]
          bucketPresence.push(encodeSortedUint32Base64(b.hashes))
          const bPayload = JSON.stringify({
            version: 2,
            domain,
            bucket: bi,
            maxFacts,
            facts: b.localFacts,
            terms: b.terms
          })
          const bRaw = Buffer.from(bPayload, 'utf8')
          const bGz = gzipSync(bRaw, {level: 9})
          const bFile = `${domain}-b${padBucket(bi)}.json.gz`
          writeFileSync(join(outDir, bFile), bGz)
          domUncompressed += bRaw.length
          totalBucketBytes += bGz.length
          bucketFiles.push({
            file: bFile,
            bucket: bi,
            facts: b.localFacts.length,
            terms: Object.keys(b.terms).length,
            bytes: bGz.length,
            sha256: sha256(bGz)
          })
        }

        const indexPayload = JSON.stringify({
          version: 2,
          domain,
          bucketCount,
          maxFacts,
          labels,
          bucketPresence
        })
        const idxRaw = Buffer.from(indexPayload, 'utf8')
        const idxGz = gzipSync(idxRaw, {level: 9})
        const indexFile = `${domain}.index.json.gz`
        writeFileSync(join(outDir, indexFile), idxGz)
        domUncompressed += idxRaw.length
        const totalDomGz = idxGz.length + totalBucketBytes

        totalUncompressedBytes += domUncompressed
        totalCompressedBytes += totalDomGz
        shardSummary[domain] = {
          version: 2,
          indexFile,
          indexBytes: idxGz.length,
          indexSha256: sha256(idxGz),
          bucketCount,
          bucketThresholdBytes,
          totalBucketBytes,
          avgBucketBytes: Math.round(totalBucketBytes / bucketCount),
          maxBucketBytes: Math.max(...bucketFiles.map(x => x.bytes)),
          bucketFiles,
          facts: facts.length,
          terms: termKeys.length,
          labels: labels.length,
          uncompressedBytes: domUncompressed,
          bytes: totalDomGz
        }
      }
    }
  } finally {
    rmSync(tmp, {recursive: true, force: true})
  }

  const schemasRoot = resolve(catalogDir, '../../../schemas/common/worlds')
  const typeSlots = collectSchemaTypeSlots(schemasRoot)
  const indexManifest = {
    version: 2,
    bucketCount,
    bucketThresholdBytes,
    monolithicDomains: [...monolithicDomains],
    typeSlots,
    totalDomains: Object.keys(shardSummary).length,
    totalCompressedBytes,
    totalUncompressedBytes,
    domains: shardSummary
  }
  writeFileSync(join(outDir, 'index.json'), JSON.stringify(indexManifest, null, 2) + '\n')
  return indexManifest
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const opt = (flag, def) => {
    const i = args.indexOf(flag)
    return i >= 0 ? args[i + 1] : def
  }
  const outDir = resolve(opt('--out', resolve(ROOT, 'runs/kb-shards')))
  const catalogDir = resolve(opt('--catalog-dir', resolveDefaultCatalogDir()))
  const threshold = Number(opt('--bucket-threshold-bytes', String(DEFAULT_BUCKET_THRESHOLD_BYTES)))
  const domainsArg = opt('--domains', '')
  const domains = domainsArg ? domainsArg.split(',').map(s => s.trim()).filter(Boolean) : BROWSER_KB_DOMAINS
  const manifest = exportKbShards({catalogDir, outDir, domains, bucketThresholdBytes: threshold})
  // Print compact summary (omit full 64-entry bucketFiles array in stdout)
  const compact = {
    ...manifest,
    domains: Object.fromEntries(
      Object.entries(manifest.domains).map(([d, info]) => {
        if (info.version !== 2) return [d, info]
        const {bucketFiles, ...rest} = info
        return [d, {...rest, bucketFileCount: bucketFiles.length}]
      })
    )
  }
  console.log(JSON.stringify(compact, null, 2))
}
