// Export compact gzipped JSON domain shards (`assets/knowledge/<domain>.json.gz`) for browser Chat (`vsaLLM-proposal.md` §3 & §7).
// Reads the sourced SQLite catalog read-only (`sop-llm-dataset/worlds/common/catalog` or fallback path),
// strips unused multi-script/telemetry `*_source` columns and diagram flags, and writes lazy-loadable
// gzipped domain shards matching `openNodeCatalog` query ranking 100%.

import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {gunzipSync, gzipSync} from 'node:zlib'
import {DatabaseSync} from 'node:sqlite'
import {parseSopRecord} from '../src/kb/catalog-node.mjs'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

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

export function exportKbShards({
  catalogDir = resolveDefaultCatalogDir(),
  outDir = resolve(ROOT, 'runs/staged-web/vsaLLM/assets/knowledge'),
  domains = BROWSER_KB_DOMAINS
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
      for (const [key, list] of termHits.entries()) {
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

      const payloadJson = JSON.stringify({
        version: 1,
        domain,
        maxFacts,
        labels,
        facts,
        terms
      })
      const rawBuf = Buffer.from(payloadJson, 'utf8')
      const gzBuf = gzipSync(rawBuf, {level: 9})
      const fileName = `${domain}.json.gz`
      writeFileSync(join(outDir, fileName), gzBuf)

      totalUncompressedBytes += rawBuf.length
      totalCompressedBytes += gzBuf.length
      shardSummary[domain] = {
        file: fileName,
        facts: facts.length,
        terms: Object.keys(terms).length,
        labels: labels.length,
        uncompressedBytes: rawBuf.length,
        bytes: gzBuf.length,
        sha256: sha256(gzBuf)
      }
    }
  } finally {
    rmSync(tmp, {recursive: true, force: true})
  }

  const indexManifest = {
    version: 1,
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
  const manifest = exportKbShards({catalogDir, outDir})
  console.log(JSON.stringify(manifest, null, 2))
}
