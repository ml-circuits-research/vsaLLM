// Node-only read-only SQLite catalog provider for sop-llm-dataset/worlds/common/catalog.
// Kept in a separate file from browser-bundled modules so web workers have zero node: imports.

import {existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {DatabaseSync} from 'node:sqlite'
import {lemmatiseWord} from '../vendor/nlu/morph.mjs'
import {normalizeTerm} from './commonsense.mjs'

export function parseSopRecord(sopLine) {
  const s = String(sopLine ?? '').trim()
  if (!s.startsWith('@')) return null
  const firstSpace = s.indexOf(' ')
  if (firstSpace < 0) return null
  const id = s.slice(1, firstSpace)
  const rest = s.slice(firstSpace + 1).trim()
  const secondSpace = rest.indexOf(' ')
  const type = secondSpace < 0 ? rest : rest.slice(0, secondSpace)
  const attrText = secondSpace < 0 ? '' : rest.slice(secondSpace + 1)
  const fields = {}
  const re = /([A-Za-z0-9_.-]+)=("(?:\\.|[^"\\])*"|\$[^\s]+|[^\s]+)/g
  for (const m of attrText.matchAll(re)) {
    const k = m[1]
    const rawVal = m[2]
    let val = rawVal
    if (rawVal.startsWith('"') && rawVal.endsWith('"')) {
      try {
        val = JSON.parse(rawVal)
      } catch {
        val = rawVal.slice(1, -1)
      }
    } else if (/^[+-]?\d+(?:\.\d+)?$/.test(rawVal)) {
      val = Number(rawVal)
    }
    if (Object.hasOwn(fields, k)) {
      if (Array.isArray(fields[k])) fields[k].push(val)
      else fields[k] = [fields[k], val]
    } else {
      fields[k] = val
    }
  }
  return {id, type, fields, source: fields['core.source'] ?? ''}
}

export function openNodeCatalog(catalogDir) {
  const catPath = join(catalogDir, 'catalog.json')
  if (!existsSync(catPath)) {
    return {
      available: false,
      domains: [],
      async find() {
        return {status: 'unavailable', total: 0, matched: '', records: []}
      },
      close() {}
    }
  }

  const catalog = JSON.parse(readFileSync(catPath, 'utf8'))
  const labelMap = new Map()
  for (const [domain, form, lemma, id] of catalog.labels ?? []) {
    const key = JSON.stringify([domain, form])
    if (!labelMap.has(key)) labelMap.set(key, new Map())
    labelMap.get(key).set(lemma, id)
  }

  const maxLimit = Math.max(Number(catalog.maxFacts) || 0, 64)
  const tmp = mkdtempSync(join(tmpdir(), 'vsallm-kb-'))
  const dbs = new Map()
  const countStmts = new Map()
  const fetchStmts = new Map()
  const idStmts = new Map()
  const memo = new Map()

  function getDb(file) {
    if (dbs.has(file)) return dbs.get(file)
    const dst = join(tmp, file.replaceAll('/', '_').replace(/\.gz$/, ''))
    const raw = file.endsWith('.gz')
      ? gunzipSync(readFileSync(join(catalogDir, file)))
      : readFileSync(join(catalogDir, file))
    writeFileSync(dst, raw)
    const db = new DatabaseSync(dst, {readOnly: true})
    dbs.set(file, db)
    countStmts.set(
      file,
      db.prepare('SELECT min(t.priority) AS p, count(DISTINCT f.id) AS cnt FROM term t JOIN fact f ON t.hit = f.rowid WHERE t.key = ?')
    )
    fetchStmts.set(
      file,
      db.prepare('SELECT f.id AS id, f.sop AS sop, MIN(t.priority) AS p FROM term t JOIN fact f ON t.hit = f.rowid WHERE t.key = ? GROUP BY f.id ORDER BY p ASC, f.id ASC LIMIT ?')
    )
    idStmts.set(
      file,
      db.prepare('SELECT DISTINCT f.id AS id FROM term t JOIN fact f ON t.hit = f.rowid WHERE t.key = ?')
    )
    return db
  }

  async function find(rawQuery, sourceId) {
    const domain = String(sourceId ?? '').startsWith('knowledge.')
      ? String(sourceId).slice(10)
      : String(sourceId ?? '')
    const cleanRaw = String(rawQuery ?? '').replace(/^literal\./, '').replace(/_20/g, ' ').trim()
    const term = normalizeTerm(cleanRaw)
    if (!term || !domain) return {status: 'miss', total: 0, matched: '', records: []}
    const shardList = catalog.domains?.[domain]
    if (!Array.isArray(shardList) || !shardList.length) {
      return {status: 'unavailable', total: 0, matched: '', records: []}
    }

    const cacheKey = `${domain}|${term}`
    if (memo.has(cacheKey)) return memo.get(cacheKey)

    const existingShards = shardList.filter(item => existsSync(join(catalogDir, item.file)))
    if (!existingShards.length) {
      return {status: 'pending', total: 0, matched: '', records: []}
    }

    const forms = [...new Set([term, ...lemmatiseWord(term).map(normalizeTerm)])].filter(Boolean)
    const variants = new Map(forms.map(f => [f, '']))
    const declared = labelMap.get(JSON.stringify([domain, term]))
    if (declared?.size === 1) {
      for (const [form, id] of declared) if (!variants.has(form)) variants.set(form, id)
    }

    let bestRank = Infinity
    let matched = ''
    const countsByForm = new Map()
    for (const item of existingShards) {
      getDb(item.file)
      const st = countStmts.get(item.file)
      for (const [form] of variants) {
        const row = st.get(form)
        const cnt = Number(row?.cnt ?? 0)
        if (!cnt) continue
        countsByForm.set(form, (countsByForm.get(form) ?? 0) + cnt)
        const rank = Number(row.p)
        if (
          rank < bestRank ||
          (rank === bestRank &&
            forms.indexOf(form) >= 0 &&
            (forms.indexOf(matched) < 0 || forms.indexOf(form) < forms.indexOf(matched)))
        ) {
          bestRank = rank
          matched = form
        }
      }
    }

    if (!matched) {
      const miss = {status: 'miss', total: 0, matchedTotal: 0, matched: '', minPriority: Infinity, records: [], domain}
      memo.set(cacheKey, miss)
      return miss
    }

    const byId = new Map()
    let anyShardHitLimit = false
    for (const item of existingShards) {
      const rows = fetchStmts.get(item.file).all(matched, maxLimit)
      if (rows.length >= maxLimit) anyShardHitLimit = true
      for (const r of rows) {
        const p = Number(r.p)
        const prev = byId.get(r.id)
        if (!prev || p < prev.p) {
          byId.set(r.id, {id: r.id, sop: r.sop, p})
        }
      }
    }

    const candidates = [...byId.values()]
    candidates.sort((a, b) => a.p - b.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    const topCandidates = candidates.slice(0, maxLimit)
    const records = []
    for (const c of topCandidates) {
      const parsed = parseSopRecord(c.sop)
      if (parsed) records.push(parsed)
    }

    let matchedTotal = byId.size
    if (existingShards.length === 1) {
      matchedTotal = countsByForm.get(matched) ?? byId.size
    } else if (anyShardHitLimit) {
      const allIds = new Set()
      for (const item of existingShards) {
        for (const r of idStmts.get(item.file).all(matched)) allIds.add(r.id)
      }
      matchedTotal = allIds.size
    }
    const total = Math.min(matchedTotal, maxLimit)
    const res = {
      status: total > 0 && records.length > 0 ? 'found' : 'miss',
      total: records.length,
      matchedTotal,
      matched,
      minPriority: Number.isFinite(bestRank) ? bestRank : Infinity,
      domain,
      records
    }
    memo.set(cacheKey, res)
    return res
  }

  const typeSlots = {}
  const schemasRoot = resolve(catalogDir, '../../../schemas/common/worlds')
  if (existsSync(schemasRoot)) {
    const walkSchemas = dir => {
      for (const ent of readdirSync(dir, {withFileTypes: true})) {
        const full = join(dir, ent.name)
        if (ent.isDirectory()) walkSchemas(full)
        else if (ent.name === 'schema.sop') {
          for (const line of readFileSync(full, 'utf8').split('\n')) {
            if (!line.includes('core.slot')) continue
            const ofM = /\bof=([A-Za-z0-9_.-]+)/.exec(line)
            const keyM = /\bkey=([A-Za-z0-9_.-]+)/.exec(line)
            if (!ofM || !keyM) continue
            if (!typeSlots[ofM[1]]) typeSlots[ofM[1]] = []
            if (!typeSlots[ofM[1]].includes(keyM[1])) typeSlots[ofM[1]].push(keyM[1])
          }
        }
      }
    }
    walkSchemas(schemasRoot)
  }

  return {
    available: true,
    domains: Object.keys(catalog.domains ?? {}),
    find,
    getTypeSlots: typeName => typeSlots[typeName] ?? [],
    close() {
      for (const db of dbs.values()) {
        try {
          db.close()
        } catch {}
      }
      dbs.clear()
      countStmts.clear()
      fetchStmts.clear()
      idStmts.clear()
      try {
        rmSync(tmp, {recursive: true, force: true})
      } catch {}
    }
  }
}
