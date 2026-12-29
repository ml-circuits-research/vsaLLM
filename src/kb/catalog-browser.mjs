// Browser-safe knowledge catalog adapter for vsaLLM.
// Zero node: imports. Uses preloaded JSON shards or commonsense index records, and returns
// explicit `pending` status when an external domain shard is configured for lazy download
// but not yet available in memory.

import {normalizeTerm, termForms} from './commonsense.mjs'

export function createBrowserCatalog({recordsByDomain = {}, pendingDomains = [], commonsense = null} = {}) {
  const pendingSet = new Set(pendingDomains)
  const index = new Map()

  for (const [domain, list] of Object.entries(recordsByDomain)) {
    const map = new Map()
    for (const rec of list ?? []) {
      const keys = [
        rec.name,
        rec.subject,
        rec.fields?.name,
        rec.fields?.subject,
        rec.fields?.country
      ]
        .map(normalizeTerm)
        .filter(Boolean)
      for (const k of keys) {
        if (!map.has(k)) map.set(k, [])
        map.get(k).push(rec)
      }
    }
    index.set(domain, map)
  }

  async function find(rawQuery, sourceId) {
    const domain = String(sourceId ?? '').startsWith('knowledge.')
      ? String(sourceId).slice(10)
      : String(sourceId ?? '')
    const term = normalizeTerm(String(rawQuery ?? '').replace(/^literal\./, '').replace(/_20/g, ' '))
    if (!term || !domain) return {status: 'miss', total: 0, matched: '', domain, records: []}

    if (pendingSet.has(domain) && !index.has(domain)) {
      return {status: 'pending', total: 0, matched: '', domain, records: []}
    }

    const domMap = index.get(domain)
    const records = []
    let matched = ''
    if (domMap) {
      for (const f of termForms(term)) {
        const hits = domMap.get(f)
        if (hits?.length) {
          matched = f
          records.push(...hits)
          break
        }
      }
    }

    // Fallback to sourced commonsense index for taxonomy/places/general/basics when available
    if (!records.length && commonsense) {
      if (domain === 'places') {
        const cap = commonsense.capitalCityOf(term)
        const country = commonsense.capitalCountryOf(term)
        const curOut = commonsense.lookupCurrency(term, 'direction.out')
        const curIn = commonsense.lookupCurrency(term, 'direction.in')
        if (cap || country || curOut || curIn) {
          matched = term
          records.push({
            id: `cs.places.${term}`,
            type: 'k.places.entry',
            fields: {
              name: rawQuery,
              ...(cap ? {capital: cap} : {}),
              ...(country ? {country, capital_of: country} : {}),
              ...(curOut ? {currency_body: curOut.body} : {}),
              ...(curIn ? {currency_in: curIn} : {})
            },
            source: (curOut?.citations?.[0] ?? curIn?.citations?.[0] ?? 'commonsense-places')
          })
        }
      }
      if (!records.length && ['taxonomy', 'general', 'basics', 'places'].includes(domain)) {
        const triples = commonsense.lookup(term)
        if (triples.length) {
          matched = triples[0].subject
          records.push(
            ...triples.map((t, idx) => ({
              id: `cs.${domain}.${matched}.${idx}`,
              type: `k.${domain}.triple`,
              fields: {
                name: t.subject,
                subject: t.subject,
                rel: t.rel,
                object: t.object,
                polarity: t.polarity,
                weight: t.weight
              },
              source: t.source
            }))
          )
        }
      }
    }

    if (!records.length) {
      return {status: 'miss', total: 0, matched: '', domain, records: []}
    }
    return {
      status: 'found',
      total: records.length,
      matched: matched || term,
      domain,
      records
    }
  }

  return {
    available: true,
    domains: [...new Set([...index.keys(), 'places', 'taxonomy', 'general', 'basics'])],
    find,
    close() {}
  }
}
