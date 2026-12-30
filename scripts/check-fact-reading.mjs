// Policy-Free `buildWorkingMemory` Prepared `wm.fact` Scorer (`scripts/check-fact-reading.mjs`).
// Reads a JSONL file of `{ sentence, expected: { owner, aliases, field, value, unit } }` (or array of expected facts)
// and scores Step 1 Reading -> Step 2 Retrieval / Step 3 Deduction (`buildWorkingMemory`) policy-free:
//   - `owner` match, `aliases` match, `field` match, `value` match, `unit` match, overall `exact` %, and latency (ms).
// Zero policy execution, zero hardcoded sentence tables.

import {existsSync, readFileSync, writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {openSyntaxReader, readVisitorMessage} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {createKnowledgeBase, loadCommonsense, lookupUnit} from '../src/kb/index.mjs'
import {openNodeCatalog} from '../src/kb/catalog-node.mjs'
import {areFieldsCompatibleForRecall, cleanRoleKey} from '../src/tools/session-facts.mjs'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

const DEFAULT_CHUNKER = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const DEFAULT_WASM = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const DEFAULT_CS = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const DEFAULT_CATALOG = resolve(SOPWORLDS, 'sop-llm-dataset/worlds/common/catalog')

const SELF_HANDLES = new Set(['', 'visitor', 'user', 'self', 'i', 'me', 'we', 'speaker'])

function normStr(v) {
  return String(v ?? '')
    .normalize('NFKC')
    .trim()
    .toLowerCase()
    .replace(/^[.,;:!?()[\]{}"'“”‘’]+|[.,;:!?()[\]{}"'“”‘’]+$/g, '')
    .replace(/\s+/g, ' ')
}

function normalizeOwner(v) {
  const n = cleanRoleKey(v)
  return SELF_HANDLES.has(n) ? '__self__' : n
}

function normalizeUnit(u, kb = null) {
  const n = normStr(u)
  if (!n) return ''
  if (n === 'clock' || n === 'time' || n === 'clock_time' || n === 'hh:mm') return 'clock'
  const info = lookupUnit(n)
  if (info) return info.unit
  if (n === 'people' || n === 'persons') return 'person'
  return kb?.singularOf?.(n) || (n.endsWith('s') && n.length > 3 ? n.slice(0, -1) : n)
}

function ownersMatch(expectedOwner, candidateOwner) {
  return normalizeOwner(expectedOwner) === normalizeOwner(candidateOwner)
}

function aliasesMatch(expectedAliases, candidate) {
  const req = Array.isArray(expectedAliases)
    ? expectedAliases.map(cleanRoleKey).filter(Boolean)
    : expectedAliases
      ? [cleanRoleKey(expectedAliases)].filter(Boolean)
      : []
  if (!req.length) return true
  const have = new Set(
    [candidate.owner, ...(candidate.aliases ?? [])]
      .map(cleanRoleKey)
      .filter(Boolean)
  )
  return req.every(r => have.has(r) || [...have].some(h => h.split(' ').includes(r)))
}

function fieldsMatch(expectedField, candidate) {
  const exp = normStr(expectedField)
  const got = normStr(candidate.field || candidate.relation)
  if (!exp) return Boolean(got)
  if (exp === got) return true
  return areFieldsCompatibleForRecall(exp, got, candidate.semanticCategory)
}

function valuesMatch(expectedValue, candidateValue) {
  const exp = normStr(expectedValue).replace(/^(?:a|an|the|on|in|at|as)\s+/i, '')
  const got = normStr(candidateValue).replace(/^(?:a|an|the|on|in|at|as)\s+/i, '')
  if (exp === got) return true
  // Handle numeric-only vs value+unit when expected separates value and unit (e.g. expected: {value: "40", unit: "minutes"} vs "40 minutes")
  if (/^\d+(?:\.\d+)?$/.test(exp) && got.startsWith(exp + ' ')) return true
  if (/^\d+(?:\.\d+)?$/.test(got) && exp.startsWith(got + ' ')) return true
  return false
}

function unitsMatch(expectedUnit, candidate, kb = null, expectedValue = '') {
  const expRaw = expectedUnit ?? ''
  const exp = normalizeUnit(expRaw, kb)
  const got = normalizeUnit(candidate.unit ?? '', kb)
  if (!exp) {
    if (!got || got === 'clock') return true
    // Accept only when `expected.value` literally contains the candidate unit word (e.g. expected `{value: "40 minutes", unit: ""}`)
    const expValNorm = normStr(expectedValue)
    const rawGotUnit = normStr(candidate.unit ?? '')
    if (expValNorm && (expValNorm.split(/\s+/).includes(got) || (rawGotUnit && expValNorm.split(/\s+/).includes(rawGotUnit)))) {
      return true
    }
    return false
  }
  return exp === got
}

function scoreSingleExpected(exp, candidates, usedIndices, kb) {
  let bestIdx = -1
  let bestHits = -1
  let bestDetail = null

  for (let i = 0; i < candidates.length; i++) {
    if (usedIndices.has(i)) continue
    const c = candidates[i]
    const ownerOk = ownersMatch(exp.owner, c.owner)
    const aliasOk = aliasesMatch(exp.aliases ?? exp.alias, c)
    const fieldOk = fieldsMatch(exp.field, c)
    const valueOk = valuesMatch(exp.value, c.value)
    const unitOk = unitsMatch(exp.unit, c, kb, exp.value)
    const hits =
      Number(ownerOk) + Number(aliasOk) + Number(fieldOk) + Number(valueOk) + Number(unitOk)
    if (hits > bestHits) {
      bestHits = hits
      bestIdx = i
      bestDetail = {ownerOk, aliasOk, fieldOk, valueOk, unitOk, exactOk: ownerOk && aliasOk && fieldOk && valueOk && unitOk, candidate: c}
    }
  }

  if (bestIdx >= 0) usedIndices.add(bestIdx)
  return (
    bestDetail ?? {
      ownerOk: false,
      aliasOk: false,
      fieldOk: false,
      valueOk: false,
      unitOk: false,
      exactOk: false,
      candidate: null
    }
  )
}

export async function scoreFactReadingCases(cases, {reader = null, kb = null} = {}) {
  let ownCatalog = null
  const activeReader =
    reader ??
    (await openSyntaxReader(readFileSync(DEFAULT_CHUNKER), {
      wasm: existsSync(DEFAULT_WASM) ? readFileSync(DEFAULT_WASM) : null
    }))
  const activeKb =
    kb ??
    (() => {
      const cs = existsSync(DEFAULT_CS) ? null : null
      void cs
      return null
    })()

  let resolvedKb = activeKb
  if (!resolvedKb) {
    const cs = existsSync(DEFAULT_CS) ? await loadCommonsense(readFileSync(DEFAULT_CS)) : null
    ownCatalog = existsSync(DEFAULT_CATALOG) ? openNodeCatalog(DEFAULT_CATALOG) : null
    resolvedKb = createKnowledgeBase({commonsense: cs, catalog: ownCatalog})
  }

  const latenciesMs = []
  let totalExpected = 0
  let ownerHits = 0
  let aliasHits = 0
  let fieldHits = 0
  let valueHits = 0
  let unitHits = 0
  let exactHits = 0
  let sentenceExactHits = 0
  let totalProducedCandidates = 0
  let extraCandidatesCount = 0
  let sentencesWithExtraCandidates = 0
  const failures = []
  const extraCandidateRows = []

  try {
    for (let idx = 0; idx < cases.length; idx++) {
      const row = cases[idx]
      const sentence = String(row.sentence ?? row.say ?? row.visitor ?? row.text ?? '').trim()
      const rawExpected =
        row.expected !== undefined
          ? row.expected
          : row.expectedWorkingMemory !== undefined
            ? row.expectedWorkingMemory
            : row.expectedFacts !== undefined
              ? row.expectedFacts
              : {
                  owner: row.owner ?? row.role ?? '',
                  aliases: row.aliases ?? (row.alias ? [row.alias] : []),
                  field: row.field ?? '',
                  value: row.value ?? '',
                  unit: row.unit ?? ''
                }
      const expectedList = (Array.isArray(rawExpected) ? rawExpected : [rawExpected]).map(e => ({
        owner: e.owner ?? e.role ?? '',
        aliases: e.aliases ?? (e.alias ? [e.alias] : []),
        field: e.field ?? '',
        value: e.value ?? '',
        unit: e.unit ?? ''
      }))

      // Optional seed state if a case provides prior context (`context` / `priorSentences` / `knownFacts`)
      let sessionState = createEmptySessionState()
      if (Array.isArray(row.knownFacts) && row.knownFacts.length) {
        sessionState = {
          ...sessionState,
          facts: row.knownFacts.map((kf, ki) => ({
            id: `sf.seed.${ki + 1}`,
            subject: kf.subject || 'user',
            field: kf.field,
            role: kf.owner ?? kf.role ?? '',
            aliases: kf.aliases ?? [],
            value: kf.value,
            ...(kf.unit ? {unit: kf.unit} : {}),
            turn: 0,
            origin: 'told'
          }))
        }
      }

      const t0 = performance.now()
      const readRes = readVisitorMessage(sentence, activeReader)
      const candidates = []
      for (const partReading of readRes.parts) {
        const wm = await buildWorkingMemory({
          sessionState,
          history: [],
          partReading,
          kb: resolvedKb,
          enableDeduction: true
        })
        for (const pf of wm.preparedFacts ?? []) {
          candidates.push({
            id: pf.id,
            owner: pf.owner,
            aliases: pf.aliases ?? [],
            field: pf.field,
            semanticCategory: pf.semanticCategory ?? '',
            value: pf.value,
            unit: pf.unit ?? ''
          })
        }
      }
      const elapsed = Number((performance.now() - t0).toFixed(3))
      latenciesMs.push(elapsed)

      const used = new Set()
      let allRowExact = true
      for (const exp of expectedList) {
        totalExpected++
        const sc = scoreSingleExpected(exp, candidates, used, resolvedKb)
        if (sc.ownerOk) ownerHits++
        if (sc.aliasOk) aliasHits++
        if (sc.fieldOk) fieldHits++
        if (sc.valueOk) valueHits++
        if (sc.unitOk) unitHits++
        if (sc.exactOk) {
          exactHits++
        } else {
          allRowExact = false
          failures.push({
            id: row.id ?? `case-${idx + 1}`,
            sentence,
            expected: exp,
            got: sc.candidate,
            allCandidates: candidates,
            checks: {
              owner: sc.ownerOk,
              aliases: sc.aliasOk,
              field: sc.fieldOk,
              value: sc.valueOk,
              unit: sc.unitOk
            }
          })
        }
      }
      if (allRowExact) sentenceExactHits++
      totalProducedCandidates += candidates.length
      const extraForRow = candidates.filter((_, ci) => !used.has(ci))
      if (extraForRow.length > 0) {
        extraCandidatesCount += extraForRow.length
        sentencesWithExtraCandidates++
        extraCandidateRows.push({
          id: row.id ?? `case-${idx + 1}`,
          sentence,
          expectedCount: expectedList.length,
          producedCount: candidates.length,
          extraCandidates: extraForRow
        })
      }
    }
  } finally {
    ownCatalog?.close?.()
  }

  const sortedLat = [...latenciesMs].sort((a, b) => a - b)
  const totalLatencyMs = Number(latenciesMs.reduce((s, x) => s + x, 0).toFixed(3))
  const meanLatencyMs = latenciesMs.length ? Number((totalLatencyMs / latenciesMs.length).toFixed(3)) : 0
  const medianLatencyMs = sortedLat.length ? sortedLat[Math.floor(sortedLat.length / 2)] : 0
  const pct = n => (totalExpected > 0 ? Number(((100 * n) / totalExpected).toFixed(2)) : 0)

  return {
    totalSentences: cases.length,
    totalExpectedFacts: totalExpected,
    totalProducedCandidates,
    extraCandidatesCount,
    sentencesWithExtraCandidates,
    precisionPct:
      totalProducedCandidates > 0
        ? Number(((100 * exactHits) / totalProducedCandidates).toFixed(2))
        : 0,
    sentenceExactHits,
    sentenceExactPct: cases.length > 0 ? Number(((100 * sentenceExactHits) / cases.length).toFixed(2)) : 0,
    counts: {
      owner: ownerHits,
      aliases: aliasHits,
      field: fieldHits,
      value: valueHits,
      unit: unitHits,
      exact: exactHits,
      spuriousExtra: extraCandidatesCount
    },
    percents: {
      ownerPct: pct(ownerHits),
      aliasPct: pct(aliasHits),
      fieldPct: pct(fieldHits),
      valuePct: pct(valueHits),
      unitPct: pct(unitHits),
      overallExactPct: pct(exactHits)
    },
    latency: {
      totalMs: totalLatencyMs,
      meanMs: meanLatencyMs,
      medianMs: medianLatencyMs
    },
    failures,
    extraCandidateRows
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2)
  const inputPath = args.find(a => !a.startsWith('--'))
  if (!inputPath) {
    console.error('Usage: node scripts/check-fact-reading.mjs <cases.jsonl> [--out <report.json>]')
    process.exit(1)
  }
  const outIdx = args.indexOf('--out')
  const outPath = outIdx >= 0 ? args[outIdx + 1] : null

  const rows = readFileSync(resolve(inputPath), 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))

  const report = await scoreFactReadingCases(rows)
  if (outPath) {
    writeFileSync(resolve(outPath), JSON.stringify(report, null, 2) + '\n')
  }
  console.log(JSON.stringify(report, null, 2))
}
