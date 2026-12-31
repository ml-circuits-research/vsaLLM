// Offline description of a batch, never an inference input or a pass/fail score.
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {pathToFileURL} from 'node:url'
import {gunzipSync} from 'node:zlib'
import {wordsOf} from '../../src/vendor/nlu/reader-input.mjs'
import {numberOf} from '../../src/vendor/nlu/words.mjs'

const bump = (map, key) => map.set(key, (map.get(key) ?? 0) + 1)
const ratio = (n, total) => total ? n / total : null
const intern = (map, key) => {
  if (!map.has(key)) map.set(key, map.size + 1)
  return map.get(key)
}

function distribution(values) {
  const sorted = Array.from(values).sort((a, b) => a - b)
  const n = sorted.length
  if (!n) return null
  return {
    min: sorted[0], median: (sorted[Math.floor((n - 1) / 2)] + sorted[Math.floor(n / 2)]) / 2,
    mean: sorted.reduce((a, b) => a + b, 0) / n, max: sorted[n - 1]
  }
}

function concentration(counts) {
  let total = 0, largest = 0, repeatedRows = 0
  for (const n of counts.values()) {
    total += n
    largest = Math.max(largest, n)
    if (n > 1) repeatedRows += n
  }
  return {rows: total, distinct: counts.size, extraCopies: total - counts.size,
    repeatedRows, largest, largestShare: ratio(largest, total)}
}

// Count document frequency once per row. A repeated clause inside a single
// example cannot make a phrase look common across different examples.
function wording() {
  const prompts = new Map(), grams = new Map()
  let windows = 0
  return {
    add(turns) {
      const key = JSON.stringify(turns)
      bump(prompts, key)
      const seen = new Set()
      for (const tokens of turns) {
        for (let i = 0; i + 5 <= tokens.length; i++) {
          windows++
          seen.add(tokens.slice(i, i + 5).join(','))
        }
      }
      for (const g of seen) bump(grams, g)
      return key
    },
    summary() {
      let shared = 0, maxRows = 0
      for (const count of grams.values()) {
        if (count > 1) shared++
        maxRows = Math.max(maxRows, count)
      }
      return {...concentration(prompts), fiveGrams: {windows, distinct: grams.size, shared, maxRows}}
    }
  }
}

function structures() {
  const counts = new Map(), wordings = new Map()
  return {
    add(shape, wordingId) {
      const key = JSON.stringify(shape)
      bump(counts, key)
      if (!wordings.has(key)) wordings.set(key, new Set())
      wordings.get(key).add(wordingId)
    },
    summary() {
      return {...concentration(counts),
        maskedFormsPerStructure: distribution(Array.from(wordings.values(), forms => forms.size))}
    }
  }
}

function numericValue(token) {
  // Signed and decimal literals already arrive as single soplang-nlu tokens.
  const literal = Number(token)
  if (Number.isFinite(literal)) return literal
  if (Object.hasOwn(Object.prototype, token)) return undefined
  return numberOf(token)?.value
}

function expressionInfo(expression, numbers) {
  let unmatched = false, ambiguous = false, depth = 0, operations = 0
  const leaves = new Map()
  const bindings = []
  function visit(node, level) {
    if (Number.isFinite(node)) {
      const positions = numbers.get(node)
      if (!positions) unmatched = true
      if (positions?.length > 1) ambiguous = true
      bindings.push([intern(leaves, node), positions ?? []])
      return null
    }
    if (!Array.isArray(node) || node.length !== 3 || !['+', '-', '*', '/'].includes(node[0])) {
      throw new Error('Expected a finite number or a binary arithmetic prefix expression')
    }
    depth = Math.max(depth, level)
    operations++
    return [node[0], visit(node[1], level + 1), visit(node[2], level + 1)]
  }
  const shape = visit(expression, 1)
  return {shape, bindings, depth, operations, unmatched, ambiguous, reused: bindings.length > leaves.size}
}

// Preserve predicate types and ordered roles. Replace participants and property
// names by local references in first-use order, including the conclusion.
function factInfo(row) {
  const entities = new Map(), properties = new Map()
  let mentions = 0
  const ref = value => {
    if (value == null || value === 'arg.none') return null
    mentions++
    return intern(entities, value)
  }
  const fact = f => [f.rel, ref(f.subject), ref(f.object),
    f.prop == null || f.prop === 'arg.none' ? null : intern(properties, f.prop),
    f.polarity ?? null, f.weight ?? null]
  const premises = row.premises.map(fact)
  const reused = mentions > entities.size
  const conclusion = row.conclusion ? fact(row.conclusion) : null
  return {shape: [premises, conclusion], reused}
}

// No thresholds. The only strings in the report beyond metric names are the
// four permitted arithmetic operations. A source parent may have many wordings.
export function diversity(rows) {
  const tokens = new Map(), parents = new Map(), splits = new Map()
  const exact = wording(), masked = wording(), lengths = [], turnCounts = []
  const arithmetic = structures(), bindings = structures(), facts = structures()
  const operators = new Map(), depths = [], opCounts = [], premiseCounts = []
  let unmatched = 0, ambiguous = 0, reusedNumbers = 0, reusedEntities = 0, missingParents = 0
  for (const row of rows) {
    const turns = row.turns?.map(t => t.say) ?? [row.say]
    if (!turns.length || turns.some(t => typeof t !== 'string' || !t.trim())) {
      throw new Error('Missing wording for diversity analysis')
    }
    if (row.sourceDataset && row.sourceItemId != null && row.sourceItemId !== '') {
      const parent = JSON.stringify([row.sourceDataset, String(row.sourceItemId)])
      bump(parents, parent)
      if (row.split != null) {
        if (!splits.has(parent)) splits.set(parent, new Set())
        splits.get(parent).add(row.split)
      }
    } else missingParents++
    const numbers = new Map(), maskedTurns = []
    let numericPosition = 0, length = 0
    const rawTurns = turns.map(turn => {
      const raw = [], abstract = []
      for (const {text} of wordsOf(turn.normalize('NFKC').toLowerCase())) {
        const id = intern(tokens, text)
        const value = numericValue(text)
        raw.push(id)
        abstract.push(value == null ? id : 0)
        if (value != null) {
          if (!numbers.has(value)) numbers.set(value, [])
          numbers.get(value).push(++numericPosition)
        }
      }
      length += raw.length
      maskedTurns.push(abstract)
      return raw
    })
    lengths.push(length)
    turnCounts.push(turns.length)
    exact.add(rawTurns)
    const form = masked.add(maskedTurns)
    if (row.expression != null) {
      const info = expressionInfo(row.expression, numbers)
      arithmetic.add(info.shape, form)
      bindings.add([info.shape, info.bindings], form)
      if (info.shape) bump(operators, info.shape[0])
      depths.push(info.depth)
      opCounts.push(info.operations)
      if (info.unmatched) unmatched++
      if (info.ambiguous) ambiguous++
      if (info.reused) reusedNumbers++
    }
    if (row.premises != null) {
      const info = factInfo(row)
      facts.add(info.shape, form)
      premiseCounts.push(row.premises.length)
      if (info.reused) reusedEntities++
    }
  }
  return {
    rows: lengths.length,
    parents: {...concentration(parents), missingRows: missingParents,
      inMultipleSplits: Array.from(splits.values()).filter(x => x.size > 1).length},
    prompts: {normalized: exact.summary(), numberMasked: masked.summary(),
      tokensPerRow: distribution(lengths), turnsPerRow: distribution(turnCounts)},
    expressions: {...arithmetic.summary(), rootOperations: Object.fromEntries([...operators].sort()),
      rootMajorityShare: concentration(operators).largestShare, depth: distribution(depths),
      operations: distribution(opCounts), nestedRows: depths.filter(n => n > 1).length,
      withOperandPositions: bindings.summary(), repeatedValueRows: reusedNumbers,
      unmatchedValueRows: unmatched, ambiguousPositionRows: ambiguous},
    facts: {...facts.summary(), premisesPerRow: distribution(premiseCounts), reusedEntityRows: reusedEntities}
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  if (process.argv.length !== 3) throw new Error('Usage: node training/circuit-diversity.mjs FILE.jsonl[.gz]')
  const path = process.argv[2]
  const data = readFileSync(path)
  const text = (path.endsWith('.gz') ? gunzipSync(data) : data).toString('utf8')
  function* records() {
    for (const line of text.split('\n')) {
      if (!line.trim()) continue
      try { yield JSON.parse(line) }
      catch { throw new Error('Invalid JSON Lines input') }
    }
  }
  console.log(JSON.stringify(diversity(records())))
}
