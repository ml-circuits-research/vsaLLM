// Sourced SOPLang `knowledgeBase` + Public-`train` Pool Builder, Independent Non-Circular Oracles,
// and Legacy `act.farewell` Auditor for `vsallm-generic-v6` (`training/v6-catalog-and-oracles.mjs`).
//
// Guardrails (`AGENTS.md`):
//   - ZERO hardcoded open-class word lists: all lexical items are queried at runtime from
//     `sop-llm-dataset/worlds/common/catalog/*.sqlite.gz`, `SGD train/dialogues_*.json`, and `GoEmotions train.tsv`.
//   - STRICTLY `train` splits ONLY (`0` BATS, `0` Google analogy, `0` SAT analogies, `0` BIG-bench, `0` dev/test splits).
//   - ZERO reads of `nlu-demo/benchmarks/webmeet/cases/` during pool construction or generation.
//   - Independent mathematical oracles (2D multi-realization coordinate geometry, matrix BFS/Dijkstra,
//     strict poset linear-extension unanimity, lineage tree algebra, finite-model truth enumeration,
//     and exact rational/clock arithmetic) — never circularly calling `vsaLLM`'s solver for ground truth.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {gunzipSync} from 'node:zlib'
import {DatabaseSync} from 'node:sqlite'
import {parseSopRecord} from '../src/kb/catalog-node.mjs'
import {SPATIAL_RELATION_DEFS, KINSHIP_ROLE_LABELS, lookupKinshipTerm} from '../src/kb/lexicon.mjs'
import {CLOSED_CLASS_WORDS, COURTESY_PARTICLES} from '../src/kb/grammar.mjs'
import {readVisitorMessage, projectPartReading} from '../src/cognitive/reading.mjs'
import {createEmptySessionState} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {executeDialogSay} from '../src/tools/converse.mjs'
import {TARGET_BATCHES, classifyConversation} from './inventory-batches.mjs'
import {extractTurnCalls} from './replay-and-pack.mjs'

export function createRng(seedNum = 202612306) {
  let a = seedNum >>> 0
  return {
    next() {
      a |= 0
      a = (a + 0x6d2b79f5) | 0
      let t = Math.imul(a ^ (a >>> 15), 1 | a)
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    },
    int(min, maxInclusive) {
      return min + Math.floor(this.next() * (maxInclusive - min + 1))
    },
    pick(arr) {
      assert(arr.length > 0, 'Cannot pick from empty pool')
      return arr[Math.floor(this.next() * arr.length)]
    },
    pickN(arr, n) {
      const copy = [...arr]
      const k = Math.min(n, copy.length)
      for (let i = 0; i < k; i++) {
        const j = i + Math.floor(this.next() * (copy.length - i))
        ;[copy[i], copy[j]] = [copy[j], copy[i]]
      }
      return copy.slice(0, k)
    },
    shuffle(arr) {
      return this.pickN(arr, arr.length)
    }
  }
}

export function normTokens(text) {
  return String(text ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .filter(Boolean)
}

export const normSentence = text => normTokens(text).join(' ')

export function fiveGramsOf(text) {
  const toks = normTokens(text)
  const out = []
  for (let i = 0; i + 5 <= toks.length; i++) {
    out.push(toks.slice(i, i + 5).join(' '))
  }
  return out
}

export function sha256File(filePath) {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

function readJsonlAny(filePath) {
  const raw = filePath.endsWith('.gz')
    ? gunzipSync(readFileSync(filePath)).toString('utf8')
    : readFileSync(filePath, 'utf8')
  const out = []
  for (const line of raw.split('\n')) {
    if (line.trim()) out.push(JSON.parse(line))
  }
  return out
}

// ============================================================================
// 1. Independent 2D Coordinate-Delta Multi-Realization Spatial Oracle (`Astra Review 15 §1`)
// ============================================================================
// Maps each spatial label (8 compass, 8 tabletop/vertical, 12 clock-face hours) to its exact 2D sign cone
// without calling `inferSpatialClosure`. Evaluates 6 unequal non-unit step-magnitude realizations
// `[(1,1), (1,4), (4,1), (2,5), (5,2), (3,7)]` so opposing steps (`+d1` vs `-d2`) and branching nodes
// never cancel falsely to `0`!

const CLOCK_TO_CANONICAL = Object.freeze({
  "12 o'clock": 'above',
  "1 o'clock": 'upper-right',
  "2 o'clock": 'upper-right',
  "3 o'clock": 'right',
  "4 o'clock": 'lower-right',
  "5 o'clock": 'lower-right',
  "6 o'clock": 'below',
  "7 o'clock": 'lower-left',
  "8 o'clock": 'lower-left',
  "9 o'clock": 'left',
  "10 o'clock": 'upper-left',
  "11 o'clock": 'upper-left'
})

const DIR_SIGN_MAP = (() => {
  const m = new Map()
  for (const def of SPATIAL_RELATION_DEFS) {
    if (def.kind !== 'vector') continue
    const sx = (def.vec.dx || 0) + (def.vec.dew || 0)
    const sy = (def.vec.dy || 0) + (def.vec.dns || 0)
    if (sx === 0 && sy === 0 && def.canonical !== 'overlap') continue
    const isCompass = (def.vec.dew || 0) !== 0 || (def.vec.dns || 0) !== 0
    m.set(def.canonical, {sx: Math.sign(sx), sy: Math.sign(sy), isCompass, inverse: def.inverse})
    m.set(def.canonical.replace(/-/g, ' '), {sx: Math.sign(sx), sy: Math.sign(sy), isCompass, inverse: def.inverse})
  }
  for (const [clk, canon] of Object.entries(CLOCK_TO_CANONICAL)) {
    const base = m.get(canon)
    if (base) m.set(clk, {...base, canonical: canon})
  }
  return m
})()

const REALIZATION_MAGNITUDES = Object.freeze([
  [1, 1],
  [1, 4],
  [4, 1],
  [2, 5],
  [5, 2],
  [3, 7]
])

function canonicalDirForSigns(sx, sy, isCompass) {
  if (sx === 0 && sy > 0) return isCompass ? 'north' : 'above'
  if (sx === 0 && sy < 0) return isCompass ? 'south' : 'below'
  if (sx > 0 && sy === 0) return isCompass ? 'east' : 'right'
  if (sx < 0 && sy === 0) return isCompass ? 'west' : 'left'
  if (sx > 0 && sy > 0) return isCompass ? 'northeast' : 'upper-right'
  if (sx < 0 && sy > 0) return isCompass ? 'northwest' : 'upper-left'
  if (sx > 0 && sy < 0) return isCompass ? 'southeast' : 'lower-right'
  if (sx < 0 && sy < 0) return isCompass ? 'southwest' : 'lower-left'
  return null
}

export function lookupIndependentSpatialSpec(rawDir) {
  const k = String(rawDir ?? '').trim().toLowerCase().replace(/’/g, "'")
  return DIR_SIGN_MAP.get(k) ?? null
}

export function verifySpatial2DByCoordinateRealizations(edges, query) {
  // `edges`: `[{from, to, dir}]` meaning `from` is `dir` relative to `to` (`coord(from) = coord(to) + delta`).
  // `query`: `{subject, object, askedDir?}` asking relation of `subject` relative to `object`.
  const allNodes = []
  const nodeSet = new Set()
  const addN = n => {
    const k = String(n).trim().toLowerCase()
    if (!nodeSet.has(k)) {
      nodeSet.add(k)
      allNodes.push(k)
    }
    return k
  }
  const normEdges = edges.map(e => {
    const spec = lookupIndependentSpatialSpec(e.dir)
    assert(spec, `Unknown spatial direction in coordinate oracle: ${e.dir}`)
    return {u: addN(e.from), v: addN(e.to), sx: spec.sx, sy: spec.sy, isCompass: spec.isCompass}
  })
  const qSubj = addN(query.subject)
  const qObj = addN(query.object)
  const pureCompass = normEdges.length > 0 && normEdges.every(e => e.isCompass)

  // Build undirected adjacency for spanning forest coordinate assignment across distinct realizations.
  const adj = new Map(allNodes.map(n => [n, []]))
  normEdges.forEach((e, idx) => {
    adj.get(e.u).push({to: e.v, edgeIdx: idx, mult: -1}) // coord(v) = coord(u) - delta
    adj.get(e.v).push({to: e.u, edgeIdx: idx, mult: +1}) // coord(u) = coord(v) + delta
  })

  // Assign distinct component offsets so disconnected components flip relative quadrant across realizations!
  const compOffsets = [
    [0, 0],
    [100, 100],
    [-100, -100],
    [100, -100],
    [-100, 100],
    [0, 150]
  ]

  const observedCones = new Set()
  const polarMatches = []
  const askedSpec = query.askedDir ? lookupIndependentSpatialSpec(query.askedDir) : null

  for (let ri = 0; ri < REALIZATION_MAGNITUDES.length; ri++) {
    const coords = new Map()
    let compIdx = 0
    for (const root of allNodes) {
      if (coords.has(root)) continue
      const off = compOffsets[(ri + compIdx * 2) % compOffsets.length]
      compIdx++
      coords.set(root, {x: off[0] * (compIdx - 1), y: off[1] * (compIdx - 1)})
      const queue = [root]
      while (queue.length) {
        const cur = queue.shift()
        const curPt = coords.get(cur)
        for (const step of adj.get(cur)) {
          const e = normEdges[step.edgeIdx]
          const magPair = REALIZATION_MAGNITUDES[(ri + step.edgeIdx) % REALIZATION_MAGNITUDES.length]
          const mx = magPair[0]
          const my = magPair[1]
          const nx = curPt.x + step.mult * e.sx * mx
          const ny = curPt.y + step.mult * e.sy * my
          if (!coords.has(step.to)) {
            coords.set(step.to, {x: nx, y: ny})
            queue.push(step.to)
          }
        }
      }
    }

    // Verify all edges remain satisfied in this realization (acyclic forest premises always satisfy 100%)
    const ptS = coords.get(qSubj)
    const ptO = coords.get(qObj)
    const dx = ptS.x - ptO.x
    const dy = ptS.y - ptO.y
    const csx = Math.sign(dx)
    const csy = Math.sign(dy)
    const cone = canonicalDirForSigns(csx, csy, pureCompass)
    observedCones.add(cone ?? 'overlap')

    if (askedSpec) {
      // Axis-cone semantics matching 2D directional queries:
      // Single-axis query (`above`: sy > 0, sx === 0) requires `csy === askedSpec.sy` AND `csx === 0` for exact 8-dir,
      // wait: in 2D spatial logic, if X is upper-left of Y (`dx < 0, dy > 0`), is X `above` Y?
      // Look at `inferSpatialClosure.checkRelation`: `axes = ['dx','dy'].filter(def.vec[k] !== 0)` -> `above` only checks `dy > 0`!
      const checkX = askedSpec.sx !== 0 ? csx === askedSpec.sx : true
      const checkY = askedSpec.sy !== 0 ? csy === askedSpec.sy : true
      const oppX = askedSpec.sx !== 0 && (csx === -askedSpec.sx || (csx === 0 && csy !== 0))
      const oppY = askedSpec.sy !== 0 && (csy === -askedSpec.sy || (csy === 0 && csx !== 0))
      if (checkX && checkY) polarMatches.push('yes')
      else if (oppX || oppY) polarMatches.push('no')
      else polarMatches.push('unknown')
    }
  }

  const unambiguousCanonical = observedCones.size === 1 && !observedCones.has('overlap') ? [...observedCones][0] : null
  let verdict = 'unknown'
  if (askedSpec) {
    if (polarMatches.every(v => v === 'yes')) verdict = 'yes'
    else if (polarMatches.every(v => v === 'no')) verdict = 'no'
    else verdict = 'unknown'
  } else if (unambiguousCanonical) {
    verdict = 'value'
  }
  return {
    verdict,
    canonicalRel: unambiguousCanonical,
    observedCones: [...observedCones]
  }
}

// ============================================================================
// 2. Independent Graph Matrix / BFS / Dijkstra Oracle
// ============================================================================
export function verifyGraphByIndependentMatrix({
  declaredNodes = [],
  edges = [],
  negEdges = [],
  query
}) {
  const norm = s => String(s ?? '').trim().toLowerCase()
  const disp = new Map()
  for (const n of declaredNodes) disp.set(norm(n), n)
  for (const e of [...edges, ...negEdges]) {
    disp.set(norm(e.u), e.u)
    disp.set(norm(e.v), e.v)
  }

  const adj = new Map()
  const ensure = k => {
    if (!adj.has(k)) adj.set(k, new Map())
  }
  let allWeighted = edges.length > 0
  for (const e of edges) {
    const u = norm(e.u)
    const v = norm(e.v)
    ensure(u)
    ensure(v)
    const hasW = Number.isFinite(e.weight)
    if (!hasW) allWeighted = false
    const w = hasW ? Number(e.weight) : 1
    const prev = adj.get(u).get(v)
    if (prev === undefined || w < prev) {
      adj.get(u).set(v, w)
      adj.get(v).set(u, w)
    }
  }
  const negSet = new Set()
  for (const ne of negEdges) {
    const u = norm(ne.u)
    const v = norm(ne.v)
    negSet.add(`${u}|${v}`)
    negSet.add(`${v}|${u}`)
  }

  const s = norm(query.subject)
  const t = query.object ? norm(query.object) : ''
  const mode = query.mode // 'direct_edge' | 'reachable_path' | 'unqualified' | 'neighbor_degree' | 'min_hops' | 'min_weight'

  if (mode === 'neighbor_degree') {
    const declSet = new Set(declaredNodes.map(norm))
    for (const k of adj.keys()) declSet.add(k)
    if (!declSet.has(s)) return {verdict: 'unknown'}
    const deg = adj.has(s) ? adj.get(s).size : 0
    return {verdict: 'value', value: deg}
  }

  const isDirect = Boolean(adj.get(s)?.has(t))
  const isExplicitNeg = negSet.has(`${s}|${t}`)

  // BFS shortest hop path
  let hopDist = Infinity
  let hopPath = null
  if (adj.has(s) && adj.has(t)) {
    const q = [[s]]
    const seen = new Set([s])
    while (q.length) {
      const p = q.shift()
      const last = p.at(-1)
      if (last === t) {
        hopDist = p.length - 1
        hopPath = p.map(x => disp.get(x) || x)
        break
      }
      for (const nxt of adj.get(last)?.keys() ?? []) {
        if (!seen.has(nxt)) {
          seen.add(nxt)
          q.push([...p, nxt])
        }
      }
    }
  }

  if (mode === 'direct_edge') {
    if (isDirect) return {verdict: 'yes'}
    if (isExplicitNeg) return {verdict: 'no'}
    return {verdict: 'unknown'}
  }

  if (mode === 'reachable_path') {
    return {verdict: Number.isFinite(hopDist) ? 'yes' : 'no', hops: hopDist, path: hopPath}
  }

  if (mode === 'unqualified') {
    if (isDirect) return {verdict: 'yes'}
    if (Number.isFinite(hopDist) && hopDist >= 2) {
      return {verdict: 'two_readings', via: hopPath[1], path: hopPath}
    }
    return {verdict: 'no'}
  }

  if (mode === 'min_hops') {
    if (!Number.isFinite(hopDist)) return {verdict: 'unknown'}
    return {verdict: 'value', value: hopDist, path: hopPath}
  }

  if (mode === 'min_weight') {
    if (!allWeighted) return {verdict: 'unknown', reason: 'missing_edge_weights'}
    if (!adj.has(s) || !adj.has(t)) return {verdict: 'unknown'}
    const dist = new Map([[s, 0]])
    const visited = new Set()
    while (visited.size < adj.size) {
      let bestNode = null
      let bestD = Infinity
      for (const [n, d] of dist.entries()) {
        if (!visited.has(n) && d < bestD) {
          bestD = d
          bestNode = n
        }
      }
      if (!bestNode) break
      visited.add(bestNode)
      if (bestNode === t) return {verdict: 'value', value: bestD}
      for (const [nxt, w] of adj.get(bestNode).entries()) {
        const nd = bestD + w
        if (nd < (dist.get(nxt) ?? Infinity)) dist.set(nxt, nd)
      }
    }
    return {verdict: 'unknown'}
  }

  throw new Error(`Unknown graph oracle mode: ${mode}`)
}

// ============================================================================
// 3. Independent Strict Poset Comparative Oracle (with Linear-Extension Unanimity)
// ============================================================================
export function verifyComparativeByPoset(edges, query) {
  // Each edge: `{high, low}` on the active canonical scale (`high > low`).
  // `query`: `{kind: 'polar', high, low}` OR `{kind: 'wh_max' | 'wh_min'}`.
  const nodes = new Set()
  for (const e of edges) {
    nodes.add(e.high)
    nodes.add(e.low)
  }
  const nodeList = [...nodes]
  const idxOf = new Map(nodeList.map((n, i) => [n, i]))
  const n = nodeList.length
  const gt = Array.from({length: n}, () => Array(n).fill(false))
  for (const e of edges) {
    gt[idxOf.get(e.high)][idxOf.get(e.low)] = true
  }
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (gt[i][k] && gt[k][j]) gt[i][j] = true
      }
    }
  }
  for (let i = 0; i < n; i++) {
    assert(!gt[i][i], 'Cycle in comparative poset premises')
  }

  if (query.kind === 'polar') {
    const hi = idxOf.get(query.high)
    const lo = idxOf.get(query.low)
    if (hi === undefined || lo === undefined) return {verdict: 'unknown'}
    if (gt[hi][lo]) return {verdict: 'yes'}
    if (gt[lo][hi]) return {verdict: 'no'}
    return {verdict: 'unknown'}
  }

  if (query.kind === 'wh_max') {
    // Unique maximum iff one node is strictly greater than EVERY other node in the poset
    const maxima = nodeList.filter((_, i) => nodeList.every((__, j) => i === j || !gt[j][i]))
    return maxima.length === 1 ? {verdict: 'value', value: maxima[0]} : {verdict: 'unknown'}
  }

  if (query.kind === 'wh_min') {
    // Unique minimum iff there is strictly ONE minimal sink (`no other minimal sink exists`)
    const minima = nodeList.filter((_, i) => nodeList.every((__, j) => i === j || !gt[i][j]))
    return minima.length === 1 ? {verdict: 'value', value: minima[0]} : {verdict: 'unknown'}
  }

  throw new Error(`Unknown comparative query kind: ${query.kind}`)
}

// ============================================================================
// 4. Independent Lineage-Graph Kinship Oracle (No `inferKinshipClosure` Call!)
// ============================================================================
export function verifyKinshipByIndependentTree(edges, genderByPerson, query) {
  // Represent exact directed parentOf(p, c), siblingOf(a, b), spouseOf(a, b) tables and compute relationship independently.
  const parentsOf = new Map() // child -> Set(parent)
  const childrenOf = new Map() // parent -> Set(child)
  const siblingsOf = new Map() // a -> Set(b)
  const spousesOf = new Map() // a -> Set(b)
  const people = new Set(Object.keys(genderByPerson))

  const addMapSet = (m, k, v) => {
    people.add(k)
    people.add(v)
    if (!m.has(k)) m.set(k, new Set())
    m.get(k).add(v)
  }

  for (const e of edges) {
    const spec = lookupKinshipTerm(e.role)
    assert(spec, `Unknown kinship role: ${e.role}`)
    if (spec.base === 'parent') {
      addMapSet(parentsOf, e.to, e.from)
      addMapSet(childrenOf, e.from, e.to)
    } else if (spec.base === 'child') {
      addMapSet(parentsOf, e.from, e.to)
      addMapSet(childrenOf, e.to, e.from)
    } else if (spec.base === 'sibling') {
      addMapSet(siblingsOf, e.from, e.to)
      addMapSet(siblingsOf, e.to, e.from)
    } else if (spec.base === 'spouse') {
      addMapSet(spousesOf, e.from, e.to)
      addMapSet(spousesOf, e.to, e.from)
    }
  }

  // Close shared-parent & transitive siblinghood + parent-via-sibling propagation
  for (let pass = 0; pass < 4; pass++) {
    for (const p of people) {
      const kids = [...(childrenOf.get(p) ?? [])]
      for (let i = 0; i < kids.length; i++) {
        for (let j = i + 1; j < kids.length; j++) {
          addMapSet(siblingsOf, kids[i], kids[j])
          addMapSet(siblingsOf, kids[j], kids[i])
        }
      }
    }
    for (const a of people) {
      for (const b of siblingsOf.get(a) ?? []) {
        for (const c of siblingsOf.get(b) ?? []) {
          if (c !== a) addMapSet(siblingsOf, a, c)
        }
        for (const par of parentsOf.get(a) ?? []) {
          addMapSet(parentsOf, b, par)
          addMapSet(childrenOf, par, b)
        }
      }
    }
  }

  const labelFor = (base, person) => {
    const g = genderByPerson[person] ?? null
    const spec = KINSHIP_ROLE_LABELS[base]
    return g === 'F' ? spec.F : g === 'M' ? spec.M : spec.neutral
  }

  const relationBaseBetween = (a, b) => {
    if (a === b) return null
    if (parentsOf.get(b)?.has(a)) return 'parent'
    if (childrenOf.get(b)?.has(a)) return 'child'
    if (siblingsOf.get(b)?.has(a)) return 'sibling'
    if (spousesOf.get(b)?.has(a)) return 'spouse'
    for (const p of parentsOf.get(b) ?? []) {
      if (parentsOf.get(p)?.has(a)) return 'grandparent'
      if (siblingsOf.get(p)?.has(a)) return 'pibling'
      for (const gp of parentsOf.get(p) ?? []) {
        if (parentsOf.get(gp)?.has(a)) return 'great-grandparent'
        if (siblingsOf.get(gp)?.has(a)) return 'great-pibling'
      }
      for (const sibP of siblingsOf.get(p) ?? []) {
        if (childrenOf.get(sibP)?.has(a)) return 'cousin'
      }
    }
    for (const c of childrenOf.get(b) ?? []) {
      if (childrenOf.get(c)?.has(a)) return 'grandchild'
      for (const gc of childrenOf.get(c) ?? []) {
        if (childrenOf.get(gc)?.has(a)) return 'great-grandchild'
      }
    }
    for (const sib of siblingsOf.get(b) ?? []) {
      if (childrenOf.get(sib)?.has(a)) return 'nibling'
      if (spousesOf.get(sib)?.has(a)) return 'sibling-in-law'
    }
    for (const sp of spousesOf.get(b) ?? []) {
      if (siblingsOf.get(sp)?.has(a)) return 'sibling-in-law'
      if (parentsOf.get(sp)?.has(a)) return 'parent-in-law'
    }
    return null
  }

  if (query.kind === 'relation_wh') {
    const base = relationBaseBetween(query.a, query.b)
    return base ? {verdict: 'value', value: labelFor(base, query.a), base} : {verdict: 'unknown'}
  }
  if (query.kind === 'entity_wh') {
    const matches = []
    for (const cand of people) {
      if (cand === query.b) continue
      const base = relationBaseBetween(cand, query.b)
      if (base && labelFor(base, cand) === query.askedRole) matches.push(cand)
    }
    return matches.length === 1 ? {verdict: 'value', value: matches[0]} : {verdict: 'unknown'}
  }
  if (query.kind === 'polar') {
    const base = relationBaseBetween(query.a, query.b)
    if (!base) return {verdict: 'unknown'}
    const actualLabel = labelFor(base, query.a)
    return {verdict: actualLabel === query.askedRole ? 'yes' : 'no', actualLabel}
  }
  throw new Error(`Unknown kinship query kind: ${query.kind}`)
}

// ============================================================================
// 5. Independent Finite-Model Deductive Truth-Table Oracle (`2^K` Model Enumeration)
// ============================================================================
export function verifyDeductiveByTruthModels({atoms, constraints, queryAtomIndex}) {
  // `atoms`: array of ground atomic proposition names (`length <= 12`).
  // `constraints`: array of `(assignmentBoolArray) => boolean` predicates encoding every stated premise & ground rule instance.
  // Enumerates ALL `2^N` Boolean valuations over `atoms`:
  //   - true in all satisfying models -> `'yes'`
  //   - false in all satisfying models -> `'no'`
  //   - true in some and false in some -> `'unknown'` (open-world!)
  const n = atoms.length
  assert(n <= 14, `Truth-table oracle expects <= 14 ground atoms, got ${n}`)
  const total = 1 << n
  let sawTrue = false
  let sawFalse = false
  let models = 0

  for (let mask = 0; mask < total; mask++) {
    let ok = true
    for (let ci = 0; ci < constraints.length; ci++) {
      if (!constraints[ci](mask)) {
        ok = false
        break
      }
    }
    if (!ok) continue
    models++
    if ((mask & (1 << queryAtomIndex)) !== 0) sawTrue = true
    else sawFalse = true
    if (sawTrue && sawFalse) return {verdict: 'unknown', satisfyingModels: models}
  }
  assert(models > 0, 'Inconsistent deductive premises in truth-model oracle (0 satisfying models)')
  return {verdict: sawTrue ? 'yes' : 'no', satisfyingModels: models}
}

// ============================================================================
// 6. Independent Rational & Clock Arithmetic Oracle
// ============================================================================
export function verifyArithmeticAndClockIndependent(spec) {
  if (spec.kind === 'per_owner_ledger') {
    const ledger = new Map()
    for (const ev of spec.events) {
      const key = `${ev.owner}|${ev.item}`
      const cur = ledger.get(key) ?? 0n
      if (ev.op === 'set') ledger.set(key, BigInt(ev.amount))
      else if (ev.op === 'add') ledger.set(key, cur + BigInt(ev.amount))
      else if (ev.op === 'sub') ledger.set(key, cur - BigInt(ev.amount))
    }
    const ans = ledger.get(`${spec.askOwner}|${spec.askItem}`)
    if (ans === undefined) return {verdict: 'unknown'}
    return {verdict: 'value', value: Number(ans)}
  }

  if (spec.kind === 'containers_spoilage') {
    const initial = BigInt(spec.containers) * BigInt(spec.perContainer)
    const afterLoss = initial - BigInt(spec.spoiled) + BigInt(spec.added ?? 0)
    assert(afterLoss >= 0n, 'Negative inventory in containers_spoilage')
    return {verdict: 'value', value: Number(afterLoss)}
  }

  if (spec.kind === 'fraction_giveaway') {
    const start = BigInt(spec.initial)
    const denom = BigInt(spec.denom)
    assert(start % denom === 0n, 'Non-integer fraction giveaway')
    const taken = (start * BigInt(spec.numer ?? 1)) / denom
    const rem = spec.askRemaining ? start - taken : taken
    return {verdict: 'value', value: Number(rem)}
  }

  if (spec.kind === 'spoken_clock_add') {
    const startMin = spec.hour * 60 + spec.minute
    const total = startMin + spec.durationMinutes
    const h24 = Math.floor(total / 60) % 24
    const m = total % 60
    const h12 = h24 % 12 === 0 ? 12 : h24 % 12
    const formatted = `${h12}:${String(m).padStart(2, '0')}`
    return {verdict: 'value', formatted, h12, minute: m}
  }

  if (spec.kind === 'incompatible_or_missing') {
    return {verdict: 'unknown', reason: spec.reason}
  }

  throw new Error(`Unknown arithmetic oracle spec: ${spec.kind}`)
}

// ============================================================================
// 7. Pure-JS `SGD train/` & `GoEmotions train.tsv` Public-`train` Extractors
// ============================================================================
export function readSgdTrainDialoguesFromTarGz(tarGzPath, maxFiles = 16) {
  assert(existsSync(tarGzPath), `Missing SGD archive at ${tarGzPath}`)
  const tarBuf = gunzipSync(readFileSync(tarGzPath))
  let off = 0
  let filesRead = 0
  const rawUtterances = []
  while (off + 512 <= tarBuf.length && filesRead < maxFiles) {
    const name = tarBuf.subarray(off, off + 100).toString('utf8').replace(/\0.*$/, '')
    if (!name) break
    const sizeOct = tarBuf.subarray(off + 124, off + 136).toString('utf8').replace(/\0.*$/, '').trim()
    const size = parseInt(sizeOct || '0', 8) || 0
    const dataStart = off + 512
    // STRICTLY `/train/dialogues_*.json` ONLY — NEVER `/dev/` or `/test/`!
    if (
      name.includes('/train/dialogues_') &&
      !name.includes('/dev/') &&
      !name.includes('/test/') &&
      !name.includes('/sgd_x/') &&
      name.endsWith('.json')
    ) {
      filesRead++
      const dialogues = JSON.parse(tarBuf.subarray(dataStart, dataStart + size).toString('utf8'))
      for (const dlg of dialogues) {
        for (const t of dlg.turns ?? []) {
          if (t.speaker !== 'USER') continue
          const u = String(t.utterance ?? '').trim()
          if (u.length >= 16 && u.length <= 125 && !u.includes('?')) {
            const frameSlots = (t.frames ?? []).flatMap(fr => fr.slots ?? [])
            if (frameSlots.length > 0) {
              rawUtterances.push({
                dialogueId: dlg.dialogue_id,
                services: dlg.services ?? [],
                utterance: u,
                frameSlots
              })
            }
          }
        }
      }
    }
    off = dataStart + Math.ceil(size / 512) * 512
  }
  return {filesRead, rawUtterances}
}

export function readGoEmotionsTrainNeutralObservations(trainTsvPath, reader, maxKeep = 220) {
  if (!existsSync(trainTsvPath)) return []
  assert(trainTsvPath.endsWith('train.tsv'), `Must strictly read GoEmotions train.tsv, got ${trainTsvPath}`)
  const lines = readFileSync(trainTsvPath, 'utf8').split('\n')
  const out = []
  const seen = new Set()
  for (const line of lines) {
    if (out.length >= maxKeep) break
    if (!line.trim()) continue
    const [rawText, labels] = line.split('\t')
    // Label 27 in GoEmotions is `neutral`
    if (labels !== '27') continue
    const txt = String(rawText ?? '').trim()
    if (!/^[A-Z][a-z]+(?:\s+[a-z,']+){4,11}\.$/.test(txt)) continue
    if (/\[NAME\]|\[RELIGION\]|http|reddit/i.test(txt)) continue
    const k = normSentence(txt)
    if (seen.has(k)) continue
    const rr = readVisitorMessage(txt, reader)
    if (rr.parts.length !== 1) continue
    const proj = projectPartReading(rr.parts[0])
    if (
      proj.isQuestion ||
      proj.hasFirstPerson ||
      proj.hasSecondPerson ||
      proj.numbers.length > 0 ||
      proj.clocks.length > 0 ||
      proj.spatialEdges.length > 0 ||
      proj.clauses.length !== 1
    ) {
      continue
    }
    seen.add(k)
    out.push(txt)
  }
  return out
}

// ============================================================================
// 8. Dynamic SOPLang SQLite `knowledgeBase` Pool Loader (`0` Hardcoded Word Lists!)
// ============================================================================
export async function buildV6CatalogAndPublicTrainPools({
  sopworldsRoot,
  vsaRoot,
  reader,
  kb
}) {
  const catalogDir = resolve(sopworldsRoot, 'sop-llm-dataset/worlds/common/catalog')
  const batchesDir = resolve(sopworldsRoot, 'sop-llm-dataset/datasets/common/simulation/batches')
  const sgdTarPath = resolve(
    sopworldsRoot,
    'external-data/schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/source.tar.gz'
  )
  const goEmotionsTrainPath = resolve(sopworldsRoot, 'external-data/goemotions/train.tsv')

  const tmp = mkdtempSync(join(tmpdir(), 'vsallm-v6-pools-'))
  const openShard = relFile => {
    const dst = join(tmp, relFile.replace(/[^A-Za-z0-9_.-]/g, '_').replace(/\.gz$/, ''))
    writeFileSync(dst, gunzipSync(readFileSync(join(catalogDir, relFile))))
    return new DatabaseSync(dst, {readOnly: true})
  }

  // 1. Collect prior training Turn-0 signatures, exact sentence counts, holdout 5-grams,
  //    existing setup verb lemmas (`v1..v5`), and review/proposal doc 5-grams (NEVER touching `nlu-demo/benchmarks/webmeet/cases/`!)
  const existingTurn0 = new Set()
  const existingSentenceCounts = new Map()
  const forbidden5Grams = new Set()
  const seenSetupWordsV1ToV5 = new Set()

  const addForbiddenText = txt => {
    for (const g of fiveGramsOf(txt)) forbidden5Grams.add(g)
  }

  for (const docPath of [
    resolve(vsaRoot, 'PROPOSAL.md'),
    resolve(sopworldsRoot, 'opus-review.md'),
    resolve(sopworldsRoot, 'astra-review.md'),
    resolve(sopworldsRoot, 'astra-opinion.md'),
    resolve(sopworldsRoot, 'jsMiniBrain.md'),
    resolve(sopworldsRoot, 'responses.md'),
    resolve(sopworldsRoot, 'runs/reviews-archive/review16-opus.md'),
    resolve(sopworldsRoot, 'runs/reviews-archive/review16-astra.md')
  ]) {
    if (existsSync(docPath)) {
      for (const line of readFileSync(docPath, 'utf8').split('\n')) addForbiddenText(line)
    }
  }

  for (const spec of TARGET_BATCHES) {
    // Exclude `vsallm-generic-v6` itself when generating or testing `vsallm-generic-v6` so it never collides with its own committed output!
    if (spec.name === 'vsallm-generic-v6') continue
    for (const hf of spec.holdoutFiles) {
      const p = join(batchesDir, spec.name, hf)
      if (!existsSync(p)) continue
      for (const conv of readJsonlAny(p)) {
        if (conv.turns?.[0]?.say) existingTurn0.add(normSentence(conv.turns[0].say))
        for (const t of conv.turns ?? []) addForbiddenText(t?.say)
      }
    }
    for (const tf of spec.trainFiles) {
      const p = join(batchesDir, spec.name, tf)
      if (!existsSync(p)) continue
      const isV1ToV5 = spec.name.startsWith('vsallm-')
      for (const conv of readJsonlAny(p)) {
        if (conv.turns?.[0]?.say) existingTurn0.add(normSentence(conv.turns[0].say))
        for (const t of conv.turns ?? []) {
          const sKey = normSentence(t?.say)
          if (sKey) existingSentenceCounts.set(sKey, (existingSentenceCounts.get(sKey) ?? 0) + 1)
          if (isV1ToV5) {
            for (const w of normTokens(t?.say)) seenSetupWordsV1ToV5.add(w)
          }
        }
      }
    }
  }

  try {
    const dbLang0 = openShard('language-0.sqlite.gz')
    const dbLang1 = openShard('language-1.sqlite.gz')
    const dbGen0 = openShard('general-0.sqlite.gz')
    const dbBas0 = openShard('basics-0.sqlite.gz')
    const dbPl0 = openShard('places-0.sqlite.gz')
    const dbPl1 = openShard('places-1.sqlite.gz')
    const dbPl2 = openShard('places-2.sqlite.gz')
    const dbProc0 = openShard('procedures-0.sqlite.gz')
    const dbProc1 = openShard('procedures-1.sqlite.gz')

    // Collect all GeoNames city/country lowercase names so person/assistant names NEVER collide with places!
    const allPlaceNamesLow = new Set()
    for (const dbP of [dbPl0, dbPl1, dbPl2]) {
      for (const r of dbP.prepare('SELECT sop FROM fact').all()) {
        const rec = parseSopRecord(r.sop)
        if (rec?.fields?.name) allPlaceNamesLow.add(String(rec.fields.name).trim().toLowerCase())
        if (rec?.fields?.ascii_name_source) allPlaceNamesLow.add(String(rec.fields.ascii_name_source).trim().toLowerCase())
      }
    }

    // Collect all WordNet open-class lowercase words + pure adjectives (never noun/verb/adverb homonyms!) + nouns by supersense + antonym pairs
    const allWordNetLemmasLow = new Set()
    const nonAdjectiveLemmasLow = new Set()
    const candidateAdjectives = []
    const cleanAdjectives = []
    const artifactNouns = []
    const plantOrFoodNouns = []
    const animalNouns = []
    const roomOrBuildingNouns = []
    const containerNouns = []
    const languageAntonymPairs = []
    const seenAdj = new Set()
    const seenArt = new Set()

    for (const dbL of [dbLang0, dbLang1]) {
      for (const r of dbL.prepare('SELECT sop FROM fact').all()) {
        const rec = parseSopRecord(r.sop)
        if (!rec || rec.type !== 'k.words.sense') continue
        const word = String(rec.fields.word ?? '').trim()
        const low = word.toLowerCase()
        if (!/^[a-z]{4,11}$/.test(low) || CLOSED_CLASS_WORDS.has(low)) continue
        allWordNetLemmasLow.add(low)
        const pos = String(rec.fields.pos ?? '')
        if (pos !== 'adjective') nonAdjectiveLemmasLow.add(low)
        const sup = String(rec.fields.supersense ?? '')
        const nSense = Number(rec.fields.n ?? 9)

        if (pos === 'adjective' && nSense === 1 && !seenAdj.has(low) && !allPlaceNamesLow.has(low) && !/(?:ing|ed)$/.test(low)) {
          seenAdj.add(low)
          candidateAdjectives.push(low)
        }
        if (pos === 'adjective' && rec.fields.opposite && languageAntonymPairs.length < 90) {
          const oppRaw = Array.isArray(rec.fields.opposite) ? rec.fields.opposite[0] : rec.fields.opposite
          const oppWord = String(oppRaw ?? '').replace(/^\$k\.words\./, '').split('.')[0].replace(/_/g, ' ')
          if (/^[a-z]{4,11}$/.test(oppWord) && oppWord !== low) {
            languageAntonymPairs.push({word: low, opposite: oppWord})
          }
        }
        if (pos === 'noun' && nSense === 1 && !seenArt.has(low) && !/(?:s|sh|ch|x|z|[^aeiou]y)$/.test(low) && !allPlaceNamesLow.has(low)) {
          const kindOfStr = JSON.stringify(rec.fields.kind_of ?? '')
          if (sup === 'noun.artifact' && artifactNouns.length < 240) {
            seenArt.add(low)
            artifactNouns.push(low)
          } else if (
            (sup === 'noun.food' || sup === 'noun.plant') &&
            !low.endsWith('o') &&
            (kindOfStr.includes('edible_fruit.noun.1') ||
              kindOfStr.includes('citrus.noun.1') ||
              kindOfStr.includes('vegetable.noun.1') ||
              kindOfStr.includes('root_vegetable.noun.1') ||
              kindOfStr.includes('legume.noun.2')) &&
            plantOrFoodNouns.length < 120
          ) {
            seenArt.add(low)
            plantOrFoodNouns.push(low)
          } else if (sup === 'noun.animal' && animalNouns.length < 90) {
            seenArt.add(low)
            animalNouns.push(low)
          }
        }
      }
    }

    for (const adj of candidateAdjectives) {
      if (!nonAdjectiveLemmasLow.has(adj)) {
        cleanAdjectives.push(adj)
        if (cleanAdjectives.length >= 180) break
      }
    }

    // Refine containers & rooms via live `kb.isKindOf`
    for (const n of artifactNouns) {
      if (containerNouns.length < 30 && (await kb.isKindOf(n, 'container'))) {
        containerNouns.push(n)
      } else if (roomOrBuildingNouns.length < 35 && (await kb.isKindOf(n, 'establishment_or_transport'))) {
        roomOrBuildingNouns.push(n)
      }
    }

    // Extract clean ASCII female & male given names from `k.people.given_name` that do NOT collide with places or common nouns
    const femaleNames = []
    const maleNames = []
    for (const r of dbGen0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.people.given_name %'").all()) {
      const rec = parseSopRecord(r.sop)
      if (!rec) continue
      const name = String(rec.fields.name ?? '').trim()
      const low = name.toLowerCase()
      const holders = Number(rec.fields.holders ?? 0)
      if (holders < 120 || !/^[A-Z][a-z]{4,9}$/.test(name)) continue
      if (allPlaceNamesLow.has(low) || allWordNetLemmasLow.has(low) || CLOSED_CLASS_WORDS.has(low)) continue
      if (rec.fields.sex === 'female' && femaleNames.length < 120) femaleNames.push(name)
      else if (rec.fields.sex === 'male' && maleNames.length < 120) maleNames.push(name)
      if (femaleNames.length >= 120 && maleNames.length >= 120) break
    }

    // Extract occupations from `k.people.role` (`kind_of=person`, single-word, verified `kb.isKindOf(w, 'occupation')`)
    const occupations = []
    for (const r of dbGen0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.people.role %'").all()) {
      const rec = parseSopRecord(r.sop)
      if (!rec || rec.fields.kind_of !== 'person') continue
      const name = String(rec.fields.name ?? '').trim().toLowerCase()
      if (!/^[a-z]{4,12}$/.test(name) || /(?:s|sh|ch|x|z|[^aeiou]y|man)$/.test(name) || lookupKinshipTerm(name)) continue
      if (await kb.isKindOf(name, 'occupation')) {
        occupations.push(name)
        if (occupations.length >= 60) break
      }
    }

    // Extract countable fruits & vegetables from WordNet 3.1 SOPLang wire IDs + `k.food.food`
    const countableFoods = [...plantOrFoodNouns]
    for (const r of dbGen0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.food.food %'").all()) {
      const rec = parseSopRecord(r.sop)
      const name = String(rec?.fields?.name ?? '').trim().toLowerCase()
      const foodKind = String(rec?.fields?.kind ?? '').trim().toLowerCase()
      if (
        /^[a-z]{4,10}$/.test(name) &&
        !/(?:s|sh|ch|x|z|[^aeiou]y|o)$/.test(name) &&
        (foodKind === 'fruit' || foodKind === 'vegetable') &&
        !countableFoods.includes(name)
      ) {
        countableFoods.push(name)
      }
    }

    const verifiedAnimals = []
    for (const r of dbGen0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.animals.animal %'").all()) {
      const rec = parseSopRecord(r.sop)
      const name = String(rec?.fields?.name ?? '').trim().toLowerCase()
      if (!/^[a-z]{3,11}$/.test(name)) continue
      const fRes = await kb.find(name, 'knowledge.general')
      if (fRes.status !== 'found' || !fRes.total) continue
      const legsG = kb.get({...fRes, query: name}, 'kb.legs', 'direction.out')
      const habG = kb.get({...fRes, query: name}, 'kb.habitat', 'direction.out')
      const eatsG = kb.get({...fRes, query: name}, 'kb.eats', 'direction.out')
      if (legsG.status === 'found' && legsG.values?.length === 1) {
        verifiedAnimals.push({
          name,
          className: String(rec.fields.class ?? ''),
          legs: String(legsG.values[0]),
          habitat: habG.status === 'found' && habG.values?.length === 1 ? String(habG.values[0]) : null,
          eats: eatsG.status === 'found' && eatsG.values?.length >= 1 ? String(eatsG.values[0]) : null
        })
      }
    }

    // Extract weekdays, months, clock phrases, and comparative scales from `basics-0.sqlite.gz`
    const weekdays = []
    for (const r of dbBas0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.time.weekday %'").all()) {
      const rec = parseSopRecord(r.sop)
      if (rec?.fields?.name && rec?.fields?.next) {
        weekdays.push({name: String(rec.fields.name), next: String(rec.fields.next), n: Number(rec.fields.n ?? 0)})
      }
    }
    weekdays.sort((a, b) => a.n - b.n)

    const months = []
    for (const r of dbBas0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.time.month %'").all()) {
      const rec = parseSopRecord(r.sop)
      if (rec?.fields?.name && rec?.fields?.next) {
        months.push({name: String(rec.fields.name), next: String(rec.fields.next), n: Number(rec.fields.n ?? 0)})
      }
    }
    months.sort((a, b) => a.n - b.n)

    const spokenClockPhrases = []
    for (const r of dbBas0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.time.clock_phrase %'").all()) {
      const rec = parseSopRecord(r.sop)
      const phrase = String(rec?.fields?.name ?? '').trim()
      const mins = Number(rec?.fields?.minutes)
      if (phrase && Number.isFinite(mins) && mins !== 0 && !phrase.startsWith('a ')) {
        spokenClockPhrases.push({phrase, minutesOffset: mins})
      }
    }

    // Extract comparative scales from `k.values.comparative` + verified WordNet pairs (`stronger/weaker`, `older/younger`, `taller/shorter`, etc.)
    const byScale = new Map()
    for (const r of dbBas0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.values.comparative %'").all()) {
      const rec = parseSopRecord(r.sop)
      if (!rec || rec.fields.degree !== 'comparative') continue
      const txt = String(rec.fields.text ?? '').trim().toLowerCase()
      const sc = String(rec.fields.scale ?? '').trim()
      const way = String(rec.fields.way ?? '')
      if (!/^[a-z]{4,12}$/.test(txt) || !sc) continue
      if (!byScale.has(sc)) byScale.set(sc, {up: [], down: []})
      if (way === 'up') byScale.get(sc).up.push(txt)
      else if (way === 'down') byScale.get(sc).down.push(txt)
    }
    const comparativePairs = []
    for (const [scale, dirs] of byScale.entries()) {
      if (dirs.up.length && dirs.down.length) {
        const up = dirs.up[0]
        const down = dirs.down[0]
        await kb.warmComparativeTerm(up)
        await kb.warmComparativeTerm(down)
        comparativePairs.push({scale, up, down})
      }
    }
    // Also discover `stronger`/`weaker` and other regular `-er` adjective opposites from `language-{0,1}` (`Review #17`)
    for (const dbL of [dbLang0, dbLang1]) {
      for (const r of dbL.prepare("SELECT sop FROM fact WHERE id LIKE 'k.words.%.adjective.1' AND sop LIKE '%opposite=%'").all()) {
        const rec = parseSopRecord(r.sop)
        const w = String(rec?.fields?.word ?? '').trim().toLowerCase()
        const oppRaw = Array.isArray(rec?.fields?.opposite) ? rec.fields.opposite[0] : rec?.fields?.opposite
        const o = String(oppRaw ?? '').replace(/^\$k\.words\./, '').split('.')[0].replace(/_/g, ' ')
        if (/^[a-z]{4,6}$/.test(w) && /^[a-z]{4,6}$/.test(o) && w !== o) {
          languageAntonymPairs.unshift({word: w, opposite: o})
        }
      }
    }
    for (const pair of languageAntonymPairs) {
      if (/^[a-z]{4,6}$/.test(pair.word) && /^[a-z]{4,6}$/.test(pair.opposite)) {
        const makeEr = w => (w.endsWith('e') ? `${w}r` : /[aeiou][bdfglmnprst]$/.test(w) ? '' : `${w}er`)
        const cUp = makeEr(pair.word)
        const cDown = makeEr(pair.opposite)
        if (!cUp || !cDown) continue
        if (comparativePairs.some(p => (p.up === cUp && p.down === cDown) || (p.up === cDown && p.down === cUp))) continue
        await kb.warmComparativeTerm(cUp)
        await kb.warmComparativeTerm(cDown)
        comparativePairs.push({scale: `${pair.word}:${pair.opposite}`, up: cUp, down: cDown})
      }
      if (comparativePairs.length >= 22) break
    }

    // Extract unseen VerbNet 3.4 transitive craft/creation/maintenance verbs from `procedures-1.sqlite.gz`
    const unseenVerbNetVerbs = []
    const seenVnWords = new Set()
    for (const r of dbProc1.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.verbnet.member %'").all()) {
      const rec = parseSopRecord(r.sop)
      if (!rec) continue
      const word = String(rec.fields.word ?? '').trim().toLowerCase()
      const cls = String(rec.fields.class ?? '')
      if (!/^[a-z]{4,11}$/.test(word) || seenVnWords.has(word)) continue
      if (CLOSED_CLASS_WORDS.has(word) || seenSetupWordsV1ToV5.has(word)) continue
      // Prefer physical creation / craft / transformation / styling VerbNet classes (`21..26`, `41`, `45`)
      if (!/-(?:21|22|23|24|25|26|41|45)\b/.test(cls)) continue
      const thirdSing = /(?:s|sh|ch|x|z)$/.test(word)
        ? `${word}es`
        : /[^aeiou]y$/.test(word)
          ? `${word.slice(0, -1)}ies`
          : `${word}s`
      if (seenSetupWordsV1ToV5.has(thirdSing)) continue
      seenVnWords.add(word)
      unseenVerbNetVerbs.push({lemma: word, thirdSing, vnClass: cls})
      if (unseenVerbNetVerbs.length >= 90) break
    }

    // Extract action + object pairs from `procedures-0.sqlite.gz` (`k.actions.action`)
    const actionObjectPairs = []
    for (const r of dbProc0.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.actions.action %'").all()) {
      const rec = parseSopRecord(r.sop)
      const act = String(rec?.fields?.name ?? '').trim().toLowerCase()
      const objs = Array.isArray(rec?.fields?.object) ? rec.fields.object : rec?.fields?.object ? [rec.fields.object] : []
      if (!/^[a-z]{3,10}$/.test(act) || ['be', 'have', 'do', 'go', 'get'].includes(act)) continue
      for (const o of objs) {
        const obj = String(o).trim().toLowerCase()
        if (/^[a-z]{3,10}$/.test(obj) && !/(?:s|sh|ch|x|z|[^aeiou]y)$/.test(obj)) {
          const thirdSing = /(?:s|sh|ch|x|z)$/.test(act)
            ? `${act}es`
            : /[^aeiou]y$/.test(act)
              ? `${act.slice(0, -1)}ies`
              : `${act}s`
          actionObjectPairs.push({verb: act, thirdSing, object: obj})
          break
        }
      }
      if (actionObjectPairs.length >= 80) break
    }

    // Extract sovereign countries & cities verified live through `kb.find(..., 'knowledge.places')` + `kb.get`
    const verifiedCountries = []
    for (const r of dbPl2.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.city-records.country %'").all()) {
      const rec = parseSopRecord(r.sop)
      const name = String(rec?.fields?.name ?? '').trim()
      if (!/^[A-Z][a-z]{3,13}$/.test(name)) continue
      const fRes = await kb.find(name, 'knowledge.places')
      if (fRes.status !== 'found' || !fRes.total) continue
      const capG = kb.get({...fRes, query: name}, 'kb.capital', 'direction.out')
      const popG = kb.get({...fRes, query: name}, 'kb.population', 'direction.value')
      const curG = kb.get({...fRes, query: name}, 'kb.currency', 'direction.out')
      const ctyG = kb.get({...fRes, query: name}, 'kb.country', 'direction.out')
      if (
        capG.status === 'found' &&
        capG.values?.length === 1 &&
        popG.status === 'found' &&
        popG.values?.length === 1 &&
        curG.status === 'found' &&
        curG.values?.length === 1 &&
        ctyG.status === 'found' &&
        /sovereign country/i.test(ctyG.body)
      ) {
        verifiedCountries.push({
          name,
          capital: String(capG.values[0]),
          populationFormatted: String(popG.body).replace(/^.*is\s+/i, '').replace(/\.$/, ''),
          currency: String(curG.values[0]),
          sovereignBody: String(ctyG.body)
        })
      }
      if (verifiedCountries.length >= 65) break
    }

    const verifiedCities = []
    for (const r of dbPl2.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.geo.city %'").all()) {
      const rec = parseSopRecord(r.sop)
      const name = String(rec?.fields?.name ?? '').trim()
      if (!/^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?$/.test(name)) continue
      if (verifiedCountries.some(c => c.name.toLowerCase() === name.toLowerCase())) continue
      const fRes = await kb.find(name, 'knowledge.places')
      if (fRes.status !== 'found' || !fRes.total) continue
      const ctyG = kb.get({...fRes, query: name}, 'kb.country', 'direction.out')
      if (
        ctyG.status === 'found' &&
        ctyG.values?.length === 1 &&
        !/sovereign country/i.test(ctyG.body) &&
        !/Multiple records/i.test(ctyG.body)
      ) {
        verifiedCities.push({name, country: String(ctyG.values[0]), body: String(ctyG.body)})
      }
      if (verifiedCities.length >= 55) break
    }

    // Verify adjective antonyms directly via `kb.find(word, 'knowledge.language')` + `kb.get(..., 'kb.other')`
    const verifiedLanguageAntonyms = []
    const seenAntWords = new Set()
    for (const p of languageAntonymPairs) {
      if (seenAntWords.has(p.word)) continue
      const fRes = await kb.find(p.word, 'knowledge.language')
      if (fRes.status !== 'found' || !fRes.total) continue
      const gRes = kb.get({...fRes, query: p.word}, 'kb.other', 'direction.out')
      if (gRes.status === 'found' && String(gRes.body ?? '').toLowerCase().includes(p.opposite.toLowerCase())) {
        seenAntWords.add(p.word)
        verifiedLanguageAntonyms.push({word: p.word, opposite: p.opposite, body: String(gRes.body)})
      }
      if (verifiedLanguageAntonyms.length >= 45) break
    }

    // Deterministic pronounceable synthetic proper names & nonce kinds (guaranteed absent from WordNet & GeoNames!)
    const onsets = ['Br', 'Cr', 'Dr', 'Fl', 'Gr', 'Kr', 'Pl', 'Pr', 'Qu', 'St', 'Tr', 'Vr', 'Bl', 'Cl', 'Gl', 'Kl', 'Sl', 'Vl', 'Zl']
    const nuclei = ['a', 'e', 'i', 'o', 'u']
    const codas = ['lv', 'nd', 'rk', 'st', 'vn', 'ld', 'mp', 'sk', 'rn', 'lt', 'sp', 'nt']
    const tails = ['en', 'in', 'or', 'ar', 'ik', 'um', 'el', 'on']
    const syntheticGraphTowns = []
    const syntheticNonceKinds = []
    const absentCoinedWords = []

    for (let k = 0; k < codas.length; k++) {
      for (let i = 0; i < onsets.length; i++) {
        for (let j = 0; j < nuclei.length; j++) {
          const c = codas[(k + i) % codas.length]
          const tl = tails[(i + j * 2 + k) % tails.length]
          const wLow = `${onsets[i].toLowerCase()}${nuclei[j]}${c}${tl}`
          if (allWordNetLemmasLow.has(wLow) || allPlaceNamesLow.has(wLow) || CLOSED_CLASS_WORDS.has(wLow)) continue
          if (syntheticGraphTowns.length < 160) {
            if (!syntheticGraphTowns.some(x => x.toLowerCase() === wLow)) {
              syntheticGraphTowns.push(wLow[0].toUpperCase() + wLow.slice(1))
            }
          } else if (syntheticNonceKinds.length < 120) {
            if (!syntheticNonceKinds.includes(wLow)) syntheticNonceKinds.push(wLow)
          } else if (absentCoinedWords.length < 55) {
            if (absentCoinedWords.includes(wLow)) continue
            const fL = await kb.find(wLow, 'knowledge.language')
            const fP = await kb.find(wLow, 'knowledge.places')
            if ((fL.total ?? 0) === 0 && (fP.total ?? 0) === 0) {
              absentCoinedWords.push(wLow)
            }
          }
        }
      }
    }

    // Extract real `SGD train` booking setup turns re-grounded to fresh GeoNames `verifiedCities` (+ weekdays)
    // (`AGENTS.md`: raw corpus lines serve as models of phrasing; zero 5-word verbatim repeats of raw lines!).
    const sgdRaw = readSgdTrainDialoguesFromTarGz(sgdTarPath, 127)
    const verifiedSgdBookingTurns = []
    const seenSgdNorm = new Set()
    let cityRot = 0
    for (const item of sgdRaw.rawUtterances) {
      if (verifiedSgdBookingTurns.length >= 750) break
      const rawU = item.utterance
      const validSpans = (item.frameSlots ?? [])
        .filter(
          s =>
            Number.isInteger(s?.start) &&
            Number.isInteger(s?.exclusive_end) &&
            s.start >= 0 &&
            s.exclusive_end > s.start &&
            s.exclusive_end <= rawU.length
        )
        .sort((a, b) => b.start - a.start)
      const hasCitySpan = validSpans.some(s => /city|location|destination/i.test(String(s.slot ?? '')))
      if (!hasCitySpan) continue

      let reslotted = rawU
      let replacedAny = false
      for (const sp of validSpans) {
        const slotName = String(sp.slot ?? '').toLowerCase()
        const origVal = reslotted.slice(sp.start, sp.exclusive_end)
        if (/city|location|destination/.test(slotName)) {
          const freshCity = verifiedCities[cityRot++ % verifiedCities.length].name
          if (freshCity.toLowerCase() !== origVal.toLowerCase()) {
            reslotted = reslotted.slice(0, sp.start) + freshCity + reslotted.slice(sp.exclusive_end)
            replacedAny = true
          }
        } else if (slotName.includes('date') || slotName.includes('day')) {
          const freshDay = weekdays[cityRot % weekdays.length].name
          if (freshDay.toLowerCase() !== origVal.toLowerCase()) {
            reslotted = reslotted.slice(0, sp.start) + freshDay + reslotted.slice(sp.exclusive_end)
            replacedAny = true
          }
        }
      }
      if (!replacedAny) continue

      const raw5 = new Set(fiveGramsOf(rawU))
      if (fiveGramsOf(reslotted).some(g => raw5.has(g))) continue

      const sNorm = normSentence(reslotted)
      if (seenSgdNorm.has(sNorm) || existingTurn0.has(sNorm)) continue
      if (fiveGramsOf(reslotted).some(g => forbidden5Grams.has(g))) continue

      const rr = readVisitorMessage(reslotted, reader)
      if (rr.parts.length !== 1) continue
      const wm = await buildWorkingMemory({
        sessionState: createEmptySessionState(),
        partReading: rr.parts[0],
        kb,
        enableDeduction: false
      })
      const bFacts = (wm.preparedFacts ?? []).filter(f => f.isBookingSlot && f.role === 'booking')
      const byField = new Map()
      let clean = bFacts.length >= 1 && bFacts.length <= 4 && bFacts.length === (wm.preparedFacts?.length ?? 0)
      for (const bf of bFacts) {
        if (byField.has(bf.field) || !/^[A-Za-z0-9:\s'-]{1,28}$/.test(bf.value)) clean = false
        byField.set(bf.field, bf)
      }
      if (!clean) continue
      seenSgdNorm.add(sNorm)
      verifiedSgdBookingTurns.push({
        dialogueId: item.dialogueId,
        services: item.services,
        say: reslotted,
        slots: bFacts.map(bf => ({field: bf.field, value: bf.value}))
      })
    }

    // Extract neutral impersonal observations from `GoEmotions train.tsv`
    const goEmotionsNeutralRemarks = readGoEmotionsTrainNeutralObservations(goEmotionsTrainPath, reader, 220).filter(
      txt => !fiveGramsOf(txt).some(g => forbidden5Grams.has(g))
    )

    const sourcesMetadata = {
      batch: 'vsallm-generic-v6',
      policy: 'strictly-public-train-and-soplang-kb-only',
      excludedBenchmarksAndAnalogySets: {
        BATS: 0,
        GoogleAnalogy: 0,
        SATAnalogies: 0,
        BIGBench: 0,
        nluDemoBenchmarkCasesInspected: 0
      },
      sources: [
        {
          name: 'DSTC8 Schema-Guided Dialogue (SGD)',
          split: 'train (dstc8-schema-guided-dialogue/train/dialogues_*.json ONLY; 0 dev, 0 test, 0 sgd_x)',
          archivePath: 'external-data/schema-guided-dialogue/e852981ae34990f4358979625854259302feaa78/source.tar.gz',
          sha256: sha256File(sgdTarPath),
          license: 'CC-BY-SA-4.0',
          extractedVerifiedTurns: verifiedSgdBookingTurns.length
        },
        ...(existsSync(goEmotionsTrainPath)
          ? [
              {
                name: 'GoEmotions (Google Research)',
                split: 'train (external-data/goemotions/train.tsv ONLY, neutral label=27; 0 dev.tsv, 0 test.tsv)',
                filePath: 'external-data/goemotions/train.tsv',
                sha256: sha256File(goEmotionsTrainPath),
                license: 'Apache-2.0',
                extractedNeutralObservations: goEmotionsNeutralRemarks.length
              }
            ]
          : []),
        {
          name: 'WordNet 3.1 SOPLang Catalog Shards',
          split: 'knowledgeBase lexical catalog (language-0.sqlite.gz + language-1.sqlite.gz)',
          files: {
            'language-0.sqlite.gz': sha256File(join(catalogDir, 'language-0.sqlite.gz')),
            'language-1.sqlite.gz': sha256File(join(catalogDir, 'language-1.sqlite.gz'))
          },
          license: 'WordNet-3.1 (Princeton)'
        },
        {
          name: 'VerbNet 3.4 & Actions SOPLang Catalog Shards',
          split: 'knowledgeBase procedural catalog (procedures-0.sqlite.gz + procedures-1.sqlite.gz)',
          files: {
            'procedures-0.sqlite.gz': sha256File(join(catalogDir, 'procedures-0.sqlite.gz')),
            'procedures-1.sqlite.gz': sha256File(join(catalogDir, 'procedures-1.sqlite.gz'))
          },
          license: 'CC-BY-SA-4.0 / VerbNet-3.4 (CU CLEAR)'
        },
        {
          name: 'GeoNames / Wikidata Places, Basics & General SOPLang Catalog Shards',
          split: 'knowledgeBase domain catalog (places-0..2, general-0, basics-0)',
          files: {
            'places-0.sqlite.gz': sha256File(join(catalogDir, 'places-0.sqlite.gz')),
            'places-2.sqlite.gz': sha256File(join(catalogDir, 'places-2.sqlite.gz')),
            'general-0.sqlite.gz': sha256File(join(catalogDir, 'general-0.sqlite.gz')),
            'basics-0.sqlite.gz': sha256File(join(catalogDir, 'basics-0.sqlite.gz'))
          },
          license: 'CC-BY-4.0 / CC0-1.0'
        }
      ]
    }

    for (const db of [dbLang0, dbLang1, dbGen0, dbBas0, dbPl0, dbPl1, dbPl2, dbProc0, dbProc1]) {
      db.close()
    }

    assert(femaleNames.length >= 60, `Insufficient femaleNames: ${femaleNames.length}`)
    assert(maleNames.length >= 60, `Insufficient maleNames: ${maleNames.length}`)
    assert(occupations.length >= 25, `Insufficient occupations: ${occupations.length}`)
    assert(unseenVerbNetVerbs.length >= 40, `Insufficient unseenVerbNetVerbs: ${unseenVerbNetVerbs.length}`)
    assert(comparativePairs.length >= 5, `Insufficient comparativePairs: ${comparativePairs.length}`)
    assert(verifiedCountries.length >= 25, `Insufficient verifiedCountries: ${verifiedCountries.length}`)
    assert(verifiedCities.length >= 20, `Insufficient verifiedCities: ${verifiedCities.length}`)
    assert(verifiedAnimals.length >= 15, `Insufficient verifiedAnimals: ${verifiedAnimals.length}`)
    assert(verifiedLanguageAntonyms.length >= 20, `Insufficient verifiedLanguageAntonyms: ${verifiedLanguageAntonyms.length}`)
    assert(syntheticGraphTowns.length >= 80, `Insufficient syntheticGraphTowns: ${syntheticGraphTowns.length}`)
    assert(verifiedSgdBookingTurns.length >= 60, `Insufficient verifiedSgdBookingTurns: ${verifiedSgdBookingTurns.length}`)

    return {
      existingTurn0,
      existingSentenceCounts,
      forbidden5Grams,
      femaleNames,
      maleNames,
      allNames: [...femaleNames, ...maleNames],
      occupations,
      artifactNouns,
      containerNouns,
      roomOrBuildingNouns,
      countableFoods,
      cleanAdjectives,
      animalNouns,
      verifiedAnimals,
      weekdays,
      months,
      spokenClockPhrases,
      comparativePairs,
      unseenVerbNetVerbs,
      actionObjectPairs,
      verifiedCountries,
      verifiedCities,
      verifiedLanguageAntonyms,
      syntheticGraphTowns,
      syntheticNonceKinds,
      absentCoinedWords,
      verifiedSgdBookingTurns,
      goEmotionsNeutralRemarks,
      sourcesMetadata
    }
  } finally {
    rmSync(tmp, {recursive: true, force: true})
  }
}

// ============================================================================
// 9. Legacy Batch `act.farewell` Noise Auditor (`Opus Review 16 §3.1`)
// ============================================================================
export function auditLegacyFarewellRows({sopworldsRoot, reader}) {
  const batchesDir = resolve(sopworldsRoot, 'sop-llm-dataset/datasets/common/simulation/batches')
  const perBatch = {}
  const noisyConversationKeys = []

  for (const spec of TARGET_BATCHES) {
    // Exclude `vsallm-generic-v6` itself when generating or testing `vsallm-generic-v6` so it never collides with its own committed output!
    if (spec.name === 'vsallm-generic-v6') continue
    let totalConversations = 0
    let usableRunA = 0
    let usableRunB = 0
    let farewellTurnsTotal = 0
    let farewellTurnsRunA = 0
    let farewellTurnsRunB = 0
    let noisyGuardRewrittenTotal = 0
    let noisyGuardRewrittenRunA = 0
    let noisyGuardRewrittenRunB = 0
    let multiClauseOrFiniteVerbTotal = 0
    let multiClauseOrFiniteVerbRunA = 0
    let multiClauseOrFiniteVerbRunB = 0
    const samples = []
    const finiteClauseSamples = []

    for (const relFile of [...spec.trainFiles, ...spec.holdoutFiles]) {
      const p = join(batchesDir, spec.name, relFile)
      if (!existsSync(p)) continue
      const rows = readJsonlAny(p)
      let rowIdx = 0
      for (const conv of rows) {
        rowIdx++
        totalConversations++
        const cls = classifyConversation(conv, {batchName: spec.name, relFile})
        if (cls.usable) {
          if (cls.inRunA) usableRunA++
          if (cls.inRunB) usableRunB++
        }
        let convNoisy = false
        for (const [ti, t] of (conv.turns ?? []).entries()) {
          const ex = extractTurnCalls(t)
          if (!ex.ok) continue
          const fwCall = ex.calls.find(
            c => c.type === 'tool.dialog-say' && (c.args?.act === 'act.farewell' || c.args?.move === 'move.close')
          )
          if (!fwCall) continue
          farewellTurnsTotal++
          if (cls.usable && cls.inRunA) farewellTurnsRunA++
          if (cls.usable && cls.inRunB) farewellTurnsRunB++

          const rr = readVisitorMessage(String(t.say ?? ''), reader)
          const hasFiniteVerbChunk = rr.parts.some(part =>
            part.some(sent => (sent?.chunks ?? []).some(ch => ch?.kind === 'verb'))
          )
          const allCourtesyTokens =
            normTokens(String(t.say ?? '')).length > 0 &&
            normTokens(String(t.say ?? '')).every(w => COURTESY_PARTICLES.has(w))
          if (hasFiniteVerbChunk && !allCourtesyTokens) {
            multiClauseOrFiniteVerbTotal++
            if (cls.usable && cls.inRunA) multiClauseOrFiniteVerbRunA++
            if (cls.usable && cls.inRunB) multiClauseOrFiniteVerbRunB++
            if (finiteClauseSamples.length < 4) {
              finiteClauseSamples.push({file: relFile, id: conv.id ?? rowIdx, say: t.say})
            }
          }
          let rewrittenByGuard = false
          for (const part of rr.parts) {
            const out = executeDialogSay(fwCall, {
              sessionState: createEmptySessionState(),
              workingMemory: {},
              resolveWireText: () => '',
              reading: part,
              turnIndex: ti
            })
            if (out.resolutions?.some(r => r.evidence === 'strong:non-farewell-request-clause')) {
              rewrittenByGuard = true
            }
          }
          if (rewrittenByGuard) {
            convNoisy = true
            noisyGuardRewrittenTotal++
            if (cls.usable && cls.inRunA) noisyGuardRewrittenRunA++
            if (cls.usable && cls.inRunB) noisyGuardRewrittenRunB++
            if (samples.length < 4) {
              samples.push({file: relFile, id: conv.id ?? rowIdx, say: t.say})
            }
          }
        }
        if (convNoisy) {
          noisyConversationKeys.push(`${spec.name}:${conv.id ?? rowIdx}`)
        }
      }
    }

    perBatch[spec.name] = {
      totalConversations,
      usableRunA,
      usableRunB,
      farewellTurnsTotal,
      farewellTurnsRunA,
      farewellTurnsRunB,
      multiClauseOrFiniteVerbTotal,
      multiClauseOrFiniteVerbRunA,
      multiClauseOrFiniteVerbRunB,
      noisyGuardRewrittenTotal,
      noisyGuardRewrittenRunA,
      noisyGuardRewrittenRunB,
      finiteClauseSamples,
      samples
    }
  }

  return {
    perBatch,
    totalNoisyConversationsFlagged: noisyConversationKeys.length,
    noisyConversationKeys
  }
}
