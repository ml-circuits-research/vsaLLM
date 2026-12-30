// Cross-Hand Development Validation Builder & Programmatic Ground-Truth Verifier
// (`scripts/build-independent-everyday-val.mjs` -> `eval/independent-everyday-val.jsonl`).
//
// Builds 150 diverse natural everyday English multi-turn conversations (Opus Review 13 §2 & Astra Review 13 §1, §3):
//   1. Natural told facts (30 convs): multi-word events/classes, possessor + apposition relatives
//      ("my uncle Matteo..." -> "What is my uncle's job?" / "What does Matteo do?"), children's ages,
//      departure times, durations, rents, parking levels, possessions.
//   2. Implicit two-turn corrections (25 convs): "actually...", "sorry, I meant...", "no, it's...",
//      "make that..." updating times, places, days, ages, rents, and people across turns.
//   3. Story-verb arithmetic & clock-time addition (25 convs): bought/ate, had/spent/paid,
//      picked/gave away, baked/served, plus departure HH:MM + duration minutes/hours -> arrival time.
//   4. Chained & inverse comparatives (25 convs): older/younger, taller/shorter, heavier/lighter,
//      earlier/later, before/after, longer/shorter, cheaper/pricier (2-3 hop chains + polar yes/no & WH).
//   5. Word-described graphs (25 convs): connected to, leads to, links to, flies to, coordinated
//      endpoints ("A connects to B and C"), 2-3 hop reachability yes/no/unknown questions.
//   6. Multi-hop syllogisms, quantifiers & unanswerable personal details (20 convs): all/some/no rules,
//      interleaved public KB questions after told quantities, and unanswerable personal questions.
//
// Provenance disclosure: Cross-hand development validation set for checkpoint selection and progress checks,
// authored independently of `training/gen-vsallm-*` with disjoint scenario/entity/template pools and 0 sliding
// 5-gram overlap against training batches, `opus-review.md`, `astra-review.md`, `PROPOSAL.md`, and `nlu-demo/benchmarks/**`.

import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {existsSync, readdirSync, readFileSync, statSync, writeFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {join, resolve} from 'node:path'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const OUT_PATH = join(ROOT, 'eval/independent-everyday-val.jsonl')

const WORD_NUMS = Object.freeze({
  0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five',
  6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten',
  11: 'eleven', 12: 'twelve', 13: 'thirteen', 14: 'fourteen', 15: 'fifteen',
  16: 'sixteen', 17: 'seventeen', 18: 'eighteen', 19: 'nineteen', 20: 'twenty',
  21: 'twenty-one', 22: 'twenty-two', 24: 'twenty-four', 25: 'twenty-five',
  30: 'thirty', 35: 'thirty-five', 40: 'forty', 45: 'forty-five', 50: 'fifty'
})

function numVariants(n) {
  const out = [String(n)]
  if (Object.hasOwn(WORD_NUMS, n)) {
    out.push(WORD_NUMS[n])
    if (WORD_NUMS[n].includes('-')) out.push(WORD_NUMS[n].replace('-', ' '))
  }
  return [...new Set(out)]
}

function normTokens(text) {
  return String(text ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .filter(Boolean)
}

function fiveGramsOf(text) {
  const toks = normTokens(text)
  const out = []
  for (let i = 0; i + 5 <= toks.length; i++) {
    out.push(toks.slice(i, i + 5).join(' '))
  }
  return out
}

function readJsonlAny(filePath) {
  const raw = filePath.endsWith('.gz')
    ? gunzipSync(readFileSync(filePath)).toString('utf8')
    : readFileSync(filePath, 'utf8')
  return raw
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))
}

// Collect 5-grams from reviews, PROPOSAL.md, and nlu-demo benchmarks so zero verbatim/5-gram leakage is guaranteed.
function buildExternalForbidden5Grams() {
  const forbidden = new Set()
  const addText = txt => {
    for (const line of String(txt ?? '').split('\n')) {
      for (const g of fiveGramsOf(line)) forbidden.add(g)
    }
  }
  for (const p of [
    resolve(SOPWORLDS, 'opus-review.md'),
    resolve(SOPWORLDS, 'astra-review.md'),
    resolve(ROOT, 'PROPOSAL.md')
  ]) {
    if (existsSync(p)) addText(readFileSync(p, 'utf8'))
  }

  const benchDir = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases')
  function walk(dir) {
    if (!existsSync(dir)) return
    for (const entry of readdirSync(dir, {withFileTypes: true})) {
      const full = join(dir, entry.name)
      if (entry.isDirectory()) walk(full)
      else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
        try {
          for (const r of readJsonlAny(full)) {
            for (const cand of [
              r.say, r.text, r.prompt, r.input, r.message,
              ...(Array.isArray(r.messages) ? r.messages : []),
              ...(Array.isArray(r.turns)
                ? r.turns.map(t => (typeof t === 'string' ? t : t?.say ?? t?.text ?? ''))
                : [])
            ]) {
              if (typeof cand === 'string') addText(cand)
            }
          }
        } catch {}
      }
    }
  }
  walk(benchDir)
  return forbidden
}

// Programmatic Fact Store Simulator for Slices 1 & 2
function simulateFactConversation({id, slice, operations}) {
  // Each fact record: {subject: 'user', field, role, aliases: [], value, numValue?, unit?}
  const store = []
  const turns = []

  const findFactIdx = (field, roleOrAlias) => {
    for (let i = store.length - 1; i >= 0; i--) {
      const f = store[i]
      if (field && f.field !== field) continue
      if (!roleOrAlias) return i
      const needle = roleOrAlias.toLowerCase()
      if (f.role.toLowerCase() === needle || (f.aliases ?? []).some(a => a.toLowerCase() === needle)) {
        return i
      }
    }
    return -1
  }

  for (const op of operations) {
    if (op.kind === 'tell') {
      const snap = []
      for (const f of op.facts) {
        const rec = {
          subject: 'user',
          field: f.field,
          role: f.role,
          ...(f.aliases?.length ? {aliases: [...f.aliases]} : {}),
          value: String(f.value),
          ...(f.numValue !== undefined ? {numValue: f.numValue} : {}),
          ...(f.unit ? {unit: f.unit} : {})
        }
        const prevIdx = findFactIdx(rec.field, rec.role)
        if (prevIdx >= 0) store[prevIdx] = rec
        else store.push(rec)
        snap.push({...rec})
      }
      turns.push({
        visitor: op.say,
        turnKind: 'statement',
        expectedFacts: snap
      })
    } else if (op.kind === 'correct') {
      // Programmatically match latest fact of `op.field` (and `op.targetRole` if specified) and replace its value!
      const idx = findFactIdx(op.field, op.targetRole ?? '')
      assert(idx >= 0, `Correction in ${id} found no matching fact for field=${op.field}, role=${op.targetRole}`)
      const oldVal = store[idx].value
      const oldNum = store[idx].numValue
      const updated = {
        ...store[idx],
        value: String(op.newValue),
        ...(op.newNumValue !== undefined ? {numValue: op.newNumValue} : {}),
        ...(op.newUnit !== undefined ? {unit: op.newUnit} : {})
      }
      store[idx] = updated
      turns.push({
        visitor: op.say,
        turnKind: 'correction',
        previousValue: oldVal,
        ...(oldNum !== undefined ? {previousNumValue: oldNum} : {}),
        expectedFacts: [{...updated}]
      })
    } else if (op.kind === 'ask') {
      const idx = findFactIdx(op.field, op.askRole ?? '')
      assert(idx >= 0, `Ask in ${id} found no fact for field=${op.field}, askRole=${op.askRole}`)
      const hit = store[idx]
      const accepted = [...(op.acceptExtra ?? [])]
      if (hit.numValue !== undefined) {
        for (const nv of numVariants(hit.numValue)) accepted.push(nv)
      } else {
        accepted.push(hit.value)
      }
      const forbid = [...(op.forbid ?? [])].filter(
        x => !accepted.some(a => a.toLowerCase() === String(x).toLowerCase())
      )
      turns.push({
        visitor: op.say,
        turnKind: 'question',
        expectedVerdict: 'found',
        expectedEntity: hit.role,
        ...(op.askRole && op.askRole.toLowerCase() !== hit.role.toLowerCase()
          ? {queriedHandle: op.askRole, expectReferent: hit.value}
          : {}),
        expectedField: hit.field,
        expectedValue: hit.numValue !== undefined && !hit.unit ? hit.numValue : hit.value,
        expectedUnit: hit.unit ?? '',
        expectAbstain: false,
        expectAnySubstrings: [...new Set(accepted)],
        ...(forbid.length ? {forbidSubstrings: [...new Set(forbid)]} : {})
      })
    }
  }

  return {
    id,
    slice,
    provenance: 'cross-hand-dev-val-r2',
    expectedFinalFacts: store.map(f => ({...f})),
    turns
  }
}

// Programmatic Clock & Arithmetic Simulator for Slice 3
function parseHHMM(s) {
  const m = /^(\d{1,2}):(\d{2})$/.exec(s.trim())
  assert(m, `Invalid clock time: ${s}`)
  return Number(m[1]) * 60 + Number(m[2])
}

function clockVariants(totalMins) {
  const mod = ((totalMins % 1440) + 1440) % 1440
  const h = Math.floor(mod / 60)
  const mm = String(mod % 60).padStart(2, '0')
  const v = [`${String(h).padStart(2, '0')}:${mm}`, `${h}:${mm}`]
  if (h > 12) v.push(`${h - 12}:${mm}`)
  return [...new Set(v)]
}

function simulateStoryArithmetic({id, setupTurns = [], questionSay, op, a, b, unit = '', entity = 'total', wrongValues = []}) {
  let result
  let expectSubs
  let forbidSubs = []
  if (op === 'add') {
    result = a + b
    expectSubs = numVariants(result)
    for (const w of [Math.abs(a - b), a, b, ...wrongValues]) {
      if (w !== result) forbidSubs.push(String(w))
    }
  } else if (op === 'sub') {
    result = a - b
    assert(result >= 0, `Negative story remainder in ${id}`)
    expectSubs = numVariants(result)
    for (const w of [a + b, a, ...wrongValues]) {
      if (w !== result && !String(result).includes(String(w))) forbidSubs.push(String(w))
    }
  } else if (op === 'mul') {
    result = a * b
    expectSubs = numVariants(result)
    for (const w of [a + b, ...wrongValues]) {
      if (w !== result) forbidSubs.push(String(w))
    }
  } else if (op === 'div') {
    assert(b !== 0 && a % b === 0, `Non-integer division in ${id}`)
    result = a / b
    expectSubs = numVariants(result)
    for (const w of [a - b, a + b, ...wrongValues]) {
      if (w !== result) forbidSubs.push(String(w))
    }
  } else if (op === 'time_add') {
    const startM = parseHHMM(a)
    result = clockVariants(startM + b)[0]
    expectSubs = clockVariants(startM + b)
    forbidSubs = [...clockVariants(startM), ...clockVariants(startM + b + 15)]
  } else {
    throw Error(`Unsupported op ${op}`)
  }

  // Filter forbidSubstrings so no substring accidentally collides with an accepted answer string
  forbidSubs = [...new Set(forbidSubs)].filter(
    f => f.length >= 2 && !expectSubs.some(acc => acc.toLowerCase().includes(f.toLowerCase()))
  )

  const turns = [
    ...setupTurns.map(s => ({
      visitor: s.say,
      turnKind: 'statement',
      ...(s.expectedFacts ? {expectedFacts: s.expectedFacts} : {})
    })),
    {
      visitor: questionSay,
      turnKind: 'question',
      expectedVerdict: 'value',
      expectedEntity: entity,
      expectedRelation: `calc.${op}`,
      expectedValue: result,
      expectedUnit: unit,
      expectAbstain: false,
      expectAnySubstrings: expectSubs,
      ...(forbidSubs.length ? {forbidSubstrings: forbidSubs} : {})
    }
  ]

  return {
    id,
    slice: 'story_arithmetic_and_time',
    provenance: 'cross-hand-dev-val-r2',
    expectedFinalFacts: setupTurns.flatMap(s => s.expectedFacts ?? []),
    turns
  }
}

// Programmatic Transitive Comparative DAG Simulator for Slice 4
function simulateComparativeChain({id, axis, greaterEdges, premiseTurns, query}) {
  // `greaterEdges`: array of `[hi, lo]` meaning `hi > lo` on `axis`
  const adj = new Map()
  for (const [u, v] of greaterEdges) {
    if (!adj.has(u)) adj.set(u, [])
    adj.get(u).push(v)
  }
  const reaches = (src, dst) => {
    const q = [src]
    const seen = new Set([src])
    while (q.length) {
      const cur = q.shift()
      for (const nxt of adj.get(cur) ?? []) {
        if (nxt === dst) return true
        if (!seen.has(nxt)) {
          seen.add(nxt)
          q.push(nxt)
        }
      }
    }
    return false
  }

  const turns = premiseTurns.map(pt => ({
    visitor: pt.say,
    turnKind: 'statement',
    expectedPremises: pt.premises
  }))

  if (query.kind === 'polar') {
    // query.direction === 'up' asks if subject > object (e.g. older/taller/after);
    // query.direction === 'down' asks if subject < object (e.g. younger/shorter/before).
    const sGtO = reaches(query.subject, query.object)
    const oGtS = reaches(query.object, query.subject)
    let verdict = 'unknown'
    if (query.direction === 'up') {
      if (sGtO) verdict = 'yes'
      else if (oGtS) verdict = 'no'
    } else {
      if (oGtS) verdict = 'yes'
      else if (sGtO) verdict = 'no'
    }
    turns.push({
      visitor: query.say,
      turnKind: verdict === 'unknown' ? 'abstention' : 'question',
      expectedVerdict: verdict,
      expectedEntity: query.subject,
      expectedRelation: axis,
      expectedValue: verdict === 'unknown' ? null : verdict,
      expectedUnit: '',
      expectAbstain: verdict === 'unknown',
      ...(verdict === 'yes'
        ? {
            expectAnySubstrings: ['yes.', 'yes,', 'yes —', 'yes -', 'yes '],
            forbidSubstrings: ['no.', 'no,', 'no —', 'no -', 'is not']
          }
        : verdict === 'no'
          ? {
              expectAnySubstrings: ['no.', 'no,', 'no —', 'no -', 'is not', 'does not', 'not '],
              forbidSubstrings: ['yes.', 'yes,', 'yes —', 'yes -']
            }
          : {})
    })
  } else if (query.kind === 'wh_pair') {
    const aGtB = reaches(query.candA, query.candB)
    const bGtA = reaches(query.candB, query.candA)
    assert(aGtB !== bGtA, `Ambiguous WH pair in ${id}`)
    const winner = query.direction === 'up' ? (aGtB ? query.candA : query.candB) : (aGtB ? query.candB : query.candA)
    const loser = winner === query.candA ? query.candB : query.candA
    turns.push({
      visitor: query.say,
      turnKind: 'question',
      expectedVerdict: 'found',
      expectedEntity: winner,
      expectedRelation: axis,
      expectedValue: winner,
      expectedUnit: '',
      expectAbstain: false,
      expectAnySubstrings: [winner],
      forbidSubstrings: [loser]
    })
  }

  return {
    id,
    slice: 'chained_inverse_comparatives',
    provenance: 'cross-hand-dev-val-r2',
    expectedFinalFacts: [],
    turns
  }
}

// Programmatic Directed Reachability Graph Simulator for Slice 5
function simulateWordGraph({id, posEdges, negEdges = [], premiseTurns, query}) {
  const adj = new Map()
  for (const [u, v] of posEdges) {
    if (!adj.has(u)) adj.set(u, [])
    adj.get(u).push(v)
  }
  const hasPath = (src, dst) => {
    const q = [src]
    const seen = new Set([src])
    while (q.length) {
      const cur = q.shift()
      for (const nxt of adj.get(cur) ?? []) {
        if (nxt === dst) return true
        if (!seen.has(nxt)) {
          seen.add(nxt)
          q.push(nxt)
        }
      }
    }
    return false
  }
  const isExplicitlyBlocked = (src, dst) =>
    negEdges.some(([u, v]) => u === src && v === dst) && !hasPath(src, dst)

  let verdict = 'unknown'
  if (hasPath(query.from, query.to)) verdict = 'yes'
  else if (isExplicitlyBlocked(query.from, query.to)) verdict = 'no'

  const turns = [
    ...premiseTurns.map(pt => ({
      visitor: pt.say,
      turnKind: 'statement',
      expectedPremises: pt.premises
    })),
    {
      visitor: query.say,
      turnKind: verdict === 'unknown' ? 'abstention' : 'question',
      expectedVerdict: verdict,
      expectedEntity: query.from,
      expectedRelation: 'connected_to',
      expectedValue: verdict === 'unknown' ? null : verdict,
      expectedUnit: '',
      expectAbstain: verdict === 'unknown',
      ...(verdict === 'yes'
        ? {
            expectAnySubstrings: ['yes.', 'yes,', 'yes —', 'yes -', 'yes '],
            forbidSubstrings: ['no.', 'no,', 'no —', 'no -', 'cannot', 'not connected']
          }
        : verdict === 'no'
          ? {
              expectAnySubstrings: ['no.', 'no,', 'no —', 'no -', 'not connected', 'no route', 'cannot', 'is not'],
              forbidSubstrings: ['yes.', 'yes,', 'yes —', 'yes -']
            }
          : {})
    }
  ]

  return {
    id,
    slice: 'word_graphs',
    provenance: 'cross-hand-dev-val-r2',
    expectedFinalFacts: [],
    turns
  }
}

// ============================================================================
// 1. SLICE 1 — Natural Told Facts (30 Multi-Turn Conversations)
// ============================================================================
function buildSlice1ToldFacts() {
  const specs = [
    // Multi-word events & classes (1..7)
    {
      id: 'indep-val-told-001',
      operations: [
        {kind: 'tell', say: 'Our mandolin rehearsal meets on Tuesday evenings.', facts: [{field: 'schedule', role: 'mandolin rehearsal', value: 'Tuesday'}]},
        {kind: 'tell', say: 'The community film screening is in Salamanca.', facts: [{field: 'location', role: 'community film screening', value: 'Salamanca'}]},
        {kind: 'ask', say: 'Which day does our mandolin rehearsal meet?', field: 'schedule', askRole: 'mandolin rehearsal', forbid: ['Thursday', 'Salamanca']}
      ]
    },
    {
      id: 'indep-val-told-002',
      operations: [
        {kind: 'tell', say: 'My woodwork evening course starts at 18:45.', facts: [{field: 'schedule', role: 'woodwork evening course', value: '18:45'}]},
        {kind: 'tell', say: 'Each session of the woodwork evening course runs for 90 minutes.', facts: [{field: 'duration', role: 'woodwork evening course', value: '90 minutes', numValue: 90, unit: 'minutes'}]},
        {kind: 'ask', say: 'At what time does my woodwork evening course begin?', field: 'schedule', askRole: 'woodwork evening course', forbid: ['90']}
      ]
    },
    {
      id: 'indep-val-told-003',
      operations: [
        {kind: 'tell', say: 'The botanical drawing group gathers on Saturday mornings.', facts: [{field: 'schedule', role: 'botanical drawing group', value: 'Saturday'}]},
        {kind: 'tell', say: 'Our neighbourhood chess social is held in Montpellier.', facts: [{field: 'location', role: 'neighbourhood chess social', value: 'Montpellier'}]},
        {kind: 'ask', say: 'Where is our neighbourhood chess social held?', field: 'location', askRole: 'neighbourhood chess social', forbid: ['Saturday']}
      ]
    },
    {
      id: 'indep-val-told-004',
      operations: [
        {kind: 'tell', say: 'My sourdough baking workshop is scheduled for Sunday.', facts: [{field: 'schedule', role: 'sourdough baking workshop', value: 'Sunday'}]},
        {kind: 'ask', say: 'What day is my sourdough baking workshop on?', field: 'schedule', askRole: 'sourdough baking workshop', forbid: ['Monday', 'Friday']}
      ]
    },
    {
      id: 'indep-val-told-005',
      operations: [
        {kind: 'tell', say: 'The indoor rowing clinic takes place in Bolzano.', facts: [{field: 'location', role: 'indoor rowing clinic', value: 'Bolzano'}]},
        {kind: 'tell', say: 'My brass ensemble practice begins at 19:15.', facts: [{field: 'schedule', role: 'brass ensemble practice', value: '19:15'}]},
        {kind: 'ask', say: 'When does my brass ensemble practice begin?', field: 'schedule', askRole: 'brass ensemble practice', forbid: ['Bolzano']},
        {kind: 'ask', say: 'And which town hosts the indoor rowing clinic?', field: 'location', askRole: 'indoor rowing clinic', forbid: ['19:15']}
      ]
    },
    {
      id: 'indep-val-told-006',
      operations: [
        {kind: 'tell', say: 'Our lantern festival parade happens on Wednesday.', facts: [{field: 'schedule', role: 'lantern festival parade', value: 'Wednesday'}]},
        {kind: 'tell', say: 'The parade rehearsal lasts 75 minutes.', facts: [{field: 'duration', role: 'parade rehearsal', value: '75 minutes', numValue: 75, unit: 'minutes'}]},
        {kind: 'ask', say: 'How long does the parade rehearsal last?', field: 'duration', askRole: 'parade rehearsal', acceptExtra: ['1 hour 15 minutes']}
      ]
    },
    {
      id: 'indep-val-told-007',
      operations: [
        {kind: 'tell', say: 'My printmaking studio session is on Monday afternoon.', facts: [{field: 'schedule', role: 'printmaking studio session', value: 'Monday'}]},
        {kind: 'ask', say: 'Which day did I say my printmaking studio session is?', field: 'schedule', askRole: 'printmaking studio session', forbid: ['Wednesday']}
      ]
    },
    // Possessor + apposition relatives queried by kinship handle AND given name (8..15)
    {
      id: 'indep-val-told-008',
      operations: [
        {kind: 'tell', say: 'My uncle Matteo works as a luthier.', facts: [{field: 'work', role: 'Matteo', aliases: ['uncle'], value: 'luthier'}]},
        {kind: 'ask', say: "What is my uncle's job?", field: 'work', askRole: 'uncle'},
        {kind: 'ask', say: 'And what does Matteo do for work?', field: 'work', askRole: 'Matteo'}
      ]
    },
    {
      id: 'indep-val-told-009',
      operations: [
        {kind: 'tell', say: 'My aunt Soraya is a paediatrician in Klagenfurt.', facts: [
          {field: 'work', role: 'Soraya', aliases: ['aunt'], value: 'paediatrician'},
          {field: 'city', role: 'Soraya', aliases: ['aunt'], value: 'Klagenfurt'}
        ]},
        {kind: 'ask', say: 'What profession is my aunt in?', field: 'work', askRole: 'aunt'},
        {kind: 'ask', say: 'Which town does Soraya live in?', field: 'city', askRole: 'Soraya'}
      ]
    },
    {
      id: 'indep-val-told-010',
      operations: [
        {kind: 'tell', say: 'My brother Niklas earns his living as an hydrologist.', facts: [{field: 'work', role: 'Niklas', aliases: ['brother'], value: 'hydrologist'}]},
        {kind: 'tell', say: 'My cousin Chiara lives in Sintra.', facts: [{field: 'city', role: 'Chiara', aliases: ['cousin'], value: 'Sintra'}]},
        {kind: 'ask', say: "What is my brother's occupation?", field: 'work', askRole: 'brother', forbid: ['Sintra']}
      ]
    },
    {
      id: 'indep-val-told-011',
      operations: [
        {kind: 'tell', say: 'Our sister Beatrice works as a stone restorer.', facts: [{field: 'work', role: 'Beatrice', aliases: ['sister'], value: 'stone restorer'}]},
        {kind: 'ask', say: 'What does Beatrice do?', field: 'work', askRole: 'Beatrice', acceptExtra: ['restorer']}
      ]
    },
    {
      id: 'indep-val-told-012',
      operations: [
        {kind: 'tell', say: 'My grandfather Viktor enjoys beekeeping in Passau.', facts: [
          {field: 'hobby', role: 'Viktor', aliases: ['grandfather'], value: 'beekeeping'},
          {field: 'city', role: 'Viktor', aliases: ['grandfather'], value: 'Passau'}
        ]},
        {kind: 'ask', say: "What is my grandfather's hobby?", field: 'hobby', askRole: 'grandfather', forbid: ['Passau']}
      ]
    },
    {
      id: 'indep-val-told-013',
      operations: [
        {kind: 'tell', say: 'My niece Amara is a glassblower.', facts: [{field: 'work', role: 'Amara', aliases: ['niece'], value: 'glassblower'}]},
        {kind: 'ask', say: 'What job does my niece have?', field: 'work', askRole: 'niece'}
      ]
    },
    {
      id: 'indep-val-told-014',
      operations: [
        {kind: 'tell', say: 'My nephew Kieran studies in Girona and plays water polo.', facts: [
          {field: 'city', role: 'Kieran', aliases: ['nephew'], value: 'Girona'},
          {field: 'hobby', role: 'Kieran', aliases: ['nephew'], value: 'water polo'}
        ]},
        {kind: 'ask', say: 'Where is my nephew based?', field: 'city', askRole: 'nephew'}
      ]
    },
    {
      id: 'indep-val-told-015',
      operations: [
        {kind: 'tell', say: 'My mother Freja works as an audiologist.', facts: [{field: 'work', role: 'Freja', aliases: ['mother'], value: 'audiologist'}]},
        {kind: 'ask', say: "What is Freja's profession?", field: 'work', askRole: 'Freja'}
      ]
    },
    // Children's & family ages (16..19)
    {
      id: 'indep-val-told-016',
      operations: [
        {kind: 'tell', say: 'My daughter Iris turned nine last week.', facts: [{field: 'age', role: 'Iris', aliases: ['daughter'], value: '9', numValue: 9}]},
        {kind: 'tell', say: 'Our son Leo is twelve years old.', facts: [{field: 'age', role: 'Leo', aliases: ['son'], value: '12', numValue: 12}]},
        {kind: 'ask', say: 'How old is Iris?', field: 'age', askRole: 'Iris', forbid: ['12', 'twelve']}
      ]
    },
    {
      id: 'indep-val-told-017',
      operations: [
        {kind: 'tell', say: 'My son Leo is eleven and my daughter Noor is seven.', facts: [
          {field: 'age', role: 'Leo', aliases: ['son'], value: '11', numValue: 11},
          {field: 'age', role: 'Noor', aliases: ['daughter'], value: '7', numValue: 7}
        ]},
        {kind: 'ask', say: "What is my daughter's age?", field: 'age', askRole: 'daughter', forbid: ['11', 'eleven']}
      ]
    },
    {
      id: 'indep-val-told-018',
      operations: [
        {kind: 'tell', say: 'My youngest brother Emil is twenty-four.', facts: [{field: 'age', role: 'Emil', aliases: ['brother', 'youngest brother'], value: '24', numValue: 24}]},
        {kind: 'ask', say: 'How old is Emil?', field: 'age', askRole: 'Emil'}
      ]
    },
    {
      id: 'indep-val-told-019',
      operations: [
        {kind: 'tell', say: 'Our twin niece Daria is six years old.', facts: [{field: 'age', role: 'Daria', aliases: ['niece'], value: '6', numValue: 6}]},
        {kind: 'ask', say: 'How old is our niece Daria?', field: 'age', askRole: 'Daria'}
      ]
    },
    // Departure times & durations (20..23)
    {
      id: 'indep-val-told-020',
      operations: [
        {kind: 'tell', say: 'The coastal catamaran departs at 07:35.', facts: [{field: 'schedule', role: 'coastal catamaran', value: '07:35'}]},
        {kind: 'tell', say: 'The sea crossing takes 55 minutes.', facts: [{field: 'duration', role: 'sea crossing', value: '55 minutes', numValue: 55, unit: 'minutes'}]},
        {kind: 'ask', say: 'What time does the coastal catamaran leave?', field: 'schedule', askRole: 'coastal catamaran', acceptExtra: ['7:35'], forbid: ['55']}
      ]
    },
    {
      id: 'indep-val-told-021',
      operations: [
        {kind: 'tell', say: 'My night sleeper train leaves at 21:10 and the ride lasts 6 hours.', facts: [
          {field: 'schedule', role: 'night sleeper train', value: '21:10'},
          {field: 'duration', role: 'ride', value: '6 hours', numValue: 6, unit: 'hours'}
        ]},
        {kind: 'ask', say: 'How long does the ride last?', field: 'duration', askRole: 'ride', forbid: ['21:10']}
      ]
    },
    {
      id: 'indep-val-told-022',
      operations: [
        {kind: 'tell', say: 'The valley funicular departs at 10:05.', facts: [{field: 'schedule', role: 'valley funicular', value: '10:05'}]},
        {kind: 'ask', say: 'When does the valley funicular depart?', field: 'schedule', askRole: 'valley funicular'}
      ]
    },
    {
      id: 'indep-val-told-023',
      operations: [
        {kind: 'tell', say: 'Our pottery kiln firing takes 4 hours.', facts: [{field: 'duration', role: 'pottery kiln firing', value: '4 hours', numValue: 4, unit: 'hours'}]},
        {kind: 'ask', say: 'What is the duration of our pottery kiln firing?', field: 'duration', askRole: 'pottery kiln firing'}
      ]
    },
    // Monthly rents, parking levels, & possessions (24..30)
    {
      id: 'indep-val-told-024',
      operations: [
        {kind: 'tell', say: 'Our attic flat rent is 840 euros per month.', facts: [{field: 'quantity', role: 'attic flat rent', aliases: ['rent', 'flat rent'], value: '840 euros', numValue: 840, unit: 'euros'}]},
        {kind: 'tell', say: 'My bicycle locker fee is 15 euros.', facts: [{field: 'quantity', role: 'bicycle locker fee', value: '15 euros', numValue: 15, unit: 'euros'}]},
        {kind: 'ask', say: 'How much is our attic flat rent?', field: 'quantity', askRole: 'attic flat rent', forbid: ['15']}
      ]
    },
    {
      id: 'indep-val-told-025',
      operations: [
        {kind: 'tell', say: 'I left our station wagon on parking level B3.', facts: [{field: 'location', role: 'station wagon', aliases: ['car'], value: 'level B3'}]},
        {kind: 'ask', say: 'Which parking level did I leave our station wagon on?', field: 'location', askRole: 'station wagon', acceptExtra: ['B3']}
      ]
    },
    {
      id: 'indep-val-told-026',
      operations: [
        {kind: 'tell', say: 'My visitor scooter is parked on deck P2.', facts: [{field: 'location', role: 'visitor scooter', value: 'deck P2'}]},
        {kind: 'tell', say: 'My spare helmet is stored in locker 18.', facts: [{field: 'location', role: 'spare helmet', value: 'locker 18'}]},
        {kind: 'ask', say: 'Where is my visitor scooter parked?', field: 'location', askRole: 'visitor scooter', acceptExtra: ['P2'], forbid: ['18']}
      ]
    },
    {
      id: 'indep-val-told-027',
      operations: [
        {kind: 'tell', say: 'My folding umbrella is burgundy.', facts: [{field: 'preference', role: 'folding umbrella', value: 'burgundy'}]},
        {kind: 'tell', say: 'My travel thermos is brushed copper.', facts: [{field: 'preference', role: 'travel thermos', value: 'brushed copper'}]},
        {kind: 'ask', say: 'What colour is my folding umbrella?', field: 'preference', askRole: 'folding umbrella', forbid: ['copper']}
      ]
    },
    {
      id: 'indep-val-told-028',
      operations: [
        {kind: 'tell', say: 'I keep my spare house key inside the terracotta pot.', facts: [{field: 'location', role: 'spare house key', value: 'terracotta pot'}]},
        {kind: 'ask', say: 'Where do I keep my spare house key?', field: 'location', askRole: 'spare house key'}
      ]
    },
    {
      id: 'indep-val-told-029',
      operations: [
        {kind: 'tell', say: 'Our workshop lease costs 690 euros a month.', facts: [{field: 'quantity', role: 'workshop lease', value: '690 euros', numValue: 690, unit: 'euros'}]},
        {kind: 'ask', say: 'How much does our workshop lease cost?', field: 'quantity', askRole: 'workshop lease'}
      ]
    },
    {
      id: 'indep-val-told-030',
      operations: [
        {kind: 'tell', say: 'My canvas rucksack holds a brass compass.', facts: [{field: 'preference', role: 'canvas rucksack', value: 'brass compass'}]},
        {kind: 'ask', say: 'What is inside my canvas rucksack?', field: 'preference', askRole: 'canvas rucksack', acceptExtra: ['compass']}
      ]
    }
  ]

  return specs.map(s => simulateFactConversation({...s, slice: 'natural_told_facts'}))
}

// ============================================================================
// 2. SLICE 2 — Implicit Two-Turn Corrections (25 Multi-Turn Conversations)
// ============================================================================
function buildSlice2ImplicitCorrections() {
  const specs = [
    // Days (1..5)
    {
      id: 'indep-val-corr-001',
      operations: [
        {kind: 'tell', say: 'My calligraphy circle meets on Monday.', facts: [{field: 'schedule', role: 'calligraphy circle', value: 'Monday'}]},
        {kind: 'correct', say: 'Actually, it meets on Wednesday.', field: 'schedule', targetRole: 'calligraphy circle', newValue: 'Wednesday'},
        {kind: 'ask', say: 'Which day does my calligraphy circle meet?', field: 'schedule', askRole: 'calligraphy circle', forbid: ['Monday']}
      ]
    },
    {
      id: 'indep-val-corr-002',
      operations: [
        {kind: 'tell', say: 'Our badminton match is on Tuesday, and the court is in Haarlem.', facts: [
          {field: 'schedule', role: 'badminton match', value: 'Tuesday'},
          {field: 'location', role: 'court', value: 'Haarlem'}
        ]},
        {kind: 'correct', say: 'Sorry, I meant Saturday for the match.', field: 'schedule', targetRole: 'badminton match', newValue: 'Saturday'},
        {kind: 'ask', say: 'What day is our badminton match on now?', field: 'schedule', askRole: 'badminton match', forbid: ['Tuesday']}
      ]
    },
    {
      id: 'indep-val-corr-003',
      operations: [
        {kind: 'tell', say: 'The violin recital is scheduled for Thursday.', facts: [{field: 'schedule', role: 'violin recital', value: 'Thursday'}]},
        {kind: 'correct', say: "No, it's on Sunday.", field: 'schedule', targetRole: 'violin recital', newValue: 'Sunday'},
        {kind: 'ask', say: 'When is the violin recital?', field: 'schedule', askRole: 'violin recital', forbid: ['Thursday']}
      ]
    },
    {
      id: 'indep-val-corr-004',
      operations: [
        {kind: 'tell', say: 'My dentist checkup is on Friday.', facts: [{field: 'schedule', role: 'dentist checkup', value: 'Friday'}]},
        {kind: 'correct', say: 'Make that Tuesday instead.', field: 'schedule', targetRole: 'dentist checkup', newValue: 'Tuesday'},
        {kind: 'ask', say: 'Which day is my dentist checkup?', field: 'schedule', askRole: 'dentist checkup', forbid: ['Friday']}
      ]
    },
    {
      id: 'indep-val-corr-005',
      operations: [
        {kind: 'tell', say: 'Our street market stall opens on Saturday.', facts: [{field: 'schedule', role: 'street market stall', value: 'Saturday'}]},
        {kind: 'correct', say: 'Actually, Friday.', field: 'schedule', targetRole: 'street market stall', newValue: 'Friday'},
        {kind: 'ask', say: 'What day does our street market stall open?', field: 'schedule', askRole: 'street market stall', forbid: ['Saturday']}
      ]
    },
    // Places (6..10)
    {
      id: 'indep-val-corr-006',
      operations: [
        {kind: 'tell', say: 'The ceramics symposium is in Cremona.', facts: [{field: 'location', role: 'ceramics symposium', value: 'Cremona'}]},
        {kind: 'correct', say: 'Sorry, I meant Bamberg.', field: 'location', targetRole: 'ceramics symposium', newValue: 'Bamberg'},
        {kind: 'ask', say: 'Where is the ceramics symposium taking place?', field: 'location', askRole: 'ceramics symposium', forbid: ['Cremona']}
      ]
    },
    {
      id: 'indep-val-corr-007',
      operations: [
        {kind: 'tell', say: 'My cousin Gael lives in Kalmar and works as a surveyor.', facts: [
          {field: 'city', role: 'Gael', aliases: ['cousin'], value: 'Kalmar'},
          {field: 'work', role: 'Gael', aliases: ['cousin'], value: 'surveyor'}
        ]},
        {kind: 'correct', say: "No, it's in Aalesund that he lives.", field: 'city', targetRole: 'Gael', newValue: 'Aalesund'},
        {kind: 'ask', say: 'Which town does Gael live in?', field: 'city', askRole: 'Gael', forbid: ['Kalmar']},
        {kind: 'ask', say: 'And what is his job?', field: 'work', askRole: 'Gael'}
      ]
    },
    {
      id: 'indep-val-corr-008',
      operations: [
        {kind: 'tell', say: 'Our choir retreat is in Mostar.', facts: [{field: 'location', role: 'choir retreat', value: 'Mostar'}]},
        {kind: 'correct', say: 'Actually, it is in Pecs.', field: 'location', targetRole: 'choir retreat', newValue: 'Pecs'},
        {kind: 'ask', say: 'Where is our choir retreat?', field: 'location', askRole: 'choir retreat', forbid: ['Mostar']}
      ]
    },
    {
      id: 'indep-val-corr-009',
      operations: [
        {kind: 'tell', say: 'I parked the van on level B1.', facts: [{field: 'location', role: 'van', value: 'level B1'}]},
        {kind: 'correct', say: 'Sorry, I meant level B4.', field: 'location', targetRole: 'van', newValue: 'level B4'},
        {kind: 'ask', say: 'Which level is the van parked on?', field: 'location', askRole: 'van', acceptExtra: ['B4'], forbid: ['B1']}
      ]
    },
    {
      id: 'indep-val-corr-010',
      operations: [
        {kind: 'tell', say: 'These days I live in Alghero.', facts: [{field: 'city', role: '', value: 'Alghero'}]},
        {kind: 'correct', say: 'Make that Rethymno.', field: 'city', targetRole: '', newValue: 'Rethymno'},
        {kind: 'ask', say: 'Where do I live?', field: 'city', askRole: '', forbid: ['Alghero']}
      ]
    },
    // Times (11..15)
    {
      id: 'indep-val-corr-011',
      operations: [
        {kind: 'tell', say: 'Our airport shuttle departs at 06:30.', facts: [{field: 'schedule', role: 'airport shuttle', value: '06:30'}]},
        {kind: 'correct', say: 'Actually, 07:15.', field: 'schedule', targetRole: 'airport shuttle', newValue: '07:15'},
        {kind: 'ask', say: 'What time does our airport shuttle depart?', field: 'schedule', askRole: 'airport shuttle', acceptExtra: ['7:15'], forbid: ['06:30', '6:30']}
      ]
    },
    {
      id: 'indep-val-corr-012',
      operations: [
        {kind: 'tell', say: 'The museum tour begins at 10:00.', facts: [{field: 'schedule', role: 'museum tour', value: '10:00'}]},
        {kind: 'correct', say: "No, it's at 11:30.", field: 'schedule', targetRole: 'museum tour', newValue: '11:30'},
        {kind: 'ask', say: 'When does the museum tour begin?', field: 'schedule', askRole: 'museum tour', forbid: ['10:00']}
      ]
    },
    {
      id: 'indep-val-corr-013',
      operations: [
        {kind: 'tell', say: 'My physiotherapy appointment is at 14:20.', facts: [{field: 'schedule', role: 'physiotherapy appointment', value: '14:20'}]},
        {kind: 'correct', say: 'Sorry, I meant 15:40.', field: 'schedule', targetRole: 'physiotherapy appointment', newValue: '15:40'},
        {kind: 'ask', say: 'At what time is my physiotherapy appointment?', field: 'schedule', askRole: 'physiotherapy appointment', acceptExtra: ['3:40'], forbid: ['14:20', '2:20']}
      ]
    },
    {
      id: 'indep-val-corr-014',
      operations: [
        {kind: 'tell', say: 'The harbour ferry sails at 08:50.', facts: [{field: 'schedule', role: 'harbour ferry', value: '08:50'}]},
        {kind: 'correct', say: 'Make that 09:25.', field: 'schedule', targetRole: 'harbour ferry', newValue: '09:25'},
        {kind: 'ask', say: 'When does the harbour ferry sail?', field: 'schedule', askRole: 'harbour ferry', acceptExtra: ['9:25'], forbid: ['08:50', '8:50']}
      ]
    },
    {
      id: 'indep-val-corr-015',
      operations: [
        {kind: 'tell', say: 'Our astronomy talk starts at 19:00 in Salamanca.', facts: [
          {field: 'schedule', role: 'astronomy talk', value: '19:00'},
          {field: 'location', role: 'astronomy talk', value: 'Salamanca'}
        ]},
        {kind: 'correct', say: 'Actually, it starts at 20:15.', field: 'schedule', targetRole: 'astronomy talk', newValue: '20:15'},
        {kind: 'ask', say: 'What time does our astronomy talk start?', field: 'schedule', askRole: 'astronomy talk', acceptExtra: ['8:15'], forbid: ['19:00']}
      ]
    },
    // Ages (16..19)
    {
      id: 'indep-val-corr-016',
      operations: [
        {kind: 'tell', say: 'My son Leo is ten years old.', facts: [{field: 'age', role: 'Leo', aliases: ['son'], value: '10', numValue: 10}]},
        {kind: 'correct', say: 'Actually, he is eleven.', field: 'age', targetRole: 'Leo', newValue: '11', newNumValue: 11},
        {kind: 'ask', say: 'How old is Leo?', field: 'age', askRole: 'Leo', forbid: ['10', 'ten']}
      ]
    },
    {
      id: 'indep-val-corr-017',
      operations: [
        {kind: 'tell', say: 'My niece Noor is eight.', facts: [{field: 'age', role: 'Noor', aliases: ['niece'], value: '8', numValue: 8}]},
        {kind: 'correct', say: 'Sorry, I meant nine.', field: 'age', targetRole: 'Noor', newValue: '9', newNumValue: 9},
        {kind: 'ask', say: "What is Noor's age?", field: 'age', askRole: 'Noor', forbid: ['8', 'eight']}
      ]
    },
    {
      id: 'indep-val-corr-018',
      operations: [
        {kind: 'tell', say: 'I am thirty-two years old.', facts: [{field: 'age', role: '', value: '32', numValue: 32}]},
        {kind: 'correct', say: "No, I'm thirty-three now.", field: 'age', targetRole: '', newValue: '33', newNumValue: 33},
        {kind: 'ask', say: 'How old am I?', field: 'age', askRole: '', acceptExtra: ['thirty-three', '33'], forbid: ['32', 'thirty-two']}
      ]
    },
    {
      id: 'indep-val-corr-019',
      operations: [
        {kind: 'tell', say: 'My brother Sander is twenty-eight.', facts: [{field: 'age', role: 'Sander', aliases: ['brother'], value: '28', numValue: 28}]},
        {kind: 'correct', say: 'Make that twenty-nine.', field: 'age', targetRole: 'Sander', newValue: '29', newNumValue: 29},
        {kind: 'ask', say: 'How old is my brother Sander?', field: 'age', askRole: 'Sander', acceptExtra: ['twenty-nine', '29'], forbid: ['28', 'twenty-eight']}
      ]
    },
    // People, jobs, & quantities/rents (20..25)
    {
      id: 'indep-val-corr-020',
      operations: [
        {kind: 'tell', say: 'My aunt Soraya works as a florist.', facts: [{field: 'work', role: 'Soraya', aliases: ['aunt'], value: 'florist'}]},
        {kind: 'correct', say: 'Actually, she is an optometrist.', field: 'work', targetRole: 'Soraya', newValue: 'optometrist'},
        {kind: 'ask', say: "What is my aunt's occupation?", field: 'work', askRole: 'aunt', forbid: ['florist']}
      ]
    },
    {
      id: 'indep-val-corr-021',
      operations: [
        {kind: 'tell', say: 'Our flat rent is 760 euros.', facts: [{field: 'quantity', role: 'flat rent', value: '760 euros', numValue: 760, unit: 'euros'}]},
        {kind: 'correct', say: 'Make that 810 euros.', field: 'quantity', targetRole: 'flat rent', newValue: '810 euros', newNumValue: 810, newUnit: 'euros'},
        {kind: 'ask', say: 'How much is our flat rent?', field: 'quantity', askRole: 'flat rent', forbid: ['760']}
      ]
    },
    {
      id: 'indep-val-corr-022',
      operations: [
        {kind: 'tell', say: 'The person leading the hike is Emil.', facts: [{field: 'name', role: 'hike leader', value: 'Emil'}]},
        {kind: 'correct', say: 'Sorry, I meant Sander is leading the hike.', field: 'name', targetRole: 'hike leader', newValue: 'Sander'},
        {kind: 'ask', say: 'Who is leading the hike?', field: 'name', askRole: 'hike leader', forbid: ['Emil']}
      ]
    },
    {
      id: 'indep-val-corr-023',
      operations: [
        {kind: 'tell', say: 'The pottery workshop lasts 45 minutes.', facts: [{field: 'duration', role: 'pottery workshop', value: '45 minutes', numValue: 45, unit: 'minutes'}]},
        {kind: 'correct', say: "No, it's 60 minutes.", field: 'duration', targetRole: 'pottery workshop', newValue: '60 minutes', newNumValue: 60, newUnit: 'minutes'},
        {kind: 'ask', say: 'How long is the pottery workshop?', field: 'duration', askRole: 'pottery workshop', acceptExtra: ['1 hour', 'one hour'], forbid: ['45']}
      ]
    },
    {
      id: 'indep-val-corr-024',
      operations: [
        {kind: 'tell', say: 'My uncle Matteo is a locksmith.', facts: [{field: 'work', role: 'Matteo', aliases: ['uncle'], value: 'locksmith'}]},
        {kind: 'correct', say: 'Sorry, I meant clockmaker.', field: 'work', targetRole: 'Matteo', newValue: 'clockmaker'},
        {kind: 'ask', say: 'What does Matteo do for a living?', field: 'work', askRole: 'Matteo', forbid: ['locksmith']}
      ]
    },
    {
      id: 'indep-val-corr-025',
      operations: [
        {kind: 'tell', say: 'You can call me Kieran.', facts: [{field: 'name', role: '', value: 'Kieran'}]},
        {kind: 'correct', say: 'Actually, call me Gael.', field: 'name', targetRole: '', newValue: 'Gael'},
        {kind: 'ask', say: 'What is my name?', field: 'name', askRole: '', forbid: ['Kieran']}
      ]
    }
  ]

  return specs.map(s => simulateFactConversation({...s, slice: 'implicit_corrections'}))
}

// ============================================================================
// 3. SLICE 3 — Story-Verb Arithmetic & Clock-Time Addition (25 Multi-Turn Convs)
// ============================================================================
function buildSlice3ArithmeticAndTime() {
  return [
    // Story-verb arithmetic (1..15)
    simulateStoryArithmetic({
      id: 'indep-val-calc-001',
      setupTurns: [{say: 'Sander bought 14 apricots at the harbour stall and ate 5 on the walk back.'}],
      questionSay: 'How many apricots does Sander have left?',
      op: 'sub', a: 14, b: 5, unit: 'apricots', entity: 'apricots'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-002',
      setupTurns: [{say: 'I carried 26 euros in my jacket pocket and spent 9 on hot lentil stew.'}],
      questionSay: 'How many euros remain in my pocket?',
      op: 'sub', a: 26, b: 9, unit: 'euros', entity: 'money'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-003',
      setupTurns: [{say: 'Beatrice picked 19 figs from the courtyard tree and gave away 7 to her neighbour.'}],
      questionSay: 'How many figs remain with Beatrice?',
      op: 'sub', a: 19, b: 7, unit: 'figs', entity: 'figs'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-004',
      setupTurns: [{say: 'Chiara baked 24 oat scones this morning and served 11 at tea.'}],
      questionSay: 'How many oat scones are left over?',
      op: 'sub', a: 24, b: 11, unit: 'scones', entity: 'oat scones'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-005',
      setupTurns: [{say: 'Niklas had 35 dollars in his wallet and paid 16 for a train pass.'}],
      questionSay: 'How many dollars does Niklas still have?',
      op: 'sub', a: 35, b: 16, unit: 'dollars', entity: 'dollars'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-006',
      setupTurns: [{say: 'Freja picked 12 tulips in the morning and picked 8 more before dusk.'}],
      questionSay: 'How many tulips did Freja pick altogether?',
      op: 'add', a: 12, b: 8, unit: 'tulips', entity: 'tulips'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-007',
      setupTurns: [{say: 'I saved 40 euros last month and earned 25 euros tutoring on Saturday.'}],
      questionSay: 'How many euros do I have in total now?',
      op: 'add', a: 40, b: 25, unit: 'euros', entity: 'euros'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-008',
      setupTurns: [{say: 'Matteo baked 16 cinnamon rolls first and then baked 9 extra rolls.'}],
      questionSay: 'What is the total number of rolls Matteo baked?',
      op: 'add', a: 16, b: 9, unit: 'rolls', entity: 'rolls'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-009',
      setupTurns: [{say: 'Soraya bought nine tangerines and ate three after lunch.'}],
      questionSay: 'How many tangerines are left?',
      op: 'sub', a: 9, b: 3, unit: 'tangerines', entity: 'tangerines'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-010',
      setupTurns: [{say: 'Viktor collected 22 pinecones and gave away 8 to his grandson.'}],
      questionSay: 'How many pinecones did Viktor keep?',
      op: 'sub', a: 22, b: 8, unit: 'pinecones', entity: 'pinecones'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-011',
      setupTurns: [{say: 'Amara arranged 5 trays with 6 ceramic cups on each tray.'}],
      questionSay: 'How many ceramic cups are on the trays altogether?',
      op: 'mul', a: 5, b: 6, unit: 'cups', entity: 'ceramic cups'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-012',
      setupTurns: [{say: 'We divided 28 walnuts equally among 4 bowls.'}],
      questionSay: 'How many walnuts went into each bowl?',
      op: 'div', a: 28, b: 4, unit: 'walnuts', entity: 'walnuts'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-013',
      setupTurns: [
        {say: 'My sister Daria runs a small bakery stand.', expectedFacts: [{subject: 'user', field: 'work', role: 'Daria', aliases: ['sister'], value: 'bakery'}]},
        {say: 'Today Daria baked 30 pretzels and sold 18 before noon.'}
      ],
      questionSay: 'How many pretzels did Daria have left at noon?',
      op: 'sub', a: 30, b: 18, unit: 'pretzels', entity: 'pretzels'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-014',
      setupTurns: [{say: 'Emil bought 11 postcards in Sintra and bought 7 more in Girona.'}],
      questionSay: 'How many postcards did Emil buy in all?',
      op: 'add', a: 11, b: 7, unit: 'postcards', entity: 'postcards'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-015',
      setupTurns: [{say: 'I had 50 euros, and I paid 19 euros for concert tickets.'}],
      questionSay: 'How many euros remain after buying the tickets?',
      op: 'sub', a: 50, b: 19, unit: 'euros', entity: 'euros'
    }),
    // Clock-time addition (16..25)
    simulateStoryArithmetic({
      id: 'indep-val-calc-016',
      setupTurns: [{say: 'The airport coach departs at 08:20 and the journey takes 45 minutes.'}],
      questionSay: 'At what time does the airport coach arrive?',
      op: 'time_add', a: '08:20', b: 45, unit: 'clock', entity: 'airport coach'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-017',
      setupTurns: [{say: 'Our mountain railcar leaves at 09:35 and the climb lasts 50 minutes.'}],
      questionSay: 'When do we reach the top?',
      op: 'time_add', a: '09:35', b: 50, unit: 'clock', entity: 'mountain railcar'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-018',
      setupTurns: [{say: 'The island ferry sails at 10:15 and the crossing takes 2 hours.'}],
      questionSay: 'What time does the ferry dock?',
      op: 'time_add', a: '10:15', b: 120, unit: 'clock', entity: 'island ferry'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-019',
      setupTurns: [{say: 'My pottery glazing class starts at 13:10 and runs for 35 minutes.'}],
      questionSay: 'What time does the class finish?',
      op: 'time_add', a: '13:10', b: 35, unit: 'clock', entity: 'pottery glazing class'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-020',
      setupTurns: [{say: 'The regional express leaves at 07:45 and takes 30 minutes to reach Bolzano.'}],
      questionSay: 'When does the regional express get to Bolzano?',
      op: 'time_add', a: '07:45', b: 30, unit: 'clock', entity: 'regional express'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-021',
      setupTurns: [{say: 'Our rye loaf begins baking at 11:05 and stays inside for 40 minutes.'}],
      questionSay: 'At what clock time should I lift the rye loaf out?',
      op: 'time_add', a: '11:05', b: 40, unit: 'clock', entity: 'bread dough'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-022',
      setupTurns: [{say: 'The chamber concert starts at 18:30 and lasts 1 hour.'}],
      questionSay: 'When does the chamber concert end?',
      op: 'time_add', a: '18:30', b: 60, unit: 'clock', entity: 'chamber concert'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-023',
      setupTurns: [{say: 'My morning tram leaves at 08:10 and the ride takes 25 minutes.'}],
      questionSay: 'When do I arrive at my stop?',
      op: 'time_add', a: '08:10', b: 25, unit: 'clock', entity: 'morning tram'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-024',
      setupTurns: [{say: 'The guided cave walk begins at 14:15 and takes 55 minutes.'}],
      questionSay: 'What time is the cave walk over?',
      op: 'time_add', a: '14:15', b: 55, unit: 'clock', entity: 'guided cave walk'
    }),
    simulateStoryArithmetic({
      id: 'indep-val-calc-025',
      setupTurns: [{say: 'Our shuttle bus departs at 09:50 and the trip lasts 35 minutes.'}],
      questionSay: 'What time will the shuttle bus arrive?',
      op: 'time_add', a: '09:50', b: 35, unit: 'clock', entity: 'shuttle bus'
    })
  ]
}

// ============================================================================
// 4. SLICE 4 — Chained & Inverse Comparatives (25 Multi-Turn Conversations)
// ============================================================================
function buildSlice4Comparatives() {
  return [
    // older / younger (1..4)
    simulateComparativeChain({
      id: 'indep-val-comp-001',
      axis: 'age',
      greaterEdges: [['Viktor', 'Matteo'], ['Matteo', 'Emil']],
      premiseTurns: [
        {say: 'Viktor is older than Matteo.', premises: [{rel: 'more_than', subject: 'Viktor', object: 'Matteo', prop: 'older'}]},
        {say: 'And Matteo is older than Emil.', premises: [{rel: 'more_than', subject: 'Matteo', object: 'Emil', prop: 'older'}]}
      ],
      query: {kind: 'polar', say: 'Is Emil younger than Viktor?', subject: 'Emil', object: 'Viktor', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-002',
      axis: 'age',
      greaterEdges: [['Soraya', 'Beatrice'], ['Beatrice', 'Iris']],
      premiseTurns: [
        {say: 'Soraya is older than Beatrice, and Beatrice is older than Iris.', premises: [
          {rel: 'more_than', subject: 'Soraya', object: 'Beatrice', prop: 'older'},
          {rel: 'more_than', subject: 'Beatrice', object: 'Iris', prop: 'older'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is Soraya younger than Iris?', subject: 'Soraya', object: 'Iris', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-003',
      axis: 'age',
      greaterEdges: [['Niklas', 'Kieran']],
      premiseTurns: [
        {say: 'Niklas is older than Kieran.', premises: [{rel: 'more_than', subject: 'Niklas', object: 'Kieran', prop: 'older'}]}
      ],
      query: {kind: 'wh_pair', say: 'Between Niklas and Kieran, who is younger?', candA: 'Niklas', candB: 'Kieran', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-004',
      axis: 'age',
      greaterEdges: [['Freja', 'Chiara'], ['Chiara', 'Amara'], ['Amara', 'Noor']],
      premiseTurns: [
        {say: 'Freja is older than Chiara, and Chiara is older than Amara.', premises: [
          {rel: 'more_than', subject: 'Freja', object: 'Chiara', prop: 'older'},
          {rel: 'more_than', subject: 'Chiara', object: 'Amara', prop: 'older'}
        ]},
        {say: 'Amara is also older than Noor.', premises: [{rel: 'more_than', subject: 'Amara', object: 'Noor', prop: 'older'}]}
      ],
      query: {kind: 'polar', say: 'Is Noor younger than Freja?', subject: 'Noor', object: 'Freja', direction: 'down'}
    }),
    // taller / shorter (5..8)
    simulateComparativeChain({
      id: 'indep-val-comp-005',
      axis: 'height',
      greaterEdges: [['Sander', 'Gael'], ['Gael', 'Leo']],
      premiseTurns: [
        {say: 'Sander is taller than Gael.', premises: [{rel: 'more_than', subject: 'Sander', object: 'Gael', prop: 'taller'}]},
        {say: 'Gael is taller than Leo.', premises: [{rel: 'more_than', subject: 'Gael', object: 'Leo', prop: 'taller'}]}
      ],
      query: {kind: 'polar', say: 'Is Leo shorter than Sander?', subject: 'Leo', object: 'Sander', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-006',
      axis: 'height',
      greaterEdges: [['Daria', 'Beatrice'], ['Beatrice', 'Amara']],
      premiseTurns: [
        {say: 'Beatrice is shorter than Daria, and Amara is shorter than Beatrice.', premises: [
          {rel: 'more_than', subject: 'Beatrice', object: 'Daria', prop: 'shorter'},
          {rel: 'more_than', subject: 'Amara', object: 'Beatrice', prop: 'shorter'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is Daria taller than Amara?', subject: 'Daria', object: 'Amara', direction: 'up'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-007',
      axis: 'height',
      greaterEdges: [['Emil', 'Matteo'], ['Matteo', 'Kieran']],
      premiseTurns: [
        {say: 'Emil is taller than Matteo, while Matteo is taller than Kieran.', premises: [
          {rel: 'more_than', subject: 'Emil', object: 'Matteo', prop: 'taller'},
          {rel: 'more_than', subject: 'Matteo', object: 'Kieran', prop: 'taller'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is Kieran taller than Emil?', subject: 'Kieran', object: 'Emil', direction: 'up'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-008',
      axis: 'height',
      greaterEdges: [['cypress', 'olive tree'], ['olive tree', 'lilac bush']],
      premiseTurns: [
        {say: 'In our yard, the cypress is taller than the olive tree.', premises: [{rel: 'more_than', subject: 'cypress', object: 'olive tree', prop: 'taller'}]},
        {say: 'The olive tree is taller than the lilac bush.', premises: [{rel: 'more_than', subject: 'olive tree', object: 'lilac bush', prop: 'taller'}]}
      ],
      query: {kind: 'polar', say: 'Is the lilac bush shorter than the cypress?', subject: 'lilac bush', object: 'cypress', direction: 'down'}
    }),
    // heavier / lighter (9..11)
    simulateComparativeChain({
      id: 'indep-val-comp-009',
      axis: 'weight',
      greaterEdges: [['iron skillet', 'copper pot'], ['copper pot', 'tin mug']],
      premiseTurns: [
        {say: 'The iron skillet is heavier than the copper pot.', premises: [{rel: 'more_than', subject: 'iron skillet', object: 'copper pot', prop: 'heavier'}]},
        {say: 'The copper pot is heavier than the tin mug.', premises: [{rel: 'more_than', subject: 'copper pot', object: 'tin mug', prop: 'heavier'}]}
      ],
      query: {kind: 'polar', say: 'Is the tin mug lighter than the iron skillet?', subject: 'tin mug', object: 'iron skillet', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-010',
      axis: 'weight',
      greaterEdges: [['oak chest', 'walnut stool'], ['walnut stool', 'wicker basket'], ['wicker basket', 'linen pouch']],
      premiseTurns: [
        {say: 'The oak chest is heavier than the walnut stool, and the walnut stool is heavier than the wicker basket.', premises: [
          {rel: 'more_than', subject: 'oak chest', object: 'walnut stool', prop: 'heavier'},
          {rel: 'more_than', subject: 'walnut stool', object: 'wicker basket', prop: 'heavier'}
        ]},
        {say: 'Also, the wicker basket is heavier than the linen pouch.', premises: [{rel: 'more_than', subject: 'wicker basket', object: 'linen pouch', prop: 'heavier'}]}
      ],
      query: {kind: 'polar', say: 'Is the oak chest lighter than the linen pouch?', subject: 'oak chest', object: 'linen pouch', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-011',
      axis: 'weight',
      greaterEdges: [['granite slab', 'brick tile']],
      premiseTurns: [
        {say: 'The brick tile is lighter than the granite slab.', premises: [{rel: 'more_than', subject: 'brick tile', object: 'granite slab', prop: 'lighter'}]}
      ],
      query: {kind: 'polar', say: 'Is the granite slab heavier than the brick tile?', subject: 'granite slab', object: 'brick tile', direction: 'up'}
    }),
    // earlier / later (12..14)
    simulateComparativeChain({
      id: 'indep-val-comp-012',
      axis: 'time',
      greaterEdges: [['Freja', 'Niklas'], ['Niklas', 'Sander']],
      premiseTurns: [
        {say: 'Freja arrived earlier than Niklas.', premises: [{rel: 'more_than', subject: 'Freja', object: 'Niklas', prop: 'earlier'}]},
        {say: 'Niklas arrived earlier than Sander.', premises: [{rel: 'more_than', subject: 'Niklas', object: 'Sander', prop: 'earlier'}]}
      ],
      query: {kind: 'polar', say: 'Did Sander arrive later than Freja?', subject: 'Sander', object: 'Freja', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-013',
      axis: 'time',
      greaterEdges: [['milk train', 'harbour bus'], ['harbour bus', 'market van']],
      premiseTurns: [
        {say: 'The milk train leaves earlier than the harbour bus, and the harbour bus leaves earlier than the market van.', premises: [
          {rel: 'more_than', subject: 'milk train', object: 'harbour bus', prop: 'earlier'},
          {rel: 'more_than', subject: 'harbour bus', object: 'market van', prop: 'earlier'}
        ]}
      ],
      query: {kind: 'polar', say: 'Does the milk train leave later than the market van?', subject: 'milk train', object: 'market van', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-014',
      axis: 'time',
      greaterEdges: [['Chiara', 'Gael']],
      premiseTurns: [
        {say: 'Gael finished later than Chiara.', premises: [{rel: 'more_than', subject: 'Gael', object: 'Chiara', prop: 'later'}]}
      ],
      query: {kind: 'polar', say: 'Did Chiara finish earlier than Gael?', subject: 'Chiara', object: 'Gael', direction: 'up'}
    }),
    // before / after (15..18)
    simulateComparativeChain({
      id: 'indep-val-comp-015',
      axis: 'temporal_order',
      greaterEdges: [['soundcheck', 'overture'], ['overture', 'intermission']],
      premiseTurns: [
        {say: 'The soundcheck happens before the overture.', premises: [{rel: 'before', subject: 'soundcheck', object: 'overture'}]},
        {say: 'The overture comes before the intermission.', premises: [{rel: 'before', subject: 'overture', object: 'intermission'}]}
      ],
      query: {kind: 'polar', say: 'Is the intermission after the soundcheck?', subject: 'intermission', object: 'soundcheck', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-016',
      axis: 'temporal_order',
      greaterEdges: [['primer', 'basecoat'], ['basecoat', 'varnish'], ['varnish', 'polishing']],
      premiseTurns: [
        {say: 'You apply the primer before the basecoat, and the basecoat before the varnish.', premises: [
          {rel: 'before', subject: 'primer', object: 'basecoat'},
          {rel: 'before', subject: 'basecoat', object: 'varnish'}
        ]},
        {say: 'The varnish goes on before the polishing.', premises: [{rel: 'before', subject: 'varnish', object: 'polishing'}]}
      ],
      query: {kind: 'polar', say: 'Does the polishing come after the primer?', subject: 'polishing', object: 'primer', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-017',
      axis: 'temporal_order',
      greaterEdges: [['registration', 'keynote'], ['keynote', 'banquet']],
      premiseTurns: [
        {say: 'The keynote is after registration, and the banquet is after the keynote.', premises: [
          {rel: 'after', subject: 'keynote', object: 'registration'},
          {rel: 'after', subject: 'banquet', object: 'keynote'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is registration before the banquet?', subject: 'registration', object: 'banquet', direction: 'up'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-018',
      axis: 'temporal_order',
      greaterEdges: [['warmup', 'sprint'], ['sprint', 'cooldown']],
      premiseTurns: [
        {say: 'The warmup is before the sprint, and the sprint is before the cooldown.', premises: [
          {rel: 'before', subject: 'warmup', object: 'sprint'},
          {rel: 'before', subject: 'sprint', object: 'cooldown'}
        ]}
      ],
      query: {kind: 'polar', say: 'Does the warmup happen after the cooldown?', subject: 'warmup', object: 'cooldown', direction: 'down'}
    }),
    // longer / shorter (19..21)
    simulateComparativeChain({
      id: 'indep-val-comp-019',
      axis: 'length',
      greaterEdges: [['fjord tunnel', 'ridge viaduct'], ['ridge viaduct', 'canal footbridge']],
      premiseTurns: [
        {say: 'The fjord tunnel is longer than the ridge viaduct.', premises: [{rel: 'more_than', subject: 'fjord tunnel', object: 'ridge viaduct', prop: 'longer'}]},
        {say: 'The ridge viaduct is longer than the canal footbridge.', premises: [{rel: 'more_than', subject: 'ridge viaduct', object: 'canal footbridge', prop: 'longer'}]}
      ],
      query: {kind: 'polar', say: 'Is the canal footbridge shorter than the fjord tunnel?', subject: 'canal footbridge', object: 'fjord tunnel', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-020',
      axis: 'length',
      greaterEdges: [['coastal path', 'orchard lane'], ['orchard lane', 'garden alley']],
      premiseTurns: [
        {say: 'The coastal path is longer than the orchard lane, and the orchard lane is longer than the garden alley.', premises: [
          {rel: 'more_than', subject: 'coastal path', object: 'orchard lane', prop: 'longer'},
          {rel: 'more_than', subject: 'orchard lane', object: 'garden alley', prop: 'longer'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is the coastal path shorter than the garden alley?', subject: 'coastal path', object: 'garden alley', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-021',
      axis: 'length',
      greaterEdges: [['linen curtain', 'lace valance']],
      premiseTurns: [
        {say: 'The lace valance is shorter than the linen curtain.', premises: [{rel: 'more_than', subject: 'lace valance', object: 'linen curtain', prop: 'shorter'}]}
      ],
      query: {kind: 'polar', say: 'Is the linen curtain longer than the lace valance?', subject: 'linen curtain', object: 'lace valance', direction: 'up'}
    }),
    // cheaper / pricier & faster / slower + unlinked unknown (22..25)
    simulateComparativeChain({
      id: 'indep-val-comp-022',
      axis: 'cost',
      greaterEdges: [['wool overcoat', 'linen blazer'], ['linen blazer', 'cotton vest']],
      premiseTurns: [
        {say: 'The wool overcoat is pricier than the linen blazer.', premises: [{rel: 'more_than', subject: 'wool overcoat', object: 'linen blazer', prop: 'pricier'}]},
        {say: 'The linen blazer is pricier than the cotton vest.', premises: [{rel: 'more_than', subject: 'linen blazer', object: 'cotton vest', prop: 'pricier'}]}
      ],
      query: {kind: 'polar', say: 'Is the cotton vest cheaper than the wool overcoat?', subject: 'cotton vest', object: 'wool overcoat', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-023',
      axis: 'cost',
      greaterEdges: [['leather satchel', 'canvas briefcase'], ['canvas briefcase', 'nylon pouch']],
      premiseTurns: [
        {say: 'The nylon pouch is cheaper than the canvas briefcase, and the canvas briefcase is cheaper than the leather satchel.', premises: [
          {rel: 'more_than', subject: 'nylon pouch', object: 'canvas briefcase', prop: 'cheaper'},
          {rel: 'more_than', subject: 'canvas briefcase', object: 'leather satchel', prop: 'cheaper'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is the leather satchel pricier than the nylon pouch?', subject: 'leather satchel', object: 'nylon pouch', direction: 'up'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-024',
      axis: 'cost',
      greaterEdges: [['espresso machine', 'burr grinder'], ['burr grinder', 'pour kettle']],
      premiseTurns: [
        {say: 'The espresso machine is pricier than the burr grinder, and the burr grinder is pricier than the pour kettle.', premises: [
          {rel: 'more_than', subject: 'espresso machine', object: 'burr grinder', prop: 'pricier'},
          {rel: 'more_than', subject: 'burr grinder', object: 'pour kettle', prop: 'pricier'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is the espresso machine cheaper than the pour kettle?', subject: 'espresso machine', object: 'pour kettle', direction: 'down'}
    }),
    simulateComparativeChain({
      id: 'indep-val-comp-025',
      axis: 'height',
      greaterEdges: [['Sander', 'Matteo'], ['Matteo', 'Emil']],
      premiseTurns: [
        {say: 'Sander is taller than Matteo, and Matteo is taller than Emil.', premises: [
          {rel: 'more_than', subject: 'Sander', object: 'Matteo', prop: 'taller'},
          {rel: 'more_than', subject: 'Matteo', object: 'Emil', prop: 'taller'}
        ]}
      ],
      query: {kind: 'polar', say: 'Is Viktor taller than Sander?', subject: 'Viktor', object: 'Sander', direction: 'up'}
    })
  ]
}

// ============================================================================
// 5. SLICE 5 — Word-Described Graphs (25 Multi-Turn Conversations)
// ============================================================================
function buildSlice5WordGraphs() {
  return [
    // 2-hop & 3-hop reachable ('yes') with connected to / leads to / links to / flies to & coordinated endpoints (1..15)
    simulateWordGraph({
      id: 'indep-val-graph-001',
      posEdges: [['Salamanca', 'Valladolid'], ['Valladolid', 'Burgos']],
      premiseTurns: [
        {say: 'Salamanca is connected to Valladolid.', premises: [{rel: 'connected_to', subject: 'Salamanca', object: 'Valladolid', polarity: 'pos'}]},
        {say: 'Valladolid is connected to Burgos.', premises: [{rel: 'connected_to', subject: 'Valladolid', object: 'Burgos', polarity: 'pos'}]}
      ],
      query: {say: 'Can I travel from Salamanca to Burgos?', from: 'Salamanca', to: 'Burgos'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-002',
      posEdges: [['Bolzano', 'Brixen'], ['Brixen', 'Innichen'], ['Innichen', 'Lienz']],
      premiseTurns: [
        {say: 'Bolzano links to Brixen, and Brixen links to Innichen.', premises: [
          {rel: 'connected_to', subject: 'Bolzano', object: 'Brixen', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Brixen', object: 'Innichen', polarity: 'pos'}
        ]},
        {say: 'Innichen leads to Lienz.', premises: [{rel: 'connected_to', subject: 'Innichen', object: 'Lienz', polarity: 'pos'}]}
      ],
      query: {say: 'Is it possible to get from Bolzano to Lienz?', from: 'Bolzano', to: 'Lienz'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-003',
      posEdges: [['Harbour Quay', 'Cedar Pier'], ['Harbour Quay', 'Lighthouse Cove'], ['Lighthouse Cove', 'Seal Island']],
      premiseTurns: [
        {say: 'Harbour Quay connects to Cedar Pier and Lighthouse Cove.', premises: [
          {rel: 'connected_to', subject: 'Harbour Quay', object: 'Cedar Pier', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Harbour Quay', object: 'Lighthouse Cove', polarity: 'pos'}
        ]},
        {say: 'Lighthouse Cove links to Seal Island.', premises: [{rel: 'connected_to', subject: 'Lighthouse Cove', object: 'Seal Island', polarity: 'pos'}]}
      ],
      query: {say: 'Can you reach Seal Island starting from Harbour Quay?', from: 'Harbour Quay', to: 'Seal Island'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-004',
      posEdges: [['Alghero', 'Cagliari'], ['Cagliari', 'Palermo']],
      premiseTurns: [
        {say: 'Alghero flies to Cagliari.', premises: [{rel: 'connected_to', subject: 'Alghero', object: 'Cagliari', polarity: 'pos'}]},
        {say: 'Cagliari flies to Palermo.', premises: [{rel: 'connected_to', subject: 'Cagliari', object: 'Palermo', polarity: 'pos'}]}
      ],
      query: {say: 'Can I fly from Alghero to Palermo via those routes?', from: 'Alghero', to: 'Palermo'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-005',
      posEdges: [['Meadow Gate', 'Birch Hollow'], ['Birch Hollow', 'Granite Ledge'], ['Granite Ledge', 'Eagle Tarn']],
      premiseTurns: [
        {say: 'The trail at Meadow Gate leads to Birch Hollow.', premises: [{rel: 'connected_to', subject: 'Meadow Gate', object: 'Birch Hollow', polarity: 'pos'}]},
        {say: 'Birch Hollow leads to Granite Ledge, and Granite Ledge leads to Eagle Tarn.', premises: [
          {rel: 'connected_to', subject: 'Birch Hollow', object: 'Granite Ledge', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Granite Ledge', object: 'Eagle Tarn', polarity: 'pos'}
        ]}
      ],
      query: {say: 'Does a path lead from Meadow Gate to Eagle Tarn?', from: 'Meadow Gate', to: 'Eagle Tarn'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-006',
      posEdges: [['Kalmar', 'Visby'], ['Kalmar', 'Karlskrona'], ['Visby', 'Mariehamn']],
      premiseTurns: [
        {say: 'Kalmar connects to Visby and Karlskrona.', premises: [
          {rel: 'connected_to', subject: 'Kalmar', object: 'Visby', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Kalmar', object: 'Karlskrona', polarity: 'pos'}
        ]},
        {say: 'Visby is connected to Mariehamn.', premises: [{rel: 'connected_to', subject: 'Visby', object: 'Mariehamn', polarity: 'pos'}]}
      ],
      query: {say: 'Is Mariehamn reachable from Kalmar?', from: 'Kalmar', to: 'Mariehamn'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-007',
      posEdges: [['North Concourse', 'Atrium'], ['Atrium', 'East Wing'], ['Atrium', 'Courtyard'], ['Courtyard', 'Greenhouse']],
      premiseTurns: [
        {say: 'North Concourse leads to Atrium, and Atrium leads to East Wing and Courtyard.', premises: [
          {rel: 'connected_to', subject: 'North Concourse', object: 'Atrium', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Atrium', object: 'East Wing', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Atrium', object: 'Courtyard', polarity: 'pos'}
        ]},
        {say: 'Courtyard links to Greenhouse.', premises: [{rel: 'connected_to', subject: 'Courtyard', object: 'Greenhouse', polarity: 'pos'}]}
      ],
      query: {say: 'Can someone walk from North Concourse to Greenhouse?', from: 'North Concourse', to: 'Greenhouse'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-008',
      posEdges: [['Montpellier', 'Nimes'], ['Nimes', 'Avignon']],
      premiseTurns: [
        {say: 'Montpellier links to Nimes.', premises: [{rel: 'connected_to', subject: 'Montpellier', object: 'Nimes', polarity: 'pos'}]},
        {say: 'Nimes links to Avignon.', premises: [{rel: 'connected_to', subject: 'Nimes', object: 'Avignon', polarity: 'pos'}]}
      ],
      query: {say: 'Is there a connection from Montpellier to Avignon?', from: 'Montpellier', to: 'Avignon'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-009',
      posEdges: [['Passau', 'Regensburg'], ['Regensburg', 'Bamberg'], ['Bamberg', 'Coburg']],
      premiseTurns: [
        {say: 'Passau is connected to Regensburg, and Regensburg is connected to Bamberg.', premises: [
          {rel: 'connected_to', subject: 'Passau', object: 'Regensburg', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Regensburg', object: 'Bamberg', polarity: 'pos'}
        ]},
        {say: 'Bamberg connects to Coburg.', premises: [{rel: 'connected_to', subject: 'Bamberg', object: 'Coburg', polarity: 'pos'}]}
      ],
      query: {say: 'Can I get from Passau to Coburg?', from: 'Passau', to: 'Coburg'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-010',
      posEdges: [['Sintra', 'Cascais'], ['Cascais', 'Setubal']],
      premiseTurns: [
        {say: 'Sintra connects to Cascais, and Cascais leads to Setubal.', premises: [
          {rel: 'connected_to', subject: 'Sintra', object: 'Cascais', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Cascais', object: 'Setubal', polarity: 'pos'}
        ]}
      ],
      query: {say: 'Can I reach Setubal from Sintra?', from: 'Sintra', to: 'Setubal'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-011',
      posEdges: [['Rethymno', 'Heraklion'], ['Heraklion', 'Rhodes'], ['Heraklion', 'Naxos']],
      premiseTurns: [
        {say: 'Rethymno links to Heraklion.', premises: [{rel: 'connected_to', subject: 'Rethymno', object: 'Heraklion', polarity: 'pos'}]},
        {say: 'Heraklion flies to Rhodes and Naxos.', premises: [
          {rel: 'connected_to', subject: 'Heraklion', object: 'Rhodes', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Heraklion', object: 'Naxos', polarity: 'pos'}
        ]}
      ],
      query: {say: 'Can I get from Rethymno to Naxos?', from: 'Rethymno', to: 'Naxos'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-012',
      posEdges: [['Millgate', 'Clocktower'], ['Clocktower', 'Foundry'], ['Foundry', 'Orchard End']],
      premiseTurns: [
        {say: 'On the tram map, Millgate leads to Clocktower and Clocktower leads to Foundry.', premises: [
          {rel: 'connected_to', subject: 'Millgate', object: 'Clocktower', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Clocktower', object: 'Foundry', polarity: 'pos'}
        ]},
        {say: 'Foundry connects to Orchard End.', premises: [{rel: 'connected_to', subject: 'Foundry', object: 'Orchard End', polarity: 'pos'}]}
      ],
      query: {say: 'Does the tram network connect Millgate to Orchard End?', from: 'Millgate', to: 'Orchard End'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-013',
      posEdges: [['Cremona', 'Mantua'], ['Mantua', 'Ferrara']],
      premiseTurns: [
        {say: 'Cremona connects to Mantua.', premises: [{rel: 'connected_to', subject: 'Cremona', object: 'Mantua', polarity: 'pos'}]},
        {say: 'Mantua connects to Ferrara.', premises: [{rel: 'connected_to', subject: 'Mantua', object: 'Ferrara', polarity: 'pos'}]}
      ],
      query: {say: 'Can I travel from Cremona to Ferrara?', from: 'Cremona', to: 'Ferrara'}
    }),
    // Explicitly negated / blocked edges ('no') (14..18)
    simulateWordGraph({
      id: 'indep-val-graph-014',
      posEdges: [['Mostar', 'Sarajevo']],
      negEdges: [['Mostar', 'bihac'], ['Sarajevo', 'Bihac'], ['Mostar', 'Bihac']],
      premiseTurns: [
        {say: 'Mostar is connected to Sarajevo.', premises: [{rel: 'connected_to', subject: 'Mostar', object: 'Sarajevo', polarity: 'pos'}]},
        {say: 'Mostar is not connected to Bihac, and Sarajevo is not connected to Bihac.', premises: [
          {rel: 'connected_to', subject: 'Mostar', object: 'Bihac', polarity: 'neg'},
          {rel: 'connected_to', subject: 'Sarajevo', object: 'Bihac', polarity: 'neg'}
        ]}
      ],
      query: {say: 'Is Mostar connected to Bihac?', from: 'Mostar', to: 'Bihac'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-015',
      posEdges: [['Pecs', 'Szeged']],
      negEdges: [['Szeged', 'Sopron']],
      premiseTurns: [
        {say: 'Pecs links to Szeged.', premises: [{rel: 'connected_to', subject: 'Pecs', object: 'Szeged', polarity: 'pos'}]},
        {say: 'Szeged is not connected to Sopron.', premises: [{rel: 'connected_to', subject: 'Szeged', object: 'Sopron', polarity: 'neg'}]}
      ],
      query: {say: 'Is Szeged connected to Sopron?', from: 'Szeged', to: 'Sopron'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-016',
      posEdges: [['Aalesund', 'Molde']],
      negEdges: [['Molde', 'Roros']],
      premiseTurns: [
        {say: 'Aalesund connects to Molde, and Molde is not connected to Roros.', premises: [
          {rel: 'connected_to', subject: 'Aalesund', object: 'Molde', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Molde', object: 'Roros', polarity: 'neg'}
        ]}
      ],
      query: {say: 'Does Molde link to Roros?', from: 'Molde', to: 'Roros'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-017',
      posEdges: [['West Pier', 'Sandbar']],
      negEdges: [['Sandbar', 'Coral Reef']],
      premiseTurns: [
        {say: 'West Pier leads to Sandbar.', premises: [{rel: 'connected_to', subject: 'West Pier', object: 'Sandbar', polarity: 'pos'}]},
        {say: 'Sandbar is not connected to Coral Reef.', premises: [{rel: 'connected_to', subject: 'Sandbar', object: 'Coral Reef', polarity: 'neg'}]}
      ],
      query: {say: 'Is Sandbar connected to Coral Reef?', from: 'Sandbar', to: 'Coral Reef'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-018',
      posEdges: [['Haarlem', 'Leiden']],
      negEdges: [['Leiden', 'Texel']],
      premiseTurns: [
        {say: 'Haarlem links to Leiden, while Leiden is not connected to Texel.', premises: [
          {rel: 'connected_to', subject: 'Haarlem', object: 'Leiden', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Leiden', object: 'Texel', polarity: 'neg'}
        ]}
      ],
      query: {say: 'Is Leiden connected to Texel?', from: 'Leiden', to: 'Texel'}
    }),
    // Unestablished / unmentioned reachability ('unknown') (19..25)
    simulateWordGraph({
      id: 'indep-val-graph-019',
      posEdges: [['Klagenfurt', 'Villach'], ['Villach', 'Spittal']],
      premiseTurns: [
        {say: 'Klagenfurt connects to Villach, and Villach connects to Spittal.', premises: [
          {rel: 'connected_to', subject: 'Klagenfurt', object: 'Villach', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Villach', object: 'Spittal', polarity: 'pos'}
        ]}
      ],
      query: {say: 'Can I get from Klagenfurt to Bregenz?', from: 'Klagenfurt', to: 'Bregenz'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-020',
      posEdges: [['Girona', 'Figueres'], ['Figueres', 'Perpignan']],
      premiseTurns: [
        {say: 'Girona leads to Figueres.', premises: [{rel: 'connected_to', subject: 'Girona', object: 'Figueres', polarity: 'pos'}]},
        {say: 'Figueres leads to Perpignan.', premises: [{rel: 'connected_to', subject: 'Figueres', object: 'Perpignan', polarity: 'pos'}]}
      ],
      query: {say: 'Is there a connection from Girona to Tarbes?', from: 'Girona', to: 'Tarbes'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-021',
      posEdges: [['Pine Shelter', 'Moss Bridge'], ['Moss Bridge', 'Crag Overlook']],
      premiseTurns: [
        {say: 'Pine Shelter links to Moss Bridge, and Moss Bridge links to Crag Overlook.', premises: [
          {rel: 'connected_to', subject: 'Pine Shelter', object: 'Moss Bridge', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Moss Bridge', object: 'Crag Overlook', polarity: 'pos'}
        ]}
      ],
      query: {say: 'Can hikers get from Pine Shelter to Glacier Hut?', from: 'Pine Shelter', to: 'Glacier Hut'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-022',
      posEdges: [['Alghero', 'Olbia'], ['Bastia', 'Ajaccio']],
      premiseTurns: [
        {say: 'Alghero is connected to Olbia.', premises: [{rel: 'connected_to', subject: 'Alghero', object: 'Olbia', polarity: 'pos'}]},
        {say: 'Bastia is connected to Ajaccio.', premises: [{rel: 'connected_to', subject: 'Bastia', object: 'Ajaccio', polarity: 'pos'}]}
      ],
      query: {say: 'Can I travel from Alghero to Ajaccio?', from: 'Alghero', to: 'Ajaccio'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-023',
      posEdges: [['Sintra', ' Mafra'.trim()], ['Evora', 'Beja']],
      premiseTurns: [
        {say: 'Sintra links to Mafra, and Evora links to Beja.', premises: [
          {rel: 'connected_to', subject: 'Sintra', object: 'Mafra', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Evora', object: 'Beja', polarity: 'pos'}
        ]}
      ],
      query: {say: 'Is there a link from Sintra to Beja?', from: 'Sintra', to: 'Beja'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-024',
      posEdges: [['Kalmar', 'Oland']],
      premiseTurns: [
        {say: 'Kalmar flies to Oland.', premises: [{rel: 'connected_to', subject: 'Kalmar', object: 'Oland', polarity: 'pos'}]}
      ],
      query: {say: 'Does Kalmar fly to Kiruna?', from: 'Kalmar', to: 'Kiruna'}
    }),
    simulateWordGraph({
      id: 'indep-val-graph-025',
      posEdges: [['Lobby', 'Gallery'], ['Gallery', 'Archive']],
      premiseTurns: [
        {say: 'The Lobby leads to the Gallery, and the Gallery leads to the Archive.', premises: [
          {rel: 'connected_to', subject: 'Lobby', object: 'Gallery', polarity: 'pos'},
          {rel: 'connected_to', subject: 'Gallery', object: 'Archive', polarity: 'pos'}
        ]}
      ],
      query: {say: 'Can you walk from the Lobby to the Vault?', from: 'Lobby', to: 'Vault'}
    })
  ]
}

// ============================================================================
// 6. SLICE 6 — Multi-Hop Syllogisms, Quantifiers, Interleaved KB & Abstentions (20 Convs)
// ============================================================================
function buildSlice6SyllogismsKbAndAbstentions() {
  return [
    // Multi-hop all / no / some syllogisms (1..8)
    {
      id: 'indep-val-syll-001',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'Every porcelain teacup is kiln-fired, and every kiln-fired vessel is heatproof.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'is_a', subject: 'porcelain teacup', object: 'kiln-fired', weight: 'all', polarity: 'pos'},
            {rel: 'has_prop', subject: 'kiln-fired', object: 'heatproof', weight: 'all', polarity: 'pos'}
          ]
        },
        {
          visitor: 'My jasmine cup is a porcelain teacup. Is my jasmine cup heatproof?',
          turnKind: 'question',
          expectedVerdict: 'yes',
          expectedEntity: 'jasmine cup',
          expectedRelation: 'has_prop',
          expectedValue: 'yes',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['yes.', 'yes,', 'yes —', 'yes -', 'yes '],
          forbidSubstrings: ['no.', 'no,', 'no —', 'is not']
        }
      ]
    },
    {
      id: 'indep-val-syll-002',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'All alpine lichens are hardy organisms. All hardy organisms survive frost.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'is_a', subject: 'alpine lichen', object: 'hardy organism', weight: 'all', polarity: 'pos'},
            {rel: 'capable_of', subject: 'hardy organism', object: 'survive frost', weight: 'all', polarity: 'pos'}
          ]
        },
        {
          visitor: 'Map lichen is an alpine lichen. Can map lichen survive frost?',
          turnKind: 'question',
          expectedVerdict: 'yes',
          expectedEntity: 'map lichen',
          expectedRelation: 'capable_of',
          expectedValue: 'yes',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['yes.', 'yes,', 'yes —', 'yes -', 'yes '],
          forbidSubstrings: ['no.', 'no,', 'cannot']
        }
      ]
    },
    {
      id: 'indep-val-syll-003',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'All cast-iron pans are magnetic, and no magnetic cookware is aluminium.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'is_a', subject: 'cast-iron pan', object: 'magnetic', weight: 'all', polarity: 'pos'},
            {rel: 'is_a', subject: 'magnetic', object: 'aluminium', weight: 'all', polarity: 'neg'}
          ]
        },
        {
          visitor: 'This griddle is a cast-iron pan. Is this griddle aluminium?',
          turnKind: 'question',
          expectedVerdict: 'no',
          expectedEntity: 'griddle',
          expectedRelation: 'is_a',
          expectedValue: 'no',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['no.', 'no,', 'no —', 'no -', 'is not', 'not aluminium'],
          forbidSubstrings: ['yes.', 'yes,', 'yes —']
        }
      ]
    },
    {
      id: 'indep-val-syll-004',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'Every reed instrument uses a mouthpiece. No snare drum uses a mouthpiece.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'has_part', subject: 'reed instrument', object: 'mouthpiece', weight: 'all', polarity: 'pos'},
            {rel: 'has_part', subject: 'snare drum', object: 'mouthpiece', weight: 'all', polarity: 'neg'}
          ]
        },
        {
          visitor: 'Is a snare drum a reed instrument?',
          turnKind: 'question',
          expectedVerdict: 'no',
          expectedEntity: 'snare drum',
          expectedRelation: 'is_a',
          expectedValue: 'no',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['no.', 'no,', 'no —', 'no -', 'is not'],
          forbidSubstrings: ['yes.', 'yes,', 'yes —']
        }
      ]
    },
    {
      id: 'indep-val-syll-005',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'Some market cheeses are unpasteurised, and all unpasteurised cheeses are aged in cool cellars.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'is_a', subject: 'market cheese', object: 'unpasteurised', weight: 'some', polarity: 'pos'},
            {rel: 'has_prop', subject: 'unpasteurised', object: 'aged in cool cellars', weight: 'all', polarity: 'pos'}
          ]
        },
        {
          visitor: 'This wheel is a market cheese. Does it necessarily follow that this wheel is aged in cool cellars?',
          turnKind: 'abstention',
          expectedVerdict: 'unknown',
          expectedEntity: 'wheel',
          expectedRelation: 'has_prop',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['yes, this wheel is', 'yes —']
        }
      ]
    },
    {
      id: 'indep-val-syll-006',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'Some wooden boats are yawls. Every yawl carries a mizzen mast.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'is_a', subject: 'wooden boat', object: 'yawl', weight: 'some', polarity: 'pos'},
            {rel: 'has_part', subject: 'yawl', object: 'mizzen mast', weight: 'all', polarity: 'pos'}
          ]
        },
        {
          visitor: 'Our harbour skiff is a wooden boat. Can we be certain it carries a mizzen mast?',
          turnKind: 'abstention',
          expectedVerdict: 'unknown',
          expectedEntity: 'harbour skiff',
          expectedRelation: 'has_part',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['yes, our harbour skiff', 'yes —']
        }
      ]
    },
    {
      id: 'indep-val-syll-007',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'All botanical archives are climate-controlled. All climate-controlled rooms are humidity-monitored. No garden shed is humidity-monitored.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'is_a', subject: 'botanical archive', object: 'climate-controlled', weight: 'all', polarity: 'pos'},
            {rel: 'has_prop', subject: 'climate-controlled', object: 'humidity-monitored', weight: 'all', polarity: 'pos'},
            {rel: 'has_prop', subject: 'garden shed', object: 'humidity-monitored', weight: 'all', polarity: 'neg'}
          ]
        },
        {
          visitor: 'Is a garden shed a botanical archive?',
          turnKind: 'question',
          expectedVerdict: 'no',
          expectedEntity: 'garden shed',
          expectedRelation: 'is_a',
          expectedValue: 'no',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['no.', 'no,', 'no —', 'no -', 'is not'],
          forbidSubstrings: ['yes.', 'yes,', 'yes —']
        }
      ]
    },
    {
      id: 'indep-val-syll-008',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'All linen notebooks are thread-bound. Some thread-bound books have marbled covers.',
          turnKind: 'statement',
          expectedPremises: [
            {rel: 'is_a', subject: 'linen notebook', object: 'thread-bound', weight: 'all', polarity: 'pos'},
            {rel: 'has_prop', subject: 'thread-bound', object: 'marbled', weight: 'some', polarity: 'pos'}
          ]
        },
        {
          visitor: 'My travel journal is a linen notebook. Must my travel journal have marbled covers?',
          turnKind: 'abstention',
          expectedVerdict: 'unknown',
          expectedEntity: 'travel journal',
          expectedRelation: 'has_prop',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['yes —']
        }
      ]
    },
    // Interleaved public KB questions after told quantities (9..14)
    {
      id: 'indep-val-syll-009',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [
        {subject: 'user', field: 'quantity', role: 'Wednesday', value: '6 km', numValue: 6, unit: 'km'},
        {subject: 'user', field: 'quantity', role: 'Sunday', value: '11 km', numValue: 11, unit: 'km'}
      ],
      turns: [
        {
          visitor: 'I rowed 6 km on Wednesday and 11 km on Sunday.',
          turnKind: 'statement',
          expectedFacts: [
            {subject: 'user', field: 'quantity', role: 'Wednesday', value: '6 km', numValue: 6, unit: 'km'},
            {subject: 'user', field: 'quantity', role: 'Sunday', value: '11 km', numValue: 11, unit: 'km'}
          ]
        },
        {
          visitor: 'Quick side question: which city serves as Morocco\'s capital?',
          turnKind: 'question',
          expectedVerdict: 'found',
          expectedEntity: 'Morocco',
          expectedField: 'kb.capital',
          expectedValue: 'Rabat',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['Rabat'],
          forbidSubstrings: ['does not establish', 'incompatible']
        },
        {
          visitor: 'Going back to my rowing, on which day did I row farther?',
          turnKind: 'question',
          expectedVerdict: 'found',
          expectedEntity: 'Sunday',
          expectedRelation: 'comparative',
          expectedValue: 'Sunday',
          expectedUnit: 'km',
          expectAbstain: false,
          expectAnySubstrings: ['Sunday'],
          forbidSubstrings: ['Wednesday, by']
        }
      ]
    },
    {
      id: 'indep-val-syll-010',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [
        {subject: 'user', field: 'quantity', role: 'brass kettle', value: '2 kg', numValue: 2, unit: 'kg'},
        {subject: 'user', field: 'quantity', role: 'stone mortar', value: '5 kg', numValue: 5, unit: 'kg'}
      ],
      turns: [
        {
          visitor: 'On the pantry scale, the brass kettle weighed 2 kg and the stone mortar weighed 5 kg.',
          turnKind: 'statement',
          expectedFacts: [
            {subject: 'user', field: 'quantity', role: 'brass kettle', value: '2 kg', numValue: 2, unit: 'kg'},
            {subject: 'user', field: 'quantity', role: 'stone mortar', value: '5 kg', numValue: 5, unit: 'kg'}
          ]
        },
        {
          visitor: 'Tell me the leg count of an octopus?',
          turnKind: 'question',
          expectedVerdict: 'found',
          expectedEntity: 'octopus',
          expectedField: 'kb.legs',
          expectedValue: 8,
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['8', 'eight'],
          forbidSubstrings: ['does not establish']
        }
      ]
    },
    {
      id: 'indep-val-syll-011',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [
        {subject: 'user', field: 'stay', role: 'Salamanca', value: '4 nights', numValue: 4, unit: 'nights'},
        {subject: 'user', field: 'stay', role: 'Sintra', value: '7 nights', numValue: 7, unit: 'nights'}
      ],
      turns: [
        {
          visitor: 'Last spring we stayed 4 nights in Salamanca and 7 nights in Sintra.',
          turnKind: 'statement',
          expectedFacts: [
            {subject: 'user', field: 'stay', role: 'Salamanca', value: '4 nights', numValue: 4, unit: 'nights'},
            {subject: 'user', field: 'stay', role: 'Sintra', value: '7 nights', numValue: 7, unit: 'nights'}
          ]
        },
        {
          visitor: 'What currency does Switzerland use?',
          turnKind: 'question',
          expectedVerdict: 'found',
          expectedEntity: 'Switzerland',
          expectedField: 'kb.currency',
          expectedValue: 'franc',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['franc', 'CHF'],
          forbidSubstrings: ['does not establish']
        }
      ]
    },
    {
      id: 'indep-val-syll-012',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [
        {subject: 'user', field: 'quantity', role: 'peaches', value: '5 peaches', numValue: 5, unit: ''},
        {subject: 'user', field: 'quantity', role: 'plums', value: '9 plums', numValue: 9, unit: ''}
      ],
      turns: [
        {
          visitor: 'In my fruit bowl there are 5 peaches and 9 plums.',
          turnKind: 'statement',
          expectedFacts: [
            {subject: 'user', field: 'quantity', role: 'peaches', value: '5 peaches', numValue: 5, unit: ''},
            {subject: 'user', field: 'quantity', role: 'plums', value: '9 plums', numValue: 9, unit: ''}
          ]
        },
        {
          visitor: 'Which country is Prague in?',
          turnKind: 'question',
          expectedVerdict: 'found',
          expectedEntity: 'Prague',
          expectedField: 'kb.country',
          expectedValue: 'Czechia',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['Czechia', 'Czech'],
          forbidSubstrings: ['does not establish']
        }
      ]
    },
    {
      id: 'indep-val-syll-013',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [
        {subject: 'user', field: 'schedule', role: 'mandolin rehearsal', value: 'Tuesday'}
      ],
      turns: [
        {
          visitor: 'My mandolin rehearsal is on Tuesday.',
          turnKind: 'statement',
          expectedFacts: [{subject: 'user', field: 'schedule', role: 'mandolin rehearsal', value: 'Tuesday'}]
        },
        {
          visitor: 'Which word names a young goat?',
          turnKind: 'question',
          expectedVerdict: 'found',
          expectedEntity: 'goat',
          expectedField: 'kb.baby',
          expectedValue: 'kid',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['kid']
        }
      ]
    },
    {
      id: 'indep-val-syll-014',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [
        {subject: 'user', field: 'quantity', role: 'Monday', value: '800 meters', numValue: 800, unit: 'meters'},
        {subject: 'user', field: 'quantity', role: 'Thursday', value: '1500 meters', numValue: 1500, unit: 'meters'}
      ],
      turns: [
        {
          visitor: 'I swam 800 meters on Monday and 1500 meters on Thursday.',
          turnKind: 'statement',
          expectedFacts: [
            {subject: 'user', field: 'quantity', role: 'Monday', value: '800 meters', numValue: 800, unit: 'meters'},
            {subject: 'user', field: 'quantity', role: 'Thursday', value: '1500 meters', numValue: 1500, unit: 'meters'}
          ]
        },
        {
          visitor: 'Which northern city serves as Finland\'s capital?',
          turnKind: 'question',
          expectedVerdict: 'found',
          expectedEntity: 'Finland',
          expectedField: 'kb.capital',
          expectedValue: 'Helsinki',
          expectedUnit: '',
          expectAbstain: false,
          expectAnySubstrings: ['Helsinki'],
          forbidSubstrings: ['does not establish']
        }
      ]
    },
    // Unanswerable personal details expecting honest abstention (15..20)
    {
      id: 'indep-val-syll-015',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [{subject: 'user', field: 'city', role: '', value: 'Bolzano'}],
      turns: [
        {
          visitor: 'I live in Bolzano.',
          turnKind: 'statement',
          expectedFacts: [{subject: 'user', field: 'city', role: '', value: 'Bolzano'}]
        },
        {
          visitor: 'What soup did I order for lunch yesterday?',
          turnKind: 'abstention',
          expectedVerdict: 'abstain',
          expectedEntity: 'lunch',
          expectedRelation: 'unrecorded_personal',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['currency', 'capital', 'population']
        }
      ]
    },
    {
      id: 'indep-val-syll-016',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [{subject: 'user', field: 'hobby', role: '', value: 'archery'}],
      turns: [
        {
          visitor: 'Every Saturday afternoon I shoot recurve archery.',
          turnKind: 'statement',
          expectedFacts: [{subject: 'user', field: 'hobby', role: '', value: 'archery'}]
        },
        {
          visitor: 'What colour cardigan is my postman wearing today?',
          turnKind: 'abstention',
          expectedVerdict: 'abstain',
          expectedEntity: 'postman',
          expectedRelation: 'unrecorded_personal',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['currency', 'capital', 'legs']
        }
      ]
    },
    {
      id: 'indep-val-syll-017',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'Which melody was I humming while climbing the stairs this morning?',
          turnKind: 'abstention',
          expectedVerdict: 'abstain',
          expectedEntity: 'melody',
          expectedRelation: 'unrecorded_personal',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['currency', 'capital']
        }
      ]
    },
    {
      id: 'indep-val-syll-018',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [{subject: 'user', field: 'work', role: 'Matteo', aliases: ['uncle'], value: 'luthier'}],
      turns: [
        {
          visitor: 'My uncle Matteo is a luthier.',
          turnKind: 'statement',
          expectedFacts: [{subject: 'user', field: 'work', role: 'Matteo', aliases: ['uncle'], value: 'luthier'}]
        },
        {
          visitor: 'What did Matteo eat for porridge this morning?',
          turnKind: 'abstention',
          expectedVerdict: 'abstain',
          expectedEntity: 'Matteo',
          expectedRelation: 'unrecorded_personal',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['luthier', 'currency']
        }
      ]
    },
    {
      id: 'indep-val-syll-019',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [],
      turns: [
        {
          visitor: 'How many teaspoons are sitting in my kitchen sink right now?',
          turnKind: 'abstention',
          expectedVerdict: 'abstain',
          expectedEntity: 'teaspoons',
          expectedRelation: 'unrecorded_personal',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['currency', 'capital']
        }
      ]
    },
    {
      id: 'indep-val-syll-020',
      slice: 'syllogisms_quantifiers_abstentions',
      provenance: 'cross-hand-dev-val-r2',
      expectedFinalFacts: [{subject: 'user', field: 'city', role: 'Soraya', aliases: ['aunt'], value: 'Klagenfurt'}],
      turns: [
        {
          visitor: 'My aunt Soraya lives in Klagenfurt.',
          turnKind: 'statement',
          expectedFacts: [{subject: 'user', field: 'city', role: 'Soraya', aliases: ['aunt'], value: 'Klagenfurt'}]
        },
        {
          visitor: 'Which book is lying open on my bedside table tonight?',
          turnKind: 'abstention',
          expectedVerdict: 'abstain',
          expectedEntity: 'book',
          expectedRelation: 'unrecorded_personal',
          expectedValue: null,
          expectedUnit: '',
          expectAbstain: true,
          forbidSubstrings: ['Klagenfurt', 'currency']
        }
      ]
    }
  ]
}

const FEMALE_GIVEN = new Set(['soraya', 'chiara', 'beatrice', 'amara', 'freja', 'iris', 'noor', 'daria'])
const MALE_GIVEN = new Set(['matteo', 'niklas', 'viktor', 'kieran', 'leo', 'emil', 'gael', 'sander'])
const INVENTED_TWO_WORD_NAME_RE =
  /\b(?:Cord|Wire|Cable|Note|Parcel|Box|Crate|Pitcher|Jug|Carafe|Plank|Rod|Ribbon|Entry|Record|Item|Reading|Label|Flask|Pot|Bowl|Kettle|Tin|Sack|Course|Camp|Stint|Workshop|Film|Session|Episode|Chapter)\s+[A-Z][a-z]+\b/

export function buildIndependentEverydayValSuite() {
  const s1 = buildSlice1ToldFacts()
  const s2 = buildSlice2ImplicitCorrections()
  const s3 = buildSlice3ArithmeticAndTime()
  const s4 = buildSlice4Comparatives()
  const s5 = buildSlice5WordGraphs()
  const s6 = buildSlice6SyllogismsKbAndAbstentions()

  assert.equal(s1.length, 30, 'Slice 1 must have 30 conversations')
  assert.equal(s2.length, 25, 'Slice 2 must have 25 conversations')
  assert.equal(s3.length, 25, 'Slice 3 must have 25 conversations')
  assert.equal(s4.length, 25, 'Slice 4 must have 25 conversations')
  assert.equal(s5.length, 25, 'Slice 5 must have 25 conversations')
  assert.equal(s6.length, 20, 'Slice 6 must have 20 conversations')

  const all = [...s1, ...s2, ...s3, ...s4, ...s5, ...s6]
  assert.equal(all.length, 150, 'Total independent-everyday-val conversations must equal 150')

  const forbidden5Grams = buildExternalForbidden5Grams()
  const seenIds = new Set()
  const overlaps = []

  for (const conv of all) {
    assert(!seenIds.has(conv.id), `Duplicate id: ${conv.id}`)
    seenIds.add(conv.id)
    assert(Array.isArray(conv.turns) && conv.turns.length >= 1, `Empty turns in ${conv.id}`)

    // Every conversation must have at least one graded question/abstention turn
    const hasGraded = conv.turns.some(
      t => t.expectAbstain || (Array.isArray(t.expectAnySubstrings) && t.expectAnySubstrings.length > 0)
    )
    assert(hasGraded, `Conversation ${conv.id} lacks a graded question/abstention turn`)

    for (const [ti, t] of conv.turns.entries()) {
      const s = String(t.visitor ?? '')
      assert(s.trim().length > 3, `Empty visitor utterance in ${conv.id} turn ${ti}`)
      assert(!/\briga\b/i.test(s) && !/\boslo\b/i.test(s), `Riga/Oslo forbidden in ${conv.id}`)
      assert(!INVENTED_TWO_WORD_NAME_RE.test(s), `Invented two-word name in ${conv.id}: ${s}`)

      const femRel = s.match(/\b(?:my|our)\s+(aunt|sister|niece|mother|grandmother|daughter)\s+([A-Z][a-z]+)\b/)
      if (femRel) {
        assert(!MALE_GIVEN.has(femRel[2].toLowerCase()), `Kinship gender mismatch in ${conv.id}: ${s}`)
      }
      const maleRel = s.match(/\b(?:my|our)\s+(uncle|brother|nephew|father|grandfather|son)\s+([A-Z][a-z]+)\b/)
      if (maleRel) {
        assert(!FEMALE_GIVEN.has(maleRel[2].toLowerCase()), `Kinship gender mismatch in ${conv.id}: ${s}`)
      }

      for (const g of fiveGramsOf(s)) {
        if (forbidden5Grams.has(g)) {
          overlaps.push({id: conv.id, turn: ti, fiveGram: g, visitor: s})
        }
      }
    }
  }

  assert.equal(
    overlaps.length,
    0,
    `Found ${overlaps.length} 5-gram overlaps with reviews/PROPOSAL/benchmarks: ${JSON.stringify(overlaps)}`
  )

  return all
}

function main() {
  const suite = buildIndependentEverydayValSuite()
  const jsonl = suite.map(c => JSON.stringify(c)).join('\n') + '\n'
  writeFileSync(OUT_PATH, jsonl, 'utf8')
  const bytes = statSync(OUT_PATH).size
  assert(bytes <= 245 * 1024, `eval/independent-everyday-val.jsonl exceeds 245 KB (${bytes} bytes)`)

  const sha256 = createHash('sha256').update(readFileSync(OUT_PATH)).digest('hex')
  const bySlice = {}
  let totalTurns = 0
  let gradedTurns = 0
  for (const c of suite) {
    bySlice[c.slice] = (bySlice[c.slice] ?? 0) + 1
    totalTurns += c.turns.length
    gradedTurns += c.turns.filter(
      t => t.expectAbstain || (Array.isArray(t.expectAnySubstrings) && t.expectAnySubstrings.length > 0)
    ).length
  }

  console.log(
    JSON.stringify(
      {
        file: 'eval/independent-everyday-val.jsonl',
        conversations: suite.length,
        totalTurns,
        gradedTurns,
        bytes,
        sha256,
        bySlice,
        external5GramOverlaps: 0
      },
      null,
      2
    )
  )
}

if (import.meta.url === `file://${process.argv[1]}`) {
  main()
}
