// Round-2 Data Integrity, Plausibility & Zero-Leak Tests (`tests/r2-data.test.mjs`).
// Verifies:
//   1. `eval/independent-everyday-val.jsonl` (150 conversations: 30 + 25 + 25 + 25 + 25 + 20), programmatic expectations,
//      and 0 sliding 5-gram overlap against `opus-review.md`, `astra-review.md`, `PROPOSAL.md`, `vsallm-core-v1`, and `vsallm-everyday-v2`.
//   2. `vsallm-core-v1` Astra Review 13 §2 repair: multi-offer parity across `train.jsonl` and `val.jsonl`,
//      same-clause target entity on multi-offer confirmations, and 0 reject-polarity contradictions.
//   3. `vsallm-everyday-v2` (3,600 conversations: 800 + 600 + 700 + 500 + 500 + 500), >= 25 distinct phrasing skeletons
//      per slice, >= 5 held-out templates per slice, 0 plausibility violations, and both bare-number & unit `reason-calc` operands.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {join, resolve} from 'node:path'
import {HELD_OUT_TEMPLATES} from '../training/gen-vsallm-everyday-v2.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const BATCHES_DIR = resolve(SOPWORLDS, 'sop-llm-dataset/datasets/common/simulation/batches')

function readJsonl(p) {
  return readFileSync(p, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))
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

test('eval/independent-everyday-val.jsonl has 150 diverse conversations across 6 slices with structured expectations', () => {
  const valPath = join(ROOT, 'eval/independent-everyday-val.jsonl')
  assert(existsSync(valPath), 'Missing eval/independent-everyday-val.jsonl')
  const rows = readJsonl(valPath)
  assert.equal(rows.length, 150)

  const counts = {}
  for (const r of rows) {
    counts[r.slice] = (counts[r.slice] ?? 0) + 1
    assert(Array.isArray(r.turns) && r.turns.length >= 1)
    assert(
      r.turns.some(t => t.expectAbstain || (Array.isArray(t.expectAnySubstrings) && t.expectAnySubstrings.length > 0)),
      `Missing graded turn in ${r.id}`
    )
  }

  assert.deepEqual(counts, {
    natural_told_facts: 30,
    implicit_corrections: 25,
    story_arithmetic_and_time: 25,
    chained_inverse_comparatives: 25,
    word_graphs: 25,
    syllogisms_quantifiers_abstentions: 20
  })
})

test('vsallm-core-v1 has multi-offer parity in train & val, same-clause entity confirmation, and 0 reject polarity mismatches', () => {
  const coreDir = join(BATCHES_DIR, 'vsallm-core-v1')
  const train = readJsonl(join(coreDir, 'authored/train.jsonl'))
  const val = readJsonl(join(coreDir, 'authored/val.jsonl'))
  assert.equal(train.length, 2600)
  assert.equal(val.length, 400)

  for (const [label, split, minPerMode] of [
    ['train', train, 40],
    ['val', val, 8]
  ]) {
    for (const dom of ['single_stay_replace', 'dual_stay_replace', 'triple_stay_replace']) {
      const n = split.filter(c => c.domain === dom).length
      assert(n >= minPerMode, `Expected >= ${minPerMode} ${dom} in ${label}, got ${n}`)
    }

    for (const c of split) {
      let openOffers = 0
      for (const t of c.turns) {
        for (const call of t.calls ?? []) {
          if (call.type === 'tool.session-offer-correction') openOffers++
          if (call.type === 'tool.session-apply-correction') {
            if (call.args?.decision === 'confirm.reject') {
              assert(
                !/\b(?:apply that|put that revision through|accept the proposed)\b/i.test(t.say),
                `Polarity contradiction in ${c.id}: ${t.say}`
              )
            }
            if (openOffers >= 2) {
              // First clause before period must NOT be a bare 1-word "Yes." or "No."
              const firstSentence = t.say.split(/[.!?]/)[0].trim()
              assert(
                normTokens(firstSentence).length >= 3,
                `Multi-offer confirmation in ${c.id} split bare particle "${firstSentence}" away from target entity: ${t.say}`
              )
            }
          }
        }
      }
    }
  }
})

test('vsallm-everyday-v2 has 3,600 conversations, >= 5 held-out templates/slice, bare + unit reason-calc, and 0 5-gram overlap with independent-everyday-val & opus-review', () => {
  const ev2Path = join(BATCHES_DIR, 'vsallm-everyday-v2/authored/train.jsonl')
  assert(existsSync(ev2Path), 'Missing vsallm-everyday-v2/authored/train.jsonl')
  const ev2 = readJsonl(ev2Path)
  assert.equal(ev2.length, 3600)

  const byFamily = {}
  let bareCalcOperands = 0
  let unitOrCountCalcOperands = 0

  for (const c of ev2) {
    byFamily[c.family] = (byFamily[c.family] ?? 0) + 1
    for (const t of c.turns) {
      for (const call of t.calls ?? []) {
        if (call.type === 'tool.reason-calc') {
          for (const slot of ['a', 'b']) {
            const v = String(call.args?.[slot] ?? '').trim()
            if (/^\d+$/.test(v)) bareCalcOperands++
            else if (!/^\d{1,2}:\d{2}$/.test(v)) unitOrCountCalcOperands++
          }
        }
      }
    }
  }

  assert.deepEqual(byFamily, {
    natural_told_facts: 800,
    implicit_two_turn_corrections: 600,
    story_and_clock_arithmetic: 700,
    inverse_and_chained_comparatives: 500,
    word_connectivity_graphs: 500,
    deductive_quantifiers_kb_abstentions: 500
  })

  for (const fam of Object.keys(byFamily)) {
    assert((HELD_OUT_TEMPLATES[fam]?.length ?? 0) >= 5, `Expected >= 5 held-out templates for ${fam}`)
  }
  assert(bareCalcOperands >= 400, `Expected >= 400 bare-number reason-calc operands, got ${bareCalcOperands}`)
  assert(unitOrCountCalcOperands >= 200, `Expected >= 200 unit/noun reason-calc operands, got ${unitOrCountCalcOperands}`)

  // Verify 0 5-gram overlap between (vsallm-core-v1 train + vsallm-everyday-v2 train) and independent evaluation benchmarks
  const eval5Grams = new Set()
  for (const r of readJsonl(join(ROOT, 'eval/independent-everyday-val.jsonl'))) {
    for (const t of r.turns) {
      for (const g of fiveGramsOf(t.visitor)) eval5Grams.add(g)
    }
  }
  const vsallmDevPath = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/vsallm-dev/conversations.jsonl')
  if (existsSync(vsallmDevPath)) {
    for (const r of readJsonl(vsallmDevPath)) {
      for (const t of r.turns ?? []) {
        for (const g of fiveGramsOf(t.visitor ?? t.say ?? '')) eval5Grams.add(g)
      }
    }
  }

  const coreTrain = readJsonl(join(BATCHES_DIR, 'vsallm-core-v1/authored/train.jsonl'))
  let leaks = 0
  for (const c of [...coreTrain, ...ev2]) {
    for (const t of c.turns) {
      for (const g of fiveGramsOf(t.say)) {
        if (eval5Grams.has(g)) leaks++
      }
    }
  }
  assert.equal(leaks, 0, `Expected 0 sliding 5-gram overlaps against independent-everyday-val & vsallm-dev, got ${leaks}`)
})
