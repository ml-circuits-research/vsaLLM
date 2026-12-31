#!/usr/bin/env node
// V6 Stratified 5-Family Pairwise Preference Generator (`training/gen-v6-prefs.mjs`).
// Strictly writes to `runs/v6-prefs/` (never modifying `sop-llm-dataset`, `nlu-demo`, or `wireVM-webmeet`).
// `enableStepWmRefresh: false` (matches `vsaLLM` main engine).
//
// Five balanced preference families:
//   1. `declarative_setup_vs_stop_and_dialog` (paired 1:1 with `genuine_social_not_state_mutation`)
//      - Mines `.jsonl.gz` (`vsallm-public-train-v7/authored/train.jsonl.gz` in full!) + `v6` + `everyday-v2` + `capabilities-v5`
//      - Samples across ALL turn depths (`ti >= 0`, keeping real `prior_turns`), caps `rel.at_loc` at <= 20% of setup pairs
//      - Skips fallback `tool.dialog-say(act.interest)` prior setup turns
//   2. `indirect_session_recall_slot_accuracy` (`Opus Review 18 §3.1`)
//      - Real indirect recall turns contrasting `chosen: session-recall(goldField)` vs `rejected: session-recall(wrongField)`
//   3. `question_never_dialog_ack` (`Opus Review 18 §3.2`)
//      - Real questions contrasting `chosen: gold call` vs `rejected: dialog-say(act.interest | act.plain | act.musing)`
//   4. `taxonomic_count_in_question_not_remember` (`Opus Review 18 §3.3`)
//      - Multi-item taxonomic inventory + `"How many <supertype>..."` mined dynamically from WordNet `is_a` in SQLite catalog
//      - Verified through `buildWorkingMemory` (`conclusions[0].diff === expectedCount`), contrasting `reason-render` vs `session-remember`
//   5. `non_commutative_and_kb_grounded`
//      - Swapped `sub` / `more_than` / `before` role arguments and wrong/ungrounded `knowledge-get` fields

import {createHash} from 'node:crypto'
import {existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join, resolve} from 'node:path'
import {DatabaseSync} from 'node:sqlite'
import {gunzipSync} from 'node:zlib'
import {SOPWORLDS_ROOT} from '../scripts/workspace-root.mjs'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader, readVisitorMessage, projectPartReading} from '../src/cognitive/reading.mjs'
import {createEmptySessionState, createEmptyHistory} from '../src/cognitive/state.mjs'
import {buildWorkingMemory} from '../src/cognitive/working-memory.mjs'
import {encodePartForDecision} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense} from '../src/kb/index.mjs'
import {openNodeCatalog, parseSopRecord} from '../src/kb/catalog-node.mjs'
import {
  replayConversation,
  extractAnyTurnCalls,
  bindCallArgumentsToHandles,
  createEpisodeFeatureExtractor
} from './replay-and-pack.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const DATASET_ROOT = resolve(SOPWORLDS_ROOT, 'sop-llm-dataset')
const BATCHES_ROOT = join(DATASET_ROOT, 'datasets/common/simulation/batches')
const BENCHMARKS_ROOT = resolve(SOPWORLDS_ROOT, 'nlu-demo/benchmarks/webmeet/cases')
const INDEP_VAL_PATH = resolve(ROOT, 'eval/independent-everyday-val.jsonl')
const UNFILT_VAL_PATH = resolve(ROOT, 'eval/independent-public-unfiltered-val.jsonl')
const CHUNKER_PATH = resolve(SOPWORLDS_ROOT, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS_ROOT, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS_ROOT, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')
const CATALOG_DIR = resolve(DATASET_ROOT, 'worlds/common/catalog')

const STATE_OR_REASON_SETUP_OPS = new Set([
  'tool.session-remember',
  'tool.session-offer-correction',
  'tool.session-apply-correction',
  'tool.reason-assert',
  'tool.reason-scope'
])

const GENUINE_SOCIAL_ACTS = new Set([
  'act.greeting',
  'act.thanks',
  'act.praise',
  'act.apology',
  'act.farewell',
  'act.about-assistant'
])

const RECALL_CONFUSOR_FIELDS = [
  'field.likes',
  'field.hobby',
  'field.goal',
  'field.work',
  'field.name',
  'field.city',
  'field.pet',
  'field.preference',
  'field.location',
  'field.age',
  'field.day',
  'field.time'
]

const NON_COMMUTATIVE_RELS = new Set(['rel.more_than', 'rel.less_than', 'rel.before', 'rel.after'])

function createRng(seedNum = 202612316) {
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
      const copy = [...arr]
      for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(this.next() * (i + 1))
        ;[copy[i], copy[j]] = [copy[j], copy[i]]
      }
      return copy
    }
  }
}

function normText(s) {
  return String(s ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

function fiveGramsOf(text) {
  const toks = normText(text).split(' ').filter(Boolean)
  const out = []
  for (let i = 0; i + 5 <= toks.length; i++) out.push(toks.slice(i, i + 5).join(' '))
  return out
}

function readJsonlAny(filePath) {
  const raw = filePath.endsWith('.gz')
    ? gunzipSync(readFileSync(filePath)).toString('utf8')
    : readFileSync(filePath, 'utf8')
  return raw.split('\n').filter(l => l.trim()).map(l => JSON.parse(l))
}

function sha256File(filePath) {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex')
}

function buildLeakIndex() {
  const forbidden5 = new Set()
  const forbiddenExact = new Set()
  const addText = txt => {
    const n = normText(txt)
    if (!n) return
    if (n.split(' ').length >= 4) forbiddenExact.add(n)
    for (const g of fiveGramsOf(n)) forbidden5.add(g)
  }
  const walk = dir => {
    if (!existsSync(dir)) return
    for (const entry of readdirSync(dir, {withFileTypes: true})) {
      const full = join(dir, entry.name)
      if (entry.isDirectory()) walk(full)
      else if (entry.name.endsWith('.jsonl') || entry.name.endsWith('.jsonl.gz')) {
        try {
          for (const row of readJsonlAny(full)) {
            for (const k of ['say', 'sentence', 'visitor', 'text', 'prompt', 'input', 'message', 'question']) {
              if (typeof row?.[k] === 'string') addText(row[k])
            }
            for (const m of row?.messages ?? []) {
              if (typeof m === 'string') addText(m)
              else if (typeof m?.text === 'string') addText(m.text)
              else if (typeof m?.content === 'string') addText(m.content)
            }
            for (const t of row?.turns ?? []) {
              if (typeof t === 'string') addText(t)
              else if (Array.isArray(t)) {
                for (const sub of t) if (typeof sub?.text === 'string') addText(sub.text)
              } else if (t && typeof t === 'object') {
                for (const tk of ['say', 'visitor', 'text', 'prompt', 'message']) {
                  if (typeof t[tk] === 'string') addText(t[tk])
                }
              }
            }
          }
        } catch {}
      }
    }
  }
  walk(BENCHMARKS_ROOT)
  if (existsSync(INDEP_VAL_PATH)) {
    for (const row of readJsonlAny(INDEP_VAL_PATH)) {
      for (const t of row?.turns ?? []) if (typeof t?.say === 'string') addText(t.say)
    }
  }
  if (existsSync(UNFILT_VAL_PATH)) {
    for (const row of readJsonlAny(UNFILT_VAL_PATH)) {
      for (const t of row?.turns ?? []) if (typeof t?.say === 'string') addText(t.say)
    }
  }
  return {forbidden5, forbiddenExact}
}

function hasLeak(utterances, leakIdx) {
  for (const u of utterances) {
    const n = normText(u)
    if (!n) continue
    if (n.split(' ').length >= 4 && leakIdx.forbiddenExact.has(n)) return true
    for (const g of fiveGramsOf(n)) if (leakIdx.forbidden5.has(g)) return true
  }
  return false
}

function discoverBatchTrainFiles() {
  const candidates = [
    ['vsallm-review19-v8', 'vsallm-review19-v8/authored/train.jsonl', 'all'],
    ['vsallm-public-train-v7', 'vsallm-public-train-v7/authored/train.jsonl.gz', 'all'],
    ['vsallm-public-train-v7', 'vsallm-public-train-v7/authored/train.jsonl', 'all'],
    ['vsallm-generic-v6', 'vsallm-generic-v6/authored/train.jsonl.gz', 'all'],
    ['vsallm-generic-v6', 'vsallm-generic-v6/authored/train.jsonl', 'all'],
    ['vsallm-everyday-v2', 'vsallm-everyday-v2/authored/train.jsonl', 'all'],
    ['vsallm-capabilities-v5', 'vsallm-capabilities-v5/authored/train.jsonl', 'setup_and_q'],
    ['smalltalk-plausible187', 'smalltalk-plausible187/authored/balanced-conversation.jsonl', 'social'],
    ['smalltalk181', 'smalltalk181/authored/balanced-r2.jsonl', 'social']
  ]
  const out = []
  const seen = new Set()
  for (const [tag, rel, role] of candidates) {
    const full = join(BATCHES_ROOT, rel)
    if (existsSync(full) && !seen.has(full)) {
      seen.add(full)
      out.push({tag, path: full, role})
    }
  }
  return out
}

function discoverWordNetTaxonomyGroups(minChildren = 6, maxGroups = 40) {
  const tmpDir = mkdtempSync(join(tmpdir(), 'v6-prefs-tax-'))
  const parentToChildren = new Map()
  try {
    for (const shard of ['language-0.sqlite.gz', 'language-1.sqlite.gz']) {
      const full = join(CATALOG_DIR, shard)
      if (!existsSync(full)) continue
      const dbFile = join(tmpDir, shard.replace(/\.gz$/, ''))
      writeFileSync(dbFile, gunzipSync(readFileSync(full)))
      const db = new DatabaseSync(dbFile, {readOnly: true})
      try {
        const rows = db.prepare("SELECT sop FROM fact WHERE sop LIKE '%k.words.sense%' AND sop LIKE '%is_a=%'").all()
        for (const row of rows) {
          const rec = parseSopRecord(row.sop)
          if (!rec || rec.fields?.pos !== 'noun' || rec.fields?.n !== 1 && String(rec.fields?.n) !== '1') continue
          const word = String(rec.fields?.word ?? '').trim().toLowerCase()
          const parent = String(rec.fields?.is_a ?? '').trim().toLowerCase()
          if (!word || !parent || word === parent) continue
          if (!/^[a-z]{3,14}$/.test(word)) continue
          if (!/^[a-z][a-z ]{2,22}$/.test(parent)) continue
          if (parent.includes('person') || parent.includes('unit') || parent.includes('act') || parent.includes('state') || parent.includes('quality') || parent.includes('property')) continue
          if (!parentToChildren.has(parent)) parentToChildren.set(parent, new Set())
          parentToChildren.get(parent).add(word)
        }
      } finally {
        db.close()
      }
    }
  } finally {
    rmSync(tmpDir, {recursive: true, force: true})
  }
  const groups = []
  for (const [parent, childrenSet] of parentToChildren.entries()) {
    const children = [...childrenSet]
    if (children.length >= minChildren && children.length <= 80) {
      groups.push({parent, children})
    }
  }
  groups.sort((a, b) => b.children.length - a.children.length)
  return groups.slice(0, maxGroups)
}

function pluralizeSimple(noun) {
  const s = String(noun ?? '').trim()
  if (!s) return s
  const parts = s.split(' ')
  const last = parts.pop()
  let pl
  if (/(?:s|sh|ch|x|z)$/i.test(last)) pl = `${last}es`
  else if (/[^aeiou]y$/i.test(last)) pl = `${last.slice(0, -1)}ies`
  else pl = `${last}s`
  return [...parts, pl].join(' ')
}

function dialogNoop(act = 'act.interest') {
  return {
    type: 'tool.dialog-say',
    args: {
      act,
      topic: 'topic.other',
      tone: 'tone.neutral',
      move: 'move.none',
      field: 'arg.none',
      kind: 'kind.none',
      about: 'arg.none'
    }
  }
}

export async function generateV6Prefs({
  outDir = resolve(ROOT, 'runs/v6-prefs'),
  seed = 202612316,
  wantSetupPerKind = 500,
  wantSocial = 500,
  wantRecallSlot = 600,
  wantQuestionNoAck = 500,
  wantTaxCount = 260,
  wantNonCommAndKb = 360
} = {}) {
  const rng = createRng(seed)
  const leakIdx = buildLeakIndex()
  const config = await compileVsaLlmMenu()
  const wasmBytes = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {wasm: wasmBytes, allowTestChunker: false})
  const cs = existsSync(CS_PATH) ? await loadCommonsense(readFileSync(CS_PATH)) : null
  const catalog = openNodeCatalog(CATALOG_DIR)
  const kb = createKnowledgeBase({commonsense: cs, catalog})
  await kb.ensureCycles()
  const helper = createEpisodeFeatureExtractor(config)

  const prefs = []
  const byFamily = {}
  const bySource = {}
  const byRelation = {}
  const byTurnDepth = {}
  const seenKeys = new Set()

  const addPref = rec => {
    const k = `${rec.pref_reason}|${normText(rec.state_turn?.say)}|${rec.prior_turns?.length ?? 0}|${JSON.stringify(rec.rejected_decision)}`
    if (seenKeys.has(k)) return false
    seenKeys.add(k)
    prefs.push(rec)
    byFamily[rec.family] = (byFamily[rec.family] ?? 0) + 1
    bySource[rec.sourceTag] = (bySource[rec.sourceTag] ?? 0) + 1
    if (rec.relTag) byRelation[rec.relTag] = (byRelation[rec.relTag] ?? 0) + 1
    const td = `t${Math.min(rec.prior_turns?.length ?? 0, 5)}`
    byTurnDepth[td] = (byTurnDepth[td] ?? 0) + 1
    return true
  }

  let setupCount = 0
  let setupAtLocCount = 0
  let socialCount = 0
  let recallSlotCount = 0
  let qNoAckCount = 0
  let qNoAckReasonQueryCount = 0
  const minQNoAckReasonQuery = Math.floor(wantQuestionNoAck * 0.35)
  let nonCommCount = 0
  let kbWrongFieldCount = 0
  let slotCorrCount = 0
  const wantSlotCorr = 220
  const maxAtLocSetup = Math.floor(wantSetupPerKind * 0.20)
  const setupCapBySource = {
    'vsallm-review19-v8': Math.floor(wantSetupPerKind * 0.25),
    'vsallm-public-train-v7': Math.floor(wantSetupPerKind * 0.35),
    'vsallm-generic-v6': Math.floor(wantSetupPerKind * 0.25),
    'vsallm-everyday-v2': Math.floor(wantSetupPerKind * 0.15),
    'vsallm-capabilities-v5': Math.floor(wantSetupPerKind * 0.15)
  }
  const setupBySourceCount = {}

  const files = discoverBatchTrainFiles()
  console.log('[gen-v6-prefs] Sources discovered:', files.map(f => `${f.tag}:${f.path.split('/').at(-1)}`))

  for (const src of files) {
    let rows
    try {
      rows = readJsonlAny(src.path)
    } catch {
      continue
    }
    if (!rows.length) continue
    const indices = rng.shuffle(rows.map((_, i) => i))

    for (const rIdx of indices) {
      const needMore =
        setupCount < wantSetupPerKind ||
        socialCount < wantSocial ||
        recallSlotCount < wantRecallSlot ||
        qNoAckCount < wantQuestionNoAck ||
        nonCommCount < Math.floor(wantNonCommAndKb * 0.6) ||
        kbWrongFieldCount < Math.floor(wantNonCommAndKb * 0.4) ||
        slotCorrCount < wantSlotCorr
      if (!needMore) break

      const conv = rows[rIdx]
      const turns = Array.isArray(conv?.turns) ? conv.turns : []
      if (!turns.length || turns.some(t => !t || typeof t !== 'object' || (t.drawn && t.drawn !== 'nothing') || t.mentionsBoardNode)) {
        continue
      }

      // Check full conversation for leaks before picking any turn
      const allUtts = turns.map(t => String(t?.say ?? ''))
      if (hasLeak(allUtts, leakIdx)) continue

      // 1A. Genuine social turn (`Turn 0` only, pure social acts, strict farewell grammar check;
      //     NO open-class graph-word exclusion list per `AGENTS.md` & `Astra Review 19 §1`!)
      if (socialCount < wantSocial && src.role !== 'setup_and_q') {
        const t0 = turns[0]
        const say0 = String(t0?.say ?? '').trim()
        const ext0 = extractAnyTurnCalls(t0)
        if (
          say0 &&
          ext0.ok &&
          ext0.calls.length === 1 &&
          ext0.calls[0].type === 'tool.dialog-say' &&
          GENUINE_SOCIAL_ACTS.has(String(ext0.calls[0].args?.act ?? ''))
        ) {
          const act = String(ext0.calls[0].args.act)
          const read0 = readVisitorMessage(say0, reader)
          if (read0.parts.length === 1) {
            const proj0 = projectPartReading(read0.parts[0])
            const validFarewell = act !== 'act.farewell' || Boolean(proj0.farewellCheck?.isFarewellCompatible)
            if (validFarewell && (act === 'act.about-assistant' || !proj0.isQuestion)) {
              const rep = await replayConversation(
                {id: `p-soc-${src.tag}-${rIdx}`, turns: [t0]},
                {config, reader, kb, featureHelper: helper}
              )
              const c0 = rep.ok ? rep.steps?.[0]?.decisions?.[0]?.call : null
              if (c0?.type === 'tool.dialog-say') {
                const rejOp = socialCount % 2 === 0 ? 'tool.reason-assert' : 'tool.session-remember'
                if (addPref({
                  id: `pref-soc-${socialCount + 1}`,
                  family: 'genuine_social_not_state_mutation',
                  pref_reason: 'genuine_social_not_state_mutation',
                  sourceTag: src.tag,
                  prior_turns: [],
                  state_turn: {say: say0, partIndex: 0, prefix_calls: []},
                  chosen_decision: c0,
                  rejected_decision: {type: rejOp, opOnly: true},
                  value_target: 1.0
                })) {
                  socialCount++
                  continue
                }
              }
            }
          }
        }
      }

      if (src.role === 'social') continue

      // Mine ALL turn depths (`ti >= 0`, preserving full `prior_turns`!)
      let tookSetup = false
      let tookRecall = false
      let tookQAck = false
      let tookNonComm = false
      let tookKb = false

      for (let ti = 0; ti < turns.length; ti++) {
        const t = turns[ti]
        const say = String(t?.say ?? '').trim()
        if (!say) continue
        const ext = extractAnyTurnCalls(t)
        if (!ext.ok || !ext.calls.length) continue
        // Skip fallback `dialog-say(act.interest)` prior setup turns (`Astra Review 18 §2`)!
        if (
          ti < turns.length - 1 &&
          ext.calls.length === 1 &&
          ext.calls[0].type === 'tool.dialog-say' &&
          String(ext.calls[0].args?.act ?? '') === 'act.interest'
        ) {
          continue
        }

        const firstCall = ext.calls[0]
        const isSetup = STATE_OR_REASON_SETUP_OPS.has(firstCall.type)
        const isRecall = firstCall.type === 'tool.session-recall'
        const isKbFind = firstCall.type === 'tool.knowledge-find'
        const isKbGet = ext.calls.length >= 2 && ext.calls[0].type === 'tool.knowledge-find' && ext.calls[1].type === 'tool.knowledge-get'
        const isSlotCorr = firstCall.type === 'tool.session-remember' && ti >= 1 && turns.slice(0, ti).some(pt => extractAnyTurnCalls(pt).calls?.some(pc => pc.type === 'tool.session-remember'))
        const isReasonQuery = firstCall.type === 'tool.reason-query'
        const isReasonCalc = firstCall.type === 'tool.reason-calc'
        const isNonCommAssert = firstCall.type === 'tool.reason-assert' && NON_COMMUTATIVE_RELS.has(String(firstCall.args?.rel ?? ''))

        const wantThisSetup =
          !tookSetup &&
          setupCount < wantSetupPerKind &&
          (setupBySourceCount[src.tag] ?? 0) < (setupCapBySource[src.tag] ?? wantSetupPerKind) &&
          isSetup &&
          !ext.calls.some(c => c.type === 'tool.dialog-say' || c.type === 'tool.reason-query' || c.type === 'tool.session-recall')
        const wantThisRecall = !tookRecall && recallSlotCount < wantRecallSlot && isRecall
        const wantThisQAck = !tookQAck && qNoAckCount < wantQuestionNoAck && (isRecall || isReasonQuery || isKbFind)
        const wantThisNonComm =
          !tookNonComm &&
          nonCommCount < Math.floor(wantNonCommAndKb * 0.6) &&
          (isNonCommAssert || (isReasonCalc && String(firstCall.args?.op ?? '') === 'calc.sub'))
        const wantThisKb = !tookKb && kbWrongFieldCount < Math.floor(wantNonCommAndKb * 0.4) && isKbGet
        const wantThisSlotCorr = slotCorrCount < wantSlotCorr && isSlotCorr

        if (!wantThisSetup && !wantThisRecall && !wantThisQAck && !wantThisNonComm && !wantThisKb && !wantThisSlotCorr) continue

        const readRes = readVisitorMessage(say, reader)
        if (readRes.parts.length !== 1) continue
        const proj = projectPartReading(readRes.parts[0])

        if (wantThisSetup) {
          if (proj.isQuestion) continue
          const relTag =
            firstCall.type === 'tool.reason-assert'
              ? String(firstCall.args?.rel ?? 'rel.other')
              : firstCall.type
          if (relTag === 'rel.at_loc' && setupAtLocCount >= maxAtLocSetup) continue

          const rep = await replayConversation(
            {id: `p-set-${src.tag}-${rIdx}-${ti}`, turns: turns.slice(0, ti + 1)},
            {config, reader, kb, featureHelper: helper}
          )
          const chosen = rep.ok ? rep.steps?.at(-1)?.decisions?.[0]?.call : null
          if (!chosen || !STATE_OR_REASON_SETUP_OPS.has(chosen.type)) continue
          const prior = turns.slice(0, ti)
          const ok1 = addPref({
            id: `pref-setstop-${setupCount + 1}`,
            family: 'declarative_setup_vs_stop_and_dialog',
            pref_reason: 'declarative_setup_no_premature_stop',
            sourceTag: src.tag,
            relTag,
            prior_turns: prior,
            state_turn: {say, partIndex: 0, prefix_calls: []},
            chosen_decision: chosen,
            rejected_decision: 'STOP',
            value_target: 1.0
          })
          const ok2 = addPref({
            id: `pref-setdlg-${setupCount + 1}`,
            family: 'declarative_setup_vs_stop_and_dialog',
            pref_reason: 'declarative_setup_not_social_dialog',
            sourceTag: src.tag,
            relTag,
            prior_turns: prior,
            state_turn: {say, partIndex: 0, prefix_calls: []},
            chosen_decision: chosen,
            rejected_decision: dialogNoop('act.interest'),
            value_target: 1.0
          })
          if (ok1 || ok2) {
            setupCount++
            setupBySourceCount[src.tag] = (setupBySourceCount[src.tag] ?? 0) + 1
            if (relTag === 'rel.at_loc') setupAtLocCount++
            tookSetup = true
          }
        }

        if ((wantThisRecall || wantThisQAck || wantThisNonComm || wantThisKb || wantThisSlotCorr) && !tookRecall && !tookQAck && !tookNonComm && !tookKb) {
          const rep = await replayConversation(
            {id: `p-q-${src.tag}-${rIdx}-${ti}`, turns: turns.slice(0, ti + 1)},
            {config, reader, kb, featureHelper: helper}
          )
          const lastStep = rep.ok ? rep.steps?.at(-1) : null
          const chosen0 = lastStep?.decisions?.[0]?.call
          if (!chosen0) continue
          const prior = turns.slice(0, ti)

          // 2. Indirect session recall slot accuracy (`Opus §3.1`)
          if (wantThisRecall && chosen0.type === 'tool.session-recall' && chosen0.args?.field) {
            const goldField = String(chosen0.args.field)
            const rivals = RECALL_CONFUSOR_FIELDS.filter(f => f !== goldField)
            // Prefer classic Opus §3.1 confusors (`likes` <-> `hobby` <-> `work` <-> `goal` <-> `name`)
            const preferredRivals =
              goldField === 'field.name'
                ? ['field.likes', 'field.hobby', 'field.work']
                : goldField === 'field.work'
                  ? ['field.hobby', 'field.goal', 'field.likes']
                  : goldField === 'field.hobby'
                    ? ['field.likes', 'field.work', 'field.goal']
                    : goldField === 'field.pet'
                      ? ['field.hobby', 'field.likes', 'field.work']
                      : goldField === 'field.city' || goldField === 'field.location'
                        ? ['field.work', 'field.hobby', 'field.likes']
                        : rivals
            const wrongField = rng.pick(preferredRivals)
            if (addPref({
              id: `pref-recslot-${recallSlotCount + 1}`,
              family: 'indirect_session_recall_slot_accuracy',
              pref_reason: 'indirect_session_recall_slot_accuracy',
              sourceTag: src.tag,
              relTag: goldField,
              prior_turns: prior,
              state_turn: {say, partIndex: 0, prefix_calls: []},
              chosen_decision: chosen0,
              rejected_decision: {
                type: 'tool.session-recall',
                args: {...chosen0.args, field: wrongField}
              },
              value_target: 1.0
            })) {
              recallSlotCount++
              tookRecall = true
            }
          }

          // 3. Question never answered with `dialog-say(act.interest | act.plain | act.musing)` (`Opus §3.2`)
          //    Reserve >= 35% quota for `tool.reason-query` so graph/logic/comparative queries are represented in `chosen`.
          const qAckOtherFull =
            chosen0.type !== 'tool.reason-query' &&
            qNoAckCount - qNoAckReasonQueryCount >= wantQuestionNoAck - minQNoAckReasonQuery
          if (
            wantThisQAck &&
            proj.isQuestion &&
            ['tool.session-recall', 'tool.reason-query', 'tool.knowledge-find'].includes(chosen0.type) &&
            !qAckOtherFull
          ) {
            const badAct = rng.pick(['act.interest', 'act.plain', 'act.musing'])
            if (addPref({
              id: `pref-qnoack-${qNoAckCount + 1}`,
              family: 'question_never_dialog_ack',
              pref_reason: 'question_never_dialog_ack',
              sourceTag: src.tag,
              relTag: chosen0.type,
              prior_turns: prior,
              state_turn: {say, partIndex: 0, prefix_calls: []},
              chosen_decision: chosen0,
              rejected_decision: dialogNoop(badAct),
              value_target: 1.0
            })) {
              qNoAckCount++
              if (chosen0.type === 'tool.reason-query') qNoAckReasonQueryCount++
              tookQAck = true
            }
          }

          // 5A. Non-commutative role swap (`more_than`, `less_than`, `before`, `after`, `calc.sub`)
          if (wantThisNonComm && chosen0.type === 'tool.reason-assert' && chosen0.args?.subject && chosen0.args?.object && chosen0.args.subject !== chosen0.args.object) {
            if (addPref({
              id: `pref-noncomm-${nonCommCount + 1}`,
              family: 'non_commutative_and_kb_grounded',
              pref_reason: 'non_commutative_arg_order',
              sourceTag: src.tag,
              relTag: String(chosen0.args.rel ?? 'rel'),
              prior_turns: prior,
              state_turn: {say, partIndex: 0, prefix_calls: []},
              chosen_decision: chosen0,
              rejected_decision: {
                type: 'tool.reason-assert',
                args: {...chosen0.args, subject: chosen0.args.object, object: chosen0.args.subject}
              },
              value_target: 1.0
            })) {
              nonCommCount++
              tookNonComm = true
            }
          } else if (wantThisNonComm && chosen0.type === 'tool.reason-calc' && chosen0.args?.op === 'calc.sub' && chosen0.args?.a && chosen0.args?.b && chosen0.args.a !== chosen0.args.b) {
            if (addPref({
              id: `pref-noncomm-${nonCommCount + 1}`,
              family: 'non_commutative_and_kb_grounded',
              pref_reason: 'non_commutative_arg_order',
              sourceTag: src.tag,
              relTag: 'calc.sub',
              prior_turns: prior,
              state_turn: {say, partIndex: 0, prefix_calls: []},
              chosen_decision: chosen0,
              rejected_decision: {
                type: 'tool.reason-calc',
                args: {...chosen0.args, a: chosen0.args.b, b: chosen0.args.a}
              },
              value_target: 1.0
            })) {
              nonCommCount++
              tookNonComm = true
            }
          }

          // 5B. Grounded step-2 KB field contrast (`knowledge-find -> knowledge-get`, `Astra Review 19 §3`)
          const chosenStep1 = lastStep?.decisions?.[1]?.call
          if (wantThisKb && chosen0.type === 'tool.knowledge-find' && chosenStep1?.type === 'tool.knowledge-get' && chosenStep1.args?.field) {
            const kbField = String(chosenStep1.args.field)
            const kbRivals = ['kb.legs', 'kb.eats', 'kb.habitat', 'kb.sound', 'kb.baby', 'kb.population', 'kb.capital', 'kb.country', 'kb.next', 'kb.currency', 'kb.other'].filter(f => f !== kbField)
            if (addPref({
              id: `pref-kbfield-${kbWrongFieldCount + 1}`,
              family: 'non_commutative_and_kb_grounded',
              pref_reason: 'grounded_kb_field_contrast',
              sourceTag: src.tag,
              relTag: kbField,
              prior_turns: prior,
              state_turn: {say, partIndex: 0, prefix_calls: [chosen0]},
              chosen_decision: chosenStep1,
              rejected_decision: {
                type: 'tool.knowledge-get',
                args: {...chosenStep1.args, field: rng.pick(kbRivals)}
              },
              value_target: 1.0
            })) {
              kbWrongFieldCount++
              tookKb = true
            }
          }

          // 6. Slot correction update vs STOP / recall / offer-correction (`Astra Review 19 §2`)
          if (wantThisSlotCorr && chosen0.type === 'tool.session-remember' && chosen0.args?.field) {
            const badOp = rng.pick(['STOP', 'tool.session-recall', 'tool.session-offer-correction'])
            const rej = badOp === 'STOP' ? 'STOP' : {type: badOp, opOnly: true}
            if (addPref({
              id: `pref-slotcorr-${slotCorrCount + 1}`,
              family: 'slot_correction_update',
              pref_reason: 'slot_correction_update_vs_noop',
              sourceTag: src.tag,
              relTag: String(chosen0.args.field),
              prior_turns: prior,
              state_turn: {say, partIndex: 0, prefix_calls: []},
              chosen_decision: chosen0,
              rejected_decision: rej,
              value_target: 1.0
            })) {
              slotCorrCount++
            }
          }
        }
      }
    }
  }

  // Second pass: guarantee `qNoAckReasonQueryCount >= minQNoAckReasonQuery` (`Astra Review 19 §1`)
  if (qNoAckReasonQueryCount < minQNoAckReasonQuery) {
    for (const src of files) {
      if (qNoAckReasonQueryCount >= minQNoAckReasonQuery) break
      if (src.role === 'social') continue
      let rows
      try {
        rows = readJsonlAny(src.path)
      } catch {
        continue
      }
      const indices = rng.shuffle(rows.map((_, i) => i))
      for (const rIdx of indices) {
        if (qNoAckReasonQueryCount >= minQNoAckReasonQuery) break
        const conv = rows[rIdx]
        const turns = Array.isArray(conv?.turns) ? conv.turns : []
        if (!turns.length || turns.some(t => !t || typeof t !== 'object' || (t.drawn && t.drawn !== 'nothing') || t.mentionsBoardNode)) continue
        if (hasLeak(turns.map(t => String(t?.say ?? '')), leakIdx)) continue
        for (let ti = 0; ti < turns.length; ti++) {
          if (qNoAckReasonQueryCount >= minQNoAckReasonQuery) break
          const t = turns[ti]
          const say = String(t?.say ?? '').trim()
          if (!say) continue
          const ext = extractAnyTurnCalls(t)
          if (!ext.ok || !ext.calls.length || ext.calls[0].type !== 'tool.reason-query') continue
          const readRes = readVisitorMessage(say, reader)
          if (readRes.parts.length !== 1) continue
          const proj = projectPartReading(readRes.parts[0])
          if (!proj.isQuestion) continue
          const rep = await replayConversation(
            {id: `p-qrq-${src.tag}-${rIdx}-${ti}`, turns: turns.slice(0, ti + 1)},
            {config, reader, kb, featureHelper: helper}
          )
          const chosen0 = rep.ok ? rep.steps?.at(-1)?.decisions?.[0]?.call : null
          if (chosen0?.type !== 'tool.reason-query') continue
          const badAct = rng.pick(['act.interest', 'act.plain', 'act.musing'])
          if (addPref({
            id: `pref-qnoack-${qNoAckCount + 1}`,
            family: 'question_never_dialog_ack',
            pref_reason: 'question_never_dialog_ack',
            sourceTag: src.tag,
            relTag: chosen0.type,
            prior_turns: turns.slice(0, ti),
            state_turn: {say, partIndex: 0, prefix_calls: []},
            chosen_decision: chosen0,
            rejected_decision: dialogNoop(badAct),
            value_target: 1.0
          })) {
            qNoAckCount++
            qNoAckReasonQueryCount++
          }
        }
      }
    }
  }

  // 4. Taxonomic kind-count in question vs `session-remember` (`Opus Review 18 §3.3`)
  //    Dynamically mined from WordNet `is_a` triples in SQLite catalog — ZERO hardcoded open-class word lists!
  const taxGroups = discoverWordNetTaxonomyGroups(6, 60)
  const numWords = {1: 'a', 2: 'two', 3: 'three', 4: 'four'}
  const verbs = ['I own', 'I have', 'I bought', 'I keep', 'I collected']
  let taxCount = 0
  let taxTries = 0
  while (taxCount < wantTaxCount && taxTries < wantTaxCount * 12 && taxGroups.length > 0) {
    taxTries++
    const grp = rng.pick(taxGroups)
    const nItems = rng.int(2, 4)
    const picked = rng.pickN(grp.children, nItems)
    let expectedTotal = 0
    const phrases = []
    for (const item of picked) {
      const q = rng.int(1, 3)
      expectedTotal += q
      const np = q === 1 ? `${/^[aeiou]/.test(item) ? 'an' : 'a'} ${item}` : `${numWords[q] || q} ${pluralizeSimple(item)}`
      phrases.push(np)
    }
    const listText =
      phrases.length === 2
        ? `${phrases[0]} and ${phrases[1]}`
        : `${phrases.slice(0, -1).join(', ')} and ${phrases.at(-1)}`
    const parentPl = pluralizeSimple(grp.parent)
    const verbPrefix = rng.pick(verbs)
    const qStem = rng.pick([
      `How many ${parentPl} do I have?`,
      `How many ${parentPl} do I own?`,
      `In total, how many ${parentPl} is that?`
    ])
    const say = `${verbPrefix} ${listText}. ${qStem}`
    if (hasLeak([say], leakIdx)) continue
    const readRes = readVisitorMessage(say, reader)
    if (readRes.parts.length !== 1) continue
    const partReading = readRes.parts[0]
    const wm = await buildWorkingMemory({
      sessionState: createEmptySessionState(),
      history: createEmptyHistory(),
      partReading,
      kb,
      enableDeduction: true
    })
    const conc = wm.conclusions?.[0]
    if (!conc || conc.diff !== expectedTotal) continue

    const chosen = {
      type: 'tool.reason-render',
      args: {format: 'rout.answer', verdict: `@${conc.id}`, focus: 'arg.none'}
    }
    const encoded = encodePartForDecision(config, createEmptySessionState(), createEmptyHistory(), partReading, wm)
    const boundCheck = bindCallArgumentsToHandles(chosen, encoded.allVisibleWires, null, null, config)
    if (!boundCheck.ok) continue

    if (addPref({
      id: `pref-taxcnt-${taxCount + 1}`,
      family: 'taxonomic_count_in_question_not_remember',
      pref_reason: 'taxonomic_count_in_question_not_remember',
      sourceTag: 'wordnet-taxonomy-dynamic',
      relTag: `is_a:${grp.parent}`,
      prior_turns: [],
      state_turn: {say, partIndex: 0, prefix_calls: []},
      chosen_decision: chosen,
      rejected_decision: {type: 'tool.session-remember', opOnly: true},
      value_target: 1.0
    })) {
      taxCount++
    }
  }

  catalog?.close?.()

  const authoredDir = join(outDir, 'authored')
  rmSync(outDir, {recursive: true, force: true})
  mkdirSync(authoredDir, {recursive: true})
  const prefsPath = join(authoredDir, 'preferences.jsonl')
  writeFileSync(prefsPath, prefs.map(p => JSON.stringify(p)).join('\n') + '\n')

  const manifest = {
    format: 'vsallm-v6-preferences-v1',
    batch: 'v6-prefs',
    enableStepWmRefresh: false,
    seed,
    totalPreferences: prefs.length,
    counts: {
      declarativeSetupPairs: setupCount * 2,
      declarativeSetupUniqueTurns: setupCount,
      declarativeSetupAtLocCount: setupAtLocCount,
      genuineSocialPairs: socialCount,
      indirectSessionRecallSlotPairs: recallSlotCount,
      questionNeverDialogAckPairs: qNoAckCount,
      questionNeverDialogAckReasonQueryPairs: qNoAckReasonQueryCount,
      taxonomicCountNotRememberPairs: taxCount,
      nonCommutativeArgOrderPairs: nonCommCount,
      kbGroundedFieldPairs: kbWrongFieldCount,
      slotCorrectionUpdatePairs: slotCorrCount
    },
    byFamily,
    bySource,
    byRelation,
    byTurnDepth,
    files: {
      'authored/preferences.jsonl': {
        rows: prefs.length,
        sha256: sha256File(prefsPath)
      }
    }
  }
  writeFileSync(join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
  writeFileSync(
    join(outDir, 'README.md'),
    `# v6-prefs (Stratified 5-Family Pairwise Preferences)\n\n` +
      `Built by \`vsaLLM/training/gen-v6-prefs.mjs\` (seed=${seed}, \`enableStepWmRefresh: false\`).\n` +
      `Total verified pairs: **${prefs.length}**.\n`
  )
  console.log('[gen-v6-prefs] DONE:', JSON.stringify(manifest.counts, null, 2))
  return manifest
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await generateV6Prefs()
}
