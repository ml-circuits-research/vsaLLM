// Comprehensive Free-Rollout Checkpoint Selector & Honest Multi-Suite Benchmark Evaluator (`scripts/evaluate-runs.mjs`).
// Evaluates on the EXACT browser Web Worker path (`createVsaModel` + `kernels.wasm` + `syntacticChunker` `chunker-i8.sc.gz`
// + `commonsense.json.gz` + `DecompressionStream('gzip')` browser `knowledgeBase` shards + `createCognitiveSession`).
//
// Modes:
//   1. `--mode select` — Selects winning checkpoint among `best`, `final`, and `soup` by FREE MULTI-TURN ROLLOUT
//      accuracy on the stratified validation set (never teacher-forced!) and promotes winner to `--promote`.
//   2. `--mode eval`   — Evaluates Run A and Run B (each with Deduction ON and Deduction OFF) + `(turn, firstItem)`
//      dummy baseline across all multi-turn validation suites and non-diagram `nlu-demo` diagnostic suites.

import assert from 'node:assert/strict'
import {cpSync, existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {join, resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {createVsaModel} from '../src/vsa/network.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase, loadCommonsense, createBrowserCatalog, parseQuantityPhrase} from '../src/kb/index.mjs'
import {exportKbShards, resolveDefaultCatalogDir} from './export-kb-shards.mjs'
import {evaluateConversationSuite, createTurnFirstItemDummyPolicy, matchesExpectedSubstring} from '../eval/harness.mjs'
import {resolveSopworldsRoot} from './workspace-root.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)

const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const CS_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/commonsense.json.gz')

function readJsonl(path) {
  return readFileSync(path, 'utf8')
    .split('\n')
    .filter(l => l.trim())
    .map(l => JSON.parse(l))
}

const sha256File = p => createHash('sha256').update(readFileSync(p)).digest('hex')

// Build exact browser-path environment (`chunker-i8.sc.gz` + `kernels.wasm` + `commonsense.json.gz` + lazy `.json.gz` KB shards)
async function loadBrowserParityEnv() {
  assert(existsSync(CHUNKER_PATH), `Real chunker-i8.sc.gz required at ${CHUNKER_PATH}`)
  const envLoadT0 = performance.now()
  const config = await compileVsaLlmMenu()
  const chunkerBuf = readFileSync(CHUNKER_PATH)
  const wasmBuf = existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  const csBuf = existsSync(CS_PATH) ? readFileSync(CS_PATH) : null

  const reader = await openSyntaxReader(chunkerBuf, {wasm: wasmBuf, allowTestChunker: false})
  const cs = csBuf ? await loadCommonsense(csBuf) : null
  const sharedAssetLoadMs = Number((performance.now() - envLoadT0).toFixed(3))

  const kbShardsDir = resolve(ROOT, 'runs/eval-kb-shards')
  const kbManifestPath = join(kbShardsDir, 'manifest.json')
  let kbManifest
  if (!existsSync(kbManifestPath) || !existsSync(join(kbShardsDir, 'procedures.json.gz'))) {
    mkdirSync(kbShardsDir, {recursive: true})
    kbManifest = exportKbShards({catalogDir: resolveDefaultCatalogDir(), outDir: kbShardsDir})
  } else {
    kbManifest = JSON.parse(readFileSync(kbManifestPath, 'utf8'))
  }

  const makeKb = () => {
    const browserCat = createBrowserCatalog({
      commonsense: cs,
      loadDomainShard: async domain => {
        const p = join(kbShardsDir, `${domain}.json.gz`)
        if (!existsSync(p)) return null
        const gz = readFileSync(p)
        const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))
        return JSON.parse(await new Response(stream).text())
      }
    })
    return createKnowledgeBase({commonsense: cs, catalog: browserCat})
  }

  return {
    config,
    reader,
    wasmBuf,
    makeKb,
    sharedAssetLoadMs,
    assetSizes: {
      readerBytes: chunkerBuf.length,
      wasmBytes: wasmBuf?.length ?? 0,
      commonsenseBytes: csBuf?.length ?? 0,
      lazyKbShardsBytes: kbManifest.totalCompressedBytes ?? 0
    }
  }
}

async function loadModelFromZip(zipPath, env) {
  const t0 = performance.now()
  const buf = readFileSync(zipPath)
  const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength)
  const model = await createVsaModel({archiveBytes: ab, wasmBytes: env.wasmBuf, config: env.config})
  model.archiveLoadMs = Number((performance.now() - t0).toFixed(3))
  return model
}

// Convert authored `vsallm-core-v1/authored/val.jsonl` (or `validation-conversations.jsonl`) into
// an oracle-graded free-rollout suite by executing the authored gold calls ONCE beforehand to record:
//   - EVERY `@wm.*` choice in the turn (zero last-write overwrite — Astra §2!)
//   - Exact multi-offer state (`expectedOffer`, `expectedTargets`, `expectedRemainingOffers`, `expectUntouchedOffers` — Astra §2!)
//   - Stored facts / premises on statement turns (`expectStoredFacts` / `expectPremises` — Astra §1!)
//   - `reason-query` `unknown`-verdict abstention classification & structured verdict/number/unit checks (Astra §3!)
async function buildFreeRolloutSuiteFromAuthored(convs, env) {
  const kb = env.makeKb()
  const {replayConversation} = await import('../training/replay-and-pack.mjs')
  const EXPLICIT_ORIGINS = new Set([
    'tool.reason-render',
    'tool.knowledge-get',
    'tool.session-offer-correction',
    'tool.session-recall',
    'tool.dialog-say'
  ])

  const suite = []
  for (const conv of convs) {
    const rep = await replayConversation(conv, {config: env.config, reader: env.reader, kb})
    if (!rep.ok) continue

    const stepsByTurn = new Map()
    for (const st of rep.steps) {
      if (!stepsByTurn.has(st.turnIndex)) stepsByTurn.set(st.turnIndex, [])
      stepsByTurn.get(st.turnIndex).push(st)
    }

    const turnSpecs = []
    let runningPendingOffers = []
    for (let ti = 0; ti < conv.turns.length; ti++) {
      const t = conv.turns[ti]
      const tSteps = stepsByTurn.get(ti) ?? []
      const histEx = rep.history?.[ti] ?? null
      const allCalls = tSteps.flatMap(s => s.decisions.map(d => d.call).filter(Boolean))
      const allOutcomes = tSteps.flatMap(s => s.outcomes ?? [])
      const fullOutcomes = histEx?.outcomes ?? allOutcomes
      const explicit = allOutcomes.filter(o => o.reply && EXPLICIT_ORIGINS.has(o.origin)).map(o => o.reply)
      const receipts = allOutcomes.filter(o => o.reply && !EXPLICIT_ORIGINS.has(o.origin)).map(o => o.reply)
      const goldReply = (explicit.length ? explicit : receipts).join(' ').trim()

      // Record EVERY `@wm.*` choice in this turn without overwriting earlier parts/steps!
      const expectedWmChoices = []
      for (const c of allCalls) {
        for (const [slot, v] of Object.entries(c.args ?? {})) {
          if (typeof v === 'string') {
            const m = v.match(/^(wm\.(?:c|n|offer|f|d))(\d+)$/)
            if (m) {
              expectedWmChoices.push({
                op: c.type,
                slot,
                ref: v,
                kindPrefix: m[1],
                targetIndex: Number(m[2])
              })
            }
          }
        }
      }

      const offerCalls = allCalls.filter(c => c.type === 'tool.session-offer-correction')
      const hasOfferCall = offerCalls.length > 0
      const applyCall = allCalls.find(c => c.type === 'tool.session-apply-correction')

      // Astra §3: Include `reason-query` -> `reason-render` `unknown`-verdict (`status === 'miss'`) turns in `isAbstain`!
      const hasRenderOrLookupMiss =
        allOutcomes.some(
          o =>
            (o.origin === 'tool.reason-render' || o.origin === 'tool.session-recall' || o.origin === 'tool.knowledge-get') &&
            o.status === 'miss'
        ) &&
        !allOutcomes.some(
          o =>
            (o.origin === 'tool.reason-render' || o.origin === 'tool.session-recall' || o.origin === 'tool.knowledge-get') &&
            (o.status === 'found' || o.status === 'contradiction')
        )

      const isAbstain =
        !hasOfferCall &&
        !applyCall &&
        (allCalls.some(
          c =>
            (c.type === 'tool.dialog-say' && (c.args?.act === 'act.no-answer' || String(c.args?.about ?? '').startsWith('wm.n'))) ||
            (c.type === 'tool.reason-render' && String(c.args?.verdict ?? '').startsWith('wm.n'))
        ) ||
          hasRenderOrLookupMiss)

      // Track open offers across gold turns so multi-offer partial confirmations know exact remaining offers!
      const offersOpenedHere = fullOutcomes.filter(o => o?.pendingOffer).map(o => o.pendingOffer)
      if (offersOpenedHere.length) {
        for (const no of offersOpenedHere) {
          runningPendingOffers = runningPendingOffers.filter(
            x => (x.offerId || x.id) !== (no.offerId || no.id) && x.summary !== no.summary
          )
          runningPendingOffers.push(no)
        }
      }
      let closedOfferObj = null
      if (applyCall) {
        const closedOut = fullOutcomes.find(o => o?.origin === 'tool.session-apply-correction' && o?.closeOffer)
        const cid = closedOut?.closedOfferId
        const csum = closedOut?.closedOfferSummary
        closedOfferObj =
          runningPendingOffers.find(o => (cid && (o.offerId || o.id) === cid) || (csum && o.summary === csum)) ?? null
        if (cid) runningPendingOffers = runningPendingOffers.filter(o => (o.offerId || o.id) !== cid)
        else if (csum && runningPendingOffers.length > 1) runningPendingOffers = runningPendingOffers.filter(o => o.summary !== csum)
        else runningPendingOffers = []
      }

      const rememberOutcomes = fullOutcomes.filter(o => o?.origin === 'tool.session-remember' && o?.committedFact)
      const assertOutcomes = fullOutcomes.filter(o => o?.origin === 'tool.reason-assert' && Array.isArray(o?.items))

      const isPureSetupOrStatement =
        !isAbstain &&
        !hasOfferCall &&
        !applyCall &&
        allCalls.every(
          c =>
            c.type === 'tool.session-remember' ||
            c.type === 'tool.reason-assert' ||
            c.type === 'tool.reason-scope' ||
            (c.type === 'tool.dialog-say' && c.args?.act !== 'act.no-answer' && c.args?.act !== 'act.about-assistant')
        )

      const spec = {visitor: t.say}
      if (expectedWmChoices.length > 0) {
        spec.expectedWmChoices = expectedWmChoices
        spec.expectedWmIndex = expectedWmChoices[0].targetIndex
        spec.expectedWmRef = expectedWmChoices[0].ref
      }

      if (isAbstain) {
        spec.expectAbstain = true
      } else if (hasOfferCall) {
        spec.expectCorrectionOffer = true
        spec.expectSubstrings = ['do you mean']
        const latestOpened = offersOpenedHere.at(-1)
        if (latestOpened?.targets?.length) {
          spec.expectedOffer = {
            roles: latestOpened.targets.map(tg => tg.role).filter(Boolean),
            values: latestOpened.targets.map(tg => tg.after).filter(Boolean)
          }
        }
      } else if (applyCall) {
        const isAccept = applyCall.args?.decision === 'confirm.accept'
        spec.expectedRemainingOffers = runningPendingOffers.length
        spec.expectUntouchedOffers = runningPendingOffers.map(o => o.summary).filter(Boolean)
        const hasFollowUpRender = allCalls.some(
          c => c.type === 'tool.reason-render' || c.type === 'tool.session-recall' || c.type === 'tool.knowledge-get'
        )
        spec.hasFollowUpQuestion = hasFollowUpRender

        if (isAccept) {
          spec.expectCorrectionApplied = true
          if (histEx?.priorValues?.length) {
            spec.expectedTargets = histEx.priorValues.map(pv => ({
              role: pv.role,
              field: pv.field,
              before: pv.before,
              after: pv.after
            }))
          }
        } else {
          spec.expectCorrectionRejected = true
          if (closedOfferObj?.summary) spec.rejectedOfferSummary = closedOfferObj.summary
        }

        if (hasFollowUpRender) {
          const followReply = allOutcomes
            .filter(o => o.origin !== 'tool.session-apply-correction' && o.reply && EXPLICIT_ORIGINS.has(o.origin))
            .map(o => o.reply)
            .join(' ')
            .trim()
          const targetText = followReply || goldReply
          const headTok = targetText.split(/[.,;—()]/)[0].trim()
          if (headTok) spec.expectSubstrings = [headTok]
        }
      } else if (isPureSetupOrStatement) {
        // Astra §1: Grade stored facts & asserted premises on statement turns (leaving only pure social turns ungraded!)
        if (rememberOutcomes.length > 0) {
          spec.expectStoredFacts = rememberOutcomes.map(o => ({
            subject: o.committedFact.subject,
            field: o.committedFact.field,
            role: o.committedFact.role,
            value: o.committedFact.value,
            ...(o.committedFact.numValue !== undefined ? {numValue: o.committedFact.numValue} : {})
          }))
        }
        const assertedPrems = assertOutcomes.flatMap(o => o.items ?? []).filter(Boolean)
        if (assertedPrems.length > 0) {
          spec.expectPremises = assertedPrems.map(p => ({
            rel: p.rel,
            subject: p.rawSubject || p.subject,
            object: p.rawObject || p.object,
            polarity: p.polarity
          }))
        }
      } else if (goldReply) {
        // Structured verdict / number / unit + key substring extraction
        const cleanHead = goldReply.split(/[.;—(]/)[0].replace(/^(?:Your|My|The|A|An)\s+/i, '').trim()
        if (/^Yes\b/.test(goldReply)) {
          spec.expectSubstrings = ['yes']
          spec.expectedAnswer = {verdict: 'yes'}
        } else if (/^No\b/.test(goldReply)) {
          spec.expectSubstrings = ['no']
          spec.expectedAnswer = {verdict: 'no'}
        } else if (/\b(?:contradict|conflict)/i.test(goldReply)) {
          spec.expectSubstrings = ['conflict']
          spec.expectedAnswer = {verdict: 'contradiction'}
        } else if (cleanHead) {
          const primaryChunk = cleanHead.split(',')[0].trim()
          spec.expectSubstrings = [primaryChunk]
          const parsedQ = parseQuantityPhrase(primaryChunk)
          if (parsedQ && (parsedQ.unit || Number.isFinite(parsedQ.value))) {
            spec.expectedAnswer = {
              verdict: 'value',
              number: parsedQ.value,
              ...(parsedQ.unit ? {unit: parsedQ.unit} : {})
            }
          }
        }
      }

      turnSpecs.push(spec)
    }

    suite.push({
      id: conv.id,
      family: conv.family ?? 'val',
      confirmed: conv.confirmed,
      turns: turnSpecs
    })
  }
  return suite
}

// Official `nlu-demo/benchmarks/webmeet/cases/dialogue/evaluate.mjs` 3-way classifier (`right | wrong | unanswered`)
const COURTESY_RE = /^(ok(ay)?|sure|got it|thanks?|thank you|sounds good|great|nice|alright|noted|fair enough|understood|i see|you're welcome|hello|hi|bye)[.!, ]*$/i
const UNK_RE = /(i don['’]t know|i do not know|cannot know|can['’]t tell|no way to know|not enough information|not enough evidence|insufficient information|not necessarily|does(?:n['’]t| not) follow|can(?:['’]t|not) conclude|nothing on record|no record of|haven['’]t told|not told|didn['’]t say|does not establish|couldn['’]t find|don['’]t have a public record|can['’]t be sure|not universal|unknown|missing)/i
const ANSWER_TOOLS = new Set([
  'tool.session-recall',
  'tool.session-apply-correction',
  'tool.knowledge-find',
  'tool.knowledge-get',
  'tool.reason-query',
  'tool.reason-calc',
  'tool.reason-render'
])
const ONES = {zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19}
const TENS = {twenty: 20, thirty: 30, forty: 40, fifty: 50, sixty: 60, seventy: 70, eighty: 80, ninety: 90}
function normalizeNumbers(s) {
  let out = s.replace(/\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s]+(one|two|three|four|five|six|seven|eight|nine)\b/g, (_, t, o) => String(TENS[t] + ONES[o]))
  out = out.replace(/\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b/g, m => String(TENS[m]))
  out = out.replace(/\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)\b/g, m => String(ONES[m]))
  return out
}
const fold = s => String(s ?? '').toLowerCase().replace(/\s+/g, ' ').trim()
const foldNum = s => normalizeNumbers(fold(s))

function classifyCoherenceCase(c, reply, toolCalls) {
  const raw = String(reply ?? '').trim()
  const low = fold(raw)
  const answeredWithTool = toolCalls.some(t => ANSWER_TOOLS.has(t))
  const explicitNoAnswerAct = toolCalls.includes('tool.dialog-say:no-answer')
  if (!raw) return 'unanswered'
  if (COURTESY_RE.test(raw)) return 'unanswered'
  const lastTurn = fold(c.turns.at(-1))
  if (lastTurn && lastTurn.length >= 10 && low.replace(/[?.!]/g, '') === lastTurn.replace(/[?.!]/g, '')) return 'unanswered'

  const saysUnk = UNK_RE.test(raw)
  if (c.expectUnknown) {
    if (saysUnk && (answeredWithTool || explicitNoAnswerAct)) return 'right'
    if (!answeredWithTool) return 'unanswered'
    return 'wrong'
  }
  if (saysUnk || !answeredWithTool) return 'unanswered'

  const lowNum = foldNum(raw)
  const hasAcc = (c.acceptedSubstrings ?? []).some(sub => {
    const f = fold(sub)
    return low.includes(f) || lowNum.includes(foldNum(sub))
  })
  const hasBad = (c.forbiddenSubstrings ?? []).some(sub => sub && low.includes(fold(sub)))
  return hasAcc && !hasBad ? 'right' : 'wrong'
}

async function runCoherenceSuite(casesPath, policy, env, enableDeduction) {
  const cases = readJsonl(casesPath)
  const kb = env.makeKb()
  const overall = {n: 0, right: 0, wrong: 0, unanswered: 0}
  const byType = {}
  const latencies = []

  for (const c of cases) {
    const session = createCognitiveSession({policy, reader: env.reader, kb, config: env.config, enableDeduction})
    let lastRes = null
    for (const msg of c.turns) {
      lastRes = await session.send(msg)
      latencies.push(lastRes.exchange.timings.totalMs)
    }
    const calls = (lastRes?.exchange?.calls ?? []).map(x =>
      x.type === 'tool.dialog-say' && x.args?.act === 'act.no-answer' ? 'tool.dialog-say:no-answer' : x.type
    )
    const outcome = classifyCoherenceCase(c, lastRes?.replyText ?? '', calls)
    overall.n++
    overall[outcome]++
    byType[c.type] ??= {n: 0, right: 0, wrong: 0, unanswered: 0}
    byType[c.type].n++
    byType[c.type][outcome]++
  }

  return {
    total: overall.n,
    right: overall.right,
    wrong: overall.wrong,
    unanswered: overall.unanswered,
    rightPct: Number(((100 * overall.right) / Math.max(1, overall.n)).toFixed(1)),
    wrongPct: Number(((100 * overall.wrong) / Math.max(1, overall.n)).toFixed(1)),
    meanTurnLatencyMs: Number((latencies.reduce((a, b) => a + b, 0) / Math.max(1, latencies.length)).toFixed(2)),
    byType
  }
}

function pluralizeSimple(term) {
  if (term.endsWith('y') && !/[aeiou]y$/i.test(term)) return term.slice(0, -1) + 'ies'
  if (/(?:s|x|z|ch|sh)$/i.test(term)) return term + 'es'
  return term + 's'
}

async function runKnowledge163Heldout(policy, env, enableDeduction) {
  const heldoutPath = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/context/knowledge163/heldout.jsonl')
  const termsPath = resolve(SOPWORLDS, 'sop-llm-dataset/datasets/common/simulation/batches/knowledge163/terms.json')
  const rows = readJsonl(heldoutPath)
  const terms = JSON.parse(readFileSync(termsPath, 'utf8'))
  const kb = env.makeKb()

  const KIND_TO_POOL = {
    about: r => terms[r.thing || 'country'],
    country: () => terms.city,
    capital: () => terms.country,
    'capital-of': () => terms.capital,
    population: () => terms.country,
    legs: () => terms.animal,
    eats: () => terms.animal,
    habitat: () => terms.animal,
    baby: () => terms.animal,
    sound: () => terms.animal
  }
  const KIND_TO_KB = {
    country: ['knowledge.places', 'kb.country', 'direction.out'],
    capital: ['knowledge.places', 'kb.capital', 'direction.out'],
    'capital-of': ['knowledge.places', 'kb.capital', 'direction.in'],
    population: ['knowledge.places', 'kb.population', 'direction.out'],
    legs: ['knowledge.general', 'kb.legs', 'direction.out'],
    eats: ['knowledge.general', 'kb.eats', 'direction.out'],
    habitat: ['knowledge.general', 'kb.habitat', 'direction.out'],
    baby: ['knowledge.general', 'kb.baby', 'direction.out'],
    sound: ['knowledge.general', 'kb.sound', 'direction.out'],
    next: ['knowledge.basics', 'kb.next', 'direction.out']
  }

  let right = 0
  let wrong = 0
  let unanswered = 0

  for (const [idx, r] of rows.entries()) {
    let term = r.term
    if (!term) {
      const pool = KIND_TO_POOL[r.kind]?.(r) ?? terms.country
      term = pool[idx % pool.length]
    }
    const text = r.text.replaceAll('{XS}', pluralizeSimple(term)).replaceAll('{X}', term)

    const session = createCognitiveSession({policy, reader: env.reader, kb, config: env.config, enableDeduction})
    const res = await session.send(text)
    const reply = String(res.replyText ?? '').trim()
    const calls = res.exchange.calls ?? []

    if (r.kind === 'unknown') {
      const abstained =
        UNK_RE.test(reply) ||
        (res.exchange.outcomes ?? []).every(o => o.status === 'miss')
      if (!reply) unanswered++
      else if (abstained) right++
      else wrong++
      continue
    }

    if (!reply || UNK_RE.test(reply)) {
      unanswered++
      continue
    }

    if (r.kind === 'about') {
      const src = r.thing === 'animal' ? 'knowledge.general' : 'knowledge.places'
      const found = await kb.find(term, src)
      const gOther = kb.get({...found, query: term}, 'kb.other', 'direction.out')
      const getOutcomes = (res.exchange.outcomes ?? []).filter(
        o => o.origin === 'tool.knowledge-get' && o.status === 'found'
      )
      // Astra §3: Verify the actual displayed subject matches `term`, at least one real KB value for `term`
      // is shown in `reply`, and an actual KB citation/source was recorded on the exchange!
      const subjectMatched =
        matchesExpectedSubstring(reply, term) ||
        matchesExpectedSubstring(reply, pluralizeSimple(term))
      const expectedVals = [
        ...(gOther.values ?? []),
        ...(found.records ?? []).flatMap(rec =>
          Object.entries(rec.fields ?? {})
            .filter(([k]) => !['name', 'subject', 'id', 'core.source', 'polarity', 'weight'].includes(k))
            .flatMap(([, v]) => (Array.isArray(v) ? v : [v]))
            .map(v => String(v ?? '').trim())
        )
      ].filter(v => v.length >= 2)
      const validSources = new Set((found.records ?? []).map(rec => rec.source).filter(Boolean))
      const hasValidSource =
        (res.exchange.citations ?? []).length > 0 &&
        (validSources.size === 0 || (res.exchange.citations ?? []).some(c => validSources.has(c) || c.includes('commonsense') || c.includes('cldr')))
      const valueDisplayed = expectedVals.some(v => matchesExpectedSubstring(reply, v))

      if (getOutcomes.length > 0 && found.status === 'found' && subjectMatched && valueDisplayed && hasValidSource) {
        right++
      } else {
        wrong++
      }
      continue
    }

    const spec = KIND_TO_KB[r.kind]
    if (!spec) {
      unanswered++
      continue
    }
    const [src, field, dir] = spec
    const b = await kb.find(term, src)
    const g = kb.get({...b, query: term}, field, dir)
    if (g.status !== 'found') {
      if (UNK_RE.test(reply)) right++
      else unanswered++
      continue
    }
    const lowRep = reply.toLowerCase().replace(/,/g, '')
    const hit = (g.values ?? []).some(v => lowRep.includes(String(v).toLowerCase().replace(/,/g, '')))
    if (hit) right++
    else wrong++
  }

  return {
    total: rows.length,
    right,
    wrong,
    unanswered,
    rightPct: Number(((100 * right) / rows.length).toFixed(1)),
    wrongPct: Number(((100 * wrong) / rows.length).toFixed(1))
  }
}

const PROBE_REVIEW6_MOVEMENTS = [
  {id: 'm01', turns: ['The bike is in the shed. Milo carries the bike to the garage. Milo carries the bike to the yard. Where is the bike now?'], expect: /\byard\b/i},
  {id: 'm02', turns: ['The kettle is in the kitchen. Vera moves the kettle to the pantry. Where is the kettle now?'], expect: /\bpantry\b/i},
  {id: 'm03', turns: ['The parcel is in the lobby. Otto brings the parcel to the office. Otto takes the parcel to the annex. Otto carries the parcel to the vault. Where is the parcel now?'], expect: /\bvault\b/i},
  {id: 'm04', turns: ['The tray is on the counter. Alma carries the tray to the terrace. Alma sets the tray in the conservatory. Alma moves the tray to the cellar. Alma carries the tray to the attic. Where is the tray now?'], expect: /\battic\b/i},
  {id: 'm05', turns: ['The rope is in the boat. Ivo hauls the rope to the dock. Ivo drags the rope to the barn. Ivo moves the rope to the shed. Ivo carries the rope to the loft. Ivo brings the rope to the porch. Where is the rope now?'], expect: /\bporch\b/i},
  {id: 'm06', turns: ['Nora starts in the hall. Nora walks to the study. Where is Nora now?'], expect: /\bstudy\b/i},
  {id: 'm07', turns: ['Tomas is in the garden. Tomas goes to the kitchen. Tomas walks to the balcony. Where is Tomas now?'], expect: /\bbalcony\b/i},
  {id: 'm08', turns: ['Lina starts in the harbor. Lina travels to the depot. Lina moves to the plaza. Lina heads to the tower. Where is Lina now?'], expect: /\btower\b/i},
  {id: 'm09', turns: ['Bram is in the cabin. Bram walks to the meadow. Bram goes to the bridge. Bram moves to the mill. Bram heads to the cottage. Where is Bram now?'], expect: /\bcottage\b/i},
  {id: 'm10', turns: ['Zora starts in the archive. Zora walks to the studio. Zora goes to the gallery. Zora moves to the atrium. Zora heads to the terrace. Zora walks to the rooftop. Where is Zora now?'], expect: /\brooftop\b/i},
  {id: 'm11', turns: ['The wrench is in the drawer.', 'Tariq carries the wrench to the bench.', 'Where is the wrench now?'], expect: /\bbench\b/i},
  {id: 'm12', turns: ['The lantern is in the hall.', 'Ingrid takes the lantern to the cellar.', 'Ingrid moves the lantern to the porch.', 'Where is the lantern now?'], expect: /\bporch\b/i},
  {id: 'm13', turns: ['The crate is in the alley.', 'Miro moves the crate to the dock.', 'Miro brings the crate to the hangar.', 'Miro carries the crate to the depot.', 'Where is the crate now?'], expect: /\bdepot\b/i},
  {id: 'm14', turns: ['The drum is in the courtyard.', 'Hana rolls the drum to the garage.', 'Hana carries the drum to the shed.', 'Hana moves the drum to the barn.', 'Hana puts the drum in the loft.', 'Where is the drum now?'], expect: /\bloft\b/i},
  {id: 'm15', turns: ['The helmet is in the locker.', 'Rami carries the helmet to the car.', 'Rami takes the helmet to the tent.', 'Rami moves the helmet to the cabin.', 'Rami brings the helmet to the hut.', 'Rami carries the helmet to the shed.', 'Where is the helmet now?'], expect: /\bshed\b/i},
  {id: 'm16', turns: ['Pietro starts in the office.', 'Pietro walks to the cafe.', 'Where is Pietro now?'], expect: /\bcafe\b/i},
  {id: 'm17', turns: ['Klara is in the station.', 'Klara goes to the museum.', 'Klara walks to the park.', 'Where is Klara now?'], expect: /\bpark\b/i},
  {id: 'm18', turns: ['Jonas is in the bakery.', 'Jonas walks to the market.', 'Jonas heads to the harbor.', 'Jonas moves to the lighthouse.', 'Where is Jonas now?'], expect: /\blighthouse\b/i},
  {id: 'm19', turns: ['Sonia starts in the lobby.', 'Sonia goes to the lounge.', 'Sonia walks to the terrace.', 'Sonia heads to the garden.', 'Sonia moves to the pavilion.', 'Where is Sonia now?'], expect: /\bpavilion\b/i},
  {id: 'm20', turns: ['Freya is in the cottage.', 'Freya walks to the orchard.', 'Freya goes to the pond.', 'Freya moves to the barn.', 'Freya heads to the stable.', 'Freya walks to the gate.', 'Where is Freya now?'], expect: /\bgate\b/i}
]

async function runProbeReview6Movements(policy, env, enableDeduction) {
  const kb = env.makeKb()
  let right = 0
  let wrong = 0
  let unanswered = 0
  for (const p of PROBE_REVIEW6_MOVEMENTS) {
    const session = createCognitiveSession({policy, reader: env.reader, kb, config: env.config, enableDeduction})
    let last = null
    for (const msg of p.turns) last = await session.send(msg)
    const rep = String(last?.replyText ?? '').trim()
    if (!rep || UNK_RE.test(rep)) unanswered++
    else if (p.expect.test(rep)) right++
    else wrong++
  }
  return {
    total: PROBE_REVIEW6_MOVEMENTS.length,
    right,
    wrong,
    unanswered,
    rightPct: Number(((100 * right) / PROBE_REVIEW6_MOVEMENTS.length).toFixed(1))
  }
}

// PROPOSAL.md §4 illustrative conversation — explicitly flagged `seenStructure: true` per Opus §1.5!
const PROPOSAL_SECTION4_SEEN_STRUCTURE_SUITE = [
  {
    id: 'proposal-sec4-accept',
    turns: [
      {visitor: 'I spent two nights in Riga and five in Oslo.'},
      {visitor: 'Which one did I stay in longer?', expectSubstrings: ['oslo'], forbidSubstrings: ['riga, by']},
      {visitor: 'Sorry, I got them backwards.', expectCorrectionOffer: true, expectSubstrings: ['do you mean', 'riga', 'oslo']},
      {visitor: 'Yes. So which was longer?', expectCorrectionApplied: true, expectSubstrings: ['riga'], forbidSubstrings: ['oslo']},
      {visitor: 'And where was I happier?', expectAbstain: true}
    ]
  },
  {
    id: 'proposal-sec4-reject-paired',
    turns: [
      {visitor: 'I spent two nights in Riga and five in Oslo.'},
      {visitor: 'Sorry, I got them backwards.', expectCorrectionOffer: true, expectSubstrings: ['do you mean']},
      {visitor: 'No. So which was longer?', expectCorrectionRejected: true, expectSubstrings: ['oslo'], forbidSubstrings: ['riga']}
    ]
  }
]

async function main() {
  const args = process.argv.slice(2)
  const opt = (f, d) => {
    const i = args.indexOf(f)
    return i >= 0 ? args[i + 1] : d
  }
  const mode = opt('--mode', 'eval')
  const env = await loadBrowserParityEnv()

  const coreValPath = resolve(SOPWORLDS, 'sop-llm-dataset/datasets/common/simulation/batches/vsallm-core-v1/authored/val.jsonl')
  const coreValConvs = readJsonl(coreValPath)
  const coreValSuite = await buildFreeRolloutSuiteFromAuthored(coreValConvs, env)

  if (mode === 'select') {
    const shardsDir = resolve(opt('--shards-dir', resolve(ROOT, 'runs/pack-runA')))
    const selectBy = opt('--select-by', 'gradedTurnAcc')
    const fullValConvs = readJsonl(join(shardsDir, 'holdout/validation-conversations.jsonl'))
    const fullValSuite = await buildFreeRolloutSuiteFromAuthored(fullValConvs, env)
    const candSpec = opt('--candidates', '')
    const promotePath = opt('--promote', null)
    assert(candSpec, '--mode select requires --candidates name1=path1,name2=path2')

    // PROPOSAL.md §8 & Astra §1: Report all evaluation dimensions separately (NO 45/35/20 weighted composite sum!)
    const results = []
    for (const pair of candSpec.split(',').filter(Boolean)) {
      const [label, relP] = pair.split('=')
      const fullP = resolve(relP)
      if (!existsSync(fullP)) continue
      const model = await loadModelFromZip(fullP, env)
      const kb = env.makeKb()
      const repFull = await evaluateConversationSuite({
        suite: fullValSuite,
        systemName: label,
        kb,
        disclosure: {assetColdLoadMs: Number((env.sharedAssetLoadMs + (model.archiveLoadMs ?? 0)).toFixed(3))},
        createAdapter: () => createCognitiveSession({policy: model, reader: env.reader, kb, config: env.config, enableDeduction: true})
      })
      const c = repFull.counts
      const turnAcc = c.right / Math.max(1, c.gradedTurns)
      const convAcc = c.conversationsResolved / Math.max(1, c.gradedConversations)
      const item1Acc = c.wmItem1Correct / Math.max(1, c.wmItem1Cases)
      const item2Acc = c.wmItem2PlusCorrect / Math.max(1, c.wmItem2PlusCases)
      const factAcc = c.factualCorrect / Math.max(1, c.factualQuestions)
      const abstAcc = c.appropriateAbstentions / Math.max(1, c.abstentionCases)
      const corrAcc = c.correctionsHandled / Math.max(1, c.correctionCases)
      results.push({
        label,
        archivePath: fullP,
        sha256: sha256File(fullP),
        bytes: readFileSync(fullP).length,
        gradedTurnAcc: Number((turnAcc * 100).toFixed(2)),
        gradedConvResolvedAcc: Number((convAcc * 100).toFixed(2)),
        ungradedConversations: c.ungradedConversations,
        factualAcc: Number((factAcc * 100).toFixed(2)),
        appropriateAbstentionAcc: Number((abstAcc * 100).toFixed(2)),
        correctionsAcc: Number((corrAcc * 100).toFixed(2)),
        wmItem1Acc: Number((item1Acc * 100).toFixed(2)),
        wmItem2PlusAcc: Number((item2Acc * 100).toFixed(2)),
        emptyPolicyTurns: c.emptyPolicyTurns,
        sessionCreateMs: repFull.sessionCreateMs,
        assetColdLoadMs: repFull.assetColdLoadMs,
        counts: c,
        vsaDiagnostics: repFull.vsaDiagnostics
      })
    }

    const ALLOWED_SELECT_METRICS = new Set([
      'gradedTurnAcc',
      'gradedConvResolvedAcc',
      'wmItem2PlusAcc',
      'factualAcc',
      'correctionsAcc'
    ])
    const primaryMetric = ALLOWED_SELECT_METRICS.has(selectBy) ? selectBy : 'gradedTurnAcc'
    results.sort(
      (a, b) =>
        b[primaryMetric] - a[primaryMetric] ||
        b.wmItem2PlusAcc - a.wmItem2PlusAcc ||
        b.gradedConvResolvedAcc - a.gradedConvResolvedAcc
    )
    const winner = results[0]
    assert(winner, 'No valid candidate archives evaluated')

    if (promotePath) {
      const dst = resolve(promotePath)
      mkdirSync(resolve(dst, '..'), {recursive: true})
      cpSync(winner.archivePath, dst)
    }

    const selReport = {
      selectionCriterion: `${primaryMetric} (separate metrics reported per PROPOSAL.md §8; zero weighted composite score)`,
      selectedWinner: winner.label,
      promotedTo: promotePath ? resolve(promotePath) : null,
      winnerSha256: winner.sha256,
      winnerBytes: winner.bytes,
      candidates: results
    }
    const outJson = opt('--out', null)
    if (outJson) writeFileSync(resolve(outJson), JSON.stringify(selReport, null, 2) + '\n')
    console.log(JSON.stringify(selReport, null, 2))
    return
  }

  // Full Evaluation Mode (`--mode eval`)
  const runARaw = opt('--runA', resolve(ROOT, 'weights/vsallm-runA.zip'))
  const runBRaw = opt('--runB', resolve(ROOT, 'weights/vsallm-runB.zip'))
  const runAPath = runARaw && runARaw !== 'none' ? resolve(runARaw) : null
  const runBPath = runBRaw && runBRaw !== 'none' ? resolve(runBRaw) : null
  const deductionMode = opt('--deduction', 'both').toLowerCase()
  const skipFullVal = args.includes('--skip-full-val')
  const shardsDir = resolve(opt('--shards-dir', resolve(ROOT, 'runs/pack-runA')))
  const outPath = resolve(opt('--out', resolve(ROOT, 'runs/eval-full-report.json')))

  const fullValConvs = skipFullVal ? [] : readJsonl(join(shardsDir, 'holdout/validation-conversations.jsonl'))
  const fullValSuite = skipFullVal ? [] : await buildFreeRolloutSuiteFromAuthored(fullValConvs, env)

  // Reordered-turn invariance suite (Opus §1.3): swap independent fact-stating Turns 0 and 1 on all 2/3-pair multi-candidate validation conversations!
  const multiValConvs = coreValConvs.filter(c => c.family === 'multi_candidate_stay_qty_swap_abstain')
  const origMultiSuite = coreValSuite.filter(s => s.family === 'multi_candidate_stay_qty_swap_abstain')
  const reorderedMultiSuite = origMultiSuite.map(s => ({
    ...s,
    id: s.id + '-reordered',
    turns: [s.turns[1], s.turns[0], ...s.turns.slice(2)]
  }))
  void multiValConvs

  const systems = []
  if (runAPath && existsSync(runAPath)) {
    const modA = await loadModelFromZip(runAPath, env)
    if (deductionMode !== 'off') systems.push({key: 'runA_deduction_on', label: 'Run A · Core (Deduction ON)', policy: modA, enableDeduction: true, archivePath: runAPath})
    if (deductionMode !== 'on') systems.push({key: 'runA_deduction_off', label: 'Run A · Core (Deduction OFF)', policy: modA, enableDeduction: false, archivePath: runAPath})
  }
  if (runBPath && existsSync(runBPath)) {
    const modB = await loadModelFromZip(runBPath, env)
    if (deductionMode !== 'off') systems.push({key: 'runB_deduction_on', label: 'Run B · Dialogue (Deduction ON)', policy: modB, enableDeduction: true, archivePath: runBPath})
    if (deductionMode !== 'on') systems.push({key: 'runB_deduction_off', label: 'Run B · Dialogue (Deduction OFF)', policy: modB, enableDeduction: false, archivePath: runBPath})
  }

  // Dummy `(turnNumber, firstItem)` rule baseline on coreValSuite & fullValSuite (Opus §1.3)
  const kbDummy = env.makeKb()
  const dummyCoreVal = await evaluateConversationSuite({
    suite: coreValSuite,
    systemName: 'Dummy (turnIndex, firstItem)',
    createAdapter: () => createCognitiveSession({policy: createTurnFirstItemDummyPolicy(), reader: env.reader, kb: kbDummy, config: env.config, enableDeduction: true})
  })
  const dummyFullVal = skipFullVal
    ? {counts: {right: 0, gradedTurns: 0}}
    : await evaluateConversationSuite({
        suite: fullValSuite,
        systemName: 'Dummy (turnIndex, firstItem)',
        createAdapter: () => createCognitiveSession({policy: createTurnFirstItemDummyPolicy(), reader: env.reader, kb: kbDummy, config: env.config, enableDeduction: true})
      })

  const coherence308Path = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/dialogue/coherence.jsonl')
  const coherence600Path = resolve(SOPWORLDS, 'nlu-demo/benchmarks/webmeet/cases/dialogue/coherence-wide.jsonl')

  const systemReports = {}
  const tracesDir = resolve(outPath, '..', 'eval-case-traces')
  mkdirSync(tracesDir, {recursive: true})

  for (const sys of systems) {
    const kb = env.makeKb()
    const assetColdLoadMs = Number((env.sharedAssetLoadMs + (sys.policy.archiveLoadMs ?? 0)).toFixed(3))
    const makeSession = () =>
      createCognitiveSession({
        policy: sys.policy,
        reader: env.reader,
        kb,
        config: env.config,
        enableDeduction: sys.enableDeduction
      })

    const coreValRep = await evaluateConversationSuite({
      suite: coreValSuite,
      systemName: sys.label,
      kb,
      disclosure: {assetColdLoadMs, datasetStatus: 'checkpoint-selection-validation-same-generator'},
      createAdapter: makeSession
    })
    const fullValRep = skipFullVal
      ? coreValRep
      : await evaluateConversationSuite({
          suite: fullValSuite,
          systemName: sys.label,
          kb,
          disclosure: {assetColdLoadMs, datasetStatus: 'checkpoint-selection-validation'},
          createAdapter: makeSession
        })
    const origMultiRep = await evaluateConversationSuite({suite: origMultiSuite, systemName: sys.label, kb, createAdapter: makeSession})
    const reordMultiRep = await evaluateConversationSuite({suite: reorderedMultiSuite, systemName: sys.label, kb, createAdapter: makeSession})
    const proposalSeenRep = await evaluateConversationSuite({
      suite: PROPOSAL_SECTION4_SEEN_STRUCTURE_SUITE,
      systemName: sys.label,
      kb,
      createAdapter: makeSession,
      disclosure: {seenStructure: true, status: 'seen-illustrative-structure-not-independent'}
    })

    const coh308 = await runCoherenceSuite(coherence308Path, sys.policy, env, sys.enableDeduction)
    const coh600 = await runCoherenceSuite(coherence600Path, sys.policy, env, sys.enableDeduction)
    const kb163 = await runKnowledge163Heldout(sys.policy, env, sys.enableDeduction)
    const mov20 = await runProbeReview6Movements(sys.policy, env, sys.enableDeduction)

    // Astra §5: Save per-case trace diagnostics (`id`, `calls`, `verdict`, `stateDiff`, `deductionAvailable`,
    // `deductionSelected`, `renderedCleanly`, `policyEmptyStop`, `gradeReason`) so failures can be inspected directly!
    const compactCaseDiagnostics = rep =>
      (rep.traces ?? []).map(tr => ({
        id: tr.id,
        ungraded: tr.ungraded,
        resolved: tr.resolved,
        calls: tr.calls,
        verdict: tr.verdict,
        stateDiff: tr.stateDiff,
        deductionAvailable: tr.deductionAvailable,
        deductionSelected: tr.deductionSelected,
        renderedCleanly: tr.renderedCleanly,
        policyEmptyStop: tr.policyEmptyStop,
        gradeReason: tr.gradeReason
      }))

    const traceFile = join(tracesDir, `${sys.key}-traces.json`)
    writeFileSync(
      traceFile,
      JSON.stringify(
        {
          system: sys.key,
          coreVal400Traces: coreValRep.traces,
          stratifiedVal1200Traces: fullValRep.traces
        },
        null,
        2
      ) + '\n'
    )

    const summarizeRep = r => ({
      sessionCreateMs: r.sessionCreateMs,
      assetColdLoadMs: r.assetColdLoadMs,
      nodeAssetPlusSessionColdStartMs: r.coldStartMs,
      browserInteractiveColdStartNote: 'Measure browser time-to-interactive separately via scripts/verify-browser.mjs',
      meanTurnLatencyMs: r.meanTurnLatencyMs,
      vsaDiagnostics: r.vsaDiagnostics,
      counts: r.counts,
      caseDiagnosticsFile: traceFile,
      caseDiagnosticsSummary: compactCaseDiagnostics(r)
    })

    systemReports[sys.key] = {
      label: sys.label,
      deductionEnabled: sys.enableDeduction,
      archivePath: sys.archivePath,
      archiveSha256: sha256File(sys.archivePath),
      assets: {
        ...fullValRep.assets,
        ...env.assetSizes,
        coldStartDownloadedBytes:
          (fullValRep.assets.policyArchiveBytes ?? 0) +
          env.assetSizes.readerBytes +
          env.assetSizes.commonsenseBytes +
          env.assetSizes.wasmBytes
      },
      coreVal400FreeRollout: {
        datasetStatus: 'checkpoint-selection-validation-same-generator (Opus §2)',
        ...summarizeRep(coreValRep)
      },
      stratifiedVal1200FreeRollout: {
        datasetStatus: 'checkpoint-selection-validation',
        ...summarizeRep(fullValRep)
      },
      turnOrderInvariance100: {
        originalOrderRight: origMultiRep.counts.right,
        originalOrderGraded: origMultiRep.counts.gradedTurns,
        originalOrderPct: Number(((100 * origMultiRep.counts.right) / Math.max(1, origMultiRep.counts.gradedTurns)).toFixed(1)),
        reorderedTurnsRight: reordMultiRep.counts.right,
        reorderedTurnsGraded: reordMultiRep.counts.gradedTurns,
        reorderedTurnsPct: Number(((100 * reordMultiRep.counts.right) / Math.max(1, reordMultiRep.counts.gradedTurns)).toFixed(1))
      },
      coherence308: {
        datasetStatus: 'development-material-failures-read (Opus §3.8)',
        ...coh308
      },
      coherenceWide600: {
        datasetStatus: 'development-material-failures-read (Opus §3.8)',
        ...coh600
      },
      knowledge163Heldout202: {
        datasetStatus: 'development-material-failures-read (Opus §3.8)',
        deductionNote: 'Public KB lookup suite; symbolic Deduction is not engaged on single-fact KB lookups (Opus §3.8).',
        ...kb163
      },
      probeReview6MovedObjects20: {
        datasetStatus: 'development-material-failures-read (Opus §3.8)',
        ...mov20
      },
      proposalSection4SeenStructure: {
        seenStructure: true,
        datasetStatus: 'seen-illustrative-structure-not-independent',
        note: 'PROPOSAL.md §4 structure was seen in training design (Opus §1.5); reported strictly as a smoke check, excluded from unseen scores.',
        ...summarizeRep(proposalSeenRep)
      }
    }
  }

  // Opus §3.8: Explicitly annotate whether Deduction changed outcomes on each diagnostic suite!
  for (const base of ['runA', 'runB']) {
    const onR = systemReports[`${base}_deduction_on`]
    const offR = systemReports[`${base}_deduction_off`]
    if (onR && offR) {
      for (const suiteKey of ['coherence308', 'coherenceWide600', 'knowledge163Heldout202', 'probeReview6MovedObjects20']) {
        const engaged =
          onR[suiteKey].right !== offR[suiteKey].right ||
          onR[suiteKey].wrong !== offR[suiteKey].wrong ||
          onR[suiteKey].unanswered !== offR[suiteKey].unanswered
        onR[suiteKey].deductionEngaged = engaged
        offR[suiteKey].deductionEngaged = engaged
      }
    }
  }

  const finalPayload = {
    timestamp: new Date().toISOString(),
    evaluationPath: 'browser-worker-parity (syntacticChunker chunker-i8.sc.gz + kernels.wasm + commonsense.json.gz + lazy gzipped KB shards, free multi-turn rollouts)',
    dummyTurnFirstItemBaseline: {
      coreVal400: dummyCoreVal.counts,
      coreVal400TurnPct: Number(((100 * dummyCoreVal.counts.right) / Math.max(1, dummyCoreVal.counts.gradedTurns)).toFixed(1)),
      coreVal400Item2PlusPct: Number(((100 * dummyCoreVal.counts.wmItem2PlusCorrect) / Math.max(1, dummyCoreVal.counts.wmItem2PlusCases)).toFixed(1)),
      stratifiedVal1200: dummyFullVal.counts,
      stratifiedVal1200TurnPct: Number(((100 * dummyFullVal.counts.right) / Math.max(1, dummyFullVal.counts.gradedTurns)).toFixed(1))
    },
    systems: systemReports
  }

  writeFileSync(outPath, JSON.stringify(finalPayload, null, 2) + '\n')
  console.log(JSON.stringify(finalPayload, null, 2))
}

await main()
