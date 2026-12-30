// Illustrative Riga / Oslo 5-Turn Pipeline & Paired-Offer Test (`tests/riga-oslo.test.mjs`) — vsaLLM-proposal.md §4.
//
// IMPORTANT MODEL INTEGRITY DISCLOSURE:
// Per `PROPOSAL.md` §4 ("Illustrative behavior, excluded from training and independent evaluation")
// and `AGENTS.md`, this test uses an explicit scripted oracle policy (`policyOrigin: "oracle-smoke-test"`)
// to verify the 6-step Cognitive Architecture pipeline (`Reading -> Retrieval <-> Deduction -> Decision -> Execution -> Update`),
// multi-part splitting, selectable `@wm.*` references, pending correction confirmation, and justified abstention.
// None of this oracle trace is ever credited to an untrained or trained neural policy.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {compileVsaLlmMenu} from '../src/tools/menu.mjs'
import {openSyntaxReader} from '../src/cognitive/reading.mjs'
import {createCognitiveSession} from '../src/cognitive/loop.mjs'
import {createKnowledgeBase} from '../src/kb/index.mjs'
import {get} from '../src/vsa/wires.mjs'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'

const CHUNKER_PATH = resolve(resolveSopworldsRoot(import.meta.dirname), 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(resolveSopworldsRoot(import.meta.dirname), 'wireVM-webmeet/models/common/assets/kernels.wasm')

async function openRealReader() {
  assert(existsSync(CHUNKER_PATH), `Real chunker-i8.sc.gz required for Riga/Oslo test at ${CHUNKER_PATH}`)
  return openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null,
    allowTestChunker: false
  })
}

function createRigaOsloOraclePolicy() {
  const findVal = (wires, text) =>
    wires.find(w => w.type === 'vm.value' && get(w, 'text').toLowerCase() === text.toLowerCase())?.id

  return {
    mode: 'oracle-test',
    untrained: false,
    begin(ctx) {
      let step = 0
      return (_enc, meta) => {
        step++
        const wires = meta.allVisibleWires ?? ctx.inputWires ?? []
        const wm = meta.workingMemory ?? ctx.workingMemory
        const words = (ctx.reading ?? [])
          .flatMap(r => (r.sourceOrder ?? []).map(o => o.value.toLowerCase()))

        // Turn 1: "I spent two nights in Riga and five in Oslo."
        if (words.includes('riga') && words.includes('oslo')) {
          if (step === 1) {
            return {
              stop: false,
              call: {
                type: 'tool.session-remember',
                args: {
                  subject: 'party.user',
                  field: 'field.stay',
                  value: findVal(wires, 'two nights') ?? findVal(wires, 'two'),
                  role: findVal(wires, 'Riga'),
                  unit: findVal(wires, 'nights')
                }
              }
            }
          }
          if (step === 2) {
            return {
              stop: false,
              call: {
                type: 'tool.session-remember',
                args: {
                  subject: 'party.user',
                  field: 'field.stay',
                  value: findVal(wires, 'five nights') ?? findVal(wires, 'five'),
                  role: findVal(wires, 'Oslo'),
                  unit: findVal(wires, 'nights')
                }
              }
            }
          }
          if (step === 3) {
            return {
              stop: false,
              call: {
                type: 'tool.dialog-say',
                args: {
                  act: 'act.interest',
                  topic: 'topic.travel',
                  tone: 'tone.cheerful',
                  move: 'move.more',
                  field: 'arg.none',
                  kind: 'kind.none',
                  about: 'arg.none'
                }
              }
            }
          }
          return {stop: true, call: null}
        }

        // Turn 2: "Which one did I stay in longer?"
        if (words.includes('which') && words.includes('one') && words.includes('longer')) {
          if (step === 1) {
            const concId = wm?.conclusions?.[0]?.id
            assert(concId, 'Expected workingMemory Deduction to prepare @wm.c1 comparative conclusion')
            return {
              stop: false,
              call: {
                type: 'tool.reason-render',
                args: {format: 'rout.explain', verdict: concId, focus: 'arg.none'}
              }
            }
          }
          return {stop: true, call: null}
        }

        // Turn 3: "Sorry, I got them backwards."
        if (words.includes('backwards')) {
          if (step === 1) {
            return {
              stop: false,
              call: {
                type: 'tool.session-offer-correction',
                args: {kind: 'corr.swap_recent', field: 'field.stay', value: 'arg.none', role: 'arg.none'}
              }
            }
          }
          return {stop: true, call: null}
        }

        // Turn 4 Part 1: "Yes." or "No." confirming/rejecting active @wm.offer1 from history!
        if ((words.includes('yes') || words.includes('no')) && words.length <= 2) {
          if (step === 1) {
            const offerId = wm?.offers?.[0]?.id ?? 'wm.offer1'
            const dec = words.includes('yes') ? 'confirm.accept' : 'confirm.reject'
            return {
              stop: false,
              call: {
                type: 'tool.session-apply-correction',
                args: {decision: dec, offer: offerId}
              }
            }
          }
          return {stop: true, call: null}
        }

        // Turn 4 Part 2: "So which was longer?"
        if (words.includes('which') && words.includes('longer')) {
          if (step === 1) {
            const concId = wm?.conclusions?.[0]?.id
            assert(concId, 'Expected workingMemory Deduction to recompute @wm.c1 after Part 1 update')
            return {
              stop: false,
              call: {
                type: 'tool.reason-render',
                args: {format: 'rout.answer', verdict: concId, focus: 'arg.none'}
              }
            }
          }
          return {stop: true, call: null}
        }

        // Turn 5: "And where was I happier?"
        if (words.includes('happier')) {
          if (step === 1) {
            const nothingId = wm?.nothings?.[0]?.id
            assert(nothingId, 'Expected workingMemory to flag @wm.n1 unestablished-by-duration')
            return {
              stop: false,
              call: {
                type: 'tool.reason-render',
                args: {format: 'rout.answer', verdict: nothingId, focus: 'arg.none'}
              }
            }
          }
          return {stop: true, call: null}
        }

        return {stop: true, call: null}
      }
    }
  }
}

test('vsaLLM-proposal.md §4: full 5-turn Riga/Oslo conversation through the 6-step cognitive loop (real syntacticChunker)', async () => {
  const config = await compileVsaLlmMenu()
  const reader = await openRealReader()
  assert.equal(reader.readerName, 'syntacticChunker')
  const kb = createKnowledgeBase()
  const session = createCognitiveSession({
    policy: createRigaOsloOraclePolicy(),
    reader,
    kb,
    config,
    policyOrigin: 'oracle-architectural-smoke-test'
  })

  // 1. "I spent two nights in Riga and five in Oslo."
  const t1 = await session.send('I spent two nights in Riga and five in Oslo.')
  assert(t1.replyText.endsWith('?'), `Expected follow-up question on Turn 1, got: ${t1.replyText}`)
  assert.equal(session.getState().facts.length, 2)
  // Verify conversation-local boundary: public KB has NOT absorbed visitor trip claims!
  const kbLeakCheck = await kb.find('Riga', 'knowledge.places')
  assert.equal(kbLeakCheck.records.some(r => String(r.fields?.stay ?? '').includes('two')), false)

  // 2. "Which one did I stay in longer?"
  const t2 = await session.send('Which one did I stay in longer?')
  assert.equal(t2.replyText, 'Oslo. Five nights there, compared with two in Riga.')
  assert.equal(t2.exchange.partTraces[0].workingMemory.conclusions.length, 1, 'Expected zero duplicate conclusions')
  assert.equal(t2.exchange.partTraces[0].workingMemory.conclusions[0].answer, 'Oslo')

  // 3. "Sorry, I got them backwards."
  const t3 = await session.send('Sorry, I got them backwards.')
  assert.equal(t3.replyText, 'Do you mean five nights in Riga and two in Oslo?')
  assert(session.getState().pendingOffer, 'Pending correction offer must be retained in sessionState')
  assert.equal(session.getState().openQuestion?.kind, 'confirm-correction')

  // 4. "Yes. So which was longer?" (Multi-part turn: Part 1 confirms swap, Part 2 queries updated state!)
  const t4 = await session.send('Yes. So which was longer?')
  assert.equal(t4.exchange.partTraces.length, 2, 'Expected "Yes." and "So which was longer?" to run as 2 parts')
  assert.equal(t4.replyText, 'Riga, by three nights.')
  assert.equal(session.getState().pendingOffer, null, 'Confirmed offer must be closed')
  assert.equal(session.getState().openQuestion, null, 'Answered confirmation question must be closed')
  assert.equal(t4.exchange.priorValues.length, 2, 'History must preserve prior values before correction')

  // 5. "And where was I happier?" (Compositional missing-property explanation, zero literal PROPOSAL §4 template)
  const t5 = await session.send('And where was I happier?')
  assert.equal(t5.exchange.partTraces[0].workingMemory.nothings.length, 1, 'Expected zero duplicate nothings')
  assert(t5.replyText.includes('does not establish') && t5.replyText.includes('happier'), `Unexpected abstention: ${t5.replyText}`)
  assert.equal(t5.exchange.outcomes[0].status, 'miss')
})

test('vsaLLM-proposal.md §4 paired case: rejecting or altering the previous offer changes what the final sentence produces', async () => {
  const config = await compileVsaLlmMenu()
  const reader = await openRealReader()
  const kb = createKnowledgeBase()
  const session = createCognitiveSession({
    policy: createRigaOsloOraclePolicy(),
    reader,
    kb,
    config,
    policyOrigin: 'oracle-architectural-smoke-test'
  })

  await session.send('I spent two nights in Riga and five in Oslo.')
  await session.send('Sorry, I got them backwards.')
  // Reject the offered swap, then ask the exact same question "So which was longer?"
  const tReject = await session.send('No. So which was longer?')
  assert.equal(tReject.replyText, 'Oslo, by three nights.')

  // Also verify "Yes." when NO offer is open returns a distinguishable `rejected` (`no-open-offer`) outcome!
  const tStrayYes = await session.send('Yes.')
  assert.equal(tStrayYes.exchange.outcomes[0].status, 'rejected')
})
