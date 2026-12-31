import test from 'node:test'
import assert from 'node:assert/strict'
import {executeReasonRender} from '../src/tools/render.mjs'

const answer = id => ({id, answer: id, verdict: 'yes', shortAnswer: id})
const render = (verdict, facts, conclusions) =>
  executeReasonRender({args: {verdict, format: 'rout.answer'}}, {workingMemory: {facts, conclusions}})

test('A rejected fact cannot silently turn into a different conclusion', () => {
  const first = answer('wm.c1')
  const second = answer('wm.c2')
  for (const fields of [{subject: 'booking'}, {role: 'booking'}, {isBookingSlot: true}]) {
    const facts = [{id: 'wm.f1', ...fields}]
    for (const order of [[first, second], [second, first], []]) {
      const out = render('@wm.f1', facts, order)
      assert.equal(out.status, 'rejected')
      assert.equal(out.reason, 'booking-fact-not-renderable-by-reason-render')
      assert.equal(out.selectedRef, 'wm.f1')
      assert.equal(out.reply, undefined)
    }
    assert.equal(render('@wm.c2', facts, [first, second]).selectedRef, 'wm.c2')
  }
})
