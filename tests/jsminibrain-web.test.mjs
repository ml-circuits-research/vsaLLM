// Automated Tests for `/nlu-demo/jsMiniBrain/` Web Workspace, Stager Guards, & Standalone Sandbox Worker
// (`tests/jsminibrain-web.test.mjs`) — Point C.

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import vm from 'node:vm'
import {stageJsMiniBrainWebBundle} from '../scripts/stage-web-jsminibrain.mjs'
import {createEmptyProgramGraph, applyProgramEdit} from '../src/jsminibrain/ir.mjs'
import {exportProgramToJavaScript} from '../src/jsminibrain/exporter.mjs'

const ROOT = resolve(import.meta.dirname, '..')

test('stageJsMiniBrainWebBundle enforces target directory guardrails and stages Point C UI + standalone worker', async () => {
  await assert.rejects(
    () => stageJsMiniBrainWebBundle({targetDir: '/home/salboaie/work/sopworlds/nlu-demo'}),
    /Refusing to stage into nlu-demo root/
  )
  await assert.rejects(
    () => stageJsMiniBrainWebBundle({targetDir: '/home/salboaie/work/sopworlds/nlu-demo/vsaLLM'}),
    /Refusing to stage into frozen/
  )

  const {targetDir, manifest} = await stageJsMiniBrainWebBundle()
  assert.equal(manifest.application, 'jsMiniBrain')
  assert.equal(manifest.demoRoute, '/nlu-demo/jsMiniBrain/')
  assert.equal(manifest.contractVersion, 'jsMiniBrain-v2')
  assert(existsSync(resolve(targetDir, 'index.html')))
  assert(existsSync(resolve(targetDir, 'app.mjs')))
  assert(existsSync(resolve(targetDir, 'worker.mjs')))
  assert(existsSync(resolve(targetDir, 'standalone-runner-worker.mjs')))
  assert(existsSync(resolve(targetDir, 'assets/jsminibrain.zip')))
  assert(existsSync(resolve(targetDir, 'assets/chunker-i8.sc.gz')))

  const html = readFileSync(resolve(targetDir, 'index.html'), 'utf8')
  assert(html.includes('id="preset-gallery"'), 'Expected Preset Gallery element')
  assert(html.includes('id="fn-name-input"'), 'Expected Editable Signature function name input')
  assert(html.includes('id="fn-params-input"'), 'Expected Editable Signature parameter input')
  assert(html.includes('id="examples-list"'), 'Expected Editable I/O Test Table')
  assert(html.includes('id="run-independent-btn"'), 'Expected Run JavaScript Independently button')
  assert(html.includes('Run JavaScript Independently'))
  assert(html.includes('id="wires-pane"'), 'Expected SOPLang Wires & Self-Repair Trace pane')
})

test('standalone-runner-worker.mjs executes clean human-readable exported JS with zero SOPLang runtime imports', () => {
  const workerPath = resolve(ROOT, 'web-jsminibrain/standalone-runner-worker.mjs')
  const workerCode = readFileSync(workerPath, 'utf8')
  assert(!workerCode.includes('import '), 'standalone-runner-worker.mjs must have zero module imports')

  // Build a clean typed SOPLang program and export human-readable JS
  let g = createEmptyProgramGraph({exportName: 'secondLargest'})
  g = applyProgramEdit(g, {
    type: 'tool.js-fn-def',
    args: {kind: 'fnkind.entry', returnType: 'type.any'}
  }).prog
  g = applyProgramEdit(g, {
    type: 'tool.js-param-add',
    args: {fn: 'fn.1', hint: 'arg.none', ptype: 'type.list'}
  }).prog
  g = applyProgramEdit(g, {
    type: 'tool.js-node-add',
    args: {fn: 'fn.1', op: 'op.group_unique', a: 'var.1', b: 'arg.none', c: 'arg.none'}
  }).prog
  g = applyProgramEdit(g, {
    type: 'tool.js-node-add',
    args: {fn: 'fn.1', op: 'op.order_desc', a: 'node.1', b: 'arg.none', c: 'arg.none'}
  }).prog
  g = applyProgramEdit(g, {
    type: 'tool.js-node-add',
    args: {fn: 'fn.1', op: 'op.select_at', a: 'node.2', b: 'const.1', c: 'const.null'}
  }).prog
  g = applyProgramEdit(g, {
    type: 'tool.js-node-add',
    args: {fn: 'fn.1', op: 'op.return', a: 'node.3', b: 'arg.none', c: 'arg.none'}
  }).prog

  const cleanExp = exportProgramToJavaScript(g, {esModule: true, readable: true, instrumented: false})
  assert.equal(cleanExp.ok, true)
  assert(!cleanExp.code.includes('_m'), 'Clean readable JS must not contain memo table _m')
  assert(!cleanExp.code.includes('_h_'), 'Clean readable JS must not contain thunk wrappers')

  let listener = null
  const replies = []
  const selfMock = {
    addEventListener(type, fn) {
      if (type === 'message') listener = fn
    },
    postMessage(msg) {
      replies.push(msg)
    }
  }
  const ctx = vm.createContext({
    self: selfMock,
    performance,
    Object,
    Array,
    Number,
    BigInt,
    Math,
    String,
    Boolean,
    JSON,
    RegExp,
    Error,
    TypeError,
    RangeError,
    Function
  })
  vm.runInContext(workerCode, ctx)
  assert.equal(typeof listener, 'function')

  listener({
    data: {
      runId: 7,
      code: cleanExp.code,
      entryName: 'secondLargest',
      tests: [
        {inputs: [[4, 9, 2, 9, 7]], output: 7},
        {inputs: [[6, 6]], output: null},
        {inputs: [[10, 20, 30]], output: 20}
      ]
    }
  })

  assert.equal(replies.length, 1)
  assert.equal(replies[0].ok, true)
  assert.equal(replies[0].entryName, 'secondLargest')
  assert.equal(replies[0].passedCount, 3)
  assert.equal(replies[0].failedCount, 0)
})
