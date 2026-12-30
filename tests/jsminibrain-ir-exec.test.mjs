// Unit & Parity Tests for SOPLang `k-js`, `kb-code.mjs`, `ir.mjs`, `menu.mjs`, `preview.mjs`,
// `exporter.mjs`, and `runner.mjs` (`tests/jsminibrain-ir-exec.test.mjs`).

import test from 'node:test'
import assert from 'node:assert/strict'
import {existsSync, readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {resolveSopworldsRoot} from '../scripts/workspace-root.mjs'
import {
  createEmptyProgramGraph,
  applyProgramEdit,
  addProgramLiteral,
  addProgramNativeNode,
  registerReadingLiterals,
  serializeProgramToSop,
  parseProgramFromSop
} from '../src/jsminibrain/ir.mjs'
import {compileJsMiniBrainMenu} from '../src/jsminibrain/menu.mjs'
import {previewProgramOnInput, deepEqualValues} from '../src/jsminibrain/preview.mjs'
import {exportProgramToJavaScript} from '../src/jsminibrain/exporter.mjs'
import {runNativeExportOnInput, runProgramChecks} from '../src/jsminibrain/runner.mjs'
import {createCodeKnowledgeBase} from '../src/jsminibrain/kb-code.mjs'
import {openSyntaxReader, readProgrammingRequest} from '../src/jsminibrain/reading.mjs'
import {buildBootstrapArchive, createVsaModel} from '../src/vsa/index.mjs'

const ROOT = resolve(import.meta.dirname, '..')
const SOPWORLDS = resolveSopworldsRoot(import.meta.dirname)
const CHUNKER_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/textVSA/weights/chunker-i8.sc.gz')
const WASM_PATH = resolve(SOPWORLDS, 'wireVM-webmeet/models/common/assets/kernels.wasm')
const SCHEMA_MJS_PATH = resolve(SOPWORLDS, 'soplang-nlu/lib/schema.mjs')

test('SOPLang k-js schema.sop and catalog.sop pass soplang-nlu checkSchema & checkCircuit with 0 errors', async () => {
  const {loadSchema, checkSchema, checkCircuit} = await import(SCHEMA_MJS_PATH)
  const schemaText = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/schema.sop'), 'utf8')
  const catalogText = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')

  const schemaFindings = checkSchema(schemaText)
  assert.deepEqual(schemaFindings, [], `k-js schema findings: ${JSON.stringify(schemaFindings)}`)

  const schema = loadSchema(schemaText)
  const circuitFindings = checkCircuit(catalogText, schema, {order: true, complete: true})
  assert.deepEqual(circuitFindings, [], `k-js catalog findings: ${JSON.stringify(circuitFindings)}`)
})

test('kb-code.mjs derives degree->radian unit mismatch + bridging formula and preserves largest_string ambiguity', async () => {
  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const catalogText = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/k-js/catalog.sop'), 'utf8')
  const codeKb = createCodeKnowledgeBase({sopText: catalogText})

  const angleReq = readProgrammingRequest(
    'Write a function taking an angle in degrees and computing its sine.',
    reader
  )
  const angleRes = await codeKb.retrieveAndDeduceForRequest(angleReq)
  assert(angleRes.deductions.some(d => d.kind === 'unit_mismatch' && d.actualUnit === 'degree' && d.requiredUnit === 'radian'))
  assert(angleRes.retrievedRecords.some(r => r.id === 'f.deg_to_rad'))

  const strReq = readProgrammingRequest('Return the largest string in a list of strings.', reader)
  const strRes = await codeKb.retrieveAndDeduceForRequest(strReq)
  assert(strRes.ambiguities.some(a => a.group === 'largest_string' && a.candidates.length >= 2))
})

test('jsMiniBrain menu compiles cleanly and standalone bootstrap policy runs with successive argument conditioning', async () => {
  const config = await compileJsMiniBrainMenu()
  assert.equal(config.mode, 'jsMiniBrain')
  assert.equal(config.contractVersion, 'jsMiniBrain-v1')
  assert.equal(config.argConditioning, 'successive')
  assert(config.ops.includes('tool.js-node-add'))
  assert(config.ops.includes('tool.js-replace-op'))
  assert(config.ops.includes('tool.js-run-checks'))
  assert(config.ops.includes('tool.js-submit'))

  const archiveBuf = await buildBootstrapArchive(config)
  const model = await createVsaModel({archiveBytes: archiveBuf, config})
  assert.equal(model.mode, 'jsMiniBrain')
  assert.equal(model.untrained, true)
})

test('IR edits, preview, exporter, repair, and multi-turn revision (secondLargestDistinct -> allow duplicates)', () => {
  let prog = createEmptyProgramGraph({exportName: 'secondLargestDistinct'})
  const apply = (type, args) => {
    const res = applyProgramEdit(prog, {type, args})
    assert(res.ok, `Edit ${type} failed: ${res.reason}`)
    prog = res.prog
    return res
  }

  // 1. Construct initial wrong attempt (ascending instead of descending, as in jsMiniBrain.md §4):
  apply('tool.js-fn-def', {kind: 'fnkind.entry', returnType: 'type.any'}) // @fn.1
  apply('tool.js-param-add', {fn: 'fn.1', ptype: 'type.list', hint: 'arg.none'}) // @var.1
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.group_unique', a: 'var.1'}) // @node.1
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.order_asc', a: 'node.1'}) // @node.2 (intentionally wrong!)
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.select_rank', a: 'node.2', b: 'const.2', c: 'const.null'}) // @node.3
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.return', a: 'node.3'}) // @node.4

  const examples = [
    {id: 'ex.1', inputs: [[4, 9, 2, 9, 7]], output: 7},
    {id: 'ex.2', inputs: [[6, 6]], output: null},
    {id: 'ex.3', inputs: [[10, 0, 10]], output: 0} // zero at rank 2 stays 0, not null!
  ]

  // Check wrong attempt: observes intermediate `[2, 4, 7, 9]` and mismatch `4 !== 7`!
  const badCheck = runProgramChecks(prog, examples)
  assert.equal(badCheck.status, 'failed')
  assert.equal(badCheck.previewNativeParity, true)
  assert.equal(badCheck.exampleResults[0].nativeOutput, 4)
  assert.deepEqual(badCheck.exampleResults[0].nodeValues['node.1'], [4, 9, 2, 7])
  assert.deepEqual(badCheck.exampleResults[0].nodeValues['node.2'], [2, 4, 7, 9])

  // 2. Repair via `tool.js-replace-op` (`op.order_asc` -> `op.order_desc`)
  apply('tool.js-replace-op', {target: 'node.2', op: 'op.order_desc'})
  const goodCheck = runProgramChecks(prog, examples)
  assert.equal(goodCheck.status, 'all_passed')
  assert.equal(goodCheck.passedCount, 3)
  assert.equal(goodCheck.previewNativeParity, true)

  // Verify input immutability explicitly
  const inputArr = [4, 9, 2, 9, 7]
  const natRes = runNativeExportOnInput(prog, [inputArr])
  assert.equal(natRes.status, 'ok')
  assert.equal(natRes.output, 7)
  assert.equal(natRes.mutatedInput, false)
  assert.deepEqual(inputArr, [4, 9, 2, 9, 7])

  // 3. Follow-up revision ("Actually, allow duplicates" — jsMiniBrain.md §1):
  // Deleting `node.1` BEFORE rewiring `node.2` must be rejected because `node.2` still consumes `node.1`!
  const prematureDel = applyProgramEdit(prog, {type: 'tool.js-delete-node', args: {target: 'node.1'}})
  assert.equal(prematureDel.ok, false)

  apply('tool.js-replace-arg', {target: 'node.2', slot: 'slot.a', value: 'var.1'})
  apply('tool.js-delete-node', {target: 'node.1'})

  const revCheck = runProgramChecks(prog, [
    {id: 'ex.1', inputs: [[4, 9, 2, 9, 7]], output: 9},
    {id: 'ex.2', inputs: [[6, 6]], output: 6}
  ])
  assert.equal(revCheck.status, 'all_passed')
  assert.equal(revCheck.previewNativeParity, true)
  assert(serializeProgramToSop(prog).includes('@node.2 js-ir.node fn=$fn.1 op=order_desc family=order out_type=list a=$var.1'))
})

test('SOPLang js-ir schema.sop passes checkSchema (0 errors) and arbitrary-literal + native-node programs pass checkCircuit & round-trip', async () => {
  const {loadSchema, checkSchema, checkCircuit} = await import(SCHEMA_MJS_PATH)
  const jsIrSchemaText = readFileSync(resolve(ROOT, 'src/jsminibrain/schemas/js-ir/schema.sop'), 'utf8')
  const schemaFindings = checkSchema(jsIrSchemaText)
  assert.deepEqual(schemaFindings, [], `js-ir schema findings: ${JSON.stringify(schemaFindings)}`)
  const jsIrSchema = loadSchema(jsIrSchemaText)

  const reader = await openSyntaxReader(readFileSync(CHUNKER_PATH), {
    wasm: existsSync(WASM_PATH) ? readFileSync(WASM_PATH) : null
  })
  const req = readProgrammingRequest(
    'Convert degrees to radians using 180 and replace "%20" in label: 90 -> 1.5707963267948966.',
    reader
  )

  let prog = registerReadingLiterals(createEmptyProgramGraph({exportName: 'degToRad'}), req)
  // Bind arbitrary literal `180` from Reading (`code.1`) into typed `@lit.1` (`js-ir.literal`) via `tool.js-literal-add`!
  const span180 = req.codeSpans.find(s => s.raw === '180')
  assert(span180, 'Expected Reading to extract arbitrary literal 180')

  const apply = (type, args) => {
    const res = applyProgramEdit(prog, {type, args})
    assert(res.ok, `Edit ${type} failed: ${res.reason}`)
    prog = res.prog
  }
  apply('tool.js-fn-def', {kind: 'fnkind.entry', returnType: 'type.num'})
  apply('tool.js-param-add', {fn: 'fn.1', ptype: 'type.num', hint: 'arg.none'})
  apply('tool.js-literal-add', {source: span180.spanId, ptype: 'type.int'}) // @lit.1 = 180
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.arith_mul', a: 'var.1', b: 'const.pi'})
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.arith_div', a: 'node.1', b: 'lit.1'})
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.return', a: 'node.2'})

  const chk = runProgramChecks(prog, [{id: 'ex.1', inputs: [90], output: Math.PI / 2}])
  assert.equal(chk.status, 'all_passed')

  // Serialize full circuit (including Reading code_span/spec_* wires + program + check feedback) and validate with checkCircuit!
  const sopCircuit = serializeProgramToSop(prog, {reading: req, checkResult: chk})
  const circuitFindings = checkCircuit(sopCircuit, jsIrSchema, {order: true, complete: true})
  assert.deepEqual(circuitFindings, [], `js-ir circuit findings: ${JSON.stringify(circuitFindings)}\n${sopCircuit}`)

  // Deterministic round-trip: parse `.sop` circuit text -> export JS -> run native check
  const roundTripped = parseProgramFromSop(sopCircuit)
  const rtCheck = runProgramChecks(roundTripped, [
    {id: 'ex.1', inputs: [90], output: Math.PI / 2},
    {id: 'ex.2', inputs: [180], output: Math.PI}
  ])
  assert.equal(rtCheck.status, 'all_passed')
  assert.equal(rtCheck.previewNativeParity, true)

  // Verify `js.native` (`js-ir.native`) marks preview as `requires_native_execution` while native JS runs cleanly!
  let natProg = createEmptyProgramGraph({exportName: 'extractDigitsRegex'})
  natProg = applyProgramEdit(natProg, {type: 'tool.js-fn-def', args: {kind: 'fnkind.entry', returnType: 'type.str'}}).prog
  natProg = applyProgramEdit(natProg, {type: 'tool.js-param-add', args: {fn: 'fn.1', ptype: 'type.str', hint: 'arg.none'}}).prog
  const addedNat = addProgramNativeNode(natProg, {
    fnId: 'fn.1',
    syntaxKind: 'regex_replace',
    sourceCode: 'String($a).replace(/[^0-9]+/g, "")',
    sourceRange: 'L1:C1-L1:C36',
    requiresNative: true,
    a: 'var.1'
  })
  assert(addedNat.ok)
  natProg = applyProgramEdit(addedNat.prog, {type: 'tool.js-node-add', args: {fn: 'fn.1', op: 'op.return', a: 'native.1'}}).prog

  const natSop = serializeProgramToSop(natProg)
  assert.deepEqual(checkCircuit(natSop, jsIrSchema, {order: true, complete: true}), [])
  const prevNat = previewProgramOnInput(natProg, ['a1b23c'])
  assert.equal(prevNat.status, 'requires_native_execution')
  const execNat = runNativeExportOnInput(parseProgramFromSop(natSop), ['a1b23c'])
  assert.equal(execNat.status, 'ok')
  assert.equal(execNat.output, '123')
})

test('General recursion & higher-order function passing: arbitrary-depth nested folderSize (jsMiniBrain.md §3)', () => {
  // Entry `size(entry)` where File = `{bytes: int}` and Folder = `{children: List<Entry>}`:
  //   if (Object.hasOwn(entry, "bytes")) return entry.bytes;
  //   else return sum(map(entry.children, size), empty=0);
  let prog = createEmptyProgramGraph({exportName: 'folderSize'})
  prog.literals['code.bytes'] = {id: 'code.bytes', value: 'bytes', ptype: 'type.str', raw: '"bytes"'}
  prog.literals['code.children'] = {id: 'code.children', value: 'children', ptype: 'type.str', raw: '"children"'}

  const apply = (type, args) => {
    const res = applyProgramEdit(prog, {type, args})
    assert(res.ok, `Edit ${type} failed: ${res.reason}`)
    prog = res.prog
  }

  apply('tool.js-fn-def', {kind: 'fnkind.entry', returnType: 'type.int'}) // @fn.1 (`size`)
  apply('tool.js-param-add', {fn: 'fn.1', ptype: 'type.record', hint: 'arg.none'}) // @var.1 (`entry`)
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.combine_contains', a: 'var.1', b: 'code.bytes'}) // @node.1 (`has bytes?`)
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.select_field', a: 'var.1', b: 'code.bytes', c: 'const.0'}) // @node.2 (`entry.bytes`)
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.select_field', a: 'var.1', b: 'code.children', c: 'const.empty_list'}) // @node.3 (`entry.children`)
  // Pass `@fn.1` (`size` itself!) as first-class mapper argument to `op.transform_map`!
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.transform_map', a: 'node.3', b: 'fn.1'}) // @node.4 (`map(children, size)`)
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.agg_sum', a: 'node.4', b: 'arg.none', c: 'const.0'}) // @node.5 (`sum(..., 0)`)
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.branch_if', a: 'node.1', b: 'node.2', c: 'node.5'}) // @node.6 (lazy!)
  apply('tool.js-node-add', {fn: 'fn.1', op: 'op.return', a: 'node.6'}) // @node.7

  const tree = {
    children: [
      {bytes: 120},
      {children: []},
      {
        children: [
          {bytes: 30},
          {children: [{children: [{bytes: 50}, {bytes: 7}]}]}
        ]
      }
    ]
  }

  const prev = previewProgramOnInput(prog, [tree])
  const nat = runNativeExportOnInput(prog, [tree])
  const exported = exportProgramToJavaScript(prog)
  assert.equal(exported.ok, true)
  assert.equal(prev.status, 'ok')
  assert.equal(nat.status, 'ok')
  assert.equal(prev.output, 207)
  assert.equal(nat.output, 207)
  assert(deepEqualValues(prev.output, nat.output))
})
