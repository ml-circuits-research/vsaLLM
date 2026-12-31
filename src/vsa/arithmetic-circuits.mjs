// Offline induction from verified numeric trees and pure execution of selected
// circuits. A postfix shape identifies a procedure, independently of its examples.
import {atom, ref, str, wire} from './wires.mjs'

const primitives = [
  {symbol: '+', code: 'a', op: 'arith_add', apply: (a, b) => a + b},
  {symbol: '-', code: 's', op: 'arith_sub', apply: (a, b) => a - b},
  {symbol: '*', code: 'm', op: 'arith_mul', apply: (a, b) => a * b},
  {symbol: '/', code: 'd', op: 'arith_div', apply: (a, b) => b === 0 ? NaN : a / b}
]

function analyze(expression) {
  const active = new Set()
  const values = []
  const shapes = new Set()
  function visit(tree) {
    if (Number.isFinite(tree)) {
      values.push(tree)
      return {shape: 'x', result: tree}
    }
    if (!Array.isArray(tree) || tree.length !== 3 || active.has(tree)) return null
    const op = primitives.find(p => p.symbol === tree[0])
    if (!op) return null
    active.add(tree)
    const a = visit(tree[1])
    const b = visit(tree[2])
    active.delete(tree)
    if (!a || !b) return null
    const result = op.apply(a.result, b.result)
    if (!Number.isFinite(result)) return null
    const shape = a.shape + b.shape + op.code
    shapes.add(shape)
    return {shape, result}
  }
  const root = visit(expression)
  return root && values.length > 1 ? {...root, values, shapes} : null
}

// Supervision only. Equal numbers in different leaf positions are independent
// parameters. The model must bind each position to its own source reference.
export function arithmeticTarget(expression) {
  const t = analyze(expression)
  return t && {id: 'arith.' + t.shape, values: t.values}
}

// Existing closed js-ir schema, restricted to numeric, single-entry trees.
const moduleWire = () => wire('mod.1', 'js-ir.module', str('path', 'arithmetic'), atom('revision', 1))
const entry = () => wire('fn.1', 'js-ir.fn', ref('module', 'mod.1'), atom('kind', 'entry'),
  atom('return_type', 'num'), str('export_name', 'solve'))
const param = n => wire('var.' + n, 'js-ir.param', ref('fn', 'fn.1'), atom('index', n), atom('ptype', 'num'))
const node = (n, op, a, b) => wire('node.' + n, 'js-ir.node', ref('fn', 'fn.1'),
  atom('op', op), atom('family', 'compute'), atom('out_type', 'num'), ref('a', a), ref('b', b))
const output = id => wire('ret.1', 'js-ir.return', ref('fn', 'fn.1'), ref('value', id))

function compile(shape, support) {
  const wires = [moduleWire(), entry()]
  const stack = []
  let arity = 0
  let nodes = 0
  for (const code of shape) {
    const op = primitives.find(p => p.code === code)
    const next = code === 'x' ? param(++arity) : node(++nodes, op.op, ...stack.splice(-2))
    wires.push(next)
    stack.push(next.id)
  }
  wires.push(output(stack.pop()))
  return {id: 'arith.' + shape, arity, support, wires}
}

export function induceArithmetic(rows) {
  const support = new Map()
  for (const {expression, group, result, split} of rows) {
    if (split !== 'train') continue
    if (!Number.isFinite(group) && !(typeof group === 'string' && group.trim())) continue
    const t = analyze(expression)
    if (!t || !Number.isFinite(result)) continue
    // The upstream labels were checked as rationals. Allow for binary64 rounding.
    const scale = Math.max(1, Math.abs(result), Math.abs(t.result))
    if (Math.abs(t.result - result) > Number.EPSILON * scale * t.values.length) continue
    for (const shape of t.shapes) {
      if (!support.has(shape)) support.set(shape, new Set())
      support.get(shape).add(String(group))
    }
  }
  return [...support.keys()].sort().filter(shape => support.get(shape).size >= 2)
    .map(shape => compile(shape, support.get(shape).size))
}

function matches(w, expected) {
  return w?.id === expected.id && w.type === expected.type && Array.isArray(w.slots) &&
    w.slots.length === expected.slots.length && expected.slots.every((s, i) =>
      Array.isArray(w.slots[i]) && w.slots[i].length === s.length && s.every((v, j) => v === w.slots[i][j]))
}

// Validate the canonical postorder, including references, while executing.
// No implicit values, forward references, unused inputs or native instructions.
export function runArithmetic(procedure, values) {
  const {id, arity, wires} = procedure ?? {}
  if (!Array.isArray(values) || values.length !== arity || arity < 2 ||
      !Array.isArray(wires) || wires.length !== 2 * arity + 2 ||
      !matches(wires[0], moduleWire()) || !matches(wires[1], entry())) return null
  const stack = []
  let input = 0
  let nodes = 0
  let shape = ''
  for (const w of wires.slice(2, -1)) {
    if (w?.type === 'js-ir.param') {
      const value = values[input]
      if (!Number.isFinite(value) || !matches(w, param(++input))) return null
      stack.push({id: w.id, value})
      shape += 'x'
    } else {
      const op = primitives.find(p => p.op === w?.slots?.[1]?.[2])
      if (!op || stack.length < 2) return null
      const [a, b] = stack.splice(-2)
      if (!matches(w, node(++nodes, op.op, a.id, b.id))) return null
      const value = op.apply(a.value, b.value)
      if (!Number.isFinite(value)) return null
      stack.push({id: w.id, value})
      shape += op.code
    }
  }
  if (stack.length !== 1 || input !== arity || id !== 'arith.' + shape ||
      !matches(wires.at(-1), output(stack[0].id))) return null
  return stack[0].value
}
