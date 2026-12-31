// Basic arithmetic wire vocabulary and validated execution.
import {atom, ref, str, wire} from '../wires/slots.mjs'

export const primitives = [
  {symbol: '+', code: 'a', op: 'arith_add', apply: (a, b) => a + b},
  {symbol: '-', code: 's', op: 'arith_sub', apply: (a, b) => a - b},
  {symbol: '*', code: 'm', op: 'arith_mul', apply: (a, b) => a * b},
  {symbol: '/', code: 'd', op: 'arith_div', apply: (a, b) => b === 0 ? NaN : a / b}
]

// Existing closed js-ir schema, restricted to numeric, single-entry trees.
export const moduleWire = () => wire('mod.1', 'js-ir.module', str('path', 'arithmetic'), atom('revision', 1))
export const entry = () => wire('fn.1', 'js-ir.fn', ref('module', 'mod.1'), atom('kind', 'entry'),
  atom('return_type', 'num'), str('export_name', 'solve'))
export const param = n => wire('var.' + n, 'js-ir.param', ref('fn', 'fn.1'), atom('index', n), atom('ptype', 'num'))
export const node = (n, op, a, b) => wire('node.' + n, 'js-ir.node', ref('fn', 'fn.1'),
  atom('op', op), atom('family', 'compute'), atom('out_type', 'num'), ref('a', a), ref('b', b))
export const output = id => wire('ret.1', 'js-ir.return', ref('fn', 'fn.1'), ref('value', id))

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
